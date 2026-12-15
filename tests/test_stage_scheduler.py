import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from keyframe import stage_scheduler as scheduler_module
from keyframe import transcript
from keyframe.stage_scheduler import (
    ActiveStage,
    DIARIZATION_MEMORY_GIB,
    FRAME_MEMORY_GIB,
    GIB,
    NATIVE_THREAD_ENVIRONMENT,
    RuntimeResources,
    StageScheduler,
    configure_worker_thread_budget,
    complete_transcription_with_auto_fallback,
    diarization_demand,
    frame_demand,
    transcription_demand,
)
from keyframe.stage_supervisor import (
    StageCheckpointError,
    StageProtocolError,
    StageSupervisor,
    StageWorkerError,
    TranscriptionWorkerRequest,
    _execute_worker,
    transcription_worker_entry,
)


AMPLE_MEMORY = 64 * GIB


def _resources(cpus=8, memory=AMPLE_MEMORY):
    return RuntimeResources(cpus, memory)


def _scheduler(*, policy="auto", cpus=8, memory=AMPLE_MEMORY):
    return StageScheduler(
        policy,
        resource_probe=lambda: _resources(cpus, memory),
    )


def test_injected_runtime_resources_have_stable_default_source():
    assert RuntimeResources(8, AMPLE_MEMORY).source == "injected"
    with pytest.raises(ValueError, match="resource source"):
        RuntimeResources(8, AMPLE_MEMORY, source="mystery")


def test_stage_memory_estimates_match_admission_contract():
    assert {
        model: transcription_demand(model, backend="whisper").memory_bytes // GIB
        for model in ("tiny", "base", "small", "medium", "large")
    } == {"tiny": 3, "base": 3, "small": 4, "medium": 6, "large": 11}
    assert diarization_demand("cpu").memory_bytes == DIARIZATION_MEMORY_GIB * GIB
    assert frame_demand("mps").memory_bytes == FRAME_MEMORY_GIB * GIB


@pytest.mark.parametrize(
    ("first", "second", "expected_mode"),
    [
        (transcription_demand("medium", backend="mlx"), diarization_demand("cpu"), "parallel"),
        (transcription_demand("medium", backend="mlx"), frame_demand("mps"), "serial"),
        (transcription_demand("medium", backend="mlx"), diarization_demand("mps"), "serial"),
        (diarization_demand("mps"), frame_demand("mps"), "serial"),
        (
            transcription_demand("medium", backend="whisper", device="cuda"),
            diarization_demand("cpu"),
            "parallel",
        ),
        (
            transcription_demand("medium", backend="whisper", device="cuda"),
            diarization_demand("cuda:0"),
            "serial",
        ),
        (
            transcription_demand("medium", backend="whisper", device="cpu"),
            diarization_demand("cuda"),
            "parallel",
        ),
        (
            transcription_demand("medium", backend="whisper", device="cpu"),
            diarization_demand("cpu"),
            "parallel",
        ),
        (frame_demand("cuda:1"), diarization_demand("cuda:0"), "parallel"),
        (frame_demand("cuda:0"), diarization_demand("cuda"), "serial"),
    ],
)
def test_auto_schedule_covers_device_pairings(first, second, expected_mode):
    decision = _scheduler().decide((first, second))

    assert decision.mode == expected_mode


def test_faster_whisper_stage_scheduler_demand_and_device_pairings():
    demand = transcription_demand("medium", backend="faster-whisper")
    assert demand.device == "cuda"
    assert demand.accelerator == "cuda:0"
    assert demand.memory_bytes == 6 * GIB

    with pytest.raises(ValueError, match="cuda"):
        transcription_demand("medium", backend="faster-whisper", device="cpu")

    scheduler = _scheduler()
    assert scheduler.decide((demand, diarization_demand("cpu"))).mode == "parallel"
    assert scheduler.decide((demand, diarization_demand("cuda"))).mode == "serial"
    assert scheduler.decide((demand, frame_demand("cuda"))).mode == "serial"


@pytest.mark.parametrize("cpus", [1, 2, 3])
def test_auto_cpu_transcription_and_diarization_require_four_cpus(cpus):
    decision = _scheduler(cpus=cpus).decide(
        (
            transcription_demand("tiny", backend="whisper", device="cpu"),
            diarization_demand("cpu"),
        )
    )

    assert not decision.parallel
    assert "at least four CPUs" in decision.reason


def test_auto_cpu_transcription_and_diarization_split_thread_budget():
    decision = _scheduler(cpus=9).decide(
        (
            transcription_demand("small", backend="whisper", device="cpu"),
            diarization_demand("cpu"),
        )
    )

    assert decision.parallel
    assert decision.cpu_threads_for("transcription") == 4
    assert decision.cpu_threads_for("diarization") == 4


def test_parallel_mlx_and_cpu_diarization_keeps_diarization_half_width():
    decision = _scheduler(cpus=10).decide(
        (
            transcription_demand("medium", backend="mlx"),
            diarization_demand("cpu"),
        )
    )

    assert decision.parallel
    assert decision.cpu_threads_for("diarization") == 5


def test_auto_cpu_frames_do_not_overlap_cpu_transcript_stages():
    decision = _scheduler(cpus=16).decide(
        (frame_demand("cpu"), diarization_demand("cpu"))
    )

    assert not decision.parallel
    assert "CPU frame work" in decision.reason


def test_explicit_parallel_cannot_force_cpu_frames_over_cpu_diarization(caplog):
    caplog.set_level(logging.WARNING)

    decision = _scheduler(policy="parallel", cpus=16).decide(
        (frame_demand("cpu"), diarization_demand("cpu"))
    )

    assert not decision.parallel
    assert "CPU frame-stage exclusion" in caplog.text


@pytest.mark.parametrize(
    ("available_memory", "parallel"),
    [
        (11 * GIB - 1, False),
        (11 * GIB, True),
        (None, False),
    ],
)
@pytest.mark.parametrize(
    "stages",
    [
        (
            transcription_demand("medium", backend="mlx"),
            diarization_demand("cpu"),
        ),
        (diarization_demand("cpu"), frame_demand("mps")),
    ],
)
def test_auto_memory_admission_requires_exactly_ten_percent_headroom(
    available_memory,
    parallel,
    stages,
):
    decision = _scheduler(memory=available_memory).decide(stages)

    assert decision.required_memory_bytes == 11 * GIB
    assert decision.parallel is parallel


@pytest.mark.parametrize(
    ("percentage", "total", "expected"),
    [
        (0, 16 * GIB, 0),
        (100, 16 * GIB, 16 * GIB),
        (37, 101, 37),
    ],
)
def test_macos_memory_pressure_probe_parses_bounded_percentage_with_flooring(
    monkeypatch,
    percentage,
    total,
    expected,
):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if args[0] == "memory_pressure":
            return SimpleNamespace(
                stdout=(
                    "header\n  System-wide   memory free percentage :  "
                    f"{percentage} %  \n"
                )
            )
        if args[0] == "sysctl":
            return SimpleNamespace(stdout=f" {total} \n")
        pytest.fail("a valid pressure result must not invoke vm_stat")

    monkeypatch.setattr(scheduler_module.subprocess, "run", run)
    monkeypatch.setattr(scheduler_module.sys, "platform", "darwin")

    assert scheduler_module._probe_available_memory() == (
        expected,
        "macos-memory-pressure",
    )
    assert [call[0] for call in calls] == [
        ["memory_pressure", "-Q"],
        ["sysctl", "-n", "hw.memsize"],
    ]
    assert all(call[1]["timeout"] == 2.0 for call in calls)
    assert all(call[1]["check"] is True for call in calls)


@pytest.mark.parametrize(
    "failure_kind",
    [
        "pressure-missing",
        "pressure-timeout",
        "pressure-nonzero",
        "pressure-malformed",
        "pressure-out-of-range",
        "sysctl-missing",
        "sysctl-timeout",
        "sysctl-nonzero",
        "sysctl-malformed",
        "sysctl-invalid-size",
    ],
)
def test_macos_pressure_failures_fall_back_to_physical_vm_stat(
    monkeypatch,
    failure_kind,
):
    calls = []
    vm_stat_output = """Mach Virtual Memory Statistics: (page size of 4096 bytes)
Pages free:                               10.
Pages active:                             999.
Pages inactive:                           20.
Pages speculative:                        5.
Pages occupied by compressor:             500.
"""

    def run(args, **kwargs):
        calls.append((args, kwargs))
        command = args[0]
        if command == "memory_pressure":
            if failure_kind == "pressure-missing":
                raise FileNotFoundError("memory_pressure")
            if failure_kind == "pressure-timeout":
                raise scheduler_module.subprocess.TimeoutExpired(args, 2.0)
            if failure_kind == "pressure-nonzero":
                raise scheduler_module.subprocess.CalledProcessError(1, args)
            if failure_kind == "pressure-malformed":
                return SimpleNamespace(stdout="free percentage unknown")
            if failure_kind == "pressure-out-of-range":
                return SimpleNamespace(
                    stdout="System-wide memory free percentage: 101%"
                )
            return SimpleNamespace(
                stdout="System-wide memory free percentage: 50%"
            )
        if command == "sysctl":
            if failure_kind == "sysctl-missing":
                raise FileNotFoundError("sysctl")
            if failure_kind == "sysctl-timeout":
                raise scheduler_module.subprocess.TimeoutExpired(args, 2.0)
            if failure_kind == "sysctl-nonzero":
                raise scheduler_module.subprocess.CalledProcessError(1, args)
            if failure_kind == "sysctl-malformed":
                return SimpleNamespace(stdout="sixteen gibibytes")
            if failure_kind == "sysctl-invalid-size":
                return SimpleNamespace(stdout="0")
            return SimpleNamespace(stdout=str(16 * GIB))
        assert command == "vm_stat"
        return SimpleNamespace(stdout=vm_stat_output)

    monkeypatch.setattr(scheduler_module.subprocess, "run", run)
    monkeypatch.setattr(scheduler_module.sys, "platform", "darwin")

    available, source = scheduler_module._probe_available_memory()

    assert available == 35 * 4096
    assert source == "macos-vm-stat"
    assert [call[0][0] for call in calls] == [
        "memory_pressure",
        "sysctl",
        "vm_stat",
    ]
    assert all(call[1]["timeout"] == 2.0 for call in calls)
    assert not any("swap" in argument for call, _kwargs in calls for argument in call)


def test_macos_probe_reports_unavailable_when_pressure_and_vm_stat_fail(monkeypatch):
    monkeypatch.setattr(scheduler_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        scheduler_module.subprocess,
        "run",
        lambda args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError(args[0])),
    )

    assert scheduler_module._probe_available_memory() == (None, "unavailable")


@pytest.mark.parametrize(
    ("platform", "os_name", "primary", "sysconf", "expected"),
    [
        (
            "linux",
            "posix",
            123,
            456,
            (123, "linux-proc-meminfo"),
        ),
        (
            "linux",
            "posix",
            None,
            456,
            (456, "posix-sysconf"),
        ),
        (
            "win32",
            "nt",
            123,
            456,
            (123, "windows-global-memory-status"),
        ),
        (
            "freebsd",
            "posix",
            None,
            456,
            (456, "posix-sysconf"),
        ),
    ],
)
def test_non_macos_probes_retain_physical_memory_behavior_and_report_source(
    monkeypatch,
    platform,
    os_name,
    primary,
    sysconf,
    expected,
):
    monkeypatch.setattr(scheduler_module.sys, "platform", platform)
    monkeypatch.setattr(scheduler_module.os, "name", os_name)
    monkeypatch.setattr(scheduler_module, "_linux_available_memory", lambda: primary)
    monkeypatch.setattr(scheduler_module, "_windows_available_memory", lambda: primary)
    monkeypatch.setattr(scheduler_module, "_sysconf_available_memory", lambda: sysconf)

    assert scheduler_module._probe_available_memory() == expected


def test_serial_policy_uses_full_cpu_budget():
    decision = _scheduler(policy="serial", cpus=7).decide(
        (
            transcription_demand("tiny", backend="mlx"),
            diarization_demand("cpu"),
        )
    )

    assert not decision.parallel
    assert decision.cpu_threads_for("transcription") == 7
    assert decision.cpu_threads_for("diarization") == 7


def test_explicit_parallel_bypasses_cpu_and_memory_with_warning(caplog):
    caplog.set_level(logging.WARNING)

    decision = _scheduler(policy="parallel", cpus=1, memory=None).decide(
        (
            transcription_demand("large", backend="whisper", device="cpu"),
            diarization_demand("cpu"),
        )
    )

    assert decision.parallel
    assert decision.cpu_threads_for("transcription") == 1
    assert decision.warnings
    assert "forces overlap" in caplog.text


def test_explicit_parallel_never_bypasses_shared_accelerator(caplog):
    caplog.set_level(logging.WARNING)

    decision = _scheduler(policy="parallel").decide(
        (
            transcription_demand("medium", backend="mlx"),
            frame_demand("mps"),
        )
    )

    assert not decision.parallel
    assert "cannot override shared-accelerator" in caplog.text


def test_cpu_transcription_may_overlap_mps_diarization():
    decision = _scheduler().decide(
        (
            transcription_demand("medium", backend="whisper", device="cpu"),
            diarization_demand("mps"),
        )
    )

    assert decision.parallel


def test_scheduler_reprobes_resources_for_every_decision():
    probes = iter((_resources(2, None), _resources(8, AMPLE_MEMORY)))
    scheduler = StageScheduler(resource_probe=lambda: next(probes))
    stages = (
        transcription_demand("tiny", backend="whisper", device="cpu"),
        diarization_demand("cpu"),
    )

    assert not scheduler.decide(stages).parallel
    assert scheduler.decide(stages).parallel


def test_resource_probe_failure_serializes_auto_and_is_logged(caplog):
    caplog.set_level(logging.WARNING)
    scheduler = StageScheduler(
        resource_probe=lambda: (_ for _ in ()).throw(OSError("probe unavailable"))
    )

    decision = scheduler.decide(
        (
            transcription_demand("tiny", backend="mlx"),
            diarization_demand("cpu"),
        )
    )

    assert not decision.parallel
    assert "available memory could not be determined" in decision.reason
    assert "resource admission probe failed" in caplog.text


def test_worker_thread_budget_sets_native_environment_before_torch_import(
    monkeypatch,
):
    calls = []
    for variable in NATIVE_THREAD_ENVIRONMENT:
        monkeypatch.setenv(variable, "before")

    class FakeTorch:
        @staticmethod
        def set_num_threads(value):
            calls.append(("intra", value))

        @staticmethod
        def set_num_interop_threads(value):
            calls.append(("interop", value))

    def import_torch(name):
        assert name == "torch"
        assert {name: os.environ[name] for name in NATIVE_THREAD_ENVIRONMENT} == {
            name: "3" for name in NATIVE_THREAD_ENVIRONMENT
        }
        calls.append(("import", name))
        return FakeTorch

    monkeypatch.setattr("keyframe.stage_scheduler.importlib.import_module", import_torch)

    configure_worker_thread_budget(3, torch_threads=True)

    assert calls == [("import", "torch"), ("intra", 3), ("interop", 3)]


def test_mlx_worker_budget_does_not_import_torch(monkeypatch):
    for variable in NATIVE_THREAD_ENVIRONMENT:
        monkeypatch.setenv(variable, "before")
    monkeypatch.setattr(
        "keyframe.stage_scheduler.importlib.import_module",
        lambda _name: pytest.fail("MLX workers must not load Torch for thread setup"),
    )

    configure_worker_thread_budget(2, torch_threads=False)

    assert all(os.environ[name] == "2" for name in NATIVE_THREAD_ENVIRONMENT)


class _TerminalCapture:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def close(self):
        pass


class _ProgressCapture:
    def put_nowait(self, _message):
        pass

    def close(self):
        pass

    def cancel_join_thread(self):
        pass


class _UnsetCancellation:
    @staticmethod
    def is_set():
        return False


@pytest.mark.parametrize(
    ("requested_backend", "expected_eligible"),
    [("auto", True), ("mlx", False)],
)
def test_transcription_worker_marks_only_auto_mlx_backend_errors_for_fallback(
    tmp_path,
    monkeypatch,
    requested_backend,
    expected_eligible,
):
    terminal = _TerminalCapture()
    monkeypatch.setattr(
        transcript,
        "current_runtime_platform",
        lambda: transcript.RuntimePlatform("Darwin", "arm64", 14, 23),
    )
    monkeypatch.setattr(
        transcript,
        "_extract_with_transcription_backend",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            transcript.MLXInferenceError("forced inference failure")
        ),
    )
    monkeypatch.setattr(
        "keyframe.stage_supervisor.configure_worker_thread_budget",
        lambda *_args, **_kwargs: None,
    )
    request = TranscriptionWorkerRequest(
        video_path=str(tmp_path / "recording.mp4"),
        model_name="tiny",
        requested_backend=requested_backend,
        checkpoint_path=str(tmp_path / "transcript.raw.json"),
    )

    with pytest.raises(transcript.MLXInferenceError):
        transcription_worker_entry(
            request,
            terminal,
            _ProgressCapture(),
            _UnsetCancellation(),
        )

    assert len(terminal.messages) == 1
    assert terminal.messages[0].fallback_eligible is expected_eligible


@pytest.mark.parametrize(
    "failure",
    [transcript.TranscriptionCancelled("cancelled"), OSError("disk full")],
)
def test_cancellation_and_checkpoint_write_failures_are_not_worker_fallbacks(
    tmp_path,
    monkeypatch,
    failure,
):
    terminal = _TerminalCapture()
    monkeypatch.setattr(
        transcript,
        "current_runtime_platform",
        lambda: transcript.RuntimePlatform("Darwin", "arm64", 14, 23),
    )
    monkeypatch.setattr(
        "keyframe.stage_supervisor.configure_worker_thread_budget",
        lambda *_args, **_kwargs: None,
    )
    if isinstance(failure, transcript.TranscriptionCancelled):
        monkeypatch.setattr(
            transcript,
            "_extract_with_transcription_backend",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
        )
    else:
        monkeypatch.setattr(
            transcript,
            "_extract_with_transcription_backend",
            lambda *_args, **_kwargs: transcript.TranscriptionResult(
                (transcript.TranscriptSegment(0.0, 1.0, "done"),),
                "en",
                {},
            ),
        )
        monkeypatch.setattr(
            transcript,
            "write_raw_transcript_checkpoint",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
        )
    request = TranscriptionWorkerRequest(
        video_path=str(tmp_path / "recording.mp4"),
        model_name="tiny",
        requested_backend="auto",
        checkpoint_path=str(tmp_path / "transcript.raw.json"),
    )

    with pytest.raises(type(failure), match=str(failure)):
        transcription_worker_entry(
            request,
            terminal,
            _ProgressCapture(),
            _UnsetCancellation(),
        )

    assert len(terminal.messages) == 1
    assert not terminal.messages[0].fallback_eligible


def test_transcription_worker_resolves_backend_once_and_matches_executed_backend(
    tmp_path,
    monkeypatch,
):
    terminal = _TerminalCapture()
    probe_calls = 0
    executed = []

    def flaky_cuda_probe():
        nonlocal probe_calls
        probe_calls += 1
        return probe_calls == 1

    monkeypatch.setattr(
        transcript,
        "current_runtime_platform",
        lambda: transcript.RuntimePlatform("Linux", "x86_64", None, 6),
    )
    monkeypatch.setattr(transcript, "faster_whisper_is_available", lambda: True)
    monkeypatch.setattr(transcript, "probe_cuda_available", flaky_cuda_probe)
    monkeypatch.setattr(
        transcript,
        "_extract_with_faster_whisper",
        lambda video, model, _platform: executed.append(("faster-whisper", video, model))
        or transcript.TranscriptionResult(
            (transcript.TranscriptSegment(0.0, 1.0, "ok"),),
            "en",
            {"device": "cuda", "compute_type": "float16"},
        ),
    )
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: pytest.fail("whisper must not run after faster-whisper resolved"),
    )
    monkeypatch.setattr(
        "keyframe.stage_supervisor.configure_worker_thread_budget",
        lambda *_args, **_kwargs: None,
    )
    request = TranscriptionWorkerRequest(
        video_path=str(tmp_path / "recording.mp4"),
        model_name="tiny",
        requested_backend="auto",
        checkpoint_path=str(tmp_path / "transcript.raw.json"),
    )

    transcription_worker_entry(
        request,
        terminal,
        _ProgressCapture(),
        _UnsetCancellation(),
    )

    assert probe_calls == 1
    assert executed == [("faster-whisper", tmp_path / "recording.mp4", "tiny")]
    assert len(terminal.messages) == 1
    assert terminal.messages[0].metadata["effective_backend"] == "faster-whisper"


class _FakeProcess:
    _next_pid = 1000

    def __init__(self, *, alive=False, exitcode=1):
        type(self)._next_pid += 1
        self.pid = type(self)._next_pid
        self._alive = alive
        self.exitcode = None if alive else exitcode

    def is_alive(self):
        return self._alive


class _FakeHandle:
    def __init__(self, *, alive=False, wait_error=None):
        self.process = _FakeProcess(alive=alive)
        self.wait_error = wait_error
        self.waited = False

    def wait(self):
        self.waited = True
        self.process._alive = False
        self.process.exitcode = 0
        if self.wait_error is not None:
            raise self.wait_error
        return "companion"


class _FakeSupervisor:
    def __init__(self, initial, initial_error):
        self.initial = initial
        self.initial_error = initial_error
        self.started = []
        self.events = []

    def complete(self, handle):
        if handle is self.initial:
            self.events.append("initial-complete")
            raise self.initial_error
        self.events.append("fallback-complete")
        return "fallback-completion"

    def start_transcription(self, video_path, **kwargs):
        self.events.append("fallback-start")
        handle = _FakeHandle()
        handle.process.exitcode = 0
        self.started.append((video_path, kwargs, handle))
        return handle


def _eligible_worker_error():
    return StageWorkerError(
        "transcription",
        "MLX allocation failed",
        exitcode=1,
        error_type="MLXModelLoadError",
        fallback_eligible=True,
    )


def test_auto_fallback_reprobes_waits_when_cpu_overlap_is_rejected_and_relaunches():
    initial = _FakeHandle()
    companion = _FakeHandle(alive=True)
    supervisor = _FakeSupervisor(initial, _eligible_worker_error())
    probes = iter((_resources(8, AMPLE_MEMORY), _resources(2, AMPLE_MEMORY)))
    scheduler = StageScheduler(resource_probe=lambda: next(probes))
    initial_schedule = scheduler.decide(
        (transcription_demand("medium", backend="mlx"), diarization_demand("cpu"))
    )

    result = complete_transcription_with_auto_fallback(
        supervisor,
        initial,
        scheduler=scheduler,
        video_path="recording.mp4",
        model_name="medium",
        requested_backend="auto",
        effective_backend="mlx",
        active_stages=(ActiveStage(diarization_demand("cpu"), companion),),
        clock=lambda: 12.5,
    )

    assert initial_schedule.parallel
    assert initial_schedule.cpu_threads_for("diarization") == 4
    assert companion.waited
    assert supervisor.events == [
        "initial-complete",
        "fallback-start",
        "fallback-complete",
    ]
    assert result.fallback_used
    assert not result.fallback_schedule.parallel
    assert supervisor.started[0][1]["requested_backend"] == "whisper"
    assert supervisor.started[0][1]["thread_budget"] == 2
    assert result.handle is not initial
    assert result.waited_for_active_stages
    assert result.settled_active_stages == (
        ("diarization", 12.5, "completed"),
    )


def test_auto_fallback_overlaps_running_cpu_diarization_when_admitted():
    initial = _FakeHandle()
    companion = _FakeHandle(alive=True)
    supervisor = _FakeSupervisor(initial, _eligible_worker_error())

    result = complete_transcription_with_auto_fallback(
        supervisor,
        initial,
        scheduler=_scheduler(cpus=8, memory=AMPLE_MEMORY),
        video_path="recording.mp4",
        model_name="small",
        requested_backend="auto",
        effective_backend="mlx",
        active_stages=(ActiveStage(diarization_demand("cpu"), companion),),
    )

    assert result.fallback_schedule.parallel
    assert result.fallback_schedule.cpu_threads_for("transcription") == 4
    assert not companion.waited
    assert supervisor.started[0][1]["thread_budget"] == 4


@pytest.mark.parametrize(
    ("requested_backend", "effective_backend", "error"),
    [
        ("mlx", "mlx", _eligible_worker_error()),
        (
            "auto",
            "mlx",
            StageWorkerError(
                "transcription",
                "cancelled",
                exitcode=1,
                error_type="TranscriptionCancelled",
                fallback_eligible=False,
            ),
        ),
    ],
)
def test_ineligible_or_explicit_mlx_failure_never_falls_back(
    requested_backend,
    effective_backend,
    error,
):
    initial = _FakeHandle()
    supervisor = _FakeSupervisor(initial, error)

    with pytest.raises(StageWorkerError) as raised:
        complete_transcription_with_auto_fallback(
            supervisor,
            initial,
            scheduler=_scheduler(),
            video_path="recording.mp4",
            model_name="medium",
            requested_backend=requested_backend,
            effective_backend=effective_backend,
        )

    assert raised.value is error
    assert supervisor.started == []


def test_checkpoint_failure_never_falls_back():
    initial = _FakeHandle()
    error = StageCheckpointError("disk write did not commit")
    supervisor = _FakeSupervisor(initial, error)

    with pytest.raises(StageCheckpointError):
        complete_transcription_with_auto_fallback(
            supervisor,
            initial,
            scheduler=_scheduler(),
            video_path="recording.mp4",
            model_name="medium",
            requested_backend="auto",
            effective_backend="mlx",
        )

    assert supervisor.started == []


def test_auto_faster_whisper_failure_falls_back_to_fresh_whisper_worker():
    scheduler = _scheduler()
    eligible_error = StageWorkerError(
        "transcription",
        "CUDA load error",
        exitcode=1,
        error_type="FasterWhisperBackendError",
        fallback_eligible=True,
    )

    initial = _FakeHandle()
    companion_cuda = _FakeHandle(alive=True)
    supervisor = _FakeSupervisor(initial, eligible_error)

    result = complete_transcription_with_auto_fallback(
        supervisor,
        initial,
        scheduler=scheduler,
        video_path="recording.mp4",
        model_name="medium",
        requested_backend="auto",
        effective_backend="faster-whisper",
        active_stages=(ActiveStage(diarization_demand("cuda"), companion_cuda),),
        clock=lambda: 9.0,
    )

    assert result.fallback_used is True
    assert result.handle is supervisor.started[0][2]
    assert companion_cuda.waited is True
    assert result.waited_for_active_stages is True
    assert supervisor.started[0][1]["requested_backend"] == "whisper"

    explicit_supervisor = _FakeSupervisor(initial, eligible_error)
    with pytest.raises(StageWorkerError) as raised:
        complete_transcription_with_auto_fallback(
            explicit_supervisor,
            initial,
            scheduler=scheduler,
            video_path="recording.mp4",
            model_name="medium",
            requested_backend="faster-whisper",
            effective_backend="faster-whisper",
        )
    assert raised.value is eligible_error
    assert explicit_supervisor.started == []

    still_alive = _FakeHandle(alive=True)
    alive_supervisor = _FakeSupervisor(still_alive, eligible_error)
    with pytest.raises(StageProtocolError, match="faster-whisper worker must exit"):
        complete_transcription_with_auto_fallback(
            alive_supervisor,
            still_alive,
            scheduler=scheduler,
            video_path="recording.mp4",
            model_name="medium",
            requested_backend="auto",
            effective_backend="faster-whisper",
        )


def _spawned_mlx_failure(request, terminal_send, progress_queue, cancellation_event):
    def fail_after_allocation():
        Path(request.video_path).write_text(str(os.getpid()), encoding="ascii")
        allocated_model = bytearray(1024 * 1024)
        assert allocated_model
        raise transcript.MLXModelLoadError("forced failure after allocation")

    _execute_worker(
        "transcription",
        terminal_send,
        progress_queue,
        cancellation_event,
        fail_after_allocation,
        transcript.is_auto_fallback_eligible,
    )


def _spawned_whisper_success(request, terminal_send, progress_queue, cancellation_event):
    def succeed():
        Path(request.video_path).write_text(str(os.getpid()), encoding="ascii")
        transcript.write_raw_transcript_checkpoint(
            [transcript.TranscriptSegment(0.0, 1.0, "fresh worker")],
            request.checkpoint_path,
        )
        return {"language": "en", "effective_backend": "whisper"}

    _execute_worker(
        "transcription",
        terminal_send,
        progress_queue,
        cancellation_event,
        succeed,
    )


class _SpawnFallbackSupervisor(StageSupervisor):
    def start_transcription(
        self,
        video_path,
        *,
        model_name,
        requested_backend,
        final_output_paths=(),
        thread_budget=None,
    ):
        staging, _public = self._require_entered()
        request = TranscriptionWorkerRequest(
            video_path=str(video_path),
            model_name=model_name,
            requested_backend=requested_backend,
            checkpoint_path=str(staging.transcript_raw),
            final_output_paths=tuple(str(path) for path in final_output_paths),
            thread_budget=thread_budget,
        )
        return self._start_stage(
            stage="transcription",
            target=_spawned_whisper_success,
            request=request,
            checkpoint_path=staging.transcript_raw,
            validator=transcript.read_raw_transcript_checkpoint,
        )


def test_eligible_mlx_failure_exits_before_fresh_spawned_whisper_worker(tmp_path):
    output = tmp_path / "output"
    mlx_pid_path = tmp_path / "mlx.pid"
    whisper_pid_path = tmp_path / "whisper.pid"

    with _SpawnFallbackSupervisor(output, run_id="fresh-fallback") as supervisor:
        staging, _public = supervisor._require_entered()
        initial_request = TranscriptionWorkerRequest(
            video_path=str(mlx_pid_path),
            model_name="tiny",
            requested_backend="auto",
            checkpoint_path=str(staging.transcript_raw),
            thread_budget=2,
        )
        initial = supervisor._start_stage(
            stage="transcription",
            target=_spawned_mlx_failure,
            request=initial_request,
            checkpoint_path=staging.transcript_raw,
            validator=transcript.read_raw_transcript_checkpoint,
        )

        result = complete_transcription_with_auto_fallback(
            supervisor,
            initial,
            scheduler=_scheduler(cpus=6),
            video_path=whisper_pid_path,
            model_name="tiny",
            requested_backend="auto",
            effective_backend="mlx",
        )

        assert result.fallback_used
        assert result.completion.records == (
            transcript.TranscriptSegment(0.0, 1.0, "fresh worker"),
        )
        assert not initial.process.is_alive()
        assert initial.process.exitcode is not None
        assert int(mlx_pid_path.read_text(encoding="ascii")) == initial.process.pid
        assert int(whisper_pid_path.read_text(encoding="ascii")) == result.handle.process.pid
        assert initial.process.pid != result.handle.process.pid


def test_gpu_vram_probe_parses_nvidia_smi_without_importing_torch(monkeypatch):
    import builtins
    import sys

    real_import = builtins.__import__

    def guard_torch_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            pytest.fail("probe_runtime_resources must never import torch")
        return real_import(name, *args, **kwargs)

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(stdout="0, 9216, 11264\n1, 20480, 24576\n")

    monkeypatch.setattr(builtins, "__import__", guard_torch_import)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(scheduler_module.sys, "platform", "linux")
    monkeypatch.setattr(scheduler_module, "_linux_available_memory", lambda: 32 * GIB)
    monkeypatch.setattr(scheduler_module.subprocess, "run", fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    resources = scheduler_module.probe_runtime_resources()

    assert "torch" not in sys.modules
    assert len(calls) == 1
    assert calls[0][0] == [
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    assert calls[0][1]["timeout"] == 2.0
    assert calls[0][1]["check"] is True
    assert resources.gpu_devices == (
        scheduler_module.GpuDeviceResources(
            "cuda:0", 11264 * scheduler_module.MIB, 9216 * scheduler_module.MIB, "nvidia-smi"
        ),
        scheduler_module.GpuDeviceResources(
            "cuda:1", 24576 * scheduler_module.MIB, 20480 * scheduler_module.MIB, "nvidia-smi"
        ),
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    remapped = scheduler_module.probe_runtime_resources()
    assert [gpu.accelerator for gpu in remapped.gpu_devices] == ["cuda:0", "cuda:1"]
    assert remapped.gpu_devices[0].total_vram_bytes == 24576 * scheduler_module.MIB
    assert remapped.gpu_devices[1].total_vram_bytes == 11264 * scheduler_module.MIB

    for hidden_value in ("", "-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", hidden_value)
        hidden = scheduler_module.probe_runtime_resources()
        assert hidden.gpu_devices == ()

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        scheduler_module.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("nvidia-smi")),
    )
    fallback = scheduler_module.probe_runtime_resources()
    assert fallback.gpu_devices == ()


def test_gpu_coschedule_admits_whisper_and_clip_on_11gb_with_headroom():
    gpu_11gb = scheduler_module.GpuDeviceResources(
        accelerator="cuda:0",
        total_vram_bytes=11 * GIB,
        free_vram_bytes=7 * GIB,
        source="injected",
    )
    resources = RuntimeResources(16, 64 * GIB, gpu_devices=(gpu_11gb,))
    gpu_scheduler = scheduler_module.GpuScheduler(resource_probe=lambda: resources)

    whisper = scheduler_module.transcription_phase_demand(
        "medium", backend="whisper", device="cuda:0"
    )
    clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="cuda:0")

    admitted, _reason = gpu_scheduler.can_admit(clip, active=(whisper,), resources=resources)
    assert admitted is True

    # Live lease startup reserve accounts for unallocated VRAM before weights load,
    # then drops as live free_vram_bytes reflects allocation.
    live_free = [10 * GIB]
    live_scheduler = scheduler_module.GpuScheduler(
        resource_probe=lambda: RuntimeResources(
            16,
            64 * GIB,
            gpu_devices=(
                scheduler_module.GpuDeviceResources(
                    "cuda:0", 11 * GIB, live_free[0], "injected"
                ),
            ),
        )
    )
    whisper_lease = live_scheduler.acquire_lease(whisper)
    try:
        # At launch free=10 GiB (usable=8.35 GiB), whisper(3.5) + clip(1.0) = 4.5 <= 8.35
        clip_lease = live_scheduler.acquire_lease(clip, timeout=1.0)
        try:
            assert clip_lease.coscheduled_at_launch is True
            assert clip_lease.concurrent_gpu_leases_at_launch == 1
        finally:
            live_scheduler.release_lease(clip_lease)
    finally:
        live_scheduler.release_lease(whisper_lease)

    tight_gpu = scheduler_module.GpuDeviceResources(
        accelerator="cuda:0",
        total_vram_bytes=11 * GIB,
        free_vram_bytes=2 * GIB,
        source="injected",
    )
    tight_resources = RuntimeResources(16, 64 * GIB, gpu_devices=(tight_gpu,))
    admitted_tight, reason_tight = gpu_scheduler.can_admit(
        clip, active=(whisper,), resources=tight_resources
    )
    assert admitted_tight is False
    assert "VRAM headroom" in reason_tight


def test_gpu_coschedule_blocks_paddle_torch_mix_without_2x_slack():
    whisper_torch = scheduler_module.transcription_phase_demand(
        "medium", backend="whisper", device="cuda:0"
    )
    paddle_ocr = scheduler_module.frame_phase_demand("frames.rescue_ocr", device="cuda:0")
    assert paddle_ocr.framework == "paddle"
    assert whisper_torch.framework == "torch"

    # 11 GiB card with 5.0 GiB free -> safety_margin = 1.65 GiB -> usable = 3.35 GiB.
    # Paddle needs 2.0 GiB: 2.0 <= 3.35 (normal headroom passes), but 2 * 2.0 = 4.0 > 3.35!
    res_11gb = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 11 * GIB, 5 * GIB, "injected"),
        ),
    )
    gpu_scheduler = scheduler_module.GpuScheduler(resource_probe=lambda: res_11gb)
    admitted_11gb, reason_11gb = gpu_scheduler.can_admit(
        paddle_ocr, active=(whisper_torch,), resources=res_11gb
    )
    assert admitted_11gb is False
    assert "cross-framework" in reason_11gb

    # Symmetric check: paddle active, torch candidate without 2x slack.
    florence_torch = scheduler_module.frame_phase_demand(
        "frames.florence_caption", device="cuda:0"
    )
    admitted_rev, reason_rev = gpu_scheduler.can_admit(
        florence_torch, active=(paddle_ocr,), resources=res_11gb
    )
    assert admitted_rev is False
    assert "cross-framework" in reason_rev

    # 24 GiB card with 18 GiB free -> safety_margin = 3.6 GiB -> usable = 14.4 GiB.
    # 2 * 2.0 = 4.0 <= 14.4 -> admitted safely.
    res_24gb = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 24 * GIB, 18 * GIB, "injected"),
        ),
    )
    admitted_24gb, _ = gpu_scheduler.can_admit(
        paddle_ocr, active=(whisper_torch,), resources=res_24gb
    )
    assert admitted_24gb is True


def test_gpu_coschedule_caps_at_two_and_serializes_8gb_or_smaller_cards():
    whisper = scheduler_module.transcription_phase_demand(
        "medium", backend="faster-whisper", device="cuda:0"
    )
    clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="cuda:0")
    florence = scheduler_module.frame_phase_demand(
        "frames.florence_caption", device="cuda:0"
    )

    # 8 GiB card must strictly serialize GPU phases even with ample free VRAM.
    res_8gb = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 8 * GIB, 7 * GIB, "injected"),
        ),
    )
    sched_8gb = scheduler_module.GpuScheduler(resource_probe=lambda: res_8gb)
    admitted_8gb, reason_8gb = sched_8gb.can_admit(
        clip, active=(whisper,), resources=res_8gb
    )
    assert admitted_8gb is False
    assert "<= 8 GiB" in reason_8gb

    # Missing GPU probe (nvidia-smi unavailable) falls back to exclusive locking.
    res_no_gpu = RuntimeResources(16, 64 * GIB, gpu_devices=())
    admitted_no_gpu, reason_no_gpu = sched_8gb.can_admit(
        clip, active=(whisper,), resources=res_no_gpu
    )
    assert admitted_no_gpu is False
    assert "exclusive GPU lock" in reason_no_gpu

    # 24 GiB card allows 2 concurrent GPU phases, but blocks a 3rd.
    res_24gb = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 24 * GIB, 20 * GIB, "injected"),
        ),
    )
    sched_24gb = scheduler_module.GpuScheduler(resource_probe=lambda: res_24gb)
    admitted_second, _ = sched_24gb.can_admit(
        clip, active=(whisper,), resources=res_24gb
    )
    assert admitted_second is True
    admitted_third, reason_third = sched_24gb.can_admit(
        florence, active=(whisper, clip), resources=res_24gb
    )
    assert admitted_third is False
    assert "maximum concurrent GPU phases" in reason_third

    # policy="serial" allows at most 1 phase total (even CPU + GPU).
    serial_sched = scheduler_module.GpuScheduler("serial", resource_probe=lambda: res_24gb)
    cpu_decode = scheduler_module.frame_phase_demand("frames.decode_and_metrics")
    admitted_serial, _ = serial_sched.can_admit(
        cpu_decode, active=(whisper,), resources=res_24gb
    )
    assert admitted_serial is False


def test_apple_accelerator_remains_strictly_exclusive():
    mlx_transcription = scheduler_module.transcription_phase_demand(
        "medium", backend="mlx"
    )
    mps_clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="mps")
    mps_diarization = scheduler_module.diarization_phase_demand("mps")
    resources = RuntimeResources(16, 64 * GIB)

    for policy in ("auto", "parallel"):
        gpu_scheduler = scheduler_module.GpuScheduler(
            policy, resource_probe=lambda: resources
        )
        admitted_mlx_mps, reason = gpu_scheduler.can_admit(
            mps_clip, active=(mlx_transcription,), resources=resources
        )
        assert admitted_mlx_mps is False
        assert "apple:0" in reason

        admitted_mps_mps, _ = gpu_scheduler.can_admit(
            mps_clip, active=(mps_diarization,), resources=resources
        )
        assert admitted_mps_mps is False


def test_gpu_oom_during_coschedule_drains_and_retries_serially_once(caplog):
    import threading

    caplog.set_level(logging.WARNING)
    resources = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 11 * GIB, 9 * GIB, "injected"),
        ),
    )
    gpu_scheduler = scheduler_module.GpuScheduler(resource_probe=lambda: resources)
    whisper = scheduler_module.transcription_phase_demand(
        "medium", backend="faster-whisper", device="cuda:0"
    )
    clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="cuda:0")

    class FakeCudaOutOfMemoryError(RuntimeError):
        pass

    assert scheduler_module.is_cuda_oom_error(RuntimeError("CUDA out of memory"))
    assert scheduler_module.is_cuda_oom_error(RuntimeError("Out of memory error on GPU 0"))
    assert scheduler_module.is_cuda_oom_error(
        type("OutOfMemoryError", (RuntimeError,), {})("alloc failed")
    )
    assert not scheduler_module.is_cuda_oom_error(ValueError("bad input"))

    whisper_lease = gpu_scheduler.acquire_lease(whisper)
    oom_triggered = threading.Event()
    whisper_released = threading.Event()
    events = []

    def release_whisper_after_oom():
        assert oom_triggered.wait(timeout=5.0)
        events.append("whisper-releasing")
        gpu_scheduler.release_lease(whisper_lease)
        whisper_released.set()

    releaser = threading.Thread(target=release_whisper_after_oom, daemon=True)
    releaser.start()

    attempts = 0

    def run_clip(lease):
        nonlocal attempts
        attempts += 1
        events.append(("clip-attempt", attempts, lease.coscheduled_at_launch, lease.exclusive))
        if attempts == 1:
            assert lease.coscheduled_at_launch is True
            oom_triggered.set()
            raise RuntimeError("CUDA out of memory while encoding CLIP batch")
        assert whisper_released.is_set()
        assert lease.coscheduled_at_launch is False
        assert lease.exclusive is True
        return "embedded-ok"

    result = gpu_scheduler.run_phase(
        clip,
        run_clip,
        cleanup_on_oom=lambda: events.append("cleanup-on-oom"),
    )
    releaser.join(timeout=5.0)

    assert result == "embedded-ok"
    assert attempts == 2
    assert gpu_scheduler.gpu_oom_serial_retry is True
    assert gpu_scheduler.oom_retry_count == 1
    assert "cleanup-on-oom" in events
    assert events.index("whisper-releasing") < events.index(
        ("clip-attempt", 2, False, True)
    )
    assert "retrying once serially" in caplog.text

    # Solo OOM must propagate immediately with no retry loop.
    solo_scheduler = scheduler_module.GpuScheduler(resource_probe=lambda: resources)
    solo_attempts = 0

    def always_oom(_lease):
        nonlocal solo_attempts
        solo_attempts += 1
        raise FakeCudaOutOfMemoryError("CUDA out of memory")

    with pytest.raises(FakeCudaOutOfMemoryError, match="CUDA out of memory"):
        solo_scheduler.run_phase(clip, always_oom)
    assert solo_attempts == 1
    assert solo_scheduler.gpu_oom_serial_retry is False


def test_stage_scheduler_decide_never_spawns_nvidia_smi(monkeypatch):
    monkeypatch.setattr(scheduler_module.sys, "platform", "linux")
    monkeypatch.setattr(scheduler_module, "_linux_available_memory", lambda: 64 * GIB)
    monkeypatch.setattr(
        scheduler_module,
        "probe_gpu_vram_resources",
        lambda **_kw: pytest.fail("StageScheduler.decide must not probe nvidia-smi"),
    )

    decision = StageScheduler("auto").decide(
        (
            transcription_demand("medium", backend="faster-whisper", device="cuda"),
            diarization_demand("cuda"),
        )
    )

    assert not decision.parallel
    assert decision.resources.gpu_devices == ()


def test_gpu_scheduler_acquire_lease_respects_exclusive_waiter_registered_during_probe():
    import threading

    resources = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 24 * GIB, 20 * GIB, "injected"),
        ),
    )
    whisper = scheduler_module.transcription_phase_demand(
        "medium", backend="faster-whisper", device="cuda:0"
    )
    clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="cuda:0")
    florence = scheduler_module.frame_phase_demand(
        "frames.florence_caption", device="cuda:0"
    )

    clip_in_probe = threading.Event()
    exclusive_registered = threading.Event()
    order: list[str] = []

    def synchronized_probe():
        if threading.current_thread().name == "clip-waiter" and not exclusive_registered.is_set():
            clip_in_probe.set()
            assert exclusive_registered.wait(timeout=5.0)
        return resources

    gpu_scheduler = scheduler_module.GpuScheduler(resource_probe=synchronized_probe)
    whisper_lease = gpu_scheduler.acquire_lease(whisper)

    def run_clip_waiter():
        lease = gpu_scheduler.acquire_lease(clip, timeout=5.0)
        order.append("clip-acquired")
        gpu_scheduler.release_lease(lease)

    def run_exclusive_waiter():
        assert clip_in_probe.wait(timeout=5.0)
        # Wait briefly until exclusive waiter registers under _condition, then release clip probe
        # and drain whisper_lease so exclusive waiter must win before clip.
        def notify_after_register():
            while gpu_scheduler._exclusive_waiters.get("cuda:0", 0) == 0:
                threading.Event().wait(0.005)
            exclusive_registered.set()
            threading.Event().wait(0.03)
            gpu_scheduler.release_lease(whisper_lease)

        notifier = threading.Thread(target=notify_after_register, daemon=True)
        notifier.start()
        lease = gpu_scheduler.acquire_lease(florence, exclusive=True, timeout=5.0)
        order.append("exclusive-acquired")
        gpu_scheduler.release_lease(lease)
        notifier.join(timeout=5.0)

    t_clip = threading.Thread(target=run_clip_waiter, name="clip-waiter", daemon=True)
    t_excl = threading.Thread(target=run_exclusive_waiter, name="excl-waiter", daemon=True)
    t_clip.start()
    t_excl.start()
    t_clip.join(timeout=5.0)
    t_excl.join(timeout=5.0)

    assert order == ["exclusive-acquired", "clip-acquired"]


def test_paddle_ocr_client_coscheduled_oom_propagates_without_persisting_failure(tmp_path):
    import sys
    import threading
    import numpy as np
    from keyframe.paddle_ocr_client import PaddleOCRClient, PaddleOCRCudaOOMError
    from keyframe.paddle_runtime import gpu_failure_marker_path

    assert scheduler_module.is_cuda_oom_error(PaddleOCRCudaOOMError("oom")) is True

    oom_flag = tmp_path / "fail_gpu_oom.flag"
    oom_flag.write_text("1", encoding="utf-8")
    worker_script = tmp_path / "fake_oom_worker.py"
    worker_script.write_text(
        "import argparse, json, os, pathlib, socket, struct\n"
        "def send(sock, hdr, payload=b''):\n"
        "    hdr = dict(hdr, payload_len=len(payload))\n"
        "    raw = json.dumps(hdr).encode('utf-8')\n"
        "    sock.sendall(struct.pack('!I', len(raw)) + raw + payload)\n"
        "def recv_exact(sock, n):\n"
        "    buf = bytearray()\n"
        "    while len(buf) < n:\n"
        "        chunk = sock.recv(n - len(buf))\n"
        "        if not chunk:\n"
        "            raise EOFError()\n"
        "        buf.extend(chunk)\n"
        "    return bytes(buf)\n"
        "def recv(sock):\n"
        "    hlen = struct.unpack('!I', recv_exact(sock, 4))[0]\n"
        "    hdr = json.loads(recv_exact(sock, hlen).decode('utf-8'))\n"
        "    return hdr, recv_exact(sock, hdr.get('payload_len', 0))\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--device', required=True)\n"
        "p.add_argument('--fd', type=int, required=True)\n"
        "args = p.parse_args()\n"
        "sock = socket.socket(fileno=args.fd)\n"
        "send(sock, {'op': 'hello', 'protocol_version': 1, 'device': args.device, 'compiled_with_cuda': True, 'paddle_version': '3.3.1', 'paddleocr_version': '3.8.0', 'pid': os.getpid()})\n"
        f"flag = pathlib.Path({str(oom_flag)!r})\n"
        "while True:\n"
        "    try:\n"
        "        hdr, _payload = recv(sock)\n"
        "    except EOFError:\n"
        "        break\n"
        "    op = hdr.get('op')\n"
        "    if op == 'shutdown':\n"
        "        send(sock, {'op': 'shutdown', 'id': hdr.get('id')})\n"
        "        break\n"
        "    if op == 'predict':\n"
        "        if args.device.startswith('gpu:') and flag.exists():\n"
        "            send(sock, {'op': 'error', 'id': hdr.get('id'), 'phase': 'predict', 'code': 'cuda_oom', 'message': 'Out of memory error on GPU', 'effective_device': args.device})\n"
        "        else:\n"
        "            body = json.dumps([{'text': 'ok', 'score': 0.99}]).encode('utf-8')\n"
        "            send(sock, {'op': 'result', 'id': hdr.get('id')}, body)\n",
        encoding="utf-8",
    )

    state_env = {"XDG_STATE_HOME": str(tmp_path / "state")}
    resources = RuntimeResources(
        16,
        64 * GIB,
        gpu_devices=(
            scheduler_module.GpuDeviceResources("cuda:0", 24 * GIB, 20 * GIB, "injected"),
        ),
    )
    gpu_scheduler = scheduler_module.GpuScheduler(resource_probe=lambda: resources)
    whisper = scheduler_module.transcription_phase_demand(
        "medium", backend="faster-whisper", device="cuda:0"
    )
    ocr_demand = scheduler_module.frame_phase_demand("frames.rescue_ocr", device="gpu:0")

    whisper_lease = gpu_scheduler.acquire_lease(whisper)
    oom_seen = threading.Event()
    calls = []
    fallback_callbacks = []
    sample_img = np.zeros((16, 16, 3), dtype=np.uint8)

    def release_whisper():
        assert oom_seen.wait(timeout=5.0)
        oom_flag.unlink(missing_ok=True)
        gpu_scheduler.release_lease(whisper_lease)

    releaser = threading.Thread(target=release_whisper, daemon=True)
    releaser.start()

    def run_ocr(lease):
        coscheduled = lease.coscheduled_at_launch
        calls.append(("attempt", coscheduled, lease.exclusive))
        with PaddleOCRClient(
            worker_python=sys.executable,
            device="gpu:0",
            worker_script=worker_script,
            propagate_cuda_oom=coscheduled,
            on_gpu_fallback=lambda phase, reason: fallback_callbacks.append((phase, reason)),
        ) as client:
            try:
                return client.predict(sample_img), client.device
            except PaddleOCRCudaOOMError:
                oom_seen.set()
                raise

    output, final_device = gpu_scheduler.run_phase(ocr_demand, run_ocr)
    releaser.join(timeout=5.0)

    assert output == [{"text": "ok", "score": 0.99}]
    assert final_device == "gpu:0"
    assert calls == [("attempt", True, False), ("attempt", False, True)]
    assert gpu_scheduler.gpu_oom_serial_retry is True
    assert fallback_callbacks == []
    assert not gpu_failure_marker_path(state_env).exists()

    # Solo/exclusive CUDA OOM (propagate_cuda_oom=False) falls back to CPU without
    # recording a persistent gpu-failure marker.
    oom_flag.write_text("1", encoding="utf-8")
    with PaddleOCRClient(
        worker_python=sys.executable,
        device="gpu:0",
        worker_script=worker_script,
        propagate_cuda_oom=False,
        on_gpu_fallback=lambda phase, reason: fallback_callbacks.append((phase, reason)),
    ) as solo_client:
        assert solo_client.predict(sample_img) == [{"text": "ok", "score": 0.99}]
        assert solo_client.device == "cpu"
    assert fallback_callbacks == []
    assert not gpu_failure_marker_path(state_env).exists()


def test_gpu_vram_probe_supports_uuid_cuda_visible_devices(monkeypatch):
    output = "\n".join(
        (
            "0, GPU-11111111-aaaa-bbbb-cccc-000000000000, 9216, 11264",
            "1, GPU-22222222-dddd-eeee-ffff-111111111111, 20480, 24576",
        )
    )

    def fake_run(cmd, **kwargs):
        assert cmd == [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=output)

    by_uuid = scheduler_module.probe_gpu_vram_resources(
        environ={"CUDA_VISIBLE_DEVICES": "GPU-22222222-dddd-eeee-ffff-111111111111"},
        runner=fake_run,
    )
    assert by_uuid == (
        scheduler_module.GpuDeviceResources(
            "cuda:0",
            24576 * scheduler_module.MIB,
            20480 * scheduler_module.MIB,
            "nvidia-smi",
        ),
    )

    by_prefix_and_index = scheduler_module.parse_nvidia_smi_vram_devices(
        output,
        environ={"CUDA_VISIBLE_DEVICES": "gpu-2222,0"},
    )
    assert [(gpu.accelerator, gpu.total_vram_bytes) for gpu in by_prefix_and_index] == [
        ("cuda:0", 24576 * scheduler_module.MIB),
        ("cuda:1", 11264 * scheduler_module.MIB),
    ]

    # Legacy 3-column CSV without UUIDs still rejects non-numeric tokens conservatively.
    legacy_csv = "0, 9216, 11264\n1, 20480, 24576\n"
    assert (
        scheduler_module.parse_nvidia_smi_vram_devices(
            legacy_csv,
            environ={"CUDA_VISIBLE_DEVICES": "GPU-2222"},
        )
        == ()
    )


def test_gpu_scheduler_solo_acquire_lease_skips_nvidia_smi_probe(monkeypatch):
    vram_probe_calls = 0

    def fake_vram_probe(**_kwargs):
        nonlocal vram_probe_calls
        vram_probe_calls += 1
        return (
            scheduler_module.GpuDeviceResources(
                "cuda:0", 24 * GIB, 20 * GIB, "nvidia-smi"
            ),
        )

    monkeypatch.setattr(scheduler_module.sys, "platform", "linux")
    monkeypatch.setattr(scheduler_module, "_linux_available_memory", lambda: 64 * GIB)
    monkeypatch.setattr(scheduler_module, "probe_gpu_vram_resources", fake_vram_probe)

    gpu_scheduler = scheduler_module.GpuScheduler("auto")
    clip = scheduler_module.frame_phase_demand("frames.clip_embed", device="cuda:0")
    florence = scheduler_module.frame_phase_demand("frames.florence_caption", device="cuda:0")

    solo_lease = gpu_scheduler.acquire_lease(clip)
    try:
        assert vram_probe_calls == 0
        assert solo_lease.coscheduled_at_launch is False
        assert solo_lease.free_vram_at_launch is None

        second_lease = gpu_scheduler.acquire_lease(florence, timeout=1.0)
        try:
            assert vram_probe_calls == 1
            assert second_lease.coscheduled_at_launch is True
            assert second_lease.free_vram_at_launch == 20 * GIB
        finally:
            gpu_scheduler.release_lease(second_lease)
    finally:
        gpu_scheduler.release_lease(solo_lease)
