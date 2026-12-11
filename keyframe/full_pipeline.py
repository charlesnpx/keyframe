"""Resource-aware orchestration for the CLI full-extraction dependency graph."""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keyframe import transcript
from keyframe.output_session import OutputSessionError
from keyframe.stage_scheduler import (
    ActiveStage,
    GpuScheduler,
    ScheduleDecision,
    StageScheduler,
    complete_transcription_with_auto_fallback,
    configure_worker_thread_budget,
    diarization_demand,
    diarization_phase_demand,
    frame_demand,
    frame_phase_demand,
    transcription_demand,
    transcription_phase_demand,
)
from keyframe.stage_supervisor import CancellableStageHandle, StageWorkerError
from keyframe.transcript_cli import (
    TranscriptPreflight,
    TranscriptRunResult,
    _final_output_paths,
    _final_output_staging_root,
    _print_preflight,
    _print_schedule,
    _print_transcript_result,
    _write_final_outputs,
)


class FullPipelineFrameError(OutputSessionError):
    """The transcript completed but the staged frame generation did not."""

    pipeline_evidence: PipelineEvidence | None = None


@dataclass(frozen=True)
class StageInterval:
    """One half-open, parent-monotonic stage interval."""

    stage: str
    launch_wave: str
    started_at: float
    ended_at: float
    outcome: str

    def __post_init__(self) -> None:
        if self.stage not in {
            "transcription",
            "diarization_retry",
            "diarization",
            "frames",
            "frames_cpu",
            "frames_gpu",
        }:
            raise ValueError(f"unknown pipeline stage: {self.stage!r}")
        if self.launch_wave not in {"initial", "post-transcription"}:
            raise ValueError(f"unknown launch wave: {self.launch_wave!r}")
        if self.outcome not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"unknown stage outcome: {self.outcome!r}")
        values = (float(self.started_at), float(self.ended_at))
        if any(not math.isfinite(value) for value in values):
            raise ValueError("stage interval bounds must be finite")
        if values[1] < values[0]:
            raise ValueError("stage interval end precedes its start")
        object.__setattr__(self, "started_at", values[0])
        object.__setattr__(self, "ended_at", values[1])

    @property
    def duration_seconds(self) -> float:
        return self.ended_at - self.started_at

    def overlaps(self, other: StageInterval) -> bool:
        return max(self.started_at, other.started_at) < min(
            self.ended_at,
            other.ended_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "launch_wave": self.launch_wave,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": self.duration_seconds,
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class PipelineEvidence:
    """Reliable launch topology independent of lossy progress output."""

    intervals: tuple[StageInterval, ...]
    gpu_oom_serial_retry: bool = False

    def interval(self, stage: str) -> StageInterval | None:
        matches = tuple(item for item in self.intervals if item.stage == stage)
        if len(matches) > 1:
            raise ValueError(f"pipeline evidence has duplicate {stage!r} intervals")
        return matches[0] if matches else None

    def to_dict(self) -> dict[str, Any]:
        return {item.stage: item.to_dict() for item in self.intervals}


class _PipelineEvidenceBuilder:
    _ORDER = {
        "transcription": 0,
        "diarization_retry": 1,
        "diarization": 2,
        "frames_cpu": 3,
        "frames_gpu": 4,
        "frames": 5,
    }

    def __init__(self) -> None:
        self._open: dict[str, tuple[str, float]] = {}
        self._closed: dict[str, StageInterval] = {}
        self._gpu_oom_serial_retry: bool = False

    def record_gpu_oom_serial_retry(self) -> None:
        self._gpu_oom_serial_retry = True

    def start(self, stage: str, launch_wave: str, started_at: float) -> None:
        if stage in self._open or stage in self._closed:
            raise RuntimeError(f"pipeline stage {stage!r} was launched more than once")
        self._open[stage] = (launch_wave, float(started_at))

    def finish(self, stage: str, ended_at: float, outcome: str) -> StageInterval:
        if stage in self._closed:
            return self._closed[stage]
        try:
            launch_wave, started_at = self._open.pop(stage)
        except KeyError as exc:
            raise RuntimeError(f"pipeline stage {stage!r} was never launched") from exc
        interval = StageInterval(
            stage=stage,
            launch_wave=launch_wave,
            started_at=started_at,
            ended_at=ended_at,
            outcome=outcome,
        )
        self._closed[stage] = interval
        return interval

    def relabel(self, source: str, target: str) -> StageInterval:
        if target in self._open or target in self._closed:
            raise RuntimeError(f"pipeline stage {target!r} already exists")
        try:
            interval = self._closed.pop(source)
        except KeyError as exc:
            raise RuntimeError(
                f"pipeline stage {source!r} is not closed"
            ) from exc
        relabeled = StageInterval(
            stage=target,
            launch_wave=interval.launch_wave,
            started_at=interval.started_at,
            ended_at=interval.ended_at,
            outcome=interval.outcome,
        )
        self._closed[target] = relabeled
        return relabeled

    def snapshot(self) -> PipelineEvidence:
        intervals = tuple(
            sorted(
                self._closed.values(),
                key=lambda item: self._ORDER[item.stage],
            )
        )
        return PipelineEvidence(
            intervals,
            gpu_oom_serial_retry=self._gpu_oom_serial_retry,
        )


@dataclass(frozen=True)
class FullPipelineRunResult:
    transcript: TranscriptRunResult
    frames: Any
    frame_device: str
    ocr_device: str
    initial_schedule: ScheduleDecision
    frame_schedule: ScheduleDecision
    critical_path: str
    timings: Mapping[str, float]
    pipeline_evidence: PipelineEvidence
    fallback_waited_for_diarization: bool

    @property
    def transcription_metadata(self) -> Mapping[str, Any]:
        return self.transcript.metadata

    @property
    def diarization_attempted_devices(self) -> tuple[str, ...]:
        return self.transcript.diarization_attempted_devices

    @property
    def diarization_fallback_used(self) -> bool:
        return self.transcript.diarization_fallback_used


def resolve_frame_device(preflight: TranscriptPreflight) -> str:
    """Resolve the frame accelerator without importing Torch in the parent."""

    if preflight.runtime_platform.supports_mlx_whisper:
        return "mps"
    devices = (
        preflight.transcription_device,
        preflight.effective_diarization_device or "",
    )
    if (
        any(device == "cuda" or device.startswith("cuda:") for device in devices)
        and preflight.torch_cuda_available is not False
    ):
        return "cuda"
    return "cpu"


def _handle_is_running(handle: Any) -> bool:
    process = handle.process
    return process.pid is not None and process.is_alive()


def _handle_ended_at(handle: Any) -> float | None:
    ended_at = getattr(handle, "ended_at", None)
    if isinstance(ended_at, bool) or not isinstance(ended_at, (int, float)):
        return None
    rendered = float(ended_at)
    return rendered if math.isfinite(rendered) and rendered >= 0 else None


def _partial_frame_error(
    error: BaseException,
    output_dir: Path,
    evidence: PipelineEvidence,
) -> FullPipelineFrameError:
    wrapped = FullPipelineFrameError(
        "partial output: transcript outputs were saved, but frame extraction "
        "did not complete; no incomplete staged generation was published and any "
        "prior frame generation remains public or in its recovery backup at "
        f"{output_dir}: "
        f"{type(error).__name__}: {error}"
    )
    wrapped.pipeline_evidence = evidence
    return wrapped


def _attach_pipeline_evidence(
    error: BaseException,
    evidence: PipelineEvidence,
) -> None:
    try:
        error.pipeline_evidence = evidence
    except (AttributeError, TypeError):
        error.add_note(f"pipeline evidence: {evidence.to_dict()!r}")


def _callable_accepts_positional_arg(fn: Callable[..., Any]) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def _callable_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _critical_path_for_split_frames(
    transcription_interval: StageInterval,
    frames_cpu: StageInterval | None,
    frames_gpu: StageInterval | None,
    diarization_interval: StageInterval | None,
    *,
    retry_interval: StageInterval | None = None,
    fallback_waited_for_diarization: bool,
) -> str:
    if transcription_interval.launch_wave != "initial":
        raise RuntimeError("transcription must belong to the initial launch wave")
    if frames_gpu is not None:
        if frames_gpu.launch_wave != "post-transcription":
            raise RuntimeError("frames_gpu must belong to the post-transcription launch wave")
        if transcription_interval.ended_at > frames_gpu.started_at:
            raise RuntimeError("frames_gpu started before transcription completed")
    if frames_cpu is not None and frames_cpu.launch_wave == "post-transcription":
        if transcription_interval.ended_at > frames_cpu.started_at:
            raise RuntimeError("post-transcription frames_cpu started before transcription completed")

    if retry_interval is not None:
        if retry_interval.outcome != "failed":
            raise RuntimeError(
                "automatic MPS retry evidence must describe a failed attempt"
            )
        if fallback_waited_for_diarization:
            raise RuntimeError(
                "MLX fallback wait evidence cannot also contain an MPS "
                "diarization retry"
            )
        if retry_interval.launch_wave == "initial":
            if retry_interval.started_at > transcription_interval.ended_at:
                raise RuntimeError(
                    "initial-wave MPS attempt started after transcription completed"
                )
            retry_barrier = max(
                transcription_interval.ended_at,
                retry_interval.ended_at,
            )
        else:
            if retry_interval.started_at < transcription_interval.ended_at:
                raise RuntimeError(
                    "post-transcription MPS attempt started before transcription "
                    "completed"
                )
            retry_barrier = retry_interval.ended_at
        if diarization_interval is not None:
            if diarization_interval.launch_wave != "post-transcription":
                raise RuntimeError("CPU diarization retry has an invalid launch wave")
            if diarization_interval.started_at < retry_barrier:
                raise RuntimeError(
                    "CPU diarization retry started before the MPS attempt settled"
                )

        no_active_diarization = (
            diarization_interval is None
            or diarization_interval.outcome == "cancelled"
        )
        if frames_cpu is not None and frames_cpu.launch_wave == "initial":
            prefix = (
                "max(T, R, F_cpu)"
                if retry_interval.launch_wave == "initial"
                else "max(T, F_cpu) + R"
            )
            if frames_gpu is None:
                if no_active_diarization:
                    return f"{prefix} + M + E"
                return f"{prefix} + D + M + E"
            if frames_gpu.started_at < retry_barrier:
                if not retry_interval.overlaps(frames_gpu):
                    raise RuntimeError(
                        "frames_gpu started before the failed MPS attempt without overlap"
                    )
                if (
                    not no_active_diarization
                    and diarization_interval is not None
                    and diarization_interval.started_at < frames_gpu.ended_at
                ):
                    raise RuntimeError(
                        "late CPU diarization retry started before frame work settled"
                    )
                late_prefix = (
                    "max(max(T, F_cpu) + F_gpu, R)"
                    if retry_interval.launch_wave == "initial"
                    else "max(T, F_cpu) + max(R, F_gpu)"
                )
                if no_active_diarization:
                    return f"{late_prefix} + M + E"
                return f"{late_prefix} + D + M + E"
            if no_active_diarization:
                return f"{prefix} + F_gpu + M + E"
            assert diarization_interval is not None
            if diarization_interval.overlaps(frames_gpu):
                return f"{prefix} + max(D, F_gpu) + M + E"
            return f"{prefix} + D + F_gpu + M + E"

        frame_expr = (
            "F_cpu + F_gpu"
            if frames_cpu is not None and frames_gpu is not None
            else "F_cpu"
            if frames_cpu is not None
            else "F_gpu"
        )
        post_intervals = tuple(
            interval for interval in (frames_cpu, frames_gpu) if interval is not None
        )
        frame_started_at = min(interval.started_at for interval in post_intervals)
        frame_ended_at = max(interval.ended_at for interval in post_intervals)
        if frame_started_at < retry_barrier:
            if not any(retry_interval.overlaps(interval) for interval in post_intervals):
                raise RuntimeError(
                    "frames started before the failed MPS attempt without overlap"
                )
            if (
                not no_active_diarization
                and diarization_interval is not None
                and diarization_interval.started_at < frame_ended_at
            ):
                raise RuntimeError(
                    "late CPU diarization retry started before frame work settled"
                )
            late_prefix = (
                f"max(T + {frame_expr}, R)"
                if retry_interval.launch_wave == "initial"
                else f"T + max(R, {frame_expr})"
            )
            if no_active_diarization:
                return f"{late_prefix} + M + E"
            return f"{late_prefix} + D + M + E"
        prefix = "max(T, R)" if retry_interval.launch_wave == "initial" else "T + R"
        if no_active_diarization:
            return f"{prefix} + {frame_expr} + M + E"
        assert diarization_interval is not None
        if any(diarization_interval.overlaps(interval) for interval in post_intervals):
            return f"{prefix} + max(D, {frame_expr}) + M + E"
        return f"{prefix} + D + {frame_expr} + M + E"

    no_diarization = (
        diarization_interval is None
        or diarization_interval.outcome == "cancelled"
        or fallback_waited_for_diarization
    )
    if frames_cpu is not None and frames_cpu.launch_wave == "initial":
        if no_diarization:
            return "max(T, F_cpu) + F_gpu + M + E" if frames_gpu is not None else "max(T, F_cpu) + M + E"
        assert diarization_interval is not None
        if diarization_interval.launch_wave == "initial":
            if frames_gpu is None:
                return "max(T, D, F_cpu) + M + E"
            if diarization_interval.overlaps(frames_gpu):
                return "max(max(T, F_cpu) + F_gpu, D) + M + E"
            return "max(T, D, F_cpu) + F_gpu + M + E"
        if frames_gpu is None:
            return "max(T, F_cpu) + D + M + E"
        if diarization_interval.overlaps(frames_gpu):
            return "max(T, F_cpu) + max(D, F_gpu) + M + E"
        return "max(T, F_cpu) + D + F_gpu + M + E"

    frame_expr = (
        "F_cpu + F_gpu"
        if frames_cpu is not None and frames_gpu is not None
        else "F_cpu"
        if frames_cpu is not None
        else "F_gpu"
    )
    if no_diarization:
        return f"T + {frame_expr} + M + E"
    assert diarization_interval is not None
    overlaps = (
        (frames_cpu is not None and diarization_interval.overlaps(frames_cpu))
        or (frames_gpu is not None and diarization_interval.overlaps(frames_gpu))
    )
    if diarization_interval.launch_wave == "initial":
        if overlaps:
            return f"max(T + {frame_expr}, D) + M + E"
        return f"max(T, D) + {frame_expr} + M + E"
    if overlaps:
        return f"T + max(D, {frame_expr}) + M + E"
    return f"T + D + {frame_expr} + M + E"


def critical_path_from_pipeline_evidence(
    evidence: PipelineEvidence,
    *,
    fallback_waited_for_diarization: bool,
) -> str:
    transcription_interval = evidence.interval("transcription")
    frame_interval = evidence.interval("frames")
    frames_cpu = evidence.interval("frames_cpu")
    frames_gpu = evidence.interval("frames_gpu")
    diarization_interval = evidence.interval("diarization")
    retry_interval = evidence.interval("diarization_retry")
    if frames_cpu is not None or frames_gpu is not None:
        if transcription_interval is None:
            raise RuntimeError("completed pipeline evidence is missing required stages")
        return _critical_path_for_split_frames(
            transcription_interval,
            frames_cpu,
            frames_gpu,
            diarization_interval,
            retry_interval=retry_interval,
            fallback_waited_for_diarization=fallback_waited_for_diarization,
        )
    if transcription_interval is None or frame_interval is None:
        raise RuntimeError("completed pipeline evidence is missing required stages")
    if transcription_interval.launch_wave != "initial":
        raise RuntimeError("transcription must belong to the initial launch wave")
    if frame_interval.launch_wave != "post-transcription":
        raise RuntimeError("frames must belong to the post-transcription launch wave")
    if transcription_interval.ended_at > frame_interval.started_at:
        raise RuntimeError("frames started before transcription completed")
    if retry_interval is not None:
        if retry_interval.outcome != "failed":
            raise RuntimeError(
                "automatic MPS retry evidence must describe a failed attempt"
            )
        if fallback_waited_for_diarization:
            raise RuntimeError(
                "MLX fallback wait evidence cannot also contain an MPS "
                "diarization retry"
            )
        if retry_interval.launch_wave == "initial":
            if retry_interval.started_at > transcription_interval.ended_at:
                raise RuntimeError(
                    "initial-wave MPS attempt started after transcription completed"
                )
            prefix = "max(T, R)"
            retry_barrier = max(
                transcription_interval.ended_at,
                retry_interval.ended_at,
            )
        else:
            if retry_interval.started_at < transcription_interval.ended_at:
                raise RuntimeError(
                    "post-transcription MPS attempt started before transcription "
                    "completed"
                )
            prefix = "T + R"
            retry_barrier = retry_interval.ended_at
        if diarization_interval is not None:
            if diarization_interval.launch_wave != "post-transcription":
                raise RuntimeError("CPU diarization retry has an invalid launch wave")
            if diarization_interval.started_at < retry_barrier:
                raise RuntimeError(
                    "CPU diarization retry started before the MPS attempt settled"
                )
        retry_overlapped_frames = frame_interval.started_at < retry_barrier
        if retry_overlapped_frames:
            if not retry_interval.overlaps(frame_interval):
                raise RuntimeError(
                    "frames started before the failed MPS attempt without overlap"
                )
            if (
                diarization_interval is not None
                and diarization_interval.outcome != "cancelled"
                and diarization_interval.started_at < frame_interval.ended_at
            ):
                raise RuntimeError(
                    "late CPU diarization retry started before frame work settled"
                )
            late_prefix = (
                "max(T + F, R)"
                if retry_interval.launch_wave == "initial"
                else "T + max(R, F)"
            )
            if (
                diarization_interval is None
                or diarization_interval.outcome == "cancelled"
            ):
                return f"{late_prefix} + M + E"
            return f"{late_prefix} + D + M + E"
        if (
            diarization_interval is None
            or diarization_interval.outcome == "cancelled"
        ):
            return f"{prefix} + F + M + E"
        if diarization_interval.overlaps(frame_interval):
            return f"{prefix} + max(D, F) + M + E"
        return f"{prefix} + D + F + M + E"
    if diarization_interval is not None:
        if (
            diarization_interval.launch_wave == "initial"
            and diarization_interval.started_at > transcription_interval.ended_at
        ):
            raise RuntimeError(
                "initial-wave diarization started after transcription completed"
            )
        if (
            diarization_interval.launch_wave == "post-transcription"
            and diarization_interval.started_at < transcription_interval.ended_at
        ):
            raise RuntimeError(
                "post-transcription diarization started before transcription completed"
            )
    if fallback_waited_for_diarization:
        if (
            diarization_interval is None
            or diarization_interval.launch_wave != "initial"
            or diarization_interval.outcome == "cancelled"
            or diarization_interval.ended_at > transcription_interval.ended_at
        ):
            raise RuntimeError(
                "fallback wait evidence requires settled initial-wave diarization "
                "within transcription"
            )
    if (
        diarization_interval is None
        or diarization_interval.outcome == "cancelled"
        or fallback_waited_for_diarization
    ):
        return "T + F + M + E"
    if diarization_interval.launch_wave == "initial":
        if diarization_interval.overlaps(frame_interval):
            return "max(T + F, D) + M + E"
        return "max(T, D) + F + M + E"
    if diarization_interval.overlaps(frame_interval):
        return "T + max(D, F) + M + E"
    return "T + D + F + M + E"


def run_supervised_full_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    preflight: TranscriptPreflight,
    *,
    supervisor: Any,
    frame_runner: Callable[..., Any],
    frame_decode_runner: Callable[..., Any] | None = None,
    frame_device: str | None = None,
    ocr_device: str = "cpu",
    scheduler: StageScheduler | None = None,
    gpu_scheduler: GpuScheduler | None = None,
    fallback_runner: Callable[..., Any] | None = None,
    clock: Callable[[], float] | None = None,
) -> FullPipelineRunResult:
    """Run transcription, diarization, frames, merge, and publication in order."""

    video = Path(video_path)
    output_dir = Path(output_dir)
    config = preflight.config
    scheduler = scheduler or StageScheduler(config.stage_concurrency)
    fallback_runner = fallback_runner or complete_transcription_with_auto_fallback
    clock = clock or time.monotonic
    frame_device = frame_device or resolve_frame_device(preflight)
    frame_stage = frame_demand(frame_device, ocr_device=ocr_device)
    output_paths = _final_output_paths(output_dir, config.fmt)
    final_paths: Iterable[Path] = output_paths

    transcription_stage = transcription_demand(
        config.model_name,
        backend=preflight.effective_backend,
        device=(
            None
            if preflight.effective_backend == "mlx"
            else preflight.transcription_device
        ),
    )
    diarization_stage = (
        diarization_demand(preflight.effective_diarization_device)
        if preflight.effective_diarization_device is not None
        else None
    )
    initial_stages = [transcription_stage]
    if diarization_stage is not None:
        initial_stages.append(diarization_stage)
    initial_schedule = scheduler.decide(initial_stages)
    _print_preflight(preflight)
    _print_schedule(initial_schedule)

    effective_gpu_scheduler = (
        gpu_scheduler
        if gpu_scheduler is not None
        else GpuScheduler(
            scheduler.policy,
            resource_probe=scheduler.resource_probe,
        )
        if frame_decode_runner is not None
        else None
    )
    overlap_frame_decode_at_t0 = False
    if (
        frame_decode_runner is not None
        and effective_gpu_scheduler is not None
        and scheduler.policy != "serial"
        and not preflight.runtime_platform.supports_mlx_whisper
        and transcription_stage.accelerator is not None
        and transcription_stage.accelerator.startswith("cuda:")
    ):
        initial_active_phases = [
            transcription_phase_demand(
                config.model_name,
                backend=preflight.effective_backend,
                device=preflight.transcription_device,
            )
        ]
        if initial_schedule.parallel and diarization_stage is not None:
            initial_active_phases.append(
                diarization_phase_demand(diarization_stage.device)
            )
        overlap_frame_decode_at_t0, _reason = effective_gpu_scheduler.can_admit(
            frame_phase_demand("frames.decode_and_metrics"),
            active=initial_active_phases,
            resources=initial_schedule.resources,
        )

    if supervisor is None or supervisor.public is None:
        raise RuntimeError("stage supervisor did not initialize public paths")
    if Path(supervisor.output_dir).resolve() != output_dir.resolve():
        raise ValueError("borrowed stage supervisor owns a different output directory")

    supervisor.public.diarization.unlink(missing_ok=True)
    evidence_builder = _PipelineEvidenceBuilder()
    timings: dict[str, float] = {}
    diarization_handle = None
    diarization_started: float | None = None
    diarization_completion = None
    diarization_settled = False
    diarization_observed_end: float | None = None
    diarization_evidence_stage = "diarization"
    diarization_retry_pending = False
    diarization_attempted_devices: list[str] = []
    diarization_fallback_used = False
    diarization_fallback_schedule: ScheduleDecision | None = None
    frame_decode_handle: Any = None
    frame_decode_started: float | None = None
    frame_decode_settled = False
    frame_decode_managed_by_supervisor = False

    def _cleanup_decoded_payload(payload: Any | None) -> None:
        if payload is not None:
            cleanup_fn = getattr(payload, "cleanup", None)
            if callable(cleanup_fn):
                cleanup_fn()

    def start_frame_decode_worker() -> Any:
        nonlocal frame_decode_handle, frame_decode_started, frame_decode_managed_by_supervisor
        assert frame_decode_runner is not None
        accepts_cancel = _callable_accepts_positional_arg(frame_decode_runner)

        def _operation(cancel_event: threading.Event) -> Any:
            if accepts_cancel:
                return frame_decode_runner(cancel_event)
            return frame_decode_runner()

        frame_decode_started = clock()
        evidence_builder.start("frames_cpu", "initial", frame_decode_started)
        start_fn = getattr(supervisor, "start_frame_decode", None)
        if callable(start_fn):
            frame_decode_managed_by_supervisor = True
            frame_decode_handle = start_fn(
                _operation,
                cleanup=_cleanup_decoded_payload,
            )
        else:
            frame_decode_managed_by_supervisor = False
            handle = CancellableStageHandle(
                stage="frames.decode_and_metrics",
                operation=_operation,
                cleanup=_cleanup_decoded_payload,
            )
            handle.start()
            frame_decode_handle = handle
        return frame_decode_handle

    def _frame_decode_end_time() -> float:
        assert frame_decode_started is not None
        if frame_decode_handle is not None and clock is time.monotonic:
            recorded = _handle_ended_at(frame_decode_handle)
            if recorded is not None:
                return max(frame_decode_started, recorded)
        return max(frame_decode_started, clock())

    def cancel_frame_decode_after_error(
        error: BaseException,
        *,
        context: str,
    ) -> None:
        nonlocal frame_decode_settled
        if frame_decode_started is None or frame_decode_settled:
            return
        if frame_decode_handle is None:
            frame_decode_settled = True
            interval = evidence_builder.finish(
                "frames_cpu",
                max(frame_decode_started, clock()),
                "failed",
            )
            timings["frames_cpu"] = interval.duration_seconds
            return
        try:
            if frame_decode_managed_by_supervisor:
                supervisor.cancel(frame_decode_handle)
            else:
                frame_decode_handle.cancel()
        except BaseException as cancel_error:
            error.add_note(
                f"failed to cancel frames.decode_and_metrics {context}: "
                f"{type(cancel_error).__name__}: {cancel_error}"
            )
        finally:
            frame_decode_settled = True
            interval = evidence_builder.finish(
                "frames_cpu",
                _frame_decode_end_time(),
                "cancelled",
            )
            timings["frames_cpu"] = interval.duration_seconds

    def start_diarization(
        decision: ScheduleDecision,
        launch_wave: str,
    ) -> Any:
        nonlocal diarization_handle, diarization_settled, diarization_started
        nonlocal diarization_retry_pending
        if diarization_stage is None:
            raise RuntimeError("diarization is disabled")
        if diarization_handle is not None:
            return diarization_handle
        diarization_retry_pending = False
        diarization_started = clock()
        evidence_builder.start(
            diarization_evidence_stage,
            launch_wave,
            diarization_started,
        )
        diarization_attempted_devices.append(diarization_stage.device)
        try:
            diarization_handle = supervisor.start_diarization(
                video,
                hf_token=preflight.hf_token or "",
                final_output_paths=final_paths,
                thread_budget=decision.cpu_threads_for("diarization"),
                device=diarization_stage.device,
            )
        except BaseException as exc:
            diarization_settled = True
            finish_diarization("failed")
            _attach_pipeline_evidence(exc, evidence_builder.snapshot())
            raise
        return diarization_handle

    def finish_diarization(
        outcome: str,
        *,
        ended_at: float | None = None,
    ) -> None:
        if diarization_started is None:
            return
        effective_end = (
            ended_at
            if ended_at is not None
            else diarization_observed_end
            if diarization_observed_end is not None
            else clock()
        )
        interval = evidence_builder.finish(
            diarization_evidence_stage,
            effective_end,
            outcome,
        )
        timings[diarization_evidence_stage] = interval.duration_seconds

    def settle_diarization(*, allow_fallback: bool = True) -> Any | None:
        nonlocal diarization_completion, diarization_settled
        nonlocal diarization_handle, diarization_started
        nonlocal diarization_stage, diarization_evidence_stage
        nonlocal diarization_retry_pending, diarization_fallback_used
        if diarization_handle is None or diarization_settled:
            return diarization_completion
        diarization_settled = True
        try:
            diarization_completion = supervisor.complete(diarization_handle)
        except Exception as exc:
            finish_diarization(
                "failed",
                ended_at=_handle_ended_at(diarization_handle),
            )
            supervisor.public.diarization.unlink(missing_ok=True)
            eligible_mps_fallback = (
                allow_fallback
                and isinstance(exc, StageWorkerError)
                and config.diarization_device == "auto"
                and diarization_stage is not None
                and diarization_stage.device == "mps"
                and not diarization_fallback_used
                and exc.fallback_eligible
            )
            if eligible_mps_fallback:
                evidence_builder.relabel(
                    "diarization",
                    "diarization_retry",
                )
                timings["diarization_retry"] = timings.pop("diarization")
                diarization_fallback_used = True
                diarization_retry_pending = True
                diarization_stage = diarization_demand("cpu")
                diarization_handle = None
                diarization_completion = None
                diarization_settled = False
                diarization_started = None
                diarization_evidence_stage = "diarization"
                print(
                    "Automatic MPS diarization failed during compute; "
                    "retrying once on CPU"
                )
                return None
            transcript._print_speaker_detection_failure(exc)
            diarization_completion = None
        else:
            finish_diarization(
                "completed",
                ended_at=_handle_ended_at(diarization_handle),
            )
        return diarization_completion

    def cancel_diarization_after_error(
        error: BaseException,
        *,
        context: str,
    ) -> None:
        nonlocal diarization_settled
        if diarization_started is None or diarization_settled:
            return
        if diarization_handle is None:
            diarization_settled = True
            finish_diarization("failed")
            return
        try:
            supervisor.cancel(diarization_handle)
        except BaseException as cancel_error:
            error.add_note(
                f"failed to cancel diarization {context}: "
                f"{type(cancel_error).__name__}: {cancel_error}"
            )
        finally:
            diarization_settled = True
            finish_diarization(
                "cancelled",
                ended_at=_handle_ended_at(diarization_handle),
            )

    transcription_started = clock()
    evidence_builder.start("transcription", "initial", transcription_started)
    transcription_handle = None
    try:
        transcription_handle = supervisor.start_transcription(
            video,
            model_name=config.model_name,
            requested_backend=config.transcription_backend,
            final_output_paths=final_paths,
            thread_budget=initial_schedule.cpu_threads_for("transcription"),
        )
        if initial_schedule.parallel and diarization_stage is not None:
            start_diarization(initial_schedule, "initial")
        if overlap_frame_decode_at_t0:
            start_frame_decode_worker()
    except BaseException as exc:
        transcription_outcome = "failed"
        if transcription_handle is not None:
            transcription_outcome = "cancelled"
            try:
                supervisor.cancel(transcription_handle)
            except BaseException as cancel_error:
                exc.add_note(
                    "failed to cancel transcription after worker launch failure: "
                    f"{type(cancel_error).__name__}: {cancel_error}"
                )
        transcription_interval = evidence_builder.finish(
            "transcription",
            clock(),
            transcription_outcome,
        )
        timings["transcription"] = transcription_interval.duration_seconds
        cancel_diarization_after_error(
            exc,
            context="after worker launch failure",
        )
        cancel_frame_decode_after_error(
            exc,
            context="after worker launch failure",
        )
        supervisor.public.diarization.unlink(missing_ok=True)
        _attach_pipeline_evidence(exc, evidence_builder.snapshot())
        raise

    active_stages = ()
    if diarization_handle is not None and diarization_stage is not None:
        active_stages = (ActiveStage(diarization_stage, diarization_handle),)
    try:
        execution = fallback_runner(
            supervisor,
            transcription_handle,
            scheduler=scheduler,
            video_path=video,
            model_name=config.model_name,
            requested_backend=config.transcription_backend,
            effective_backend=preflight.effective_backend,
            active_stages=active_stages,
            final_output_paths=final_paths,
            clock=clock,
        )
    except BaseException as exc:
        transcription_ended = clock()
        transcription_interval = evidence_builder.finish(
            "transcription",
            transcription_ended,
            "failed",
        )
        timings["transcription"] = transcription_interval.duration_seconds
        settled_active_stages = {
            stage: (ended_at, outcome)
            for stage, ended_at, outcome in getattr(
                exc,
                "settled_active_stages",
                (),
            )
        }
        if diarization_handle is not None and "diarization" in settled_active_stages:
            ended_at, outcome = settled_active_stages["diarization"]
            diarization_settled = True
            finish_diarization(outcome, ended_at=ended_at)
        else:
            cancel_diarization_after_error(
                exc,
                context="after transcription failure",
            )
        cancel_frame_decode_after_error(
            exc,
            context="after transcription failure",
        )
        supervisor.public.diarization.unlink(missing_ok=True)
        _attach_pipeline_evidence(exc, evidence_builder.snapshot())
        raise
    transcription_ended = clock()
    transcription_interval = evidence_builder.finish(
        "transcription",
        transcription_ended,
        "completed",
    )
    timings["transcription"] = transcription_interval.duration_seconds
    settled_active_stages = {
        stage: (ended_at, outcome)
        for stage, ended_at, outcome in execution.settled_active_stages
    }
    if "diarization" in settled_active_stages:
        diarization_observed_end = settled_active_stages["diarization"][0]
    if execution.fallback_schedule is not None:
        if preflight.effective_backend == "faster-whisper":
            print("faster-whisper fallback selected a fresh Whisper worker")
        else:
            print("MLX fallback selected a fresh CPU Whisper worker")
        _print_schedule(execution.fallback_schedule)

    segments = tuple(execution.completion.records)
    language = str(execution.completion.metadata.get("language") or "unknown")
    effective_backend = str(
        execution.completion.metadata.get("effective_backend")
        or preflight.effective_backend
    )

    try:
        if not segments:
            if diarization_handle is not None:
                if _handle_is_running(diarization_handle):
                    supervisor.cancel(diarization_handle)
                    diarization_settled = True
                    finish_diarization("cancelled")
                else:
                    settle_diarization(allow_fallback=False)
                supervisor.public.diarization.unlink(missing_ok=True)
            diarization_stage = None
        elif preflight.missing_hf_token:
            transcript._print_missing_hf_token_warning()

        frame_schedule: ScheduleDecision
        diarization_runs_with_frames = False
        if diarization_stage is None:
            frame_schedule = scheduler.decide((frame_stage,))
        elif diarization_handle is None:
            frame_schedule = scheduler.decide((diarization_stage, frame_stage))
            diarization_runs_with_frames = frame_schedule.parallel
        elif _handle_is_running(diarization_handle):
            frame_schedule = scheduler.decide((diarization_stage, frame_stage))
            diarization_runs_with_frames = frame_schedule.parallel
        else:
            settle_diarization()
            frame_schedule = scheduler.decide((frame_stage,))
        print("Frame-stage admission after transcription:")
        _print_schedule(frame_schedule)

        if (
            diarization_stage is not None
            and diarization_handle is None
            and not diarization_retry_pending
        ):
            start_diarization(frame_schedule, "post-transcription")
        if (
            diarization_handle is not None
            and not diarization_settled
            and not diarization_runs_with_frames
        ):
            settle_diarization()

        if diarization_retry_pending:
            if diarization_stage is None or diarization_stage.device != "cpu":
                raise RuntimeError("automatic diarization retry did not select CPU")
            frame_schedule = scheduler.decide((diarization_stage, frame_stage))
            diarization_fallback_schedule = frame_schedule
            diarization_runs_with_frames = frame_schedule.parallel
            print("CPU diarization fallback admission after failed MPS attempt:")
            _print_schedule(frame_schedule)
            start_diarization(frame_schedule, "post-transcription")
            if not diarization_runs_with_frames:
                settle_diarization()
    except BaseException as exc:
        cancel_frame_decode_after_error(
            exc,
            context="after post-transcription failure",
        )
        cancel_diarization_after_error(
            exc,
            context="after post-transcription failure",
        )
        supervisor.public.diarization.unlink(missing_ok=True)
        _attach_pipeline_evidence(exc, evidence_builder.snapshot())
        raise

    frame_generation = None
    frame_error: BaseException | None = None

    def _invoke_frame_runner(
        *,
        decoded: Any = None,
        has_decoded: bool = False,
    ) -> Any:
        runner_kwargs: dict[str, Any] = {}
        if (
            effective_gpu_scheduler is not None
            and _callable_accepts_kwarg(frame_runner, "gpu_scheduler")
        ):
            runner_kwargs["gpu_scheduler"] = effective_gpu_scheduler
        if has_decoded and _callable_accepts_positional_arg(frame_runner):
            return frame_runner(decoded, **runner_kwargs)
        return frame_runner(**runner_kwargs)

    if frame_decode_runner is None:
        frame_started = clock()
        evidence_builder.start("frames", "post-transcription", frame_started)
        frame_outcome = "completed"
        try:
            try:
                configure_worker_thread_budget(
                    frame_schedule.cpu_threads_for("frames"),
                    torch_threads=True,
                )
                frame_generation = _invoke_frame_runner(has_decoded=False)
            except SystemExit as exc:
                if exc.code in (None, 0):
                    frame_outcome = "cancelled"
                    raise
                frame_outcome = "failed"
                frame_error = exc
            except Exception as exc:
                frame_outcome = "failed"
                frame_error = exc
            except BaseException:
                frame_outcome = "cancelled"
                raise
            finally:
                frame_ended = clock()
                frame_interval = evidence_builder.finish(
                    "frames",
                    frame_ended,
                    frame_outcome,
                )
                timings["frames"] = frame_interval.duration_seconds
        except BaseException as exc:
            cancel_diarization_after_error(
                exc,
                context="after parent interruption",
            )
            supervisor.public.diarization.unlink(missing_ok=True)
            _attach_pipeline_evidence(exc, evidence_builder.snapshot())
            raise
    else:
        decoded_frames: Any = None
        try:
            if frame_decode_handle is not None:
                decode_outcome = "completed"
                try:
                    decoded_frames = frame_decode_handle.wait()
                except SystemExit as exc:
                    if exc.code in (None, 0):
                        decode_outcome = "cancelled"
                        raise
                    decode_outcome = "failed"
                    frame_error = exc
                except Exception as exc:
                    decode_outcome = "failed"
                    frame_error = exc
                except BaseException:
                    decode_outcome = "cancelled"
                    raise
                finally:
                    if decode_outcome == "cancelled":
                        if frame_decode_managed_by_supervisor:
                            supervisor.cancel(frame_decode_handle)
                        else:
                            frame_decode_handle.cancel()
                    frame_decode_settled = True
                    decode_interval = evidence_builder.finish(
                        "frames_cpu",
                        _frame_decode_end_time(),
                        decode_outcome,
                    )
                    timings["frames_cpu"] = decode_interval.duration_seconds
            else:
                frame_decode_started = clock()
                evidence_builder.start("frames_cpu", "post-transcription", frame_decode_started)
                decode_outcome = "completed"
                accepts_cancel = _callable_accepts_positional_arg(frame_decode_runner)
                local_cancel = threading.Event()
                try:
                    decoded_frames = (
                        frame_decode_runner(local_cancel)
                        if accepts_cancel
                        else frame_decode_runner()
                    )
                except SystemExit as exc:
                    if exc.code in (None, 0):
                        decode_outcome = "cancelled"
                        raise
                    decode_outcome = "failed"
                    frame_error = exc
                except Exception as exc:
                    decode_outcome = "failed"
                    frame_error = exc
                except BaseException:
                    local_cancel.set()
                    decode_outcome = "cancelled"
                    raise
                finally:
                    frame_decode_settled = True
                    decode_interval = evidence_builder.finish(
                        "frames_cpu",
                        max(frame_decode_started, clock()),
                        decode_outcome,
                    )
                    timings["frames_cpu"] = decode_interval.duration_seconds

            if frame_error is None:
                frame_gpu_started = clock()
                evidence_builder.start("frames_gpu", "post-transcription", frame_gpu_started)
                frame_gpu_outcome = "completed"
                try:
                    configure_worker_thread_budget(
                        frame_schedule.cpu_threads_for("frames"),
                        torch_threads=True,
                    )
                    frame_generation = _invoke_frame_runner(
                        decoded=decoded_frames,
                        has_decoded=True,
                    )
                except SystemExit as exc:
                    if exc.code in (None, 0):
                        frame_gpu_outcome = "cancelled"
                        raise
                    frame_gpu_outcome = "failed"
                    frame_error = exc
                except Exception as exc:
                    frame_gpu_outcome = "failed"
                    frame_error = exc
                except BaseException:
                    frame_gpu_outcome = "cancelled"
                    raise
                finally:
                    _cleanup_decoded_payload(decoded_frames)
                    frame_gpu_ended = max(frame_gpu_started, clock())
                    frame_gpu_interval = evidence_builder.finish(
                        "frames_gpu",
                        frame_gpu_ended,
                        frame_gpu_outcome,
                    )
                    timings["frames_gpu"] = frame_gpu_interval.duration_seconds
        except BaseException as exc:
            _cleanup_decoded_payload(decoded_frames)
            cancel_frame_decode_after_error(
                exc,
                context="after parent interruption",
            )
            cancel_diarization_after_error(
                exc,
                context="after parent interruption",
            )
            supervisor.public.diarization.unlink(missing_ok=True)
            _attach_pipeline_evidence(exc, evidence_builder.snapshot())
            raise

    if diarization_handle is not None and not diarization_settled:
        settle_diarization()

    if diarization_retry_pending:
        if diarization_stage is None or diarization_stage.device != "cpu":
            raise RuntimeError("automatic diarization retry did not select CPU")
        diarization_fallback_schedule = scheduler.decide((diarization_stage,))
        print("CPU diarization fallback admission after frame work:")
        _print_schedule(diarization_fallback_schedule)
        start_diarization(
            diarization_fallback_schedule,
            "post-transcription",
        )
        settle_diarization()

    if effective_gpu_scheduler is not None and effective_gpu_scheduler.gpu_oom_serial_retry:
        evidence_builder.record_gpu_oom_serial_retry()

    pipeline_evidence = evidence_builder.snapshot()
    critical_path = critical_path_from_pipeline_evidence(
        pipeline_evidence,
        fallback_waited_for_diarization=execution.waited_for_active_stages,
    )
    if execution.waited_for_active_stages:
        print("Fallback timing note: any serialized D wait is included in T.")
    print(f"Full-run critical path: {critical_path}")

    merge_started = clock()
    if diarization_completion is not None and segments:
        try:
            labeled = transcript._assign_speakers(
                segments,
                diarization_completion.records,
            )
            if not any(segment.speaker for segment in labeled):
                raise RuntimeError(
                    "speaker diarization produced no usable speaker overlaps"
                )
            segments = tuple(labeled)
        except Exception as exc:
            supervisor.public.diarization.unlink(missing_ok=True)
            transcript._print_speaker_detection_failure(exc)

    try:
        _write_final_outputs(
            segments,
            output_paths,
            config.fmt,
            staging_root=_final_output_staging_root(supervisor),
        )
    except BaseException as exc:
        if frame_error is not None:
            exc.add_note(
                "frame extraction also failed before transcript output writing: "
                f"{type(frame_error).__name__}: {frame_error}"
            )
        _attach_pipeline_evidence(exc, pipeline_evidence)
        raise
    timings["merge"] = clock() - merge_started
    if frame_error is not None:
        _print_transcript_result(segments, language, timings)
        raise _partial_frame_error(
            frame_error,
            output_dir,
            pipeline_evidence,
        ) from frame_error
    if frame_generation is None:
        error = RuntimeError("frame runner returned no staged generation")
        _attach_pipeline_evidence(error, pipeline_evidence)
        raise error

    enrichment_started = clock()
    try:
        frame_generation.enrich_manifest(segments)
        public_frames = frame_generation.promote()
    except Exception as exc:
        timings["manifest"] = clock() - enrichment_started
        _print_transcript_result(segments, language, timings)
        raise _partial_frame_error(
            exc,
            output_dir,
            pipeline_evidence,
        ) from exc
    timings["manifest"] = clock() - enrichment_started
    _print_transcript_result(segments, language, timings)

    transcript_result = TranscriptRunResult(
        segments=segments,
        language=language,
        effective_backend=effective_backend,
        fallback_used=execution.fallback_used,
        initial_schedule=initial_schedule,
        timings=dict(timings),
        metadata=dict(execution.completion.metadata),
        diarization_attempted_devices=tuple(diarization_attempted_devices),
        diarization_fallback_used=diarization_fallback_used,
        diarization_fallback_schedule=diarization_fallback_schedule,
    )
    return FullPipelineRunResult(
        transcript=transcript_result,
        frames=public_frames,
        frame_device=frame_device,
        ocr_device=str(getattr(public_frames, "ocr_device", ocr_device)),
        initial_schedule=initial_schedule,
        frame_schedule=frame_schedule,
        critical_path=critical_path,
        timings=dict(timings),
        pipeline_evidence=pipeline_evidence,
        fallback_waited_for_diarization=execution.waited_for_active_stages,
    )
