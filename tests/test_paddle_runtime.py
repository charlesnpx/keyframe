from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from keyframe import cli
from keyframe.frames import ManagedPaddleOCR, PaddleOCRRuntimeError
from keyframe.paddle_runtime import (
    DEFAULT_VERIFY_TIMEOUT,
    PADDLE_VERSION,
    _VERIFY_SCRIPT,
    NvidiaDevice,
    NvidiaProbe,
    PaddleRuntimeManager,
    PaddleRuntimeSelection,
    PaddleSetupError,
    _default_runner,
    _distributions_in_dir,
    activate_paddle_runtime,
    cuda_flavor_for_version,
    ensure_paddle_runtime,
    load_paddle_runtime_state,
    paddle_data_dir,
    parse_nvidia_smi_devices,
    probe_nvidia,
    python_abi_tag,
    state_file_path,
    wheel_cache_dir,
)
from keyframe.stage_scheduler import GIB, RuntimeResources, StageScheduler, diarization_demand, frame_demand


@pytest.fixture(autouse=True)
def _isolate_paddle_home_and_sys_path(tmp_path, monkeypatch):
    original_sys_path = list(sys.path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    yield
    sys.path[:] = original_sys_path


def _write_fake_dist_info(target_dir: Path, distribution: str, version: str = PADDLE_VERSION) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    normalized = distribution.replace("-", "_")
    dist_info = target_dir / f"{normalized}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n",
        encoding="utf-8",
    )


def _gpu_probe(*, cuda=(13, 0), capability=(8, 9), logical_index=0):
    return NvidiaProbe(
        devices=(
            NvidiaDevice(
                logical_index=logical_index,
                physical_id=str(logical_index),
                name="NVIDIA Test GPU",
                capability=capability,
            ),
        ),
        cuda_version=cuda,
        reason="compatible NVIDIA CUDA device detected",
    )


class FakePaddleEnvironment:
    def __init__(
        self,
        installed=None,
        *,
        fail_download=None,
        fail_install=None,
        fail_install_once=None,
        fail_verify=None,
        pip_available=True,
        fail_ensurepip=False,
        timeout_download=None,
        timeout_verify=None,
    ):
        self.installed = dict(installed or {})
        self.fail_download = fail_download
        self.fail_install = fail_install
        self.fail_install_once = fail_install_once
        self.fail_verify = fail_verify
        self.pip_available = pip_available
        self.fail_ensurepip = fail_ensurepip
        self.timeout_download = timeout_download
        self.timeout_verify = timeout_verify
        self.commands = []
        self.calls = []

    def distribution_version(self, name):
        return self.installed.get(name)

    def __call__(self, command, **kwargs):
        command = tuple(command)
        self.commands.append(command)
        self.calls.append((command, dict(kwargs)))
        if "pip" in command and "--version" in command:
            if not self.pip_available:
                return subprocess.CompletedProcess(
                    command, 1, "", "python: No module named pip"
                )
            return subprocess.CompletedProcess(command, 0, "pip 25.0", "")
        if "ensurepip" in command:
            if self.fail_ensurepip:
                return subprocess.CompletedProcess(
                    command, 1, "", "python: No module named ensurepip"
                )
            self.pip_available = True
            return subprocess.CompletedProcess(command, 0, "Successfully installed pip", "")
        if "pip" in command and "download" in command:
            spec = command[-1]
            distribution = spec.split("==", 1)[0]
            if distribution == self.timeout_download:
                timeout = kwargs.get("timeout")
                raise subprocess.TimeoutExpired(
                    command, 600.0 if timeout is None else timeout
                )
            if distribution == self.fail_download:
                return subprocess.CompletedProcess(command, 1, "", "download failed")
            destination = Path(command[command.index("--dest") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            wheel_name = distribution.replace("-", "_") + "-3.3.1-py3-none-any.whl"
            (destination / wheel_name).write_bytes(b"wheel")
            return subprocess.CompletedProcess(command, 0, "downloaded", "")
        if "pip" in command and "uninstall" in command:
            idx = command.index("-y")
            for dist in command[idx + 1 :]:
                self.installed.pop(dist, None)
            return subprocess.CompletedProcess(command, 0, "uninstalled", "")
        if "pip" in command and "install" in command:
            spec = command[-1]
            if "==" in spec:
                distribution = spec.split("==", 1)[0]
            else:
                wheel = Path(spec)
                distribution = (
                    "paddlepaddle-gpu"
                    if wheel.name.startswith("paddlepaddle_gpu-")
                    else "paddlepaddle"
                )
            if distribution == self.fail_install_once:
                self.fail_install_once = None
                return subprocess.CompletedProcess(command, 1, "", "corrupt wheel")
            if distribution == self.fail_install:
                return subprocess.CompletedProcess(command, 1, "", "install failed")
            if "--target" in command:
                target_dir = Path(command[command.index("--target") + 1])
                _write_fake_dist_info(target_dir, distribution, PADDLE_VERSION)
            else:
                self.installed[distribution] = PADDLE_VERSION
            return subprocess.CompletedProcess(command, 0, "installed", "")
        if len(command) > 2 and "KEYFRAME_PADDLE_VERIFY" in command[2]:
            status = command[3]
            runtime_dir = command[5] if len(command) > 5 else ""
            if status == self.timeout_verify:
                timeout = kwargs.get("timeout")
                raise subprocess.TimeoutExpired(
                    command, DEFAULT_VERIFY_TIMEOUT if timeout is None else timeout
                )
            if callable(self.fail_verify):
                error = self.fail_verify(status, runtime_dir)
                if error:
                    return subprocess.CompletedProcess(command, 1, "", str(error))
            elif status == self.fail_verify:
                return subprocess.CompletedProcess(command, 1, "", f"{status} verify failed")
            return subprocess.CompletedProcess(command, 0, "verified", "")
        raise AssertionError(f"unexpected command: {command}")


def _manager(
    tmp_path,
    environment,
    *,
    probe=None,
    system="Linux",
    machine="x86_64",
    environ=None,
    download_timeout=None,
    progress=None,
    python_abi=None,
):
    merged_env = {
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
    }
    if environ is not None:
        merged_env.update(environ)
    return PaddleRuntimeManager(
        state_path=tmp_path / "state" / "paddle-runtime.json",
        python_abi=python_abi,
        system=system,
        machine=machine,
        runner=environment,
        distribution_version=environment.distribution_version,
        gpu_probe=lambda: probe or NvidiaProbe(reason="no visible NVIDIA GPU"),
        progress=progress,
        python_executable="python-test",
        environ=merged_env,
        download_timeout=download_timeout,
    )


def test_state_path_uses_xdg_state_home():
    assert state_file_path({"XDG_STATE_HOME": "/state-root"}) == Path(
        "/state-root/keyframe/paddle-runtime.json"
    )


@pytest.mark.parametrize(
    ("cuda", "flavor"),
    [
        ("13.1", "cu130"),
        ("13.0", "cu130"),
        ("12.9", "cu129"),
        ("12.8", "cu126"),
        ("12.6", "cu126"),
        ("12.5", "cu118"),
        ("11.8", "cu118"),
        ("11.7", None),
        ("malformed", None),
    ],
)
def test_cuda_version_maps_to_highest_supported_official_wheel(cuda, flavor):
    assert cuda_flavor_for_version(cuda) == flavor


def test_nvidia_visibility_mask_remaps_logical_devices_and_filters_capability():
    output = "\n".join(
        (
            "0, GPU-aaa, Old GPU, 7.0",
            "1, GPU-bbb, New GPU, 8.9",
            "2, GPU-ccc, Mid GPU, 7.5",
            "malformed",
        )
    )

    devices = parse_nvidia_smi_devices(
        output,
        environ={"CUDA_VISIBLE_DEVICES": "2,GPU-bbb"},
    )

    assert [(item.logical_index, item.physical_id, item.capability) for item in devices] == [
        (0, "2", (7, 5)),
        (1, "1", (8, 9)),
    ]
    assert NvidiaProbe(devices=devices, cuda_version=(12, 9)).selected_device.logical_index == 1


def test_empty_visibility_mask_skips_all_probes():
    def runner(*_args, **_kwargs):
        pytest.fail("CUDA probes must not run when all devices are masked")

    probe = probe_nvidia(runner=runner, environ={"CUDA_VISIBLE_DEVICES": "-1"})

    assert probe.selected_device is None
    assert "hides all" in probe.reason


def test_probe_rejects_rocm_even_when_nvidia_smi_succeeds():
    def runner(command, **_kwargs):
        if "--query-gpu" in command:
            return subprocess.CompletedProcess(command, 0, "0, GPU-a, GPU, 8.9\n", "")
        if command == ("nvidia-smi",):
            return subprocess.CompletedProcess(command, 0, "CUDA Version: 13.0", "")
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps({"hip": "6.2", "cuda_available": False}),
            "",
        )

    probe = probe_nvidia(runner=runner, environ={})

    assert probe.rocm
    assert probe.selected_device is None
    assert "ROCm" in probe.reason


def test_malformed_and_timed_out_probes_return_a_cpu_reason():
    def runner(command, **_kwargs):
        if command == ("nvidia-smi",):
            raise subprocess.TimeoutExpired(command, 5)
        return subprocess.CompletedProcess(command, 0, "not json", "")

    probe = probe_nvidia(runner=runner, environ={})

    assert probe.selected_device is None
    assert "no visible" in probe.reason


def test_macos_setup_is_a_noop_without_state_or_commands(tmp_path):
    environment = FakePaddleEnvironment()
    result = _manager(
        tmp_path,
        environment,
        system="Darwin",
        machine="arm64",
    ).ensure()

    assert result.status == "not-applicable"
    assert result.changed is False
    assert environment.commands == []
    assert not (tmp_path / "state" / "paddle-runtime.json").exists()


def test_unsupported_platform_returns_a_nonusable_error(tmp_path):
    environment = FakePaddleEnvironment()
    with pytest.raises(PaddleSetupError) as raised:
        _manager(tmp_path, environment, system="Linux", machine="aarch64").ensure()

    assert raised.value.result.status == "error"
    assert environment.commands == []


def test_fresh_gpu_install_downloads_to_cache_installs_isolated_target_and_persists_selection(tmp_path):
    environment = FakePaddleEnvironment()
    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    expected_target = tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    assert result.status == "gpu"
    assert result.distribution == "paddlepaddle-gpu"
    assert result.cuda_flavor == "cu130"
    assert result.ocr_device == "gpu:0"
    assert result.runtime_dir == str(expected_target)
    assert result.changed
    assert environment.installed == {}
    assert _distributions_in_dir(expected_target) == {"paddlepaddle-gpu": PADDLE_VERSION}
    assert not any("uninstall" in command for command in environment.commands)
    verbs = [
        "download" if "download" in command else "install" if "install" in command else "other"
        for command in environment.commands
    ]
    assert verbs.index("download") < verbs.index("install")
    loaded = load_paddle_runtime_state(result.state_path)
    assert loaded.status == "gpu"
    assert loaded.runtime_dir == str(expected_target)


def test_existing_cpu_migrates_to_isolated_gpu_without_mutating_venv(tmp_path):
    venv_non_paddle = {"torch": "2.8.0", "nvidia-nccl-cu12": "2.27.3"}
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION, **venv_non_paddle}
    )
    result = _manager(tmp_path, environment, probe=_gpu_probe(cuda=(12, 9))).ensure()

    assert result.status == "gpu"
    assert result.runtime_dir is not None
    assert environment.installed == venv_non_paddle
    download_specs = [command[-1] for command in environment.commands if "download" in command]
    assert download_specs == ["paddlepaddle-gpu==3.3.1"]
    uninstall_cmds = [command for command in environment.commands if "uninstall" in command]
    assert len(uninstall_cmds) == 1
    assert uninstall_cmds[0][-2:] == ("-y", "paddlepaddle")
    uninstall_idx = environment.commands.index(uninstall_cmds[0])
    verify_idx = next(
        idx
        for idx, cmd in enumerate(environment.commands)
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert uninstall_idx < verify_idx


def test_recorded_valid_gpu_is_verified_without_package_changes(tmp_path):
    environment = FakePaddleEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    path = tmp_path / "state" / "paddle-runtime.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "gpu",
                "distribution": "paddlepaddle-gpu",
                "version": "3.3.1",
                "ocr_device": "gpu:0",
                "cuda_flavor": "cu130",
                "reason": "selected NVIDIA Test GPU (compute capability 8.9) with cu130",
                "gpu_failure": None,
                "pending_cpu_install": False,
                "ocr_verified": True,
            }
        )
    )

    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert result.status == "gpu"
    assert not result.changed
    assert not any("pip" in command for command in environment.commands)


def test_conflicting_distributions_yield_clean_isolated_gpu_target(tmp_path):
    venv_non_paddle = {"torch": "2.8.0", "nvidia-nccl-cu12": "2.27.3"}
    environment = FakePaddleEnvironment(
        {
            "paddlepaddle": PADDLE_VERSION,
            "paddlepaddle-gpu": PADDLE_VERSION,
            **venv_non_paddle,
        }
    )

    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert result.status == "gpu"
    assert result.runtime_dir is not None
    assert _distributions_in_dir(Path(result.runtime_dir)) == {
        "paddlepaddle-gpu": PADDLE_VERSION
    }
    assert environment.installed == venv_non_paddle
    uninstall_cmds = [cmd for cmd in environment.commands if "uninstall" in cmd]
    assert len(uninstall_cmds) == 1
    assert uninstall_cmds[0][-3:] == ("-y", "paddlepaddle", "paddlepaddle-gpu")

    # Reusing the existing isolated GPU target dir also clears any newly-introduced venv Paddle.
    environment.commands.clear()
    environment.installed["paddlepaddle"] = PADDLE_VERSION
    reused = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()
    assert reused.status == "gpu"
    assert reused.runtime_dir == result.runtime_dir
    assert environment.installed == venv_non_paddle
    assert any("uninstall" in cmd and "paddlepaddle" in cmd for cmd in environment.commands)
    assert not any("download" in cmd for cmd in environment.commands)


@pytest.mark.parametrize("failure", ["download", "install", "verify"])
def test_gpu_setup_failures_restore_and_verify_cpu(tmp_path, failure):
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        fail_download="paddlepaddle-gpu" if failure == "download" else None,
        fail_install="paddlepaddle-gpu" if failure == "install" else None,
        fail_verify="gpu" if failure == "verify" else None,
    )

    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert result.status == "cpu"
    assert result.gpu_failure
    expected_gpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    )
    assert not expected_gpu_target.exists()
    if failure == "verify":
        expected_cpu_target = (
            tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
        )
        assert environment.installed == {}
        assert result.runtime_dir == str(expected_cpu_target)
        assert _distributions_in_dir(expected_cpu_target) == {"paddlepaddle": PADDLE_VERSION}
    else:
        assert environment.installed == {"paddlepaddle": PADDLE_VERSION}
    assert any(
        len(command) > 3
        and "KEYFRAME_PADDLE_VERIFY" in command[2]
        and command[3] == "cpu"
        for command in environment.commands
    )


def test_no_installable_cpu_runtime_returns_a_persisted_error(tmp_path):
    environment = FakePaddleEnvironment(fail_download="paddlepaddle")

    with pytest.raises(PaddleSetupError) as raised:
        _manager(tmp_path, environment).ensure()

    assert raised.value.result.status == "error"
    assert "no usable Paddle runtime" in raised.value.result.reason
    recorded = load_paddle_runtime_state(tmp_path / "state" / "paddle-runtime.json")
    assert recorded.status == "error"


def test_cpu_verification_failure_returns_a_nonusable_error(tmp_path):
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        fail_verify="cpu",
    )

    with pytest.raises(PaddleSetupError) as raised:
        _manager(tmp_path, environment).ensure()

    assert raised.value.result.status == "error"
    assert "cpu verify failed" in raised.value.result.reason


def test_failure_record_suppresses_probe_until_force(tmp_path):
    environment = FakePaddleEnvironment({"paddlepaddle": PADDLE_VERSION})
    first = _manager(tmp_path, environment, probe=_gpu_probe())
    first_result = first.ensure()
    assert first_result.status == "gpu"

    # Simulate the persisted result of an in-run GPU-to-CPU OCR fallback.
    environment.installed = {"paddlepaddle": PADDLE_VERSION}
    path = first_result.state_path
    payload = json.loads(path.read_text())
    payload.update(
        status="cpu",
        distribution="paddlepaddle",
        ocr_device="cpu",
        cuda_flavor=None,
        gpu_failure="prediction failed",
    )
    path.write_text(json.dumps(payload))
    calls = []
    suppressed = PaddleRuntimeManager(
        state_path=path,
        system="Linux",
        machine="x86_64",
        runner=environment,
        distribution_version=environment.distribution_version,
        gpu_probe=lambda: calls.append("probe") or _gpu_probe(),
        python_executable="python-test",
    ).ensure()

    assert suppressed.status == "cpu"
    assert calls == []

    forced = PaddleRuntimeManager(
        state_path=path,
        system="Linux",
        machine="x86_64",
        runner=environment,
        distribution_version=environment.distribution_version,
        gpu_probe=lambda: calls.append("probe") or _gpu_probe(),
        python_executable="python-test",
    ).ensure(force=True)
    assert forced.status == "gpu"
    assert calls == ["probe"]


def _runtime_selection(tmp_path):
    return PaddleRuntimeSelection(
        schema_version=1,
        status="gpu",
        distribution="paddlepaddle-gpu",
        version="3.3.1",
        ocr_device="gpu:0",
        cuda_flavor="cu130",
        reason="test",
        state_path=tmp_path / "paddle-runtime.json",
    )


class _Engine:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def predict(self, _image):
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_first_gpu_prediction_retries_once_on_explicit_cpu_and_records_failure(tmp_path):
    devices = []

    def constructor(device):
        devices.append(device)
        return (
            _Engine([RuntimeError("gpu kernel")])
            if device == "gpu:0"
            else _Engine([[{"rec_texts": [], "rec_scores": []}]])
        )

    managed = ManagedPaddleOCR(
        "gpu:0",
        _runtime_selection(tmp_path),
        constructor=constructor,
    )

    assert managed.predict(object()) == [{"rec_texts": [], "rec_scores": []}]
    assert managed.device == "cpu"
    assert devices == ["gpu:0", "cpu"]
    recorded = load_paddle_runtime_state(tmp_path / "paddle-runtime.json")
    assert recorded.status == "cpu"
    assert recorded.pending_cpu_install
    assert "first prediction" in recorded.gpu_failure


def test_gpu_initialization_falls_back_to_explicit_cpu(tmp_path):
    devices = []

    def constructor(device):
        devices.append(device)
        if device == "gpu:0":
            raise RuntimeError("gpu init")
        return _Engine([[]])

    managed = ManagedPaddleOCR(
        "gpu:0",
        _runtime_selection(tmp_path),
        constructor=constructor,
    )

    assert managed.device == "cpu"
    assert devices == ["gpu:0", "cpu"]


def test_combined_gpu_and_cpu_prediction_failure_preserves_both_errors(tmp_path):
    def constructor(device):
        return (
            _Engine([RuntimeError("gpu predict")])
            if device == "gpu:0"
            else _Engine([ValueError("cpu predict")])
        )

    managed = ManagedPaddleOCR(
        "gpu:0",
        _runtime_selection(tmp_path),
        constructor=constructor,
    )

    with pytest.raises(PaddleOCRRuntimeError, match="gpu predict.*cpu predict"):
        managed.predict(object())
    assert not (tmp_path / "paddle-runtime.json").exists()


def test_gpu_backed_ocr_claims_cuda_when_torch_frames_are_cpu():
    scheduler = StageScheduler(
        resource_probe=lambda: RuntimeResources(8, 64 * GIB),
    )
    frames = frame_demand("cpu", ocr_device="gpu:0")

    assert frames.owned_accelerators == {"cuda:0"}
    decision = scheduler.decide((frames, diarization_demand("cuda")))
    assert not decision.parallel
    assert "cuda:0" in decision.reason


def test_setup_paddle_json_has_stable_public_schema(monkeypatch, capsys):
    result = PaddleRuntimeSelection(
        schema_version=1,
        status="cpu",
        distribution="paddlepaddle",
        version="3.3.1",
        ocr_device="cpu",
        cuda_flavor=None,
        reason="no GPU",
        changed=True,
    )
    observed = {}

    def fake_ensure(self, force=False, verify_cached=True):
        observed["force"] = force
        observed["verify_cached"] = verify_cached
        return result

    monkeypatch.setattr(
        "keyframe.paddle_runtime.PaddleRuntimeManager.ensure",
        fake_ensure,
    )

    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False)) == 0
    assert observed == {"force": False, "verify_cached": True}
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {
        "schema_version",
        "status",
        "distribution",
        "version",
        "ocr_device",
        "cuda_flavor",
        "changed",
        "reason",
    }
    assert payload["status"] == "cpu"


def test_setup_paddle_returns_nonzero_only_for_nonusable_runtime(monkeypatch, capsys):
    result = PaddleRuntimeSelection(
        schema_version=1,
        status="error",
        distribution=None,
        version=None,
        ocr_device=None,
        cuda_flavor=None,
        reason="offline",
    )

    def fail(self, force=False, verify_cached=True):
        raise PaddleSetupError("offline", result)

    monkeypatch.setattr("keyframe.paddle_runtime.PaddleRuntimeManager.ensure", fail)

    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


class _LiveNvidiaEnvironment(FakePaddleEnvironment):
    def __init__(
        self,
        installed=None,
        *,
        smi_rows="0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 570.124.06\n",
        smi_cuda="12.8",
        torch_cuda="12.8",
        torch_hip=None,
        cuda_available=True,
        capability=(7, 5),
        torch_devices=None,
    ):
        super().__init__(installed)
        self.smi_rows = smi_rows
        self.smi_cuda = smi_cuda
        self.torch_cuda = torch_cuda
        self.torch_hip = torch_hip
        self.cuda_available = cuda_available
        self.capability = capability
        self.torch_devices = torch_devices

    def __call__(self, command, **kwargs):
        command = tuple(command)
        if command[0] == "nvidia-smi":
            self.commands.append(command)
            if len(command) > 1 and command[1].startswith("--query-gpu="):
                return subprocess.CompletedProcess(command, 0, self.smi_rows, "")
            return subprocess.CompletedProcess(command, 0, f"CUDA Version: {self.smi_cuda}\n", "")
        if len(command) > 2 and "torch.cuda.is_available" in command[2]:
            self.commands.append(command)
            devices = (
                list(self.torch_devices)
                if self.torch_devices is not None
                else [
                    {
                        "logical_index": 0,
                        "name": "NVIDIA GeForce RTX 2080 Ti",
                        "capability": list(self.capability),
                    }
                ]
                if self.cuda_available
                else []
            )
            payload = {
                "cuda_available": self.cuda_available,
                "cuda_version": self.torch_cuda,
                "hip": self.torch_hip,
                "devices": devices,
            }
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")
        return super().__call__(command, **kwargs)


def test_cached_gpu_fingerprint_skips_verify_subprocess_on_extraction(tmp_path):
    from keyframe.frame_preflight import FrameRuntimePlatform, preflight_frame_runtime

    env = _LiveNvidiaEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    state_path = tmp_path / "state" / "paddle-runtime.json"
    progress_messages: list[str] = []
    manager = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        progress=progress_messages.append,
        python_executable="python-test",
        environ={},
    )

    first = manager.ensure(force=False, verify_cached=True)
    assert first.status == "gpu"
    assert first.cuda_flavor == "cu126"
    assert first.runtime_fingerprint == {
        "distribution_version": f"paddlepaddle-gpu=={PADDLE_VERSION}",
        "python_executable": "python-test",
        "cuda_visible_devices": "<unset>",
        "gpu_uuid": "GPU-uuid-0",
        "driver_version": "570.124.06",
        "cuda_flavor": "cu126",
    }
    assert any(len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands)
    assert sum(1 for cmd in env.commands if cmd[0] == "nvidia-smi") == 2

    env.commands.clear()
    progress_messages.clear()

    cached = manager.ensure(force=False, verify_cached=False)
    assert cached.status == "gpu"
    assert cached.ocr_device == "gpu:0"
    assert cached.cuda_flavor == "cu126"
    assert not cached.changed
    assert len(env.commands) == 1
    assert env.commands[0][0] == "nvidia-smi"
    assert "--query-gpu=index,uuid,name,compute_cap,driver_version" in env.commands[0]
    assert not any(len(cmd) > 2 and "torch.cuda.is_available" in cmd[2] for cmd in env.commands)
    assert not any(len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands)
    assert progress_messages == [
        "Using verified Paddle GPU runtime on gpu:0 (cu126)."
    ]

    preflight_calls = []

    def fake_paddle_setup(**kwargs):
        preflight_calls.append(kwargs)
        return cached

    preflight_frame_runtime(
        FrameRuntimePlatform("Linux", "x86_64"),
        importer=lambda name: (
            SimpleNamespace(PaddleOCR=lambda **_kw: object())
            if name == "paddleocr"
            else object()
        ),
        paddle_setup=fake_paddle_setup,
    )
    assert preflight_calls[0]["force"] is False
    assert preflight_calls[0]["verify_cached"] is False


@pytest.mark.parametrize(
    ("change_kind", "new_smi_rows", "new_environ", "switch_venv"),
    [
        (
            "driver_upgrade",
            "0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 575.51.02\n",
            {},
            False,
        ),
        (
            "cuda_visible_devices",
            "0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 570.124.06\n",
            {"CUDA_VISIBLE_DEVICES": "0"},
            False,
        ),
        (
            "gpu_uuid_change",
            "0, GPU-uuid-new, NVIDIA GeForce RTX 2080 Ti, 7.5, 570.124.06\n",
            {},
            False,
        ),
        (
            "symlinked_venv",
            "0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 570.124.06\n",
            {},
            True,
        ),
    ],
)
def test_fingerprint_mismatch_triggers_reverification(
    tmp_path, change_kind, new_smi_rows, new_environ, switch_venv
):
    env = _LiveNvidiaEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    state_path = tmp_path / "state" / "paddle-runtime.json"
    if switch_venv:
        base_python = tmp_path / "base" / "python3.12"
        base_python.parent.mkdir(parents=True)
        base_python.write_text("", encoding="utf-8")
        initial_python = tmp_path / "venv1" / "bin" / "python"
        second_python = tmp_path / "venv2" / "bin" / "python"
        initial_python.parent.mkdir(parents=True)
        second_python.parent.mkdir(parents=True)
        initial_python.symlink_to(base_python)
        second_python.symlink_to(base_python)
        initial_executable = str(initial_python)
        second_executable = str(second_python)
    else:
        initial_executable = "python-test"
        second_executable = "python-test"

    initial = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable=initial_executable,
        environ={},
    ).ensure(force=False, verify_cached=True)
    assert initial.status == "gpu"
    assert initial.runtime_fingerprint is not None

    env.commands.clear()
    env.smi_rows = new_smi_rows
    reverified = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable=second_executable,
        environ=new_environ,
    ).ensure(force=False, verify_cached=False)

    assert reverified.status == "gpu", change_kind
    assert any(
        len(cmd) > 2 and "torch.cuda.is_available" in cmd[2] for cmd in env.commands
    ), change_kind
    assert any(
        len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands
    ), change_kind
    assert reverified.runtime_fingerprint != initial.runtime_fingerprint
    if switch_venv:
        assert (
            reverified.runtime_fingerprint["python_executable"]
            != initial.runtime_fingerprint["python_executable"]
        )


def test_probe_nvidia_caps_torch_cuda_by_driver_smi_cuda():
    env = _LiveNvidiaEnvironment(
        smi_rows="0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 550.54.14\n",
        smi_cuda="12.4",
        torch_cuda="12.8",
    )

    probe = probe_nvidia(runner=env, environ={}, python_executable="python-test")

    assert probe.cuda_version == (12, 4)
    assert cuda_flavor_for_version(probe.cuda_version) == "cu118"


def test_probe_nvidia_omits_uuid_and_fails_closed_on_multigpu_order_mismatch(tmp_path):
    env = _LiveNvidiaEnvironment(
        {"paddlepaddle-gpu": PADDLE_VERSION},
        smi_rows=(
            "0, GPU-uuid-0, NVIDIA GeForce RTX 2080 Ti, 7.5, 570.124.06\n"
            "1, GPU-uuid-1, NVIDIA GeForce RTX 4090, 8.9, 570.124.06\n"
        ),
        torch_devices=[
            {
                "logical_index": 0,
                "name": "NVIDIA GeForce RTX 4090",
                "capability": [8, 9],
            },
            {
                "logical_index": 1,
                "name": "NVIDIA GeForce RTX 2080 Ti",
                "capability": [7, 5],
            },
        ],
    )

    probe = probe_nvidia(runner=env, environ={}, python_executable="python-test")

    assert probe.selected_device is not None
    assert probe.selected_device.logical_index == 0
    assert probe.selected_device.name == "NVIDIA GeForce RTX 4090"
    assert probe.selected_device.physical_id == "0"
    assert probe.selected_device.uuid is None

    state_path = tmp_path / "state" / "paddle-runtime.json"
    manager = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable="python-test",
        environ={},
    )
    first = manager.ensure(force=False, verify_cached=True)
    assert first.status == "gpu"
    assert first.runtime_fingerprint is None

    env.commands.clear()
    second = manager.ensure(force=False, verify_cached=False)
    assert second.status == "gpu"
    assert any(len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands)


def test_rocm_never_uses_cached_gpu_fast_path(tmp_path):
    env = _LiveNvidiaEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    state_path = tmp_path / "state" / "paddle-runtime.json"
    initial = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable="python-test",
        environ={},
    ).ensure(force=False, verify_cached=True)
    assert initial.status == "gpu"
    assert initial.runtime_fingerprint is not None

    env.commands.clear()
    env.installed["torch"] = "2.8.0+rocm6.2"
    env.torch_hip = "6.2"
    env.cuda_available = False
    rocm_result = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable="python-test",
        environ={},
    ).ensure(force=False, verify_cached=False)
    assert rocm_result.status == "cpu"
    assert "ROCm" in rocm_result.reason
    assert any(len(cmd) > 2 and "torch.cuda.is_available" in cmd[2] for cmd in env.commands)


def test_missing_pip_bootstraps_via_ensurepip_and_completes_gpu_setup(tmp_path):
    environment = FakePaddleEnvironment(pip_available=False)

    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert result.status == "gpu"
    assert result.runtime_dir is not None
    assert _distributions_in_dir(Path(result.runtime_dir)) == {
        "paddlepaddle-gpu": PADDLE_VERSION
    }
    assert environment.installed == {}
    pip_checks = [cmd for cmd in environment.commands if "pip" in cmd and "--version" in cmd]
    ensurepip_calls = [cmd for cmd in environment.commands if "ensurepip" in cmd]
    assert pip_checks == [
        ("python-test", "-m", "pip", "--version"),
        ("python-test", "-m", "pip", "--version"),
    ]
    assert ensurepip_calls == [("python-test", "-m", "ensurepip", "--default-pip")]
    assert environment.commands.index(ensurepip_calls[0]) < next(
        idx for idx, cmd in enumerate(environment.commands) if "download" in cmd
    )


def test_missing_pip_with_failed_ensurepip_fails_once_without_cpu_fallback(tmp_path):
    environment = FakePaddleEnvironment(pip_available=False, fail_ensurepip=True)

    with pytest.raises(PaddleSetupError) as raised:
        _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    message = str(raised.value)
    assert "pip" in message
    assert "ensurepip" in message
    assert "python-test -m ensurepip --default-pip" in message
    assert raised.value.result is not None
    assert raised.value.result.status == "error"
    assert raised.value.result.gpu_failure is None
    assert environment.commands == [
        ("python-test", "-m", "pip", "--version"),
        ("python-test", "-m", "ensurepip", "--default-pip"),
    ]


def test_already_installed_cpu_and_cached_gpu_skip_pip_check(tmp_path):
    cpu_env = FakePaddleEnvironment({"paddlepaddle": PADDLE_VERSION}, pip_available=False)
    cpu_result = _manager(tmp_path / "cpu", cpu_env).ensure()
    assert cpu_result.status == "cpu"
    assert not any("pip" in cmd or "ensurepip" in cmd for cmd in cpu_env.commands)

    gpu_env = _LiveNvidiaEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    state_path = tmp_path / "gpu" / "state" / "paddle-runtime.json"
    first = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=gpu_env,
        distribution_version=gpu_env.distribution_version,
        python_executable="python-test",
        environ={},
    ).ensure(force=False, verify_cached=True)
    assert first.status == "gpu"

    gpu_env.commands.clear()
    gpu_env.pip_available = False
    cached = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=gpu_env,
        distribution_version=gpu_env.distribution_version,
        python_executable="python-test",
        environ={},
    ).ensure(force=False, verify_cached=False)
    assert cached.status == "gpu"
    assert not any("pip" in cmd or "ensurepip" in cmd for cmd in gpu_env.commands)


def test_download_timeout_defaults_env_cli_override_and_validation(tmp_path, monkeypatch):
    default_env = FakePaddleEnvironment()
    _manager(tmp_path / "default", default_env, probe=_gpu_probe()).ensure()
    timeouts_by_verb = {
        (
            "download"
            if "download" in cmd
            else "install"
            if "install" in cmd
            else "verify"
            if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
            else "other"
        ): kwargs.get("timeout")
        for cmd, kwargs in default_env.calls
    }
    assert timeouts_by_verb["download"] is None
    assert timeouts_by_verb["install"] is None
    assert timeouts_by_verb["verify"] == DEFAULT_VERIFY_TIMEOUT == 300.0

    env_override = FakePaddleEnvironment()
    _manager(
        tmp_path / "env",
        env_override,
        probe=_gpu_probe(),
        environ={"KEYFRAME_PADDLE_TIMEOUT": "1800"},
    ).ensure()
    download_call = next(
        kwargs for cmd, kwargs in env_override.calls if "pip" in cmd and "download" in cmd
    )
    verify_call = next(
        kwargs
        for cmd, kwargs in env_override.calls
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert download_call["timeout"] == 1800.0
    assert verify_call["timeout"] == 1800.0

    small_override = FakePaddleEnvironment()
    _manager(
        tmp_path / "small",
        small_override,
        probe=_gpu_probe(),
        download_timeout=120.0,
    ).ensure()
    small_verify_call = next(
        kwargs
        for cmd, kwargs in small_override.calls
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert small_verify_call["timeout"] == DEFAULT_VERIFY_TIMEOUT

    zero_override = FakePaddleEnvironment()
    _manager(
        tmp_path / "zero",
        zero_override,
        probe=_gpu_probe(),
        environ={"KEYFRAME_PADDLE_TIMEOUT": "1800"},
        download_timeout=0,
    ).ensure()
    zero_download_call = next(
        kwargs for cmd, kwargs in zero_override.calls if "pip" in cmd and "download" in cmd
    )
    assert zero_download_call["timeout"] is None

    with pytest.raises(PaddleSetupError, match="KEYFRAME_PADDLE_TIMEOUT"):
        _manager(
            tmp_path / "bad-env",
            FakePaddleEnvironment(),
            environ={"KEYFRAME_PADDLE_TIMEOUT": "not-a-number"},
        )
    with pytest.raises(PaddleSetupError, match="KEYFRAME_PADDLE_TIMEOUT"):
        _manager(
            tmp_path / "neg-env",
            FakePaddleEnvironment(),
            environ={"KEYFRAME_PADDLE_TIMEOUT": "-5"},
        )

    parsed_cli = cli._build_setup_paddle_parser().parse_args(["--timeout", "900"])
    assert parsed_cli.timeout == 900.0
    parsed_zero = cli._build_setup_paddle_parser().parse_args(["--timeout", "0"])
    assert parsed_zero.timeout == 0.0
    with pytest.raises(SystemExit):
        cli._build_setup_paddle_parser().parse_args(["--timeout", "-1"])

    captured_timeout = {}

    def fake_ensure(self, force=False, verify_cached=True):
        captured_timeout["download_timeout"] = self.download_timeout
        return PaddleRuntimeSelection(
            schema_version=1,
            status="cpu",
            distribution="paddlepaddle",
            version=PADDLE_VERSION,
            ocr_device="cpu",
            cuda_flavor=None,
            reason="ok",
        )

    monkeypatch.setenv("KEYFRAME_PADDLE_TIMEOUT", "1800")
    monkeypatch.setattr("keyframe.paddle_runtime.PaddleRuntimeManager.ensure", fake_ensure)
    assert cli.cmd_setup_paddle(parsed_cli) == 0
    assert captured_timeout["download_timeout"] == 900.0
    assert cli.cmd_setup_paddle(parsed_zero) == 0
    assert captured_timeout["download_timeout"] is None
    ensure_paddle_runtime(download_timeout=42.0)
    assert captured_timeout["download_timeout"] == 42.0


def test_gpu_download_timeout_reports_timeout_and_overrides(tmp_path):
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        timeout_download="paddlepaddle-gpu",
    )
    progress_messages: list[str] = []

    result = _manager(
        tmp_path,
        environment,
        probe=_gpu_probe(),
        download_timeout=120.0,
        progress=progress_messages.append,
    ).ensure()

    assert result.status == "cpu"
    for text in (result.reason, result.gpu_failure or "", "\n".join(progress_messages)):
        assert "timed out" in text.lower()
        assert "KEYFRAME_PADDLE_TIMEOUT" in text
        assert "keyframe setup-paddle --timeout" in text
        assert "--force" in text

    verify_timeout_env = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        timeout_verify="gpu",
    )
    verify_result = _manager(
        tmp_path / "verify-timeout",
        verify_timeout_env,
        probe=_gpu_probe(),
    ).ensure()
    assert verify_result.status == "cpu"
    assert verify_result.gpu_failure is not None
    assert "KEYFRAME_PADDLE_VERIFY" not in verify_result.gpu_failure
    assert "KEYFRAME_PADDLE_VERIFY" not in verify_result.reason
    for text in (verify_result.reason, verify_result.gpu_failure):
        assert "timed out" in text.lower()
        assert "KEYFRAME_PADDLE_TIMEOUT" in text
        assert "keyframe setup-paddle --timeout" in text
        assert "--force" in text


def test_download_progress_streams_to_stderr_without_polluting_setup_paddle_json(
    tmp_path, monkeypatch, capfd
):
    environment = FakePaddleEnvironment()

    def streaming_runner(command, **kwargs):
        command = tuple(command)
        if "pip" in command and "download" in command:
            assert kwargs.get("capture_output") is not True
            assert kwargs.get("stdout") is sys.stderr
            destination = Path(command[command.index("--dest") + 1])
            spec = command[-1]
            distribution = spec.split("==", 1)[0]
            wheel_name = distribution.replace("-", "_") + "-3.3.1-py3-none-any.whl"
            script = (
                "import pathlib, sys; "
                f"print('Downloading {wheel_name} (1.2 GB) 100%'); "
                f"pathlib.Path({str(destination / wheel_name)!r}).write_bytes(b'wheel')"
            )
            return _default_runner(
                (sys.executable, "-c", script),
                check=kwargs.get("check", False),
                stdout=kwargs.get("stdout"),
                stderr=kwargs.get("stderr"),
                text=kwargs.get("text", True),
                timeout=kwargs.get("timeout"),
            )
        return environment(command, **kwargs)

    real_init = PaddleRuntimeManager.__init__

    def patched_init(self, **kwargs):
        kwargs.update(
            state_path=tmp_path / "state" / "paddle-runtime.json",
            system="Linux",
            machine="x86_64",
            runner=streaming_runner,
            distribution_version=environment.distribution_version,
            gpu_probe=_gpu_probe,
            python_executable="python-test",
            environ={},
        )
        real_init(self, **kwargs)

    monkeypatch.setattr(PaddleRuntimeManager, "__init__", patched_init)

    exit_code = cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False, timeout=None))
    captured = capfd.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["status"] == "gpu"
    assert "Downloading paddlepaddle_gpu" not in captured.out
    assert "Downloading paddlepaddle_gpu-3.3.1-py3-none-any.whl (1.2 GB) 100%" in captured.err


def test_isolated_target_install_caches_reuses_and_recovers_corrupt_wheel_without_mutating_venv(
    tmp_path,
):
    import shutil

    xdg_env = {
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
        "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
    }
    assert wheel_cache_dir("cu130", xdg_env) == tmp_path / "xdg-cache" / "keyframe" / "paddle" / "cu130"
    assert paddle_data_dir(xdg_env) == tmp_path / "xdg-data" / "keyframe" / "paddle"
    expected_target = (
        paddle_data_dir(xdg_env) / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    )

    venv_packages = {"torch": "2.8.0", "nvidia-nccl-cu12": "2.27.3"}
    environment = FakePaddleEnvironment(venv_packages)
    manager = _manager(tmp_path, environment, probe=_gpu_probe(), environ=xdg_env)

    first = manager.ensure()
    assert first.status == "gpu"
    assert first.runtime_dir == str(expected_target)
    assert environment.installed == venv_packages
    assert not any("uninstall" in cmd for cmd in environment.commands)
    download_cmd = next(cmd for cmd in environment.commands if "pip" in cmd and "download" in cmd)
    assert Path(download_cmd[download_cmd.index("--dest") + 1]) == wheel_cache_dir("cu130", xdg_env)
    install_cmd = next(cmd for cmd in environment.commands if "pip" in cmd and "install" in cmd)
    assert "--target" in install_cmd
    assert "--only-binary=:all:" in install_cmd
    assert install_cmd[-1] == f"paddlepaddle-gpu=={PADDLE_VERSION}"
    assert Path(install_cmd[install_cmd.index("--find-links") + 1]) == wheel_cache_dir("cu130", xdg_env)
    assert set(first.to_dict()) == {
        "schema_version",
        "status",
        "distribution",
        "version",
        "ocr_device",
        "cuda_flavor",
        "changed",
        "reason",
    }
    assert first.stored_dict()["runtime_dir"] == str(expected_target)

    # Remove installed target dir while preserving cached wheel -> must reuse cache without download.
    shutil.rmtree(expected_target)
    environment.commands.clear()
    second = manager.ensure()
    assert second.status == "gpu"
    assert second.runtime_dir == str(expected_target)
    assert not any("pip" in cmd and "download" in cmd for cmd in environment.commands)
    assert any("pip" in cmd and "install" in cmd and "--target" in cmd for cmd in environment.commands)
    assert environment.installed == venv_packages

    # Corrupt cached wheel install -> clears cache, re-downloads cleanly, and succeeds.
    shutil.rmtree(expected_target)
    environment.commands.clear()
    environment.fail_install_once = "paddlepaddle-gpu"
    recovered = manager.ensure()
    assert recovered.status == "gpu"
    assert recovered.runtime_dir == str(expected_target)
    assert sum(1 for cmd in environment.commands if "pip" in cmd and "download" in cmd) == 1
    assert sum(1 for cmd in environment.commands if "pip" in cmd and "install" in cmd) == 2
    assert environment.installed == venv_packages


def test_activate_paddle_runtime_appends_after_site_packages_and_switches_flavors(
    tmp_path,
    monkeypatch,
):
    from keyframe.frame_preflight import FrameRuntimePlatform, preflight_frame_runtime

    data_root = tmp_path / "data" / "keyframe" / "paddle"
    gpu_dir = data_root / "cpython-312" / f"{PADDLE_VERSION}-cu126"
    cpu_dir = data_root / "cpython-312" / f"{PADDLE_VERSION}-cpu"
    gpu_dir.mkdir(parents=True)
    cpu_dir.mkdir(parents=True)

    site_packages = "/venv/lib/python3.12/site-packages"
    fake_path = ["/app", site_packages]

    activate_paddle_runtime(gpu_dir, sys_path=fake_path, data_dir=data_root)
    assert fake_path == ["/app", site_packages, str(gpu_dir.resolve())]
    assert fake_path.index(str(gpu_dir.resolve())) > fake_path.index(site_packages)

    # Idempotent activation does not duplicate or move before site-packages.
    activate_paddle_runtime(gpu_dir, sys_path=fake_path, data_dir=data_root)
    assert fake_path == ["/app", site_packages, str(gpu_dir.resolve())]

    # Switching flavor removes stale GPU dir and appends CPU dir after site-packages.
    activate_paddle_runtime(cpu_dir, sys_path=fake_path, data_dir=data_root)
    assert fake_path == ["/app", site_packages, str(cpu_dir.resolve())]

    # Deactivating clears managed runtime dirs without touching site-packages.
    activate_paddle_runtime(None, sys_path=fake_path, data_dir=data_root)
    assert fake_path == ["/app", site_packages]

    # preflight_frame_runtime activates runtime_dir and sets Paddle env vars before importing paddleocr.
    monkeypatch.delenv("FLAGS_use_mkldnn", raising=False)
    monkeypatch.delenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", raising=False)
    seen_in_sys_path = []
    seen_env = {}

    def fake_importer(name):
        if name == "paddleocr":
            seen_in_sys_path.append(str(gpu_dir.resolve()) in sys.path)
            seen_env["flags_use_mkldnn"] = os.environ.get("FLAGS_use_mkldnn")
            seen_env["disable_source_check"] = os.environ.get(
                "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"
            )
            return SimpleNamespace(PaddleOCR=lambda **_kw: object())
        return object()

    preflight_frame_runtime(
        FrameRuntimePlatform("Linux", "x86_64"),
        importer=fake_importer,
        paddle_setup=lambda **_kw: SimpleNamespace(
            ocr_device="gpu:0",
            runtime_dir=str(gpu_dir),
        ),
    )
    assert seen_in_sys_path == [True]
    assert seen_env == {
        "flags_use_mkldnn": "0",
        "disable_source_check": "True",
    }
    assert sys.path[-1] == str(gpu_dir.resolve())


def _fake_paddle_module(*, cuda: bool = False, prologue: str = "") -> str:
    return (
        f"{prologue}"
        "class _Val:\n"
        "    def numpy(self):\n"
        "        return self\n"
        "    def sum(self):\n"
        "        return 4\n"
        "class _Cuda:\n"
        "    @staticmethod\n"
        "    def device_count():\n"
        "        return 1\n"
        "    @staticmethod\n"
        "    def synchronize():\n"
        "        pass\n"
        "class _Device:\n"
        "    cuda = _Cuda()\n"
        "device = _Device()\n"
        "def is_compiled_with_cuda():\n"
        f"    return {cuda!r}\n"
        "def set_device(dev):\n"
        "    pass\n"
        "def ones(shape, dtype='float32'):\n"
        "    return _Val()\n"
    )


def _verify_subprocess_env(site_dir: Path) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(repo_root)])
    return env


def test_verify_script_appends_runtime_dir_and_imports_torch_before_paddle(tmp_path):
    site_dir = tmp_path / "site"
    runtime_dir = tmp_path / "runtime"
    site_dir.mkdir()
    runtime_dir.mkdir()
    order_log = tmp_path / "import-order.txt"

    (site_dir / "torch.py").write_text(
        "__version__ = '2.8.0-site'\n"
        f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('torch:site\\n')\n",
        encoding="utf-8",
    )
    # Shadowing torch in runtime_dir must NEVER win because runtime_dir is appended after site_dir.
    (runtime_dir / "torch.py").write_text(
        "raise AssertionError('runtime_dir torch shadowed site-packages torch')\n",
        encoding="utf-8",
    )
    (runtime_dir / "paddle.py").write_text(
        _fake_paddle_module(
            cuda=False,
            prologue=(
                "import sys\n"
                f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
                "    f.write('paddle:runtime\\n')\n"
                f"assert sys.path[-1] == {str(runtime_dir)!r}\n"
            ),
        ),
        encoding="utf-8",
    )
    (site_dir / "paddleocr.py").write_text(
        f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('paddleocr:site\\n')\n"
        "class PaddleOCR:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = kwargs\n"
        "    def predict(self, image):\n"
        "        return [{'rec_texts': [], 'rec_scores': []}]\n",
        encoding="utf-8",
    )

    env = _verify_subprocess_env(site_dir)
    ok = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert order_log.read_text(encoding="utf-8").splitlines() == [
        "torch:site",
        "paddle:runtime",
        "paddleocr:site",
    ]
    payload = json.loads(ok.stdout)
    assert payload["torch_version"] == "2.8.0-site"
    assert payload["ocr_verified"] is True

    # A broken torch shared library fails verification immediately.
    broken_site = tmp_path / "broken-site"
    broken_site.mkdir()
    (broken_site / "torch.py").write_text(
        "raise ImportError('libtorch_cuda.so: undefined symbol: ncclCommWindowRegister')\n",
        encoding="utf-8",
    )
    failed = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=_verify_subprocess_env(broken_site),
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    assert "ncclCommWindowRegister" in failed.stderr


def test_gpu_verify_failure_removes_failed_gpu_target_dir_before_cpu_fallback(tmp_path):
    environment = FakePaddleEnvironment(fail_verify="gpu")
    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    abi = python_abi_tag()
    gpu_target = tmp_path / "data" / "keyframe" / "paddle" / abi / f"{PADDLE_VERSION}-cu130"
    cpu_target = tmp_path / "data" / "keyframe" / "paddle" / abi / f"{PADDLE_VERSION}-cpu"

    assert result.status == "cpu"
    assert result.gpu_failure
    assert not gpu_target.exists()
    assert str(gpu_target.resolve()) not in sys.path
    assert cpu_target.is_dir()
    assert result.runtime_dir == str(cpu_target)
    assert sys.path[-1] == str(cpu_target.resolve())


def test_reinstall_warns_when_missing_and_reattaches_isolated_dir_without_redownload(
    tmp_path,
):
    # 1. Legacy venv state after pipx reinstall -> warns clearly and recovers into isolated dir.
    legacy_root = tmp_path / "legacy"
    legacy_state = legacy_root / "state" / "paddle-runtime.json"
    legacy_state.parent.mkdir(parents=True)
    legacy_state.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "gpu",
                "distribution": "paddlepaddle-gpu",
                "version": PADDLE_VERSION,
                "ocr_device": "gpu:0",
                "cuda_flavor": "cu130",
                "reason": "previous venv install",
                "gpu_failure": None,
                "pending_cpu_install": False,
            }
        ),
        encoding="utf-8",
    )
    legacy_env = FakePaddleEnvironment()
    legacy_messages: list[str] = []
    recovered = _manager(
        legacy_root,
        legacy_env,
        probe=_gpu_probe(),
        progress=legacy_messages.append,
    ).ensure()
    assert recovered.status == "gpu"
    assert any(
        "Paddle runtime missing after reinstall; run `keyframe setup-paddle`" in msg
        for msg in legacy_messages
    )

    # 2. Reinstall with isolated target dir surviving -> re-attaches without warning or download.
    reinstall_root = tmp_path / "survives"
    reinstall_env = _LiveNvidiaEnvironment()
    xdg_env = {
        "XDG_CACHE_HOME": str(reinstall_root / "cache"),
        "XDG_DATA_HOME": str(reinstall_root / "data"),
    }
    state_path = reinstall_root / "state" / "paddle-runtime.json"
    first = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=reinstall_env,
        distribution_version=reinstall_env.distribution_version,
        python_executable=str(reinstall_root / "venv1" / "bin" / "python"),
        environ=xdg_env,
    ).ensure(force=False, verify_cached=True)
    assert first.status == "gpu"
    assert first.runtime_dir is not None

    reinstall_env.commands.clear()
    reinstall_messages: list[str] = []
    reattached = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=reinstall_env,
        distribution_version=reinstall_env.distribution_version,
        progress=reinstall_messages.append,
        python_executable=str(reinstall_root / "venv2" / "bin" / "python"),
        environ=xdg_env,
    ).ensure(force=False, verify_cached=False)
    assert reattached.status == "gpu"
    assert reattached.runtime_dir == first.runtime_dir
    assert not any("missing after reinstall" in msg for msg in reinstall_messages)
    assert not any("pip" in cmd for cmd in reinstall_env.commands)
    assert sys.path[-1] == str(Path(first.runtime_dir).resolve())

    # 3. Python ABI upgrade does not reuse old ABI target dir; warns and installs new ABI dir.
    reinstall_env.commands.clear()
    abi_messages: list[str] = []
    upgraded_abi = "cpython-399"
    assert upgraded_abi != python_abi_tag()
    upgraded = PaddleRuntimeManager(
        state_path=state_path,
        python_abi=upgraded_abi,
        system="Linux",
        machine="x86_64",
        runner=reinstall_env,
        distribution_version=reinstall_env.distribution_version,
        progress=abi_messages.append,
        python_executable=str(reinstall_root / "venv399" / "bin" / "python"),
        environ=xdg_env,
    ).ensure(force=False, verify_cached=False)
    assert upgraded.status == "gpu"
    assert upgraded_abi in (upgraded.runtime_dir or "")
    assert upgraded.runtime_dir != first.runtime_dir
    assert any(
        "Paddle runtime missing after reinstall; run `keyframe setup-paddle`" in msg
        for msg in abi_messages
    )


def test_verify_script_rejects_shadowed_paddle_and_cuda_in_cpu_mode(tmp_path):
    site_dir = tmp_path / "site"
    runtime_dir = tmp_path / "runtime"
    site_dir.mkdir()
    runtime_dir.mkdir()
    (site_dir / "torch.py").write_text("__version__ = '2.8.0-site'\n", encoding="utf-8")

    (runtime_dir / "paddle.py").write_text(_fake_paddle_module(cuda=False), encoding="utf-8")
    (site_dir / "paddle.py").write_text(_fake_paddle_module(cuda=False), encoding="utf-8")

    env = _verify_subprocess_env(site_dir)
    shadowed = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert shadowed.returncode != 0
    assert str((site_dir / "paddle.py").resolve()) in shadowed.stderr
    assert str(runtime_dir.resolve()) in shadowed.stderr

    # Remove the shadowing site-packages paddle and put a CUDA paddle in runtime_dir -> rejected in cpu mode.
    (site_dir / "paddle.py").unlink()
    (runtime_dir / "paddle.py").write_text(_fake_paddle_module(cuda=True), encoding="utf-8")
    cuda_in_cpu = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cuda_in_cpu.returncode != 0
    assert "compiled with CUDA" in cuda_in_cpu.stderr


def test_corrupted_isolated_cpu_target_dir_is_repaired_on_force(tmp_path):
    cpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
    )
    _write_fake_dist_info(cpu_target, "paddlepaddle", PADDLE_VERSION)
    corrupt_marker = cpu_target / "corrupt.marker"
    corrupt_marker.write_text("broken", encoding="utf-8")

    def fail_while_corrupt(status, runtime_dir):
        if status == "cpu" and runtime_dir and (Path(runtime_dir) / "corrupt.marker").exists():
            return "corrupted CPU target"
        return None

    environment = FakePaddleEnvironment(fail_verify=fail_while_corrupt)
    result = _manager(tmp_path, environment).ensure(force=True)

    assert result.status == "cpu"
    assert result.changed is True
    assert result.runtime_dir == str(cpu_target)
    assert not corrupt_marker.exists()
    assert _distributions_in_dir(cpu_target) == {"paddlepaddle": PADDLE_VERSION}
    verify_calls = [
        cmd for cmd in environment.commands if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    ]
    install_calls = [cmd for cmd in environment.commands if "pip" in cmd and "install" in cmd]
    assert len(verify_calls) == 2
    assert len(install_calls) == 1


def test_verify_script_runs_ocr_inference_with_cpu_mkldnn_disabled_and_fails_on_predict_error(
    tmp_path,
):
    site_dir = tmp_path / "site"
    runtime_dir = tmp_path / "runtime"
    site_dir.mkdir()
    runtime_dir.mkdir()
    ocr_log = tmp_path / "ocr-call.json"

    (site_dir / "torch.py").write_text("__version__ = '2.8.0-site'\n", encoding="utf-8")
    (site_dir / "paddleocr.py").write_text(
        "import json, os\n"
        "class PaddleOCR:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = dict(kwargs)\n"
        "    def predict(self, image):\n"
        "        if os.environ.get('FAIL_OCR_PREDICT') == '1':\n"
        "            raise NotImplementedError(\n"
        "                '(Unimplemented) ConvertPirAttribute2RuntimeAttribute not support '\n"
        "                '[pir::ArrayAttribute<pir::DoubleAttribute>] '\n"
        "                '(at .../onednn/onednn_instruction.cc:116)'\n"
        "            )\n"
        "        dark_px = int((image.mean(axis=2) < 128).sum())\n"
        "        light_px = int((image.mean(axis=2) > 200).sum())\n"
        "        payload = {\n"
        "            'kwargs': self.kwargs,\n"
        "            'flags_use_mkldnn': os.environ.get('FLAGS_use_mkldnn'),\n"
        "            'disable_source_check': os.environ.get('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'),\n"
        "            'image_shape': list(image.shape),\n"
        "            'image_dtype': str(image.dtype),\n"
        "            'dark_px': dark_px,\n"
        "            'light_px': light_px,\n"
        "        }\n"
        f"        with open({str(ocr_log)!r}, 'w', encoding='utf-8') as f:\n"
        "            json.dump(payload, f)\n"
        "        return [{'rec_texts': [], 'rec_scores': []}]\n",
        encoding="utf-8",
    )

    base_env = _verify_subprocess_env(site_dir)
    base_env.pop("FLAGS_use_mkldnn", None)
    base_env.pop("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", None)

    # 1. CPU mode sets FLAGS_use_mkldnn=0 and runs text-bearing RGB smoke inference.
    (runtime_dir / "paddle.py").write_text(_fake_paddle_module(cuda=False), encoding="utf-8")
    cpu_ok = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_ok.returncode == 0, cpu_ok.stderr
    assert json.loads(cpu_ok.stdout)["ocr_verified"] is True
    cpu_record = json.loads(ocr_log.read_text(encoding="utf-8"))
    assert cpu_record["flags_use_mkldnn"] == "0"
    assert cpu_record["disable_source_check"] == "True"
    assert cpu_record["kwargs"]["device"] == "cpu"
    assert cpu_record["kwargs"]["enable_mkldnn"] is False
    assert cpu_record["image_shape"] == [96, 320, 3]
    assert cpu_record["image_dtype"] == "uint8"
    assert cpu_record["dark_px"] > 100
    assert cpu_record["light_px"] > cpu_record["dark_px"]

    # 2. GPU mode omits enable_mkldnn and still runs smoke inference.
    (runtime_dir / "paddle.py").write_text(_fake_paddle_module(cuda=True), encoding="utf-8")
    gpu_ok = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "gpu", "gpu:0", str(runtime_dir)),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert gpu_ok.returncode == 0, gpu_ok.stderr
    assert json.loads(gpu_ok.stdout)["ocr_verified"] is True
    gpu_record = json.loads(ocr_log.read_text(encoding="utf-8"))
    assert gpu_record["kwargs"]["device"] == "gpu:0"
    assert "enable_mkldnn" not in gpu_record["kwargs"]

    # 3. OCR predict failure fails verification with the underlying error.
    (runtime_dir / "paddle.py").write_text(_fake_paddle_module(cuda=False), encoding="utf-8")
    failing_env = dict(base_env)
    failing_env["FAIL_OCR_PREDICT"] = "1"
    cpu_fail = subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, "cpu", "cpu", str(runtime_dir)),
        env=failing_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cpu_fail.returncode != 0
    assert "onednn_instruction.cc" in cpu_fail.stderr


def test_legacy_unverified_gpu_state_triggers_reverification_once(tmp_path):
    env = _LiveNvidiaEnvironment({"paddlepaddle-gpu": PADDLE_VERSION})
    state_path = tmp_path / "state" / "paddle-runtime.json"
    manager = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable="python-test",
        environ={},
    )
    first = manager.ensure(force=False, verify_cached=True)
    assert first.ocr_verified is True
    assert set(first.to_dict()) == {
        "schema_version",
        "status",
        "distribution",
        "version",
        "ocr_device",
        "cuda_flavor",
        "changed",
        "reason",
    }

    # Simulate a pre-U3 tensor-only state file missing ocr_verified.
    stored = json.loads(state_path.read_text(encoding="utf-8"))
    stored.pop("ocr_verified", None)
    state_path.write_text(json.dumps(stored), encoding="utf-8")

    env.commands.clear()
    reverified = manager.ensure(force=False, verify_cached=False)
    assert reverified.status == "gpu"
    assert reverified.ocr_verified is True
    assert any(len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands)

    # Once ocr_verified=True is persisted, cached fast path skips _verify again.
    env.commands.clear()
    cached = manager.ensure(force=False, verify_cached=False)
    assert cached.status == "gpu"
    assert not any(len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2] for cmd in env.commands)
