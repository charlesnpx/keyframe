from __future__ import annotations

import importlib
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
    DEFAULT_UV_HTTP_RETRIES,
    DEFAULT_UV_HTTP_TIMEOUT_SECONDS,
    DEFAULT_VERIFY_TIMEOUT,
    PADDLE_INDEXES,
    PADDLE_VERSION,
    _VERIFY_SCRIPT,
    NvidiaDevice,
    NvidiaProbe,
    PaddleRuntimeManager,
    PaddleRuntimeSelection,
    PaddleSetupError,
    _PaddleCommandTimeoutError,
    _default_runner,
    _distributions_in_dir,
    activate_paddle_runtime,
    create_paddle_ocr,
    cuda_flavor_for_version,
    load_paddle_runtime_state,
    paddle_data_dir,
    parse_nvidia_smi_devices,
    probe_nvidia,
    python_abi_tag,
    record_gpu_runtime_failure,
    state_file_path,
    uv_cache_dir,
)
from keyframe.stage_scheduler import GIB, RuntimeResources, StageScheduler, diarization_demand, frame_demand


@pytest.fixture(autouse=True)
def _isolate_paddle_home_and_sys_path(tmp_path, monkeypatch):
    original_sys_path = list(sys.path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setitem(sys.modules, "uv", None)
    yield
    sys.path[:] = original_sys_path


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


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
        fail_install=None,
        fail_offline=None,
        fail_uninstall=False,
        fail_verify=None,
        uv_available=True,
        timeout_install=None,
        http_timeout_install=None,
        timeout_verify=None,
    ):
        self.installed = dict(installed or {})
        self.fail_install = fail_install
        self.fail_offline = fail_offline
        self.fail_uninstall = fail_uninstall
        self.fail_verify = fail_verify
        self.uv_available = uv_available
        self.timeout_install = timeout_install
        self.http_timeout_install = http_timeout_install
        self.timeout_verify = timeout_verify
        self.commands = []
        self.calls = []

    def distribution_version(self, name):
        return self.installed.get(name)

    def __call__(self, command, **kwargs):
        command = tuple(command)
        self.commands.append(command)
        self.calls.append((command, dict(kwargs)))
        if len(command) == 2 and command[1] == "--version":
            if not self.uv_available:
                return subprocess.CompletedProcess(
                    command, 1, "", "uv binary failed to execute"
                )
            return subprocess.CompletedProcess(command, 0, "uv 0.13.15", "")
        if len(command) >= 3 and command[1:3] == ("pip", "uninstall"):
            if self.fail_uninstall:
                return subprocess.CompletedProcess(
                    command, 1, "", "uv pip uninstall failed"
                )
            idx = command.index("--python")
            for dist in command[idx + 2 :]:
                self.installed.pop(dist, None)
            return subprocess.CompletedProcess(command, 0, "", "Uninstalled")
        if len(command) >= 3 and command[1:3] == ("pip", "install"):
            spec = command[-1]
            distribution = spec.split("==", 1)[0]
            offline = "--offline" in command
            cache_dir = Path(command[command.index("--cache-dir") + 1])
            target_dir = Path(command[command.index("--target") + 1])
            cache_marker = cache_dir / f"{distribution}-{PADDLE_VERSION}.cached"
            if distribution == self.timeout_install:
                timeout = kwargs.get("timeout")
                raise subprocess.TimeoutExpired(
                    command, 600.0 if timeout is None else timeout
                )
            if distribution == self.http_timeout_install and not offline:
                return subprocess.CompletedProcess(
                    command,
                    1,
                    "",
                    "error: Failed to download wheel\n  Caused by: operation timed out",
                )
            if offline:
                if (
                    (cache_dir / "corrupt.marker").exists()
                    or self.fail_offline in (True, distribution)
                    or not cache_marker.exists()
                ):
                    return subprocess.CompletedProcess(
                        command, 1, "", "offline cache miss"
                    )
                _write_fake_dist_info(target_dir, distribution, PADDLE_VERSION)
                return subprocess.CompletedProcess(command, 0, "", "installed offline")
            if (cache_dir / "corrupt.marker").exists():
                return subprocess.CompletedProcess(
                    command, 1, "", "corrupt uv cache"
                )
            if (
                distribution == self.fail_install
                or (
                    isinstance(self.fail_install, (set, frozenset, tuple, list))
                    and distribution in self.fail_install
                )
            ):
                return subprocess.CompletedProcess(command, 1, "", "install failed")
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_marker.write_text("cached", encoding="utf-8")
            _write_fake_dist_info(target_dir, distribution, PADDLE_VERSION)
            return subprocess.CompletedProcess(command, 0, "", "installed")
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
                if isinstance(error, tuple):
                    return subprocess.CompletedProcess(command, int(error[0]), "", str(error[1]))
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
    python_executable="python-test",
):
    merged_env = {
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
    }
    if environ is None and python_executable == "python-test":
        merged_env["PATH"] = str(_make_executable(tmp_path / "uv-bin" / "uv").parent)
    elif environ is not None:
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
        python_executable=python_executable,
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
    expected_cache = tmp_path / "cache" / "keyframe" / "uv" / "cu130"
    assert result.status == "gpu"
    assert result.distribution == "paddlepaddle-gpu"
    assert result.cuda_flavor == "cu130"
    assert result.ocr_device == "gpu:0"
    assert result.runtime_dir == str(expected_target)
    assert result.changed
    assert environment.installed == {}
    assert _distributions_in_dir(expected_target) == {"paddlepaddle-gpu": PADDLE_VERSION}
    assert not any("uninstall" in command for command in environment.commands)
    expected_uv = str(tmp_path / "uv-bin" / "uv")
    assert environment.commands[0] == (expected_uv, "--version")
    install_cmds = [cmd for cmd in environment.commands if cmd[1:3] == ("pip", "install")]
    assert len(install_cmds) == 1
    install_cmd = install_cmds[0]
    assert "--offline" not in install_cmd
    assert install_cmd[:5] == (expected_uv, "pip", "install", "--no-config", "--no-python-downloads")
    assert install_cmd[install_cmd.index("--python") + 1] == "python-test"
    assert Path(install_cmd[install_cmd.index("--cache-dir") + 1]) == expected_cache
    assert install_cmd[install_cmd.index("--default-index") + 1] == PADDLE_INDEXES["cu130"]
    assert install_cmd[install_cmd.index("--only-binary") + 1] == ":all:"
    assert install_cmd[-1] == f"paddlepaddle-gpu=={PADDLE_VERSION}"
    verify_cmd = next(
        cmd for cmd in environment.commands if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert Path(verify_cmd[5]).parent == expected_target.parent
    assert Path(verify_cmd[5]) != expected_target
    assert list(expected_target.parent.glob("*-staging-*")) == []
    loaded = load_paddle_runtime_state(result.state_path)
    assert loaded.status == "gpu"
    assert loaded.runtime_dir == str(expected_target)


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
    assert not any(Path(cmd[0]).name == "uv" for cmd in environment.commands)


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
    expected_uv = str(tmp_path / "uv-bin" / "uv")
    assert uninstall_cmds == [
        (
            expected_uv,
            "pip",
            "uninstall",
            "--no-config",
            "--python",
            "python-test",
            "paddlepaddle",
            "paddlepaddle-gpu",
        )
    ]
    uninstall_idx = environment.commands.index(uninstall_cmds[0])
    verify_idx = next(
        idx
        for idx, cmd in enumerate(environment.commands)
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert uninstall_idx < verify_idx

    # Reusing the existing isolated GPU target dir also clears any newly-introduced venv Paddle.
    environment.commands.clear()
    environment.installed["paddlepaddle"] = PADDLE_VERSION
    reused = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()
    assert reused.status == "gpu"
    assert reused.runtime_dir == result.runtime_dir
    assert environment.installed == venv_non_paddle
    assert any(
        cmd[1:3] == ("pip", "uninstall") and "paddlepaddle" in cmd
        for cmd in environment.commands
    )
    assert not any(cmd[1:3] == ("pip", "install") for cmd in environment.commands)


@pytest.mark.parametrize("failure", ["install", "verify"])
def test_gpu_setup_failures_restore_and_verify_cpu(tmp_path, failure):
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        fail_install="paddlepaddle-gpu" if failure == "install" else None,
        fail_verify=(
            (lambda status, _dir: "cudaErrorLaunchTimeout: the launch timed out" if status == "gpu" else None)
            if failure == "verify"
            else None
        ),
    )

    result = _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert result.status == "cpu"
    assert result.gpu_failure
    expected_gpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    )
    assert not expected_gpu_target.exists()
    if failure == "verify":
        assert "UV_HTTP_TIMEOUT" not in result.gpu_failure
        expected_cpu_target = (
            tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
        )
        assert environment.installed == {}
        assert result.runtime_dir == str(expected_cpu_target)
        assert _distributions_in_dir(expected_cpu_target) == {"paddlepaddle": PADDLE_VERSION}
        assert str(expected_gpu_target.resolve()) not in sys.path
        assert sys.path[-1] == str(expected_cpu_target.resolve())
    else:
        assert environment.installed == {"paddlepaddle": PADDLE_VERSION}
    assert any(
        len(command) > 3
        and "KEYFRAME_PADDLE_VERIFY" in command[2]
        and command[3] == "cpu"
        for command in environment.commands
    )


def test_no_installable_cpu_runtime_returns_a_persisted_error(tmp_path):
    environment = FakePaddleEnvironment(fail_install="paddlepaddle")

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
    uv_env = {"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)}
    suppressed = PaddleRuntimeManager(
        state_path=path,
        system="Linux",
        machine="x86_64",
        runner=environment,
        distribution_version=environment.distribution_version,
        gpu_probe=lambda: calls.append("probe") or _gpu_probe(),
        python_executable="python-test",
        environ=uv_env,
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
        environ=uv_env,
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
        runtime_dir=str(tmp_path / "runtime"),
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
    assert recorded.runtime_dir == str(tmp_path / "runtime")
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
        self.progress("Downloading paddlepaddle (progress)")
        return result

    monkeypatch.setattr(
        "keyframe.paddle_runtime.PaddleRuntimeManager.ensure",
        fake_ensure,
    )

    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False)) == 0
    assert observed == {"force": False, "verify_cached": True}
    captured = capsys.readouterr()
    assert "Downloading paddlepaddle (progress)" in captured.err
    payload = json.loads(captured.out)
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
        environ={"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)},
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
    env.uv_available = False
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

    uv_env = {"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)}
    initial = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable=initial_executable,
        environ=uv_env,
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
        environ={**uv_env, **new_environ},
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
        environ={"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)},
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
    uv_env = {"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)}
    initial = PaddleRuntimeManager(
        state_path=state_path,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        python_executable="python-test",
        environ=uv_env,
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
        environ=uv_env,
    ).ensure(force=False, verify_cached=False)
    assert rocm_result.status == "cpu"
    assert "ROCm" in rocm_result.reason
    assert any(len(cmd) > 2 and "torch.cuda.is_available" in cmd[2] for cmd in env.commands)


def test_uv_resolution_order_sibling_package_and_path(tmp_path, monkeypatch):
    sibling_uv = _make_executable(tmp_path / "venv" / "bin" / "uv")
    pkg_uv = _make_executable(tmp_path / "pkg" / "uv")
    path_uv = _make_executable(tmp_path / "path-bin" / "uv")
    py_exe = str(tmp_path / "venv" / "bin" / "python")
    base_env = {"PATH": str(path_uv.parent)}

    monkeypatch.setitem(sys.modules, "uv", SimpleNamespace(find_uv_bin=lambda: str(pkg_uv)))

    # 1. Interpreter-sibling binary beats uv.find_uv_bin() and PATH.
    sibling_env = FakePaddleEnvironment()
    _manager(
        tmp_path / "sibling",
        sibling_env,
        probe=_gpu_probe(),
        python_executable=py_exe,
        environ=base_env,
    ).ensure()
    assert sibling_env.commands[0] == (str(sibling_uv), "--version")

    # 2. Non-executable sibling is skipped in favor of uv.find_uv_bin().
    sibling_uv.chmod(0o644)
    pkg_env = FakePaddleEnvironment()
    _manager(
        tmp_path / "pkg",
        pkg_env,
        probe=_gpu_probe(),
        python_executable=py_exe,
        environ=base_env,
    ).ensure()
    assert pkg_env.commands[0] == (str(pkg_uv), "--version")

    # 3. Missing uv package falls back to PATH lookup.
    monkeypatch.setitem(sys.modules, "uv", None)
    path_env = FakePaddleEnvironment()
    _manager(
        tmp_path / "path",
        path_env,
        probe=_gpu_probe(),
        python_executable=py_exe,
        environ=base_env,
    ).ensure()
    assert path_env.commands[0] == (str(path_uv), "--version")


def test_missing_or_broken_uv_fails_once_without_cpu_fallback(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "uv", None)

    # 1. No uv anywhere fails immediately with gpu_failure=None and zero commands.
    missing_env = FakePaddleEnvironment()
    with pytest.raises(PaddleSetupError) as missing_exc:
        _manager(
            tmp_path / "missing",
            missing_env,
            probe=_gpu_probe(),
            environ={},
        ).ensure()
    msg = str(missing_exc.value)
    assert "uv is unavailable" in msg
    assert "reinstall keyframe" in msg
    assert "PATH" in msg
    assert missing_exc.value.result is not None
    assert missing_exc.value.result.status == "error"
    assert missing_exc.value.result.gpu_failure is None
    assert missing_env.commands == []

    # 2. Broken uv (--version exits non-zero) fails once with gpu_failure=None.
    broken_root = tmp_path / "broken"
    broken_env = FakePaddleEnvironment(uv_available=False)
    with pytest.raises(PaddleSetupError) as broken_exc:
        _manager(broken_root, broken_env, probe=_gpu_probe()).ensure()
    assert "uv is unavailable" in str(broken_exc.value)
    assert broken_exc.value.result is not None
    assert broken_exc.value.result.status == "error"
    assert broken_exc.value.result.gpu_failure is None
    assert broken_env.commands == [(str(broken_root / "uv-bin" / "uv"), "--version")]

    # 3. Existing isolated GPU target with failing uv pip uninstall preserves the
    #    target dir and fails with gpu_failure=None instead of falling back to CPU.
    uninstall_root = tmp_path / "uninstall-fail"
    uninstall_gpu_target = (
        uninstall_root
        / "data"
        / "keyframe"
        / "paddle"
        / python_abi_tag()
        / f"{PADDLE_VERSION}-cu130"
    )
    _write_fake_dist_info(uninstall_gpu_target, "paddlepaddle-gpu", PADDLE_VERSION)
    uninstall_env = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        fail_uninstall=True,
    )
    with pytest.raises(PaddleSetupError) as uninstall_exc:
        _manager(uninstall_root, uninstall_env, probe=_gpu_probe()).ensure()
    assert uninstall_exc.value.result is not None
    assert uninstall_exc.value.result.status == "error"
    assert uninstall_exc.value.result.gpu_failure is None
    assert uninstall_gpu_target.is_dir()
    assert _distributions_in_dir(uninstall_gpu_target) == {
        "paddlepaddle-gpu": PADDLE_VERSION
    }
    recorded = load_paddle_runtime_state(
        uninstall_root / "state" / "paddle-runtime.json"
    )
    assert recorded is not None
    assert recorded.status == "error"
    assert recorded.gpu_failure is None
    assert not any(
        len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
        for cmd in uninstall_env.commands
    )


def test_warm_fast_paths_skip_uv_check(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "uv", None)

    cpu_env = FakePaddleEnvironment({"paddlepaddle": PADDLE_VERSION}, uv_available=False)
    cpu_result = _manager(
        tmp_path / "cpu",
        cpu_env,
        environ={},
    ).ensure()
    assert cpu_result.status == "cpu"
    assert not any("--version" in cmd or cmd[1:2] == ("pip",) for cmd in cpu_env.commands)


def test_uv_env_sanitization_and_http_timeout_defaults(tmp_path):
    uv_bin = _make_executable(tmp_path / "uv-bin" / "uv")
    hostile_env = {
        "PATH": f"{uv_bin.parent}{os.pathsep}/usr/bin",
        "VIRTUAL_ENV": "/should/be/removed",
        "SSL_CERT_FILE": "/etc/ssl/corp.pem",
        "HTTPS_PROXY": "https://proxy.internal:8443",
        "UV_NATIVE_TLS": "1",
        "UV_SYSTEM_CERTS": "1",
        "UV_NO_PROGRESS": "1",
        "UV_INDEX_URL": "http://127.0.0.1:1/bad",
        "UV_EXTRA_INDEX_URL": "https://pypi.org/simple",
        "UV_INDEX": "https://evil.example/simple",
        "UV_NO_INDEX": "1",
        "UV_OFFLINE": "1",
        "UV_EXCLUDE_NEWER": "2020-01-01",
        "UV_CONSTRAINT": "/tmp/constraints.txt",
        "UV_OVERRIDE": "/tmp/overrides.txt",
        "UV_REQUIRE_HASHES": "1",
        "UV_NO_DEPS": "1",
    }
    env_runner = FakePaddleEnvironment({"paddlepaddle": PADDLE_VERSION})
    _manager(tmp_path / "default", env_runner, probe=_gpu_probe(), environ=hostile_env).ensure()

    uv_calls = [
        (cmd, kwargs)
        for cmd, kwargs in env_runner.calls
        if cmd[0] == str(uv_bin)
    ]
    assert len(uv_calls) == 3  # --version, pip install, pip uninstall
    for _, kwargs in uv_calls:
        child_env = kwargs["env"]
        assert "VIRTUAL_ENV" not in child_env
        for forbidden in (
            "UV_INDEX_URL",
            "UV_EXTRA_INDEX_URL",
            "UV_INDEX",
            "UV_NO_INDEX",
            "UV_OFFLINE",
            "UV_EXCLUDE_NEWER",
            "UV_CONSTRAINT",
            "UV_OVERRIDE",
            "UV_REQUIRE_HASHES",
            "UV_NO_DEPS",
        ):
            assert forbidden not in child_env
        assert child_env["SSL_CERT_FILE"] == "/etc/ssl/corp.pem"
        assert child_env["HTTPS_PROXY"] == "https://proxy.internal:8443"
        assert child_env["UV_NATIVE_TLS"] == "1"
        assert child_env["UV_SYSTEM_CERTS"] == "1"
        assert child_env["UV_NO_PROGRESS"] == "1"
        assert child_env["UV_HTTP_TIMEOUT"] == str(DEFAULT_UV_HTTP_TIMEOUT_SECONDS) == "300"
        assert child_env["UV_HTTP_RETRIES"] == str(DEFAULT_UV_HTTP_RETRIES) == "5"

    # Clamping when download_timeout < 300, cap at 300 when > 300, and caller overrides preserved.
    clamped = _manager(tmp_path / "clamp", FakePaddleEnvironment(), download_timeout=120.0)
    assert clamped._uv_env()["UV_HTTP_TIMEOUT"] == "120"

    subsecond = _manager(tmp_path / "subsec", FakePaddleEnvironment(), download_timeout=0.2)
    assert subsecond._uv_env()["UV_HTTP_TIMEOUT"] == "1"

    large = _manager(tmp_path / "large", FakePaddleEnvironment(), download_timeout=1800.0)
    assert large._uv_env()["UV_HTTP_TIMEOUT"] == "300"

    explicit = _manager(
        tmp_path / "explicit",
        FakePaddleEnvironment(),
        download_timeout=60.0,
        environ={"UV_HTTP_TIMEOUT": "600", "UV_HTTP_RETRIES": "2"},
    )
    assert explicit._uv_env()["UV_HTTP_TIMEOUT"] == "600"
    assert explicit._uv_env()["UV_HTTP_RETRIES"] == "2"


def test_download_timeout_defaults_env_cli_override_and_validation(tmp_path, monkeypatch):
    default_env = FakePaddleEnvironment()
    _manager(tmp_path / "default", default_env, probe=_gpu_probe()).ensure()
    timeouts_by_verb = {
        (
            "install"
            if cmd[1:3] == ("pip", "install")
            else "verify"
            if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
            else "other"
        ): kwargs.get("timeout")
        for cmd, kwargs in default_env.calls
    }
    assert timeouts_by_verb["install"] is None
    assert timeouts_by_verb["verify"] == DEFAULT_VERIFY_TIMEOUT == 300.0

    uv_path = str(_make_executable(tmp_path / "uv-bin" / "uv").parent)
    env_override = FakePaddleEnvironment()
    _manager(
        tmp_path / "env",
        env_override,
        probe=_gpu_probe(),
        environ={"PATH": uv_path, "KEYFRAME_PADDLE_TIMEOUT": "1800"},
    ).ensure()
    install_call = next(
        kwargs for cmd, kwargs in env_override.calls if cmd[1:3] == ("pip", "install")
    )
    verify_call = next(
        kwargs
        for cmd, kwargs in env_override.calls
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert install_call["timeout"] == 1800.0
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
        environ={"PATH": uv_path, "KEYFRAME_PADDLE_TIMEOUT": "1800"},
        download_timeout=0,
    ).ensure()
    zero_install_call = next(
        kwargs for cmd, kwargs in zero_override.calls if cmd[1:3] == ("pip", "install")
    )
    zero_verify_call = next(
        kwargs
        for cmd, kwargs in zero_override.calls
        if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    )
    assert zero_install_call["timeout"] is None
    assert zero_verify_call["timeout"] is None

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

    parser = cli._build_setup_paddle_parser()
    parsed_cli = parser.parse_args(["--timeout", "900"])
    assert parsed_cli.timeout == 900.0
    parsed_zero = parser.parse_args(["--timeout", "0"])
    assert parsed_zero.timeout == 0.0
    with pytest.raises(SystemExit):
        parser.parse_args(["--timeout", "-1"])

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


def test_gpu_download_timeout_reports_timeout_and_overrides(tmp_path):
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        timeout_install="paddlepaddle-gpu",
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

    http_timeout_env = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        http_timeout_install="paddlepaddle-gpu",
    )
    http_result = _manager(
        tmp_path / "http-timeout",
        http_timeout_env,
        probe=_gpu_probe(),
    ).ensure()
    assert http_result.status == "cpu"
    assert http_result.gpu_failure is not None
    assert "UV_HTTP_TIMEOUT" in http_result.gpu_failure
    for text in (http_result.reason, http_result.gpu_failure):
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


def test_real_subprocess_pipe_tee_streams_stderr_strips_ansi_and_handles_wall_timeout(
    tmp_path, capfd
):
    manager = PaddleRuntimeManager(
        state_path=tmp_path / "state" / "paddle-runtime.json",
        system="Linux",
        machine="x86_64",
        runner=_default_runner,
        environ={},
    )

    # 1. Success streams stderr live while keeping stdout out of caller stdout.
    ok_script = (
        "import sys; "
        "sys.stdout.write('ignored-stdout\\n'); sys.stdout.flush(); "
        "sys.stderr.write('Downloading paddlepaddle-gpu (1.9GiB)\\n'); sys.stderr.flush()"
    )
    ok = manager._run((sys.executable, "-c", ok_script), stream_output=True)
    captured = capfd.readouterr()
    assert ok.returncode == 0
    assert captured.out == ""
    assert "Downloading paddlepaddle-gpu (1.9GiB)" in captured.err

    # 2. Failure retains bounded tail, strips ANSI escapes, and preserves error text.
    ansi_fail_script = (
        "import sys; "
        "sys.stderr.write('noise ' * 5000 + '\\n'); "
        "sys.stderr.write('\\x1b[1;31merror\\x1b[0m: wheel checksum mismatch\\n'); "
        "sys.exit(2)"
    )
    with pytest.raises(PaddleSetupError) as ansi_exc:
        manager._run(
            (sys.executable, "-c", ansi_fail_script),
            stream_output=True,
            timeout_action="downloading/installing paddle",
        )
    capfd.readouterr()
    err_msg = str(ansi_exc.value)
    assert not isinstance(ansi_exc.value, _PaddleCommandTimeoutError)
    assert "error: wheel checksum mismatch" in err_msg
    assert "\x1b[" not in err_msg
    assert len(err_msg) < 20_000

    # 3. Wall-clock timeout terminates child and raises _PaddleCommandTimeoutError.
    with pytest.raises(_PaddleCommandTimeoutError) as wall_exc:
        manager._run(
            (sys.executable, "-c", "import time; time.sleep(5)"),
            timeout=0.2,
            stream_output=True,
            timeout_action="downloading/installing paddle",
        )
    capfd.readouterr()
    assert "timed out" in str(wall_exc.value).lower()
    assert "KEYFRAME_PADDLE_TIMEOUT" in str(wall_exc.value)


def test_isolated_target_install_offline_cache_reuse_miss_and_corrupt_recovery(
    tmp_path,
):
    import shutil

    xdg_env = {
        "PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent),
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
        "XDG_DATA_HOME": str(tmp_path / "xdg-data"),
    }
    cache_dir = uv_cache_dir("cu130", xdg_env)
    assert cache_dir == tmp_path / "xdg-cache" / "keyframe" / "uv" / "cu130"
    assert paddle_data_dir(xdg_env) == tmp_path / "xdg-data" / "keyframe" / "paddle"
    expected_target = (
        paddle_data_dir(xdg_env) / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    )

    venv_packages = {"torch": "2.8.0", "nvidia-nccl-cu12": "2.27.3"}
    environment = FakePaddleEnvironment(venv_packages)
    manager = _manager(tmp_path, environment, probe=_gpu_probe(), environ=xdg_env)

    # 1. Cold install -> single online uv pip install populating cache and isolated target.
    first = manager.ensure()
    assert first.runtime_dir == str(expected_target)
    assert environment.installed == venv_packages
    install_cmds = [cmd for cmd in environment.commands if cmd[1:3] == ("pip", "install")]
    assert len(install_cmds) == 1
    assert "--offline" not in install_cmds[0]
    assert Path(install_cmds[0][install_cmds[0].index("--cache-dir") + 1]) == cache_dir
    assert first.stored_dict()["runtime_dir"] == str(expected_target)

    # 2. Target deleted while cache remains -> offline-first succeeds with zero online calls.
    shutil.rmtree(expected_target)
    environment.commands.clear()
    second = manager.ensure()
    assert second.status == "gpu"
    assert second.runtime_dir == str(expected_target)
    offline_cmds = [
        cmd for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" in cmd
    ]
    online_cmds = [
        cmd for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" not in cmd
    ]
    assert len(offline_cmds) == 1
    assert online_cmds == []
    assert environment.installed == venv_packages

    # 3. Offline cache miss -> falls through cleanly to online install.
    shutil.rmtree(expected_target)
    environment.commands.clear()
    environment.fail_offline = "paddlepaddle-gpu"
    miss_recovered = manager.ensure()
    environment.fail_offline = None
    assert miss_recovered.status == "gpu"
    assert sum(
        1 for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" in cmd
    ) == 1
    assert sum(
        1 for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" not in cmd
    ) == 1

    # 4. Corrupt cache -> offline fails, online fails, clears cache_dir, retries online once.
    shutil.rmtree(expected_target)
    corrupt_marker = cache_dir / "corrupt.marker"
    corrupt_marker.write_text("corrupt", encoding="utf-8")
    environment.commands.clear()
    recovered = manager.ensure()
    assert recovered.status == "gpu"
    assert recovered.runtime_dir == str(expected_target)
    assert not corrupt_marker.exists()
    assert sum(
        1 for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" in cmd
    ) == 1
    assert sum(
        1 for cmd in environment.commands if cmd[1:3] == ("pip", "install") and "--offline" not in cmd
    ) == 2
    assert environment.installed == venv_packages

    # 5. Online timeout with pre-existing cache does NOT clear cache or retry online.
    shutil.rmtree(expected_target)
    sentinel = cache_dir / "keep.sentinel"
    sentinel.write_text("keep", encoding="utf-8")
    environment.commands.clear()
    environment.fail_offline = "paddlepaddle-gpu"
    environment.http_timeout_install = "paddlepaddle-gpu"
    timed_out = manager.ensure(force=True)
    environment.fail_offline = None
    environment.http_timeout_install = None
    assert timed_out.status == "cpu"
    assert sentinel.exists()
    gpu_online_cmds = [
        cmd
        for cmd in environment.commands
        if cmd[1:3] == ("pip", "install")
        and "--offline" not in cmd
        and cmd[-1] == f"paddlepaddle-gpu=={PADDLE_VERSION}"
    ]
    assert len(gpu_online_cmds) == 1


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

    # Moving an earlier target entry places it strictly after site-packages.
    early_path = [str(gpu_dir.resolve()), "/app", site_packages]
    activate_paddle_runtime(gpu_dir, sys_path=early_path, data_dir=data_root)
    assert early_path == ["/app", site_packages, str(gpu_dir.resolve())]

    # Deactivating clears managed runtime dirs without touching site-packages.
    activate_paddle_runtime(None, sys_path=fake_path, data_dir=data_root)
    assert fake_path == ["/app", site_packages]

    # preflight_frame_runtime sets Paddle env vars before importing paddleocr.
    monkeypatch.delenv("FLAGS_use_mkldnn", raising=False)
    monkeypatch.delenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", raising=False)
    seen_env = {}

    def fake_importer(name):
        if name == "paddleocr":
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
    assert seen_env == {
        "flags_use_mkldnn": "0",
        "disable_source_check": "True",
    }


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


def _setup_verify_sandbox(
    tmp_path: Path,
    *,
    cuda: bool = False,
    order_log: Path | None = None,
    ocr_log: Path | None = None,
    shadow_runtime_torch: bool = False,
    shadow_site_paddle: bool = False,
    torch_source: str | None = None,
) -> tuple[Path, Path]:
    site_dir = tmp_path / "site"
    runtime_dir = tmp_path / "runtime"
    site_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    if torch_source is None:
        torch_lines = ["__version__ = '2.8.0-site'"]
        if order_log is not None:
            torch_lines.append(
                f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f: f.write('torch:site\\n')"
            )
        torch_source = "\n".join(torch_lines) + "\n"
    (site_dir / "torch.py").write_text(torch_source, encoding="utf-8")

    runtime_torch = runtime_dir / "torch.py"
    if shadow_runtime_torch:
        runtime_torch.write_text(
            "raise AssertionError('runtime_dir torch shadowed site-packages torch')\n",
            encoding="utf-8",
        )
    else:
        runtime_torch.unlink(missing_ok=True)

    paddle_prologue = ""
    if order_log is not None:
        paddle_prologue = (
            "import sys\n"
            f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write('paddle:runtime\\n')\n"
            f"assert sys.path[-1] == {str(runtime_dir)!r}\n"
        )
    (runtime_dir / "paddle.py").write_text(
        _fake_paddle_module(cuda=cuda, prologue=paddle_prologue),
        encoding="utf-8",
    )

    site_paddle = site_dir / "paddle.py"
    if shadow_site_paddle:
        site_paddle.write_text(_fake_paddle_module(cuda=cuda), encoding="utf-8")
    else:
        site_paddle.unlink(missing_ok=True)

    ocr_order = (
        f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write('paddleocr:site\\n')\n"
        if order_log is not None
        else ""
    )
    ocr_record = (
        "        payload = {\n"
        "            'flags_use_mkldnn': os.environ.get('FLAGS_use_mkldnn'),\n"
        "            'disable_source_check': os.environ.get('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'),\n"
        "            'image_shape': list(image.shape),\n"
        "            'image_dtype': str(image.dtype),\n"
        "        }\n"
        f"        with open({str(ocr_log)!r}, 'w', encoding='utf-8') as f:\n"
        "            json.dump(payload, f)\n"
        if ocr_log is not None
        else ""
    )
    (site_dir / "paddleocr.py").write_text(
        "import json, os, urllib.error\n"
        f"{ocr_order}"
        "class PaddleOCR:\n"
        "    def __init__(self, **kwargs):\n"
        "        if os.environ.get('FAIL_OCR_MODEL_ACQ') == '1':\n"
        "            raise urllib.error.URLError('offline model hoster')\n"
        "        self.kwargs = dict(kwargs)\n"
        "    def predict(self, image):\n"
        "        if os.environ.get('FAIL_OCR_PREDICT') == '1':\n"
        "            raise NotImplementedError(\n"
        "                '(Unimplemented) ConvertPirAttribute2RuntimeAttribute not support '\n"
        "                '[pir::ArrayAttribute<pir::DoubleAttribute>] '\n"
        "                '(at .../onednn/onednn_instruction.cc:116)'\n"
        "            )\n"
        f"{ocr_record}"
        "        return [{'rec_texts': [], 'rec_scores': []}]\n",
        encoding="utf-8",
    )
    return site_dir, runtime_dir


def _run_verify_script(
    site_dir: Path,
    runtime_dir: Path,
    *,
    mode: str = "cpu",
    device: str = "cpu",
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    env = _verify_subprocess_env(site_dir)
    env.pop("FLAGS_use_mkldnn", None)
    env.pop("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        (sys.executable, "-c", _VERIFY_SCRIPT, mode, device, str(runtime_dir)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_verify_script_enforces_import_order_isolation_and_ocr_smoke_contract(tmp_path):
    order_log = tmp_path / "import-order.txt"
    ocr_log = tmp_path / "ocr-call.json"
    site_dir, runtime_dir = _setup_verify_sandbox(
        tmp_path / "main",
        cuda=False,
        order_log=order_log,
        ocr_log=ocr_log,
        shadow_runtime_torch=True,
    )

    # 1. Appends runtime_dir after site_dir, imports torch -> paddle -> paddleocr,
    #    sets oneDNN/source-check env vars, and runs a text-bearing RGB smoke check.
    ok = _run_verify_script(site_dir, runtime_dir)
    assert ok.returncode == 0, ok.stderr
    assert order_log.read_text(encoding="utf-8").splitlines() == [
        "torch:site",
        "paddle:runtime",
        "paddleocr:site",
    ]
    payload = json.loads(ok.stdout)
    assert payload["torch_version"] == "2.8.0-site"
    assert payload["ocr_verified"] is True
    ocr_record = json.loads(ocr_log.read_text(encoding="utf-8"))
    assert ocr_record["flags_use_mkldnn"] == "0"
    assert ocr_record["disable_source_check"] == "True"
    shape = ocr_record["image_shape"]
    assert len(shape) == 3 and shape[0] > 0 and shape[1] > 0 and shape[2] == 3
    assert ocr_record["image_dtype"] == "uint8"

    # 2. Model acquisition network error exits with code 3; runtime predict failure exits non-3.
    acq_fail = _run_verify_script(
        site_dir,
        runtime_dir,
        extra_env={"FAIL_OCR_MODEL_ACQ": "1"},
    )
    assert acq_fail.returncode == 3
    assert "OCR model acquisition failed" in acq_fail.stderr

    ocr_fail = _run_verify_script(
        site_dir,
        runtime_dir,
        extra_env={"FAIL_OCR_PREDICT": "1"},
    )
    assert ocr_fail.returncode not in (0, 3)
    assert "onednn_instruction.cc" in ocr_fail.stderr

    # 3. A broken torch shared library fails verification immediately.
    broken_site, _ = _setup_verify_sandbox(
        tmp_path / "broken-torch",
        torch_source="raise ImportError('libtorch_cuda.so: undefined symbol: ncclCommWindowRegister')\n",
    )
    torch_fail = _run_verify_script(broken_site, runtime_dir)
    assert torch_fail.returncode != 0
    assert "ncclCommWindowRegister" in torch_fail.stderr

    # 4. Shadowed site-packages paddle is rejected with both paths reported.
    shadow_site, shadow_runtime = _setup_verify_sandbox(
        tmp_path / "shadow",
        cuda=False,
        shadow_site_paddle=True,
    )
    shadowed = _run_verify_script(shadow_site, shadow_runtime)
    assert shadowed.returncode != 0
    assert str((shadow_site / "paddle.py").resolve()) in shadowed.stderr
    assert str(shadow_runtime.resolve()) in shadowed.stderr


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
    uv_bin = _make_executable(reinstall_root / "uv-bin" / "uv")
    xdg_env = {
        "PATH": str(uv_bin.parent),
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
    assert not any(cmd[0] == str(uv_bin) for cmd in reinstall_env.commands)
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


def test_corrupted_isolated_cpu_target_dir_is_repaired_on_force(tmp_path):
    cpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
    )
    _write_fake_dist_info(cpu_target, "paddlepaddle", PADDLE_VERSION)
    corrupt_marker = cpu_target / "corrupt.marker"
    corrupt_marker.write_text("broken", encoding="utf-8")

    def fail_while_corrupt(status, runtime_dir):
        if status == "cpu" and runtime_dir and (Path(runtime_dir) / "corrupt.marker").exists():
            return "runtime check timed out"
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
        environ={"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)},
    )
    first = manager.ensure(force=False, verify_cached=True)
    assert first.ocr_verified is True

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


def test_repeated_ensure_with_default_distribution_lookup_reuses_activated_isolated_gpu(
    tmp_path,
):
    from importlib import metadata as importlib_metadata

    xdg_env = {
        "PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
    }
    env = _LiveNvidiaEnvironment()
    manager = PaddleRuntimeManager(
        state_path=tmp_path / "state" / "paddle-runtime.json",
        system="Linux",
        machine="x86_64",
        runner=env,
        python_executable="python-test",
        environ=xdg_env,
    )

    first = manager.ensure(force=False, verify_cached=True)
    assert first.status == "gpu"
    assert first.runtime_dir is not None
    assert str(Path(first.runtime_dir).resolve()) in sys.path
    assert importlib_metadata.version("paddlepaddle-gpu") == PADDLE_VERSION
    assert manager._installed() == {}

    env.commands.clear()
    second = manager.ensure(force=False, verify_cached=False)
    assert second.status == "gpu"
    assert second.changed is False
    assert second.runtime_dir == first.runtime_dir
    assert len(env.commands) == 1
    assert env.commands[0][0] == "nvidia-smi"
    assert not any("uninstall" in cmd for cmd in env.commands)


def test_broken_legacy_venv_cpu_migrates_to_isolated_target_while_timeout_fails(tmp_path):
    cpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
    )
    environment = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        fail_verify=lambda status, runtime_dir: (
            "broken legacy cpu" if status == "cpu" and not runtime_dir else None
        ),
    )

    repaired = _manager(tmp_path, environment).ensure(force=True)
    assert repaired.status == "cpu"
    assert repaired.changed is True
    assert repaired.runtime_dir == str(cpu_target)
    assert environment.installed == {}
    assert _distributions_in_dir(cpu_target) == {"paddlepaddle": PADDLE_VERSION}
    assert any("uninstall" in cmd and "paddlepaddle" in cmd for cmd in environment.commands)
    verify_calls = [
        cmd for cmd in environment.commands if len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
    ]
    assert len(verify_calls) == 2

    timeout_env = FakePaddleEnvironment(
        {"paddlepaddle": PADDLE_VERSION},
        timeout_verify="cpu",
    )
    with pytest.raises(PaddleSetupError, match="timed out"):
        _manager(tmp_path / "timeout", timeout_env).ensure(force=True)
    assert not any(cmd[1:3] == ("pip", "install") for cmd in timeout_env.commands)


def test_model_acquisition_error_preserves_gpu_target_without_cpu_fallback(tmp_path):
    gpu_target = (
        tmp_path / "data" / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cu130"
    )
    environment = FakePaddleEnvironment(
        fail_verify=lambda status, _dir: (3, "OCR model acquisition failed: URLError: offline")
        if status == "gpu"
        else None,
    )

    with pytest.raises(PaddleSetupError, match="OCR model acquisition failed") as raised:
        _manager(tmp_path, environment, probe=_gpu_probe()).ensure()

    assert raised.value.result is not None
    assert raised.value.result.status == "error"
    assert raised.value.result.gpu_failure is None
    assert _distributions_in_dir(gpu_target) == {"paddlepaddle-gpu": PADDLE_VERSION}
    assert list(gpu_target.parent.glob("*-staging-*")) == []
    assert not any(
        cmd[1:3] == ("pip", "install") and cmd[-1].startswith("paddlepaddle==")
        for cmd in environment.commands
    )


def test_host_wide_error_does_not_persist_gpu_failure_or_lock_out_gpu(tmp_path):
    environment = FakePaddleEnvironment(
        fail_install={"paddlepaddle-gpu", "paddlepaddle"},
    )
    manager = _manager(tmp_path, environment, probe=_gpu_probe())

    with pytest.raises(PaddleSetupError) as raised:
        manager.ensure()
    assert raised.value.result is not None
    assert raised.value.result.status == "error"
    assert raised.value.result.gpu_failure is None
    recorded = load_paddle_runtime_state(tmp_path / "state" / "paddle-runtime.json")
    assert recorded is not None and recorded.status == "error" and recorded.gpu_failure is None

    environment.fail_install = None
    recovered = manager.ensure(force=False)
    assert recovered.status == "gpu"

    record_gpu_runtime_failure(
        recovered,
        "CUDA error during OCR",
        state_path=tmp_path / "state" / "paddle-runtime.json",
    )
    environment.fail_install = {"paddlepaddle"}
    with pytest.raises(PaddleSetupError) as repair_err:
        manager.ensure(force=False)
    assert repair_err.value.result is not None
    assert repair_err.value.result.status == "error"
    assert repair_err.value.result.gpu_failure == "CUDA error during OCR"
    recorded_after_repair_err = load_paddle_runtime_state(
        tmp_path / "state" / "paddle-runtime.json"
    )
    assert recorded_after_repair_err is not None
    assert recorded_after_repair_err.status == "error"
    assert recorded_after_repair_err.gpu_failure == "CUDA error during OCR"

    environment.fail_install = None
    retried = manager.ensure(force=False)
    assert retried.status == "cpu"
    assert retried.gpu_failure == "CUDA error during OCR"


def test_cached_cpu_fast_path_skips_verify_until_verify_cached_or_pending_repair(tmp_path):
    environment = FakePaddleEnvironment()
    manager = _manager(tmp_path, environment)

    initial = manager.ensure(force=False, verify_cached=True)
    assert initial.status == "cpu"
    assert initial.ocr_verified is True

    environment.commands.clear()
    fast = manager.ensure(force=False, verify_cached=False)
    assert fast.status == "cpu"
    assert fast.changed is False
    assert environment.commands == []

    verified = manager.ensure(force=False, verify_cached=True)
    assert verified.status == "cpu"
    assert any(
        len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
        for cmd in environment.commands
    )

    state_path = tmp_path / "state" / "paddle-runtime.json"
    stored = json.loads(state_path.read_text(encoding="utf-8"))
    stored["pending_cpu_install"] = True
    state_path.write_text(json.dumps(stored), encoding="utf-8")

    environment.commands.clear()
    repaired = manager.ensure(force=False, verify_cached=False)
    assert repaired.status == "cpu"
    assert repaired.pending_cpu_install is False
    assert any(
        len(cmd) > 2 and "KEYFRAME_PADDLE_VERIFY" in cmd[2]
        for cmd in environment.commands
    )


def test_create_paddle_ocr_auto_activates_saved_runtime_dir_on_linux(tmp_path, monkeypatch):
    state_home = tmp_path / "state"
    data_home = tmp_path / "data"
    site_dir = tmp_path / "site"
    site_dir.mkdir(parents=True)
    (site_dir / "paddleocr.py").write_text(
        "import paddle\n"
        "\n"
        "class PaddleOCR:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = kwargs\n"
        "        self.paddle_file = paddle.__file__\n",
        encoding="utf-8",
    )
    runtime_dir = data_home / "keyframe" / "paddle" / python_abi_tag() / f"{PADDLE_VERSION}-cpu"
    runtime_dir.mkdir(parents=True)
    (runtime_dir / "paddle.py").write_text("VALUE = 1\n", encoding="utf-8")
    state_file = state_home / "keyframe" / "paddle-runtime.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "cpu",
                "distribution": "paddlepaddle",
                "version": PADDLE_VERSION,
                "ocr_device": "cpu",
                "cuda_flavor": None,
                "reason": "verified",
                "runtime_dir": str(runtime_dir),
                "ocr_verified": True,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    for env_var in (
        "FLAGS_use_mkldnn",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr("keyframe.paddle_runtime.platform.system", lambda: "Linux")
    monkeypatch.setattr("keyframe.paddle_runtime.platform.machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "path", [str(site_dir)])
    monkeypatch.delitem(sys.modules, "paddle", raising=False)
    monkeypatch.delitem(sys.modules, "paddleocr", raising=False)

    try:
        engine = create_paddle_ocr("cpu")
    finally:
        sys.modules.pop("paddle", None)
        sys.modules.pop("paddleocr", None)
        importlib.invalidate_caches()

    assert sys.path[-1] == str(runtime_dir.resolve())
    assert engine.kwargs["device"] == "cpu"
    assert engine.kwargs["enable_mkldnn"] is False
    assert Path(engine.paddle_file).resolve().is_relative_to(runtime_dir.resolve())


def test_xdg_filesystem_oserror_raises_paddle_setup_error(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")

    # 1. Unwritable XDG_STATE_HOME (lock/state path under a regular file).
    env = FakePaddleEnvironment()
    state_mgr = PaddleRuntimeManager(
        state_path=blocker / "keyframe" / "paddle-runtime.json",
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        gpu_probe=NvidiaProbe,
        python_executable="python-test",
        environ={"PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent)},
    )
    with pytest.raises(PaddleSetupError, match="filesystem operation failed"):
        state_mgr.ensure()

    # 2. Unwritable XDG_DATA_HOME persists status="error" when state path is writable.
    data_state = tmp_path / "state" / "paddle-runtime.json"
    data_mgr = PaddleRuntimeManager(
        state_path=data_state,
        system="Linux",
        machine="x86_64",
        runner=env,
        distribution_version=env.distribution_version,
        gpu_probe=NvidiaProbe,
        python_executable="python-test",
        environ={
            "PATH": str(_make_executable(tmp_path / "uv-bin" / "uv").parent),
            "XDG_DATA_HOME": str(blocker),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        },
    )
    with pytest.raises(PaddleSetupError, match="filesystem operation failed") as exc_info:
        data_mgr.ensure()
    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "error"
    assert load_paddle_runtime_state(data_state).status == "error"
