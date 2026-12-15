from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from keyframe.gpu_probe import NvidiaDevice, NvidiaProbe
from keyframe.paddle_ocr_client import PaddleOCRCudaOOMError, PaddleOCRRuntimeError
from keyframe.paddle_runtime import (
    PADDLE_INDEXES,
    PADDLE_VERSION,
    PADDLEOCR_VERSION,
    STATE_SCHEMA_VERSION,
    PaddleSetupError,
    PaddleVenvManager,
    gpu_failure_marker_path,
    load_gpu_failure_marker,
    paddle_data_dir,
    paddle_uv_cache_dir,
    paddle_venv_dir,
    paddle_venv_lock_path,
    paddle_venv_root,
    paddleocr_uv_cache_dir,
    python_abi_tag,
)


@pytest.fixture(autouse=True)
def _isolate_home_and_uv(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setitem(sys.modules, "uv", None)


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_dist_info(site_packages: Path, name: str, version: str) -> None:
    site_packages.mkdir(parents=True, exist_ok=True)
    dist_dir = site_packages / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )


def _gpu_probe(
    *,
    cuda: tuple[int, int] = (12, 8),
    capability: tuple[int, int] = (8, 9),
    uuid: str = "GPU-uuid-0",
    driver_version: str = "570.124.06",
) -> NvidiaProbe:
    return NvidiaProbe(
        devices=(
            NvidiaDevice(
                logical_index=0,
                physical_id="0",
                name="NVIDIA RTX 4090",
                capability=capability,
                uuid=uuid,
                driver_version=driver_version,
            ),
        ),
        cuda_version=cuda,
        reason="compatible NVIDIA CUDA device detected",
    )


class FakeUvRunner:
    def __init__(
        self,
        *,
        extra_dists_on_step2b: dict[str, str] | None = None,
        fail_pip_check: bool = False,
        timeout_step: str | None = None,
        python_exec: str | None = None,
    ) -> None:
        self.extra_dists_on_step2b = dict(extra_dists_on_step2b or {})
        self.fail_pip_check = fail_pip_check
        self.timeout_step = timeout_step
        self.python_exec = python_exec
        self.commands: list[tuple[str, ...]] = []
        self.calls: list[tuple[tuple[str, ...], dict]] = []
        self.constraints_seen: list[str] = []

    def __call__(self, command, **kwargs):
        cmd = tuple(command)
        self.commands.append(cmd)
        self.calls.append((cmd, dict(kwargs)))
        if len(cmd) == 2 and cmd[1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, "uv 0.8.14", "")
        if len(cmd) >= 2 and cmd[1] == "venv":
            staged_dir = Path(cmd[-1])
            worker_py = staged_dir / "bin" / "python"
            if self.python_exec is not None:
                worker_py.parent.mkdir(parents=True, exist_ok=True)
                worker_py.write_text(
                    f'#!/bin/sh\nexec "{self.python_exec}" "$@"\n',
                    encoding="utf-8",
                )
                worker_py.chmod(0o755)
            else:
                _make_executable(worker_py)
            (staged_dir / "lib" / "python3.12" / "site-packages").mkdir(
                parents=True, exist_ok=True
            )
            return subprocess.CompletedProcess(cmd, 0, "", "created venv")
        if len(cmd) >= 3 and cmd[1:3] == ("pip", "install"):
            python_path = Path(cmd[cmd.index("--python") + 1])
            staged_dir = python_path.parent.parent
            site_packages = staged_dir / "lib" / "python3.12" / "site-packages"
            cache_dir = Path(cmd[cmd.index("--cache-dir") + 1])
            constraint_path = Path(cmd[cmd.index("--constraint") + 1])
            self.constraints_seen.append(constraint_path.read_text(encoding="utf-8"))
            offline = "--offline" in cmd
            is_step2b = any(arg.startswith("paddleocr==") for arg in cmd)
            step = "paddleocr" if is_step2b else "paddle"
            if self.timeout_step == step and not offline:
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout") or 300.0)
            if offline:
                if (
                    (cache_dir / "corrupt.marker").exists()
                    or not (cache_dir / f"{step}.cached").exists()
                ):
                    return subprocess.CompletedProcess(cmd, 1, "", "offline cache miss")
            else:
                if (cache_dir / "corrupt.marker").exists():
                    return subprocess.CompletedProcess(cmd, 1, "", "corrupt cache")
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{step}.cached").write_text("ok", encoding="utf-8")

            for arg in cmd:
                if arg.startswith(("paddlepaddle==", "paddlepaddle-gpu==", "paddleocr==")):
                    name, version = arg.split("==", 1)
                    _write_dist_info(site_packages, name, version)
            if is_step2b:
                for name, version in self.extra_dists_on_step2b.items():
                    _write_dist_info(site_packages, name, version)
            return subprocess.CompletedProcess(cmd, 0, "", "installed")
        if len(cmd) >= 3 and cmd[1:3] == ("pip", "check"):
            if self.fail_pip_check:
                return subprocess.CompletedProcess(cmd, 1, "", "dependency conflict")
            return subprocess.CompletedProcess(cmd, 0, "Checked ok", "")
        raise AssertionError(f"unexpected command: {cmd}")


def _xdg_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    uv_bin = _make_executable(tmp_path / "uv-bin" / "uv")
    env = {
        "PATH": str(uv_bin.parent),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }
    env.update(extra)
    return env


def test_non_linux_x86_64_returns_unsupported_with_zero_disk_or_uv_calls(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    mgr = PaddleVenvManager(
        system="Darwin",
        machine="arm64",
        runner=runner,
        gpu_probe=lambda: pytest.fail("must not probe GPU on unsupported platform"),
        verifier=lambda *_a: pytest.fail("must not verify on unsupported platform"),
        environ=env,
    )

    selection = mgr.ensure()

    assert selection.status == "unsupported"
    assert selection.usable is False
    assert selection.schema_version == STATE_SCHEMA_VERSION == 2
    assert selection.worker_python is None
    assert selection.venv_dir is None
    assert selection.changed is False
    assert runner.commands == []
    assert not paddle_venv_root(env).exists()
    assert not paddle_venv_lock_path(env).exists()


def test_fresh_gpu_provisioning_commands_caches_constraints_checks_and_ready_v2(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path, UV_VENV_SEED="1", VIRTUAL_ENV="/host/venv")
    verified: list[tuple[Path, str, float | None]] = []

    def fake_verify(worker_python: Path, device: str, timeout: float | None):
        verified.append((worker_python, device, timeout))
        return {"protocol_version": 1, "compiled_with_cuda": True}

    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=fake_verify,
        python_executable="/opt/py312/bin/python",
        environ=env,
    )
    selection = mgr.ensure()

    expected_dir = paddle_venv_dir("cu126", environ=env)
    expected_python = expected_dir / "bin" / "python"
    assert selection.status == "gpu"
    assert selection.usable is True
    assert selection.distribution == "paddlepaddle-gpu"
    assert selection.version == PADDLE_VERSION == "3.3.1"
    assert selection.paddleocr_version == PADDLEOCR_VERSION == "3.8.0"
    assert selection.ocr_device == "gpu:0"
    assert selection.cuda_flavor == "cu126"
    assert selection.worker_python == str(expected_python)
    assert selection.venv_dir == str(expected_dir)
    assert selection.changed is True
    assert set(selection.to_dict()) == {
        "schema_version",
        "status",
        "distribution",
        "version",
        "paddleocr_version",
        "ocr_device",
        "cuda_flavor",
        "worker_python",
        "venv_dir",
        "changed",
        "reason",
        "gpu_failure",
    }

    # Verify uv venv invocation and env sanitization.
    venv_cmd, venv_kwargs = next(
        (cmd, kw) for cmd, kw in runner.calls if len(cmd) >= 2 and cmd[1] == "venv"
    )
    assert venv_cmd[1:7] == (
        "venv",
        "--no-config",
        "--no-python-downloads",
        "--relocatable",
        "--python",
        "/opt/py312/bin/python",
    )
    assert not any(arg.startswith("--seed") for arg in venv_cmd)
    assert "UV_VENV_SEED" not in venv_kwargs["env"]
    assert "VIRTUAL_ENV" not in venv_kwargs["env"]

    # Verify separate caches and shared constraints across Step 2a and Step 2b.
    install_cmds = [cmd for cmd in runner.commands if cmd[1:3] == ("pip", "install")]
    assert len(install_cmds) == 2
    step2a, step2b = install_cmds
    assert Path(step2a[step2a.index("--cache-dir") + 1]) == paddle_uv_cache_dir("cu126", env)
    assert step2a[step2a.index("--default-index") + 1] == PADDLE_INDEXES["cu126"]
    assert step2a[-1] == f"paddlepaddle-gpu=={PADDLE_VERSION}"
    assert Path(step2b[step2b.index("--cache-dir") + 1]) == paddleocr_uv_cache_dir(env)
    assert "--default-index" not in step2b
    assert step2b[-2:] == (f"paddleocr=={PADDLEOCR_VERSION}", f"paddlepaddle-gpu=={PADDLE_VERSION}")
    assert runner.constraints_seen == [
        f"paddlepaddle-gpu=={PADDLE_VERSION}\nnumpy<2.4\n",
        f"paddlepaddle-gpu=={PADDLE_VERSION}\nnumpy<2.4\n",
    ]
    assert list(expected_dir.parent.glob("*-constraints-*")) == []
    assert list(expected_dir.parent.glob("*-staging-*")) == []

    # Verify uv pip check and staged worker verification before promotion.
    check_cmds = [cmd for cmd in runner.commands if cmd[1:3] == ("pip", "check")]
    assert len(check_cmds) == 1
    assert len(verified) == 1
    assert verified[0][0].parent.parent != expected_dir
    assert verified[0][1] == "gpu:0"

    # Verify ready.json Schema v2 contents.
    ready = json.loads((expected_dir / "ready.json").read_text(encoding="utf-8"))
    assert ready == {
        "schema_version": 2,
        "flavor": "cu126",
        "distribution": "paddlepaddle-gpu",
        "paddle_version": PADDLE_VERSION,
        "paddleocr_version": PADDLEOCR_VERSION,
        "python_abi": python_abi_tag(),
        "verified": True,
    }


def test_offline_first_and_isolated_step2b_cache_retry_preserves_step2a_cache(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=lambda *_a: None,
        environ=env,
    )
    assert mgr.ensure().status == "gpu"

    paddle_cache = paddle_uv_cache_dir("cu126", env)
    paddleocr_cache = paddleocr_uv_cache_dir(env)
    sentinel = paddle_cache / "preserve-gpu-wheels.bin"
    sentinel.write_text("2gb-wheel", encoding="utf-8")
    (paddleocr_cache / "corrupt.marker").write_text("bad", encoding="utf-8")

    runner.commands.clear()
    rebuilt = mgr.ensure(force=True)
    assert rebuilt.status == "gpu"
    assert sentinel.exists(), "clearing Step 2b cache must preserve Step 2a cache"
    assert not (paddleocr_cache / "corrupt.marker").exists()

    step2a_cmds = [
        cmd
        for cmd in runner.commands
        if cmd[1:3] == ("pip", "install") and "--default-index" in cmd
    ]
    step2b_cmds = [
        cmd
        for cmd in runner.commands
        if cmd[1:3] == ("pip", "install") and "--default-index" not in cmd
    ]
    assert len(step2a_cmds) == 1 and "--offline" in step2a_cmds[0]
    assert len(step2b_cmds) == 3  # offline -> online (corrupt) -> clear & retry online
    assert "--offline" in step2b_cmds[0]
    assert "--offline" not in step2b_cmds[1] and "--offline" not in step2b_cmds[2]


def test_dual_paddle_distributions_rejected_and_falls_back_to_cpu(tmp_path):
    # Injecting CPU paddlepaddle alongside paddlepaddle-gpu during GPU step2b must be rejected.
    runner = FakeUvRunner(extra_dists_on_step2b={"paddlepaddle": PADDLE_VERSION})
    env = _xdg_env(tmp_path)
    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=lambda *_a: None,
        environ=env,
    )

    selection = mgr.ensure()

    assert selection.status == "cpu"
    assert selection.gpu_failure is not None
    assert "expected {'paddlepaddle-gpu'" in selection.gpu_failure
    assert not paddle_venv_dir("cu126", environ=env).exists()


def test_atomic_backup_swap_promotion_rolls_back_on_replace_failure(tmp_path, monkeypatch):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=lambda *_a: None,
        environ=env,
    )
    initial = mgr.ensure()
    target_dir = Path(initial.venv_dir)
    old_marker = target_dir / "previous-version.txt"
    old_marker.write_text("keep-me", encoding="utf-8")

    real_replace = os.replace
    replace_calls = {"count": 0}

    def flaky_replace(src, dst):
        if Path(dst) == target_dir and "-staging-" in Path(src).name:
            replace_calls["count"] += 1
            raise OSError("simulated atomic replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr("keyframe.paddle_runtime.os.replace", flaky_replace)

    with pytest.raises(PaddleSetupError, match="filesystem operation failed"):
        mgr.ensure(force=True)

    assert replace_calls["count"] == 1
    assert old_marker.read_text(encoding="utf-8") == "keep-me"
    assert list(target_dir.parent.glob("*-staging-*")) == []
    assert list(target_dir.parent.glob("*-backup-*")) == []
    assert load_gpu_failure_marker(env) is None


def test_cached_hit_skips_uv_and_dangling_symlink_triggers_reprovision(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    verify_calls = {"count": 0}

    def verifier(*_args):
        verify_calls["count"] += 1

    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=verifier,
        environ=env,
    )
    first = mgr.ensure()
    assert first.changed is True
    assert verify_calls["count"] == 1

    # Warm cached hit runs zero uv commands and zero verifier calls.
    runner.commands.clear()
    cached = mgr.ensure()
    assert cached.changed is False
    assert cached.worker_python == first.worker_python
    assert runner.commands == []
    assert verify_calls["count"] == 1

    # Replace worker_python with a dangling symlink -> must trigger clean reprovision.
    worker_py = Path(first.worker_python)
    worker_py.unlink()
    worker_py.symlink_to(tmp_path / "deleted-cpython" / "bin" / "python3.12")
    assert not worker_py.is_file()

    reprovisioned = mgr.ensure()
    assert reprovisioned.changed is True
    assert Path(reprovisioned.worker_python).is_file()
    assert os.access(reprovisioned.worker_python, os.X_OK)
    assert any(cmd[1] == "venv" for cmd in runner.commands)
    assert verify_calls["count"] == 2

    # Non-executable worker_python also triggers reprovision via ensure().
    runner.commands.clear()
    Path(reprovisioned.worker_python).chmod(0o644)
    repaired = mgr.ensure()
    assert repaired.changed is True
    assert os.access(repaired.worker_python, os.X_OK)
    assert any(cmd[1] == "venv" for cmd in runner.commands)
    assert verify_calls["count"] == 3


def test_model_acquisition_failure_promotes_without_ready_json_cpu_fallback_or_marker(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    fail_model = {"enabled": True}

    def verifier(_worker_python: Path, _device: str, _timeout: float | None):
        if fail_model["enabled"]:
            raise PaddleOCRRuntimeError(
                "URLError: offline model hoster",
                code="model_acquisition_failed",
                phase="predict",
                effective_device="gpu:0",
            )

    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=verifier,
        environ=env,
    )

    with pytest.raises(PaddleSetupError, match="model acquisition failed") as exc_info:
        mgr.ensure()

    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "error"
    assert exc_info.value.result.gpu_failure is None
    gpu_dir = paddle_venv_dir("cu126", environ=env)
    assert (gpu_dir / "bin" / "python").is_file()
    assert not (gpu_dir / "ready.json").exists()
    assert not paddle_venv_dir("cpu", environ=env).exists()
    assert not gpu_failure_marker_path(env).exists()

    # Once network returns, retry verifies the promoted venv without re-running uv.
    fail_model["enabled"] = False
    runner.commands.clear()
    recovered = mgr.ensure()
    assert recovered.status == "gpu"
    assert recovered.changed is True
    assert (gpu_dir / "ready.json").is_file()
    assert runner.commands == []


def test_gpu_failure_marker_suppresses_retry_until_force_or_hardware_change(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    probe_state = {"driver": "570.124.06", "uuid": "GPU-uuid-0"}
    fail_gpu = {"enabled": True}
    verify_devices: list[str] = []

    def verifier(_worker_python: Path, device: str, _timeout: float | None):
        verify_devices.append(device)
        if device.startswith("gpu:") and fail_gpu["enabled"]:
            raise PaddleOCRRuntimeError(
                "CUDA kernel launch failed",
                code="worker_error",
                phase="predict",
                effective_device=device,
            )

    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=lambda: _gpu_probe(
            driver_version=probe_state["driver"],
            uuid=probe_state["uuid"],
        ),
        verifier=verifier,
        environ=env,
    )

    # 1. GPU failure falls back to CPU and records paddle-gpu-failure.json.
    first = mgr.ensure()
    assert first.status == "cpu"
    assert first.gpu_failure is not None
    marker = load_gpu_failure_marker(env)
    assert marker is not None
    assert marker["schema_version"] == 2
    assert marker["driver_version"] == "570.124.06"
    assert marker["gpu_uuid"] == "GPU-uuid-0"
    assert verify_devices == ["gpu:0", "cpu"]

    # 2. Subsequent run with matching (driver_version, gpu_uuid) skips GPU completely.
    verify_devices.clear()
    runner.commands.clear()
    suppressed = mgr.ensure()
    assert suppressed.status == "cpu"
    assert suppressed.changed is False
    assert suppressed.gpu_failure == marker["reason"]
    assert verify_devices == []
    assert runner.commands == []

    # 3. Driver upgrade clears marker and retries GPU.
    fail_gpu["enabled"] = False
    probe_state["driver"] = "575.51.02"
    retried = mgr.ensure()
    assert retried.status == "gpu"
    assert load_gpu_failure_marker(env) is None

    # 4. Recording marker again and calling force=True clears marker and retries GPU.
    fail_gpu["enabled"] = True
    assert mgr.ensure(force=True).status == "cpu"
    assert load_gpu_failure_marker(env) is not None
    fail_gpu["enabled"] = False
    forced = mgr.ensure(force=True)
    assert forced.status == "gpu"
    assert load_gpu_failure_marker(env) is None


def test_cuda_oom_during_gpu_verify_falls_back_without_writing_failure_marker(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)

    def verifier(_worker_python: Path, device: str, _timeout: float | None):
        if device.startswith("gpu:"):
            raise PaddleOCRCudaOOMError("out of memory", effective_device=device)

    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=_gpu_probe,
        verifier=verifier,
        environ=env,
    )

    selection = mgr.ensure()
    assert selection.status == "cpu"
    assert selection.gpu_failure is None
    assert not gpu_failure_marker_path(env).exists()

    # ensure_cpu() directly reuses the ready CPU venv with zero uv calls.
    runner.commands.clear()
    cpu_again = mgr.ensure_cpu()
    assert cpu_again.status == "cpu"
    assert cpu_again.changed is False
    assert runner.commands == []


def test_legacy_paddle_dir_untouched_by_default_reported_and_removed_on_force(tmp_path):
    runner = FakeUvRunner()
    env = _xdg_env(tmp_path)
    legacy_dir = paddle_data_dir(env) / "cpython-312" / f"{PADDLE_VERSION}-cpu"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "marker.txt").write_text("legacy", encoding="utf-8")

    messages: list[str] = []
    mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=runner,
        gpu_probe=lambda: NvidiaProbe(reason="no GPU"),
        verifier=lambda *_a: None,
        progress=messages.append,
        environ=env,
    )

    # Default ensure() never reports or deletes legacy dir.
    assert mgr.ensure().status == "cpu"
    assert legacy_dir.exists()
    assert not any(str(paddle_data_dir(env)) in msg for msg in messages)

    # report_legacy=True reports the legacy dir without deleting it.
    messages.clear()
    assert mgr.ensure(report_legacy=True, force=False).status == "cpu"
    assert legacy_dir.exists()
    assert any(str(paddle_data_dir(env)) in msg for msg in messages)

    # report_legacy=True with force=True deletes the legacy dir.
    messages.clear()
    assert mgr.ensure(report_legacy=True, force=True).status == "cpu"
    assert not paddle_data_dir(env).exists()
    assert any(str(paddle_data_dir(env)) in msg for msg in messages)


_FAKE_VERIFY_WORKER_SCRIPT = r"""
import argparse
import json
import os
import socket
import struct


def send_frame(sock, header, payload=b""):
    out = dict(header)
    out["payload_len"] = len(payload)
    raw = json.dumps(out, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw + payload)


def recv_exact(sock, size):
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = sock.recv_into(view[got:])
        if n == 0:
            raise EOFError("eof")
        got += n
    return bytes(buf)


def recv_frame(sock):
    hdr_len = struct.unpack("!I", recv_exact(sock, 4))[0]
    hdr = json.loads(recv_exact(sock, hdr_len).decode("utf-8"))
    payload = recv_exact(sock, hdr.get("payload_len", 0))
    return hdr, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--fd", required=True, type=int)
    args = parser.parse_args()

    record = {
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "custom_env": os.environ.get("KEYFRAME_CUSTOM_TEST_ENV"),
        "ops": ["hello"],
    }
    record_path = os.environ.get("FAKE_VERIFY_RECORD_PATH")
    mode = os.environ.get("FAKE_VERIFY_MODE", "ok")

    def flush_record():
        if record_path:
            tmp = f"{record_path}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
            os.replace(tmp, record_path)

    sock = socket.socket(fileno=args.fd)
    try:
        flush_record()
        send_frame(
            sock,
            {
                "op": "hello",
                "protocol_version": 1,
                "device": args.device,
                "compiled_with_cuda": True,
                "paddle_version": "3.3.1",
                "paddleocr_version": "3.8.0",
                "pid": os.getpid(),
            },
        )
        while True:
            try:
                hdr, payload = recv_frame(sock)
            except EOFError:
                break
            op = hdr.get("op")
            req_id = hdr.get("id")
            record["ops"].append(op)
            if op == "predict":
                record["predict_size"] = [hdr.get("width"), hdr.get("height"), len(payload)]
                flush_record()
                if mode == "model_acq_init":
                    send_frame(
                        sock,
                        {
                            "op": "error",
                            "id": req_id,
                            "phase": "init",
                            "code": "model_acquisition_failed",
                            "message": "URLError: offline model hoster",
                            "effective_device": args.device,
                        },
                    )
                    break
                body = json.dumps([{"text": "KEYFRAME OCR 123", "score": 0.99}]).encode("utf-8")
                send_frame(sock, {"op": "result", "id": req_id}, body)
            elif op == "shutdown":
                flush_record()
                send_frame(sock, {"op": "shutdown", "id": req_id})
                break
    finally:
        sock.close()


if __name__ == "__main__":
    main()
"""


def test_default_verifier_forwards_env_and_handles_init_model_acquisition_after_hello(
    tmp_path, monkeypatch
):
    worker_script = tmp_path / "fake_verify_worker.py"
    worker_script.write_text(_FAKE_VERIFY_WORKER_SCRIPT, encoding="utf-8")
    monkeypatch.setattr("keyframe.paddle_ocr_client._DEFAULT_WORKER_SCRIPT", worker_script)

    ok_record = tmp_path / "ok-record.json"
    ok_env = _xdg_env(
        tmp_path / "ok",
        CUDA_VISIBLE_DEVICES="0",
        KEYFRAME_CUSTOM_TEST_ENV="forwarded-value",
        FAKE_VERIFY_RECORD_PATH=str(ok_record),
        FAKE_VERIFY_MODE="ok",
    )
    ok_mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(python_exec=sys.executable),
        gpu_probe=_gpu_probe,
        environ=ok_env,
    )
    selection = ok_mgr.ensure()

    assert selection.status == "gpu"
    assert selection.changed is True
    observed = json.loads(ok_record.read_text(encoding="utf-8"))
    assert observed["device"] == "gpu:0"
    assert observed["cuda_visible_devices"] == "0"
    assert observed["custom_env"] == "forwarded-value"
    assert observed["ops"][:2] == ["hello", "predict"]
    assert observed["predict_size"] == [320, 96, 320 * 96 * 3]

    # phase="init" model_acquisition_failed after hello must promote without ready.json,
    # raise PaddleSetupError, skip CPU fallback, and avoid paddle-gpu-failure.json.
    acq_record = tmp_path / "acq-record.json"
    acq_env = _xdg_env(
        tmp_path / "acq",
        CUDA_VISIBLE_DEVICES="0",
        KEYFRAME_CUSTOM_TEST_ENV="forwarded-acq",
        FAKE_VERIFY_RECORD_PATH=str(acq_record),
        FAKE_VERIFY_MODE="model_acq_init",
    )
    acq_mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(python_exec=sys.executable),
        gpu_probe=_gpu_probe,
        environ=acq_env,
    )
    with pytest.raises(PaddleSetupError, match="model acquisition failed") as exc_info:
        acq_mgr.ensure()

    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "error"
    assert exc_info.value.result.gpu_failure is None
    gpu_dir = paddle_venv_dir("cu126", environ=acq_env)
    assert (gpu_dir / "bin" / "python").is_file()
    assert not (gpu_dir / "ready.json").exists()
    assert not paddle_venv_dir("cpu", environ=acq_env).exists()
    assert not gpu_failure_marker_path(acq_env).exists()
    acq_observed = json.loads(acq_record.read_text(encoding="utf-8"))
    assert acq_observed["ops"] == ["hello", "predict"]
    assert acq_observed["custom_env"] == "forwarded-acq"


def test_timeout_zero_disables_verifier_timeout_and_uv_timeout_preserves_cache(tmp_path):
    # download_timeout=0 forwards timeout=None to verifier.
    timeouts_arg: list[float | None] = []
    env_arg = _xdg_env(tmp_path / "arg-zero")
    mgr_arg = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(),
        gpu_probe=lambda: NvidiaProbe(reason="no GPU"),
        verifier=lambda _py, _dev, timeout: timeouts_arg.append(timeout),
        environ=env_arg,
        download_timeout=0,
    )
    assert mgr_arg.ensure().status == "cpu"
    assert timeouts_arg == [None]

    # KEYFRAME_PADDLE_TIMEOUT=0 forwards timeout=None to verifier.
    timeouts_env: list[float | None] = []
    env_zero = _xdg_env(tmp_path / "env-zero", KEYFRAME_PADDLE_TIMEOUT="0")
    mgr_env = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(),
        gpu_probe=lambda: NvidiaProbe(reason="no GPU"),
        verifier=lambda _py, _dev, timeout: timeouts_env.append(timeout),
        environ=env_zero,
    )
    assert mgr_env.ensure().status == "cpu"
    assert timeouts_env == [None]

    # uv install timeout raises PaddleSetupError without clearing the uv cache dir.
    env_timeout = _xdg_env(tmp_path / "uv-timeout")
    cache_dir = paddle_uv_cache_dir("cpu", env_timeout)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sentinel = cache_dir / "keep-partial-wheels.bin"
    sentinel.write_text("cached-bytes", encoding="utf-8")

    timeout_mgr = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(timeout_step="paddle"),
        gpu_probe=lambda: NvidiaProbe(reason="no GPU"),
        verifier=lambda *_a: pytest.fail("must not verify after install timeout"),
        environ=env_timeout,
        download_timeout=15.0,
    )
    with pytest.raises(PaddleSetupError, match="timed out"):
        timeout_mgr.ensure()

    assert sentinel.exists(), "uv install timeout must not clear the uv cache dir"
    assert not paddle_venv_dir("cpu", environ=env_timeout).exists()


def test_pip_check_failure_rejects_staged_venv_and_missing_uv_on_gpu_fails_cleanly(tmp_path):
    # uv pip check failure rejects the staged venv without promoting or writing ready.json.
    env_check = _xdg_env(tmp_path / "pip-check")
    mgr_check = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=FakeUvRunner(fail_pip_check=True),
        gpu_probe=lambda: NvidiaProbe(reason="no GPU"),
        verifier=lambda *_a: pytest.fail("must not verify when uv pip check fails"),
        environ=env_check,
    )
    with pytest.raises(PaddleSetupError, match="dependency conflict"):
        mgr_check.ensure()

    cpu_dir = paddle_venv_dir("cpu", environ=env_check)
    assert not cpu_dir.exists()
    assert not (cpu_dir / "ready.json").exists()
    assert list(cpu_dir.parent.glob("*-staging-*")) == []

    # Missing uv on a GPU host fails cleanly without CPU fallback or paddle-gpu-failure.json.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir(parents=True, exist_ok=True)
    env_no_uv = {
        "PATH": str(empty_bin),
        "XDG_DATA_HOME": str(tmp_path / "no-uv" / "data"),
        "XDG_STATE_HOME": str(tmp_path / "no-uv" / "state"),
        "XDG_CACHE_HOME": str(tmp_path / "no-uv" / "cache"),
    }
    no_uv_runner = FakeUvRunner()
    mgr_no_uv = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        runner=no_uv_runner,
        gpu_probe=_gpu_probe,
        verifier=lambda *_a: pytest.fail("must not verify when uv is missing"),
        python_executable=str(tmp_path / "no-uv-py" / "bin" / "python"),
        environ=env_no_uv,
    )
    with pytest.raises(PaddleSetupError, match="uv is unavailable") as exc_info:
        mgr_no_uv.ensure()

    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "error"
    assert exc_info.value.result.gpu_failure is None
    assert no_uv_runner.commands == []
    assert not paddle_venv_dir("cu126", environ=env_no_uv).exists()
    assert not paddle_venv_dir("cpu", environ=env_no_uv).exists()
    assert not gpu_failure_marker_path(env_no_uv).exists()
