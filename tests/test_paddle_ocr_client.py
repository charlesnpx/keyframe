"""Unit, fake-worker, and real-worker protocol tests for isolated PaddleOCR."""

from __future__ import annotations

import ast
import gc
import importlib.util
import json
import os
import signal
import socket
import stat
import sys
import threading
import types
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from keyframe import _paddle_ocr_worker as worker_mod
from keyframe import paddle_ocr_client as client_mod
from keyframe.paddle_ocr_client import (
    PROTOCOL_VERSION,
    PaddleOCRClient,
    PaddleOCRCudaOOMError,
    PaddleOCRRuntimeError,
    make_ocr_smoke_image,
)
from keyframe.stage_scheduler import is_cuda_oom_error


_FAKE_WORKER_SOURCE = r'''
import argparse
import json
import os
import signal
import socket
import struct
import sys
import time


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


def next_action(actions, index):
    if not actions:
        return {"mode": "ok"}
    if index < len(actions):
        return actions[index]
    return actions[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--fd", required=True, type=int)
    args = parser.parse_args()

    cfg = json.loads(os.environ.get("FAKE_OCR_CONFIG", "{}"))
    venv_tag = os.environ.get("FAKE_WORKER_VENV", "default")
    device = args.device
    top1 = bool(device.startswith("gpu:") and os.getenv("KEYFRAME_OCR_TOP1_DIR") and cfg.get("top1"))
    profile = (
        (cfg.get("top1") if top1 else None)
        or cfg.get("profiles", {}).get(f"{venv_tag}:{device}")
        or cfg.get("profiles", {}).get(device)
        or cfg.get("profiles", {}).get(venv_tag)
        or cfg
    )

    if profile.get("noisy_stdout"):
        sys.stdout.write("NOISY C++ BANNER BEFORE HELLO\n" * 4)
        sys.stdout.flush()

    if profile.get("ignore_sigterm"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    record_path = os.environ.get("FAKE_OCR_RECORD_PATH")
    record = {
        "device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "custom_env": os.environ.get("KEYFRAME_CUSTOM_TEST_ENV"),
        "ops": ["hello"],
    }

    def flush_record():
        if record_path:
            tmp = f"{record_path}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
            os.replace(tmp, record_path)

    sock = socket.socket(fileno=args.fd)
    sock.settimeout(None)
    try:
        hello_mode = profile.get("hello_mode", "ok")
        if hello_mode == "sleep":
            time.sleep(float(profile.get("hello_sleep", 2.0)))
        elif hello_mode == "crash":
            os.kill(os.getpid(), signal.SIGKILL)
        elif hello_mode == "eof":
            return int(profile.get("exit_code", 1))
        elif hello_mode == "error":
            send_frame(
                sock,
                {
                    "op": "error",
                    "id": None,
                    "phase": "init",
                    "code": "worker_error",
                    "message": profile.get("hello_message", "startup failure"),
                    "effective_device": device,
                },
            )
            return 1

        flush_record()
        send_frame(
            sock,
            {
                "op": "hello",
                "protocol_version": profile.get("protocol_version", 1),
                "device": device,
                "compiled_with_cuda": profile.get("compiled_with_cuda", True),
                "gpu_top1": top1,
                "paddle_version": "3.3.1",
                "paddleocr_version": "3.8.0",
                "pid": os.getpid(),
            },
        )

        actions = profile.get("predict_actions", [{"mode": "ok"}])
        call_idx = 0
        while True:
            try:
                hdr, payload = recv_frame(sock)
            except EOFError:
                return 0
            op = hdr.get("op")
            req_id = hdr.get("id")
            record["ops"].append(op)
            if op == "shutdown":
                flush_record()
                if profile.get("hang_shutdown"):
                    time.sleep(60.0)
                    return 0
                send_frame(sock, {"op": "shutdown", "id": req_id})
                return 0

            record["predict_size"] = [hdr.get("width"), hdr.get("height"), len(payload)]
            flush_record()
            if profile.get("noisy_stdout"):
                sys.stdout.write(f"NOISY PREDICT {call_idx}\n")
                sys.stdout.flush()

            action = next_action(actions, call_idx)
            call_idx += 1
            mode = action.get("mode", "ok")
            if mode == "error" and (
                (action.get("skip_smoke") and (hdr["width"], hdr["height"]) == (320, 96))
                or (
                    action.get("if_flag_exists")
                    and not os.path.exists(action["if_flag_exists"])
                )
            ):
                mode = "ok"

            if mode == "ok":
                items = action.get(
                    "items",
                    [{"text": f"{venv_tag}:{device}:{hdr['width']}x{hdr['height']}", "score": 0.95}],
                )
                body = json.dumps(items).encode("utf-8")
                resp_id = action.get("resp_id", req_id)
                send_frame(sock, {"op": "result", "id": resp_id}, body)
            elif mode == "raw_result":
                body = action["raw_body"].encode("utf-8")
                send_frame(sock, {"op": "result", "id": req_id}, body)
            elif mode == "error":
                send_frame(
                    sock,
                    {
                        "op": "error",
                        "id": action.get("resp_id", req_id),
                        "phase": action.get("phase", "predict"),
                        "code": action.get("code", "worker_error"),
                        "message": action.get("message", "simulated failure"),
                        "effective_device": device,
                    },
                )
            elif mode == "crash":
                os.kill(os.getpid(), signal.SIGKILL)
            elif mode == "sleep":
                time.sleep(float(action.get("seconds", 2.0)))
                items = action.get("items", [{"text": "after-sleep", "score": 0.9}])
                send_frame(sock, {"op": "result", "id": req_id}, json.dumps(items).encode("utf-8"))
    finally:
        sock.close()


if __name__ == "__main__":
    raise SystemExit(main())
'''


def write_fake_paddle_worker(tmp_path: Path) -> Path:
    script = tmp_path / "fake_paddle_worker.py"
    script.write_text(_FAKE_WORKER_SOURCE, encoding="utf-8")
    return script


@pytest.fixture
def fake_worker(tmp_path: Path) -> Path:
    return write_fake_paddle_worker(tmp_path)


def make_fake_venv_python(tmp_path: Path, name: str, venv_tag: str) -> Path:
    wrapper = tmp_path / name
    wrapper.write_text(
        f'#!/bin/sh\nFAKE_WORKER_VENV="{venv_tag}" exec "{sys.executable}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


def fake_worker_env(config: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env["FAKE_OCR_CONFIG"] = json.dumps(config)
    return env


_make_venv_python_wrapper = make_fake_venv_python
_worker_env = fake_worker_env


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sample_rgb(width: int = 32, height: int = 16) -> np.ndarray:
    return np.full((height, width, 3), 127, dtype=np.uint8)


# ── Partition 1: Happy path, PIL & ndarray normalization, stdout isolation, empty [] ──


def test_happy_path_verify_predict_stdout_isolation_and_empty_result(
    fake_worker: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = {
        "noisy_stdout": True,
        "compiled_with_cuda": True,
        "predict_actions": [
            {"mode": "ok", "items": [{"text": "SMOKE", "score": 0.99}]},
            {"mode": "ok", "items": [{"text": "PIL RGBA", "score": 0.88}]},
            {"mode": "ok", "items": [{"text": "NDARRAY SLICE", "score": 0.77}]},
            {"mode": "ok", "items": []},
        ],
    }
    with PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env(cfg),
    ) as client:
        assert client.verify() == [{"text": "SMOKE", "score": 0.99}]
        assert client.is_alive
        assert client.pid is not None
        assert client.hello_info is not None
        assert client.hello_info["protocol_version"] == PROTOCOL_VERSION
        assert client.hello_info["compiled_with_cuda"] is True

        pil_rgba = Image.new("RGBA", (24, 12), (10, 20, 30, 255))
        assert client.predict(pil_rgba) == [{"text": "PIL RGBA", "score": 0.88}]

        non_contig = _sample_rgb(20, 10)[:, ::-1, :]
        assert not non_contig.flags["C_CONTIGUOUS"]
        assert client.predict(non_contig) == [{"text": "NDARRAY SLICE", "score": 0.77}]

        assert client.predict(_sample_rgb()) == []
        worker_pid = client.pid

    assert not client.is_alive
    assert client.pid is None
    assert not _is_pid_alive(worker_pid)
    assert capsys.readouterr().out == ""


# ── Partition 2: Protocol validation ──


def test_protocol_validation(fake_worker: Path) -> None:
    # Incompatible protocol_version
    with PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env({"protocol_version": 99}),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError, match="protocol_version"):
            client.verify()
        assert not client.is_alive

    # gpu:0 with compiled_with_cuda=False rejected (no fallback)
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        allow_fallback=False,
        env=_worker_env({"compiled_with_cuda": False}),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError, match="not compiled with CUDA"):
            client.verify()
        assert not client.is_alive

    # Mismatched response id rejected and worker reaped
    with PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env({"predict_actions": [{"mode": "ok", "resp_id": 999}]}),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError, match="id mismatch"):
            client.predict(_sample_rgb())
        assert not client.is_alive

    # Non-finite score (NaN / Inf) rejected and worker reaped
    for raw_body in ('[{"text":"x","score":NaN}]', '[{"text":"x","score":Infinity}]'):
        with PaddleOCRClient(
            sys.executable,
            device="cpu",
            worker_script=fake_worker,
            env=_worker_env({"predict_actions": [{"mode": "raw_result", "raw_body": raw_body}]}),
        ) as client:
            with pytest.raises(PaddleOCRRuntimeError, match="non-finite"):
                client.predict(_sample_rgb())
            assert not client.is_alive


# ── Partition 3: Local & worker invalid_input do not fallback or reap worker ──


def test_invalid_input_preserves_live_gpu_worker_without_fallback(fake_worker: Path) -> None:
    fallback_events: list[tuple[str, str]] = []
    cfg = {
        "compiled_with_cuda": True,
        "predict_actions": [
            {"mode": "ok", "items": [{"text": "ok-1", "score": 0.9}]},
            {"mode": "error", "code": "invalid_input", "phase": "predict", "message": "bad dims"},
            {"mode": "ok", "items": [{"text": "ok-2", "score": 0.9}]},
        ],
    }
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg),
    ) as client:
        assert client.verify() == [{"text": "ok-1", "score": 0.9}]
        original_pid = client.pid
        assert original_pid is not None

        for bad_input in (
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
            "not-an-image",
            np.broadcast_to(np.zeros((1, 1, 3), dtype=np.uint8), (7000, 7000, 3)),
        ):
            with pytest.raises(PaddleOCRRuntimeError) as local_exc:
                client.predict(bad_input)
            assert local_exc.value.code == "invalid_input"
            assert local_exc.value.phase == "predict"
            assert local_exc.value.effective_device == "gpu:0"
            assert client.pid == original_pid
            assert client.device == "gpu:0"
            assert fallback_events == []

        with pytest.raises(PaddleOCRRuntimeError) as exc_info:
            client.predict(_sample_rgb())
        assert exc_info.value.code == "invalid_input"
        assert client.pid == original_pid
        assert client.device == "gpu:0"
        assert fallback_events == []

        assert client.predict(_sample_rgb()) == [{"text": "ok-2", "score": 0.9}]
        assert client.pid == original_pid


# ── Partition 4: model_acquisition_failed never falls back or calls on_gpu_fallback ──


def test_model_acquisition_failed_no_fallback_and_no_callback(fake_worker: Path) -> None:
    fallback_events: list[tuple[str, str]] = []
    ensure_cpu_calls = 0

    def ensure_cpu() -> Path:
        nonlocal ensure_cpu_calls
        ensure_cpu_calls += 1
        return Path(sys.executable)

    cfg = {
        "compiled_with_cuda": True,
        "predict_actions": [
            {
                "mode": "error",
                "phase": "init",
                "code": "model_acquisition_failed",
                "message": "URLError: Name or service not known",
            }
        ],
    }
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        ensure_cpu_worker=ensure_cpu,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError) as exc_info:
            client.verify()
        assert exc_info.value.code == "model_acquisition_failed"
        assert exc_info.value.phase == "init"
        assert exc_info.value.effective_device == "gpu:0"
        assert client.device == "gpu:0"
        assert not client.is_alive
        assert fallback_events == []
        assert ensure_cpu_calls == 0


# ── Partition 5: cuda_oom propagation vs mid-run fallback ──


def test_cuda_oom_propagate_and_midrun_cpu_fallback(fake_worker: Path) -> None:
    fallback_events: list[tuple[str, str]] = []
    cfg = {
        "profiles": {
            "gpu:0": {
                "compiled_with_cuda": True,
                "predict_actions": [
                    {"mode": "ok", "items": [{"text": "frame-1", "score": 0.95}]},
                    {
                        "mode": "error",
                        "phase": "predict",
                        "code": "cuda_oom",
                        "message": "ResourceExhaustedError: Out of memory error on GPU",
                    },
                ],
            },
            "cpu": {
                "compiled_with_cuda": True,
                "predict_actions": [
                    {"mode": "ok", "items": [{"text": "cpu-smoke", "score": 0.91}]},
                    {"mode": "ok", "items": [{"text": "frame-2-cpu", "score": 0.92}]},
                ],
            },
        }
    }

    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        propagate_cuda_oom=True,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg),
    ) as client:
        assert client.predict(_sample_rgb()) == [{"text": "frame-1", "score": 0.95}]
        with pytest.raises(PaddleOCRCudaOOMError) as exc_info:
            client.predict(_sample_rgb())
        assert "CUDA out of memory" in str(exc_info.value)
        assert is_cuda_oom_error(exc_info.value)
        assert exc_info.value.code == "cuda_oom"
        assert client.device == "gpu:0"
        assert not client.is_alive
        assert fallback_events == []

    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        propagate_cuda_oom=False,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg),
    ) as client:
        assert client.predict(_sample_rgb()) == [{"text": "frame-1", "score": 0.95}]
        assert client.predict(_sample_rgb()) == [{"text": "frame-2-cpu", "score": 0.92}]
        assert client.device == "cpu"
        assert client.gpu_fallback_reason is not None
        assert fallback_events == []


# ── Partition 6: GPU fallback chain (same venv -> cpu venv -> error) & F-04 boundary ──


@pytest.mark.parametrize(
    "gpu_profile",
    [
        {"hello_mode": "crash"},
        {"compiled_with_cuda": True, "predict_actions": [{"mode": "error", "message": "cudnn fail"}]},
        {"compiled_with_cuda": True, "predict_actions": [{"mode": "sleep", "seconds": 5.0}]},
    ],
    ids=["hello-crash", "first-predict-worker-error", "first-predict-timeout"],
)
def test_gpu_fallback_reuses_gpu_venv_cpu_and_notifies_callback(
    fake_worker: Path,
    gpu_profile: dict[str, Any],
) -> None:
    fallback_events: list[tuple[str, str]] = []
    ensure_cpu_calls = 0

    def ensure_cpu() -> Path:
        nonlocal ensure_cpu_calls
        ensure_cpu_calls += 1
        return Path(sys.executable)

    cfg = {
        "profiles": {
            "gpu:0": gpu_profile,
            "cpu": {
                "compiled_with_cuda": True,
                "predict_actions": [
                    {"mode": "ok", "items": [{"text": "cpu-smoke", "score": 0.9}]},
                    {"mode": "ok", "items": [{"text": "cpu-retried", "score": 0.94}]},
                ],
            },
        }
    }
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        timeout=0.35,
        ensure_cpu_worker=ensure_cpu,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg),
    ) as client:
        result = client.predict(_sample_rgb())
        assert result == [{"text": "cpu-retried", "score": 0.94}]
        assert client.device == "cpu"
        assert client.gpu_fallback_reason is not None
        assert len(fallback_events) == 1
        assert ensure_cpu_calls == 0


def test_gpu_fallback_escalates_to_ensure_cpu_worker_and_fails_cleanly_when_all_fail(
    tmp_path: Path,
    fake_worker: Path,
) -> None:
    gpu_py = _make_venv_python_wrapper(tmp_path, "gpu-python", "gpuvenv")
    cpu_py = _make_venv_python_wrapper(tmp_path, "cpu-python", "cpuvenv")
    fallback_events: list[tuple[str, str]] = []
    ensure_calls = 0

    def ensure_cpu() -> Path:
        nonlocal ensure_calls
        ensure_calls += 1
        return cpu_py

    cfg_step3_ok = {
        "profiles": {
            "gpuvenv:gpu:0": {"hello_mode": "eof", "exit_code": 1},
            "gpuvenv:cpu": {"hello_mode": "error", "hello_message": "broken libpaddle.so"},
            "cpuvenv:cpu": {
                "compiled_with_cuda": False,
                "predict_actions": [
                    {"mode": "ok", "items": [{"text": "cpuvenv-smoke", "score": 0.95}]},
                ],
            },
        }
    }
    with PaddleOCRClient(
        gpu_py,
        device="gpu:0",
        worker_script=fake_worker,
        ensure_cpu_worker=ensure_cpu,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env(cfg_step3_ok),
    ) as client:
        assert client.verify() == [{"text": "cpuvenv-smoke", "score": 0.95}]
        assert client.device == "cpu"
        assert client.worker_python == str(cpu_py)
        assert ensure_calls == 1
        assert len(fallback_events) == 1

    cfg_all_fail = {
        "profiles": {
            "gpuvenv:gpu:0": {"hello_mode": "error", "hello_message": "gpu boom"},
            "gpuvenv:cpu": {"hello_mode": "error", "hello_message": "same-venv cpu boom"},
            "cpuvenv:cpu": {"hello_mode": "error", "hello_message": "dedicated cpu boom"},
        }
    }
    with PaddleOCRClient(
        gpu_py,
        device="gpu:0",
        worker_script=fake_worker,
        ensure_cpu_worker=lambda: cpu_py,
        env=_worker_env(cfg_all_fail),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError) as exc_info:
            client.verify()
        msg = str(exc_info.value)
        assert "gpu boom" in msg
        assert "same-venv cpu boom" in msg
        assert "dedicated cpu boom" in msg
        assert not client.is_alive


def test_gpu_fallback_smoke_ok_retry_fail_does_not_call_ensure_cpu_worker(
    fake_worker: Path,
) -> None:
    ensure_calls = 0

    def ensure_cpu() -> Path:
        nonlocal ensure_calls
        ensure_calls += 1
        return Path(sys.executable)

    cfg = {
        "profiles": {
            "gpu:0": {"hello_mode": "error", "hello_message": "gpu init fail"},
            "cpu": {
                "compiled_with_cuda": True,
                "predict_actions": [
                    {"mode": "ok", "items": [{"text": "cpu-smoke", "score": 0.95}]},
                    {"mode": "error", "code": "worker_error", "message": "retry frame boom"},
                ],
            },
        }
    }
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        ensure_cpu_worker=ensure_cpu,
        env=_worker_env(cfg),
    ) as client:
        with pytest.raises(PaddleOCRRuntimeError, match="retry frame boom"):
            client.predict(_sample_rgb())
        assert ensure_calls == 0
        assert not client.is_alive


# ── Partition 7: Dangling worker_python propagates FileNotFoundError directly (F-03) ──


def test_dangling_worker_python_propagates_file_not_found_without_fallback(
    tmp_path: Path,
    fake_worker: Path,
) -> None:
    dangling_py = tmp_path / "dangling-python"
    dangling_py.symlink_to(tmp_path / "does-not-exist-python")
    ensure_calls = 0
    fallback_events: list[tuple[str, str]] = []

    def ensure_cpu() -> Path:
        nonlocal ensure_calls
        ensure_calls += 1
        return Path(sys.executable)

    with PaddleOCRClient(
        dangling_py,
        device="gpu:0",
        worker_script=fake_worker,
        ensure_cpu_worker=ensure_cpu,
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
    ) as client:
        with pytest.raises(FileNotFoundError):
            client.verify()
        assert ensure_calls == 0
        assert fallback_events == []
        assert client.device == "gpu:0"
        assert not client.is_alive


def test_dangling_worker_python_reprovision_single_retry_and_second_oserror(
    tmp_path: Path,
    fake_worker: Path,
) -> None:
    dangling_py = tmp_path / "dangling-python"
    dangling_py.symlink_to(tmp_path / "does-not-exist-python")
    still_dangling_py = tmp_path / "still-dangling-python"
    still_dangling_py.symlink_to(tmp_path / "still-does-not-exist")
    repaired_py = _make_venv_python_wrapper(tmp_path, "repaired-py", "repaired")

    reprovision_devices: list[str] = []
    fallback_events: list[tuple[str, str]] = []

    with PaddleOCRClient(
        dangling_py,
        device="gpu:0",
        worker_script=fake_worker,
        reprovision_worker=lambda dev: (reprovision_devices.append(dev), repaired_py)[1],
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env({"compiled_with_cuda": True}),
    ) as client:
        result = client.predict(_sample_rgb(20, 10))
        assert result == [{"text": "repaired:gpu:0:20x10", "score": 0.95}]
        assert reprovision_devices == ["gpu:0"]
        assert client.worker_python == str(repaired_py)
        assert client.device == "gpu:0"
        assert fallback_events == []

    reprovision_devices.clear()
    with PaddleOCRClient(
        dangling_py,
        device="gpu:0",
        worker_script=fake_worker,
        reprovision_worker=lambda dev: (reprovision_devices.append(dev), still_dangling_py)[1],
        on_gpu_fallback=lambda phase, reason: fallback_events.append((phase, reason)),
        env=_worker_env({"compiled_with_cuda": True}),
    ) as client:
        with pytest.raises(FileNotFoundError):
            client.verify()
        assert reprovision_devices == ["gpu:0"]
        assert fallback_events == []
        assert client.device == "gpu:0"
        assert not client.is_alive


# ── Partition 8: timeout=0 disables deadlines ──


def test_timeout_zero_disables_deadlines(fake_worker: Path) -> None:
    cfg = {
        "hello_mode": "sleep",
        "hello_sleep": 0.05,
        "predict_actions": [
            {"mode": "sleep", "seconds": 0.05, "items": [{"text": "ok", "score": 1.0}]}
        ],
    }
    with PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        timeout=0,
        env=_worker_env(cfg),
    ) as client:
        assert client._timeout is None
        assert client._hello_timeout is None
        assert client.predict(_sample_rgb()) == [{"text": "ok", "score": 1.0}]
        assert client._sock is not None
        assert client._sock.gettimeout() is None


# ── Partition 9: Forced killpg teardown, mid-run crash, and cancellation (F-01) ──


def test_hanging_shutdown_killpg_and_midrun_crash_reap(
    fake_worker: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_mod, "DEFAULT_SHUTDOWN_GRACE", 0.15)
    cfg_hang = {
        "ignore_sigterm": True,
        "hang_shutdown": True,
        "predict_actions": [{"mode": "ok", "items": [{"text": "alive", "score": 0.9}]}],
    }
    client = PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env(cfg_hang),
    )
    client.verify()
    hung_pid = client.pid
    assert hung_pid is not None
    client.close()
    assert not client.is_alive
    assert client.pid is None
    assert not _is_pid_alive(hung_pid)
    client.close()

    cfg_crash = {
        "compiled_with_cuda": True,
        "predict_actions": [
            {"mode": "ok", "items": [{"text": "first", "score": 0.9}]},
            {"mode": "crash"},
        ],
    }
    with PaddleOCRClient(
        sys.executable,
        device="gpu:0",
        worker_script=fake_worker,
        env=_worker_env(cfg_crash),
    ) as client2:
        assert client2.predict(_sample_rgb()) == [{"text": "first", "score": 0.9}]
        crashed_pid = client2.pid
        assert crashed_pid is not None
        with pytest.raises(PaddleOCRRuntimeError):
            client2.predict(_sample_rgb())
        assert not client2.is_alive
        assert client2.pid is None
        assert not _is_pid_alive(crashed_pid)


def test_keyboard_interrupt_cancellation_reaps_worker(
    fake_worker: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_ki(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt("simulated ctrl-c")

    # Interrupt during predict()
    client1 = PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env({"predict_actions": [{"mode": "ok"}]}),
    )
    client1.verify()
    pid1 = client1.pid
    assert pid1 is not None
    with monkeypatch.context() as mp:
        mp.setattr(client_mod, "_recv_frame", _raise_ki)
        with pytest.raises(KeyboardInterrupt):
            client1.predict(_sample_rgb())
    assert not client1.is_alive
    assert client1.pid is None
    assert not _is_pid_alive(pid1)

    # Interrupt during close()
    client2 = PaddleOCRClient(
        sys.executable,
        device="cpu",
        worker_script=fake_worker,
        env=_worker_env({"predict_actions": [{"mode": "ok"}]}),
    )
    client2.verify()
    pid2 = client2.pid
    assert pid2 is not None
    with monkeypatch.context() as mp:
        mp.setattr(client_mod, "_recv_frame", _raise_ki)
        with pytest.raises(KeyboardInterrupt):
            client2.close()
    assert not client2.is_alive
    assert client2.pid is None
    assert not _is_pid_alive(pid2)


# ── Partition 10: Unspawned client GC emits no unraisable exception (Eco-4) ──


def test_unspawned_client_gc_emits_no_unraisable(monkeypatch: pytest.MonkeyPatch) -> None:
    unraisables: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda args: unraisables.append(args))

    client = PaddleOCRClient(sys.executable, device="cpu")
    del client
    gc.collect()

    assert unraisables == []


# ── Partition 11: Real _paddle_ocr_worker.main() end-to-end over socketpair (F-05) ──


def test_real_worker_main_end_to_end_over_socketpair(monkeypatch: pytest.MonkeyPatch) -> None:
    init_calls: list[dict[str, Any]] = []
    predict_call_count = 0

    class _StubPaddleOCR:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)

        def predict(self, image: np.ndarray) -> Any:
            nonlocal predict_call_count
            predict_call_count += 1
            if predict_call_count == 1:
                assert image.shape == (2, 4, 3)
                assert image.dtype == np.uint8
                return iter([
                    {"rec_texts": ["HELLO", "BAD"], "rec_scores": [0.95, float("nan")]},
                ])
            raise RuntimeError("stub engine failure")

    stub_paddle = types.ModuleType("paddle")
    stub_paddle.__version__ = "3.3.1"  # type: ignore[attr-defined]
    stub_paddle.is_compiled_with_cuda = lambda: False  # type: ignore[attr-defined]

    stub_paddleocr = types.ModuleType("paddleocr")
    stub_paddleocr.__version__ = "3.8.0"  # type: ignore[attr-defined]
    stub_paddleocr.PaddleOCR = _StubPaddleOCR  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "paddle", stub_paddle)
    monkeypatch.setitem(sys.modules, "paddleocr", stub_paddleocr)
    monkeypatch.setattr(worker_mod, "_configure_pdeathsig", lambda: None)
    for var in (
        "FLAGS_use_mkldnn",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child_fd = child_sock.detach()
    result_box: dict[str, int] = {}

    def _run_worker() -> None:
        result_box["rc"] = worker_mod.main(["--device", "cpu", "--fd", str(child_fd)])

    thread = threading.Thread(target=_run_worker, daemon=True)
    thread.start()
    try:
        # 1. hello arrives before PaddleOCR is instantiated (lazy init)
        hello_hdr, hello_payload = client_mod._recv_frame(parent_sock)
        assert hello_hdr["op"] == "hello"
        assert hello_hdr["protocol_version"] == PROTOCOL_VERSION
        assert hello_hdr["device"] == "cpu"
        assert hello_hdr["compiled_with_cuda"] is False
        assert hello_hdr["paddle_version"] == "3.3.1"
        assert hello_hdr["paddleocr_version"] == "3.8.0"
        assert hello_payload == b""
        assert init_calls == []

        # 2. First valid predict instantiates PaddleOCR with exact kwargs
        frame = np.zeros((2, 4, 3), dtype=np.uint8)
        client_mod._send_frame(
            parent_sock,
            {"op": "predict", "id": 1, "width": 4, "height": 2},
            memoryview(frame).cast("B"),
        )
        res_hdr, res_payload = client_mod._recv_frame(parent_sock)
        assert res_hdr["op"] == "result"
        assert res_hdr["id"] == 1
        assert json.loads(res_payload.decode("utf-8")) == [{"text": "HELLO", "score": 0.95}]
        assert init_calls == [
            {
                "lang": "en",
                "device": "cpu",
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                "cpu_threads": 2,
                "text_recognition_batch_size": 16,
                "enable_mkldnn": False,
            }
        ]

        # 3. invalid_input keeps worker loop alive
        client_mod._send_frame(
            parent_sock,
            {"op": "predict", "id": 2, "width": 0, "height": 2},
            b"",
        )
        inv_hdr, _ = client_mod._recv_frame(parent_sock)
        assert inv_hdr["op"] == "error"
        assert inv_hdr["id"] == 2
        assert inv_hdr["code"] == "invalid_input"
        assert inv_hdr["phase"] == "predict"

        # 4. Runtime error inside predict returns structured error
        client_mod._send_frame(
            parent_sock,
            {"op": "predict", "id": 3, "width": 4, "height": 2},
            memoryview(frame).cast("B"),
        )
        err_hdr, _ = client_mod._recv_frame(parent_sock)
        assert err_hdr["op"] == "error"
        assert err_hdr["id"] == 3
        assert err_hdr["code"] == "worker_error"
        assert err_hdr["phase"] == "predict"
        assert "stub engine failure" in err_hdr["message"]

        # 5. Graceful shutdown
        client_mod._send_frame(parent_sock, {"op": "shutdown", "id": 4})
        shut_hdr, _ = client_mod._recv_frame(parent_sock)
        assert shut_hdr["op"] == "shutdown"
        assert shut_hdr["id"] == 4
    finally:
        parent_sock.close()
        thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert result_box["rc"] == 0


# ── Partition 12: Worker helpers & strict isolation AST check ──


def test_worker_helpers_and_strict_import_isolation() -> None:
    worker_path = Path(worker_mod.__file__)
    tree = ast.parse(worker_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in {"keyframe", "PIL"}, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports forbidden in standalone worker"
            root = (node.module or "").split(".", 1)[0]
            assert root not in {"keyframe", "PIL"}, f"forbidden from-import: {node.module}"

    env_high = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "bad"}
    assert worker_mod._configure_runtime_env(env_high) == 2
    assert env_high["FLAGS_use_mkldnn"] == "0"
    assert env_high["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] == "True"
    assert env_high["OMP_NUM_THREADS"] == "2"
    assert env_high["OPENBLAS_NUM_THREADS"] == "1"
    assert env_high["MKL_NUM_THREADS"] == "2"

    env_one = {"OMP_NUM_THREADS": "1"}
    assert worker_mod._configure_runtime_env(env_one) == 1
    assert env_one["OPENBLAS_NUM_THREADS"] == "1"
    assert env_one["MKL_NUM_THREADS"] == "1"

    cpu_kw = worker_mod._build_paddle_ocr_kwargs("cpu", 2)
    assert cpu_kw == {
        "lang": "en",
        "device": "cpu",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "cpu_threads": 2,
        "text_recognition_batch_size": 16,
        "enable_mkldnn": False,
    }
    gpu_kw = worker_mod._build_paddle_ocr_kwargs("gpu:0", 2)
    assert "enable_mkldnn" not in gpu_kw
    assert gpu_kw["device"] == "gpu:0"

    assert worker_mod._map_exception_code(worker_mod._InvalidInputError("bad")) == "invalid_input"
    assert (
        worker_mod._map_exception_code(urllib.error.URLError("offline"))
        == "model_acquisition_failed"
    )
    chained_net = RuntimeError("wrapper")
    chained_net.__cause__ = ConnectionResetError("reset")
    assert worker_mod._map_exception_code(chained_net) == "model_acquisition_failed"
    assert (
        worker_mod._map_exception_code(RuntimeError("CUDA failed to download? no: cuda error"))
        == "worker_error"
    )
    assert worker_mod._map_exception_code(ImportError("no module")) == "worker_error"
    assert worker_mod._map_exception_code(MemoryError()) == "cuda_oom"
    assert (
        worker_mod._map_exception_code(RuntimeError("ResourceExhaustedError: Out of memory error on GPU"))
        == "cuda_oom"
    )
    assert (
        worker_mod._map_exception_code(RuntimeError("cudaErrorMemoryAllocation"))
        == "cuda_oom"
    )
    assert len(worker_mod._format_error_message(RuntimeError("x" * 5000))) <= 2048

    class _ObjResult:
        def __init__(self, res: dict[str, Any]) -> None:
            self.res = res

    extracted = worker_mod._extract_ocr_items(
        iter([
            {"rec_texts": ["hello", "bad-nan", "low"], "rec_scores": [0.95, float("nan"), 0.4]},
            _ObjResult({"rec_texts": ["world"], "rec_scores": [np.float32(0.8)]}),
        ])
    )
    assert len(extracted) == 3
    assert extracted[0] == {"text": "hello", "score": 0.95}
    assert extracted[1] == {"text": "low", "score": 0.4}
    assert extracted[2]["text"] == "world"
    assert abs(extracted[2]["score"] - 0.8) < 1e-6
    assert worker_mod._extract_ocr_items([{"rec_texts": [], "rec_scores": []}]) == []

    smoke = make_ocr_smoke_image()
    assert smoke.shape == (96, 320, 3)
    assert smoke.dtype == np.uint8
    assert smoke.flags["C_CONTIGUOUS"]

    if importlib.util.find_spec("paddle") is None:
        with PaddleOCRClient(
            sys.executable,
            device="cpu",
            allow_fallback=False,
        ) as real_client:
            with pytest.raises(PaddleOCRRuntimeError) as exc_info:
                real_client.verify()
            assert exc_info.value.phase == "init"
            assert exc_info.value.code == "worker_error"
            assert not real_client.is_alive


@pytest.mark.parametrize("verify", [True, False])
def test_graph_worker_failure_retries_stock_gpu_before_cpu(fake_worker, tmp_path, capsys, verify):
    events = []
    env = fake_worker_env({"top1": {"predict_actions": [{"mode": "error"}]}})
    env["KEYFRAME_OCR_TOP1_DIR"] = str(tmp_path)
    with PaddleOCRClient(
        sys.executable, "gpu:0", worker_script=fake_worker, env=env,
        on_gpu_fallback=lambda *args: events.append(args),
    ) as client:
        rows = client.verify() if verify else client.predict(_sample_rgb())
        assert rows[0]["text"] == ("default:gpu:0:320x96" if verify else "default:gpu:0:32x16")
        assert not client.hello_info["gpu_top1"]
        assert client.device == "gpu:0" and not events
        assert client.predict(_sample_rgb())[0]["text"] == "default:gpu:0:32x16"
    assert env["KEYFRAME_OCR_TOP1_DIR"] == str(tmp_path)
    assert capsys.readouterr().err.count("retrying standard OCR") == 1


def test_stock_gpu_failure_after_top1_keeps_normal_fallback(fake_worker, tmp_path):
    events = []
    env = fake_worker_env({
        "top1": {"predict_actions": [{"mode": "error", "message": "graph failure"}]},
        "profiles": {"gpu:0": {"predict_actions": [{"mode": "error", "message": "stock failure"}]}},
    })
    env["KEYFRAME_OCR_TOP1_DIR"] = str(tmp_path)
    with PaddleOCRClient(
        sys.executable, "gpu:0", worker_script=fake_worker, env=env,
        on_gpu_fallback=lambda *args: events.append(args),
    ) as client:
        assert client.verify()[0]["text"] == "default:cpu:320x96"
        assert client.device == "cpu" and len(events) == 1
        assert "stock failure" in events[0][1]


@pytest.mark.parametrize("case", ["strict", "mid_run", "invalid_input", "model_acquisition_failed", "cuda_oom"])
def test_top1_retry_only_before_results_and_for_worker_errors(fake_worker, tmp_path, case):
    actions = [{"mode": "ok"}] if case == "mid_run" else []
    code = "worker_error" if case in ("strict", "mid_run") else case
    actions.append({"mode": "error", "code": code})
    env = fake_worker_env({"top1": {"predict_actions": actions}})
    env["KEYFRAME_OCR_TOP1_DIR"] = str(tmp_path)
    with PaddleOCRClient(
        sys.executable, "gpu:0", worker_script=fake_worker, env=env,
        allow_fallback=case != "strict", propagate_cuda_oom=True,
    ) as client:
        if case == "mid_run":
            client.predict(_sample_rgb())
        with pytest.raises(PaddleOCRRuntimeError) as info:
            client.predict(_sample_rgb())
        assert info.value.code == code and client.hello_info["gpu_top1"]


def test_environment_verification_checks_standard_gpu_independently(fake_worker, tmp_path, monkeypatch):
    from keyframe.paddle_runtime import _verify_worker_with_client

    monkeypatch.setattr(client_mod, "_DEFAULT_WORKER_SCRIPT", fake_worker)
    env = fake_worker_env({"top1": {"predict_actions": [{"mode": "error"}]}})
    env["KEYFRAME_OCR_TOP1_DIR"] = str(tmp_path)
    _verify_worker_with_client(Path(sys.executable), "gpu:0", 5.0, env)
    assert env["KEYFRAME_OCR_TOP1_DIR"] == str(tmp_path)
