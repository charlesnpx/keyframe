from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from keyframe import cli
from keyframe.paddle_ocr_client import DEFAULT_PREDICT_TIMEOUT
from keyframe.paddle_runtime import (
    PADDLE_VERSION,
    PADDLEOCR_VERSION,
    STATE_SCHEMA_VERSION,
    PaddleSetupError,
    PaddleVenvManager,
    PaddleWorkerSelection,
    _PaddleCommandTimeoutError,
    resolve_paddle_timeout,
)
from keyframe.stage_scheduler import (
    GIB,
    RuntimeResources,
    StageScheduler,
    diarization_demand,
    frame_demand,
)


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
    result = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="cpu",
        cuda_flavor=None,
        worker_python="/tmp/paddle-venv/bin/python",
        venv_dir="/tmp/paddle-venv",
        changed=True,
        reason="no GPU",
        gpu_failure=None,
    )
    observed = {}

    def fake_ensure(self, force=False, report_legacy=False):
        observed["force"] = force
        observed["report_legacy"] = report_legacy
        self.progress("Installing paddlepaddle (progress)")
        return result

    monkeypatch.setattr(
        "keyframe.paddle_runtime.PaddleVenvManager.ensure",
        fake_ensure,
    )

    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False, timeout=None)) == 0
    assert observed == {"force": False, "report_legacy": True}
    captured = capsys.readouterr()
    assert "Installing paddlepaddle (progress)" in captured.err
    payload = json.loads(captured.out)
    assert set(payload) == {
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
    assert payload["schema_version"] == STATE_SCHEMA_VERSION == 2
    assert payload["status"] == "cpu"
    assert payload["worker_python"] == "/tmp/paddle-venv/bin/python"
    assert payload["venv_dir"] == "/tmp/paddle-venv"


def test_setup_paddle_human_output_and_darwin_unsupported_exit_zero(monkeypatch, capsys):
    gpu_result = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python="/data/paddle-venv/bin/python",
        venv_dir="/data/paddle-venv",
        changed=False,
        reason="selected RTX 4090 with cu126",
    )
    monkeypatch.setattr(
        "keyframe.paddle_runtime.PaddleVenvManager.ensure",
        lambda self, force=False, report_legacy=False: gpu_result,
    )

    assert cli.cmd_setup_paddle(SimpleNamespace(json=False, force=False, timeout=None)) == 0
    out = capsys.readouterr().out
    assert "Paddle runtime: gpu" in out
    assert f"PaddleOCR: {PADDLEOCR_VERSION}" in out
    assert "Venv dir: /data/paddle-venv" in out
    assert "Worker python: /data/paddle-venv/bin/python" in out
    assert "Runtime dir:" not in out

    # Darwin arm64 reports status="unsupported" and exits 0 cleanly.
    unsupported = PaddleWorkerSelection(
        status="unsupported",
        reason="isolated PaddleOCR worker supports Linux x86-64 only (detected Darwin arm64)",
    )
    monkeypatch.setattr(
        "keyframe.paddle_runtime.PaddleVenvManager.ensure",
        lambda self, force=False, report_legacy=False: unsupported,
    )
    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False, timeout=None)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unsupported"


def test_setup_paddle_returns_nonzero_for_setup_error(monkeypatch, capsys):
    result = PaddleWorkerSelection(
        status="error",
        reason="offline",
    )

    def fail(self, force=False, report_legacy=False):
        raise PaddleSetupError("offline", result)

    monkeypatch.setattr("keyframe.paddle_runtime.PaddleVenvManager.ensure", fail)

    assert cli.cmd_setup_paddle(SimpleNamespace(json=True, force=False, timeout=None)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_setup_paddle_cli_timeout_and_force_flags(monkeypatch):
    parser = cli._build_setup_paddle_parser()
    parsed_cli = parser.parse_args(["--timeout", "900", "--force"])
    assert parsed_cli.timeout == 900.0
    assert parsed_cli.force is True
    parsed_zero = parser.parse_args(["--timeout", "0"])
    assert parsed_zero.timeout == 0.0
    assert parsed_zero.force is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--timeout", "-1"])

    captured = {}

    def fake_ensure(self, force=False, report_legacy=False):
        captured["download_timeout"] = self.download_timeout
        captured["verify_timeout"] = self.verify_timeout
        captured["force"] = force
        captured["report_legacy"] = report_legacy
        return PaddleWorkerSelection(
            status="cpu",
            distribution="paddlepaddle",
            version=PADDLE_VERSION,
            paddleocr_version=PADDLEOCR_VERSION,
            ocr_device="cpu",
            worker_python="/tmp/venv/bin/python",
            venv_dir="/tmp/venv",
            reason="ok",
        )

    monkeypatch.setenv("KEYFRAME_PADDLE_TIMEOUT", "1800")
    monkeypatch.setattr("keyframe.paddle_runtime.PaddleVenvManager.ensure", fake_ensure)

    assert cli.cmd_setup_paddle(parsed_cli) == 0
    assert captured == {
        "download_timeout": 900.0,
        "verify_timeout": 900.0,
        "force": True,
        "report_legacy": True,
    }

    assert cli.cmd_setup_paddle(parsed_zero) == 0
    assert captured == {
        "download_timeout": None,
        "verify_timeout": None,
        "force": False,
        "report_legacy": True,
    }

    # Unset -> default; env -> parsed; explicit overrides env; 0 disables; invalid rejected.
    assert resolve_paddle_timeout(default=None, environ={}) is None
    assert resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT, environ={}) == DEFAULT_PREDICT_TIMEOUT
    assert resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "  "}) == DEFAULT_PREDICT_TIMEOUT
    assert resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "0"}) is None
    assert resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "45"}) == 45.0
    assert resolve_paddle_timeout(0, default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "45"}) is None
    assert resolve_paddle_timeout(12, default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "45"}) == 12.0
    for bad in (-1, float("nan"), float("inf"), True, "nope"):
        with pytest.raises(PaddleSetupError, match="invalid"):
            resolve_paddle_timeout(bad, default=DEFAULT_PREDICT_TIMEOUT, environ={})
    with pytest.raises(PaddleSetupError, match="KEYFRAME_PADDLE_TIMEOUT"):
        resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT, environ={"KEYFRAME_PADDLE_TIMEOUT": "-5"})


def test_real_subprocess_pipe_tee_streams_stderr_strips_ansi_and_handles_wall_timeout(
    tmp_path, capfd
):
    del tmp_path
    manager = PaddleVenvManager(
        system="Linux",
        machine="x86_64",
        environ={},
    )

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
