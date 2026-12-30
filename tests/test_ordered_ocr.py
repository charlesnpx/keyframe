import hashlib
import importlib.metadata
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from keyframe import _paddle_ocr_worker as worker


class Decoder:
    def __call__(self, *args):
        raise AssertionError("unmodified decoder")

    def decode(self, idx, prob, **kwargs):
        assert idx.tolist() == [[0, 18709]] and prob.tolist() == [[0.5, 0.75]]
        assert kwargs == {"is_remove_duplicate": True, "return_word_box": False}
        return [("line", 0.75)]


def test_opt_in_and_hash_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    hello = dict(compiled_with_cuda=True, paddle_version="3.3.1", paddleocr_version="3.8.0")
    gpu = worker._build_paddle_ocr_kwargs("gpu:0", 2)
    monkeypatch.delenv("KEYFRAME_OCR_TOP1_DIR", raising=False)
    assert worker._ocr_model(hello, gpu) is None
    monkeypatch.setenv("KEYFRAME_OCR_TOP1_DIR", "")
    cpu = worker._build_paddle_ocr_kwargs("cpu", 2)
    assert worker._ocr_model({}, cpu) is None and cpu["lang"] == "en"
    with pytest.raises(ValueError, match="absolute"):
        worker._ocr_model(hello, gpu)
    monkeypatch.setenv("KEYFRAME_OCR_TOP1_DIR", str(tmp_path))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "3.8.0")
    with pytest.raises(RuntimeError, match="CUDA"):
        worker._ocr_model(dict(hello, compiled_with_cuda=False), gpu)
    for name in worker._TOP1_HASHES:
        (tmp_path / name).write_bytes(b"bad")
        with pytest.raises(ValueError, match="hash mismatch"):
            worker._ocr_model(hello, gpu)
        monkeypatch.setitem(worker._TOP1_HASHES, name, hashlib.sha256(b"bad").hexdigest())
    monkeypatch.setitem(sys.modules, "paddlex.inference.models.text_recognition.processors",
                        SimpleNamespace(CTCLabelDecode=Decoder))
    assert worker._ocr_model(hello, gpu) is Decoder
    assert "lang" not in gpu and gpu["text_recognition_model_dir"] == str(tmp_path)


def test_top1(capsys):
    decode = worker._ocr_decoder()
    prob = np.array([[[0.5], [0.75]]], dtype=np.float32)
    idx = np.array([[[0], [18709]]], dtype=np.int64)
    for pair in ([prob, idx], (idx, prob)):
        assert decode(Decoder(), pair) == (["line"], [0.75])
    assert capsys.readouterr().err.count("GPU top-1") == 1
    for bad in ([prob], [prob, 1], [prob, prob], [prob, idx.astype(np.int32)],
                [prob[:, :, 0], idx[:, :, 0]], [prob, idx + 1], [prob, idx - 1],
                [prob, idx[:, :1]], [prob * np.nan, idx], [prob * 2, idx]):
        with pytest.raises(ValueError):
            decode(Decoder(), bad)
    with pytest.raises(ValueError):
        decode(Decoder(), [prob, idx], return_word_box=True)


def test_call_restored_on_worker_exit(monkeypatch):
    original = Decoder.__call__
    monkeypatch.setattr(worker, "_configure_pdeathsig", lambda: None)
    monkeypatch.setattr(worker, "_configure_runtime_env", lambda: 2)
    monkeypatch.setattr(worker, "_ocr_model", lambda hello, kwargs: Decoder)
    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(is_compiled_with_cuda=lambda: True))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=object))

    def check_call(sock, header):
        assert header["gpu_top1"] and Decoder.__call__ is not original
        raise OSError("test disconnect")

    monkeypatch.setattr(worker, "_send_frame", check_call)
    left, right = socket.socketpair()
    with left, right, pytest.raises(OSError, match="disconnect"):
        worker.main(["--fd", str(right.detach()), "--device", "gpu:0"])
    assert Decoder.__call__ is original


@pytest.mark.parametrize("failure", [FileNotFoundError, ValueError, RuntimeError, ImportError])
def test_optional_graph_failure_keeps_stock_worker(monkeypatch, failure):
    monkeypatch.setattr(worker, "_configure_pdeathsig", lambda: None)
    monkeypatch.setattr(worker, "_configure_runtime_env", lambda: 2)
    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(is_compiled_with_cuda=lambda: True))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=object))

    def unavailable(hello, kwargs):
        raise failure("unavailable")

    def verify(sock, header):
        assert header["op"] == "hello" and header["device"] == "gpu:0"
        assert "gpu_top1" not in header
        raise OSError("disconnect")

    monkeypatch.setattr(worker, "_ocr_model", unavailable)
    monkeypatch.setattr(worker, "_send_frame", verify)
    left, right = socket.socketpair()
    with left, right, pytest.raises(OSError, match="disconnect"):
        worker.main(["--fd", str(right.detach()), "--device", "gpu:0"])
