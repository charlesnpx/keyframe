"""Standalone isolated PaddleOCR worker speaking Unix socketpair Protocol v1.

This script runs inside the dedicated PaddleOCR venv with ``python -I -B``.
It must never import from ``keyframe`` or ``PIL``.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import math
import os
import signal
import socket
import ssl
import struct
import sys
import urllib.error
from collections.abc import Iterator, Mapping, MutableMapping
from typing import Any


PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 65536
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
_MAX_ERROR_MESSAGE_CHARS = 2048
_DEFAULT_CPU_THREADS = 2
_DEFAULT_REC_BATCH_SIZE = 16
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
_PR_SET_PDEATHSIG = 1

_MODEL_ACQUISITION_EXC_ROOTS = frozenset(
    {"requests", "urllib3", "httpx", "aiohttp", "huggingface_hub"}
)
_MODEL_ACQUISITION_EXC_NAMES = frozenset({
    "RequestException",
    "HTTPError",
    "ClientError",
    "HfHubHTTPError",
    "EntryNotFoundError",
    "FileMetadataError",
})
_MODEL_ACQUISITION_MSG_EXCLUSIONS = ("cuda", "cudnn", "cublas", "onednn", "mkldnn", "pir::")
_MODEL_ACQUISITION_MSG_MARKERS = (
    "model hoster",
    "failed to download",
    "cannot download",
    "could not resolve host",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname",
    "network is unreachable",
    "connection refused",
    "connection reset",
    "connection timed out",
    "remote end closed connection",
    "max retries exceeded",
    "failed to establish a new connection",
    "offline mode",
)
_STDLIB_NETWORK_ERRORS = (
    urllib.error.URLError,
    ConnectionError,
    TimeoutError,
    socket.gaierror,
    http.client.HTTPException,
    ssl.SSLError,
)
_NON_ACQUISITION_ERRORS = (ImportError, NotImplementedError)

_OOM_CLASS_NAMES = frozenset({"OutOfMemoryError", "ResourceExhaustedError"})
_OOM_MSG_MARKERS = (
    "resourceexhaustederror",
    "out of memory error on gpu",
    "cudaerrormemoryallocation",
    "cuda out of memory",
    "out of memory",
    "outofmemoryerror",
)


class _InvalidInputError(ValueError):
    """Malformed request framing, op, dimensions, or payload length."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _configure_pdeathsig() -> None:
    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None)
    libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    if os.getppid() == 1:
        raise SystemExit(1)


def _configure_runtime_env(environ: MutableMapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    env["FLAGS_use_mkldnn"] = "0"
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    cpu_threads = _DEFAULT_CPU_THREADS
    raw_omp = env.get("OMP_NUM_THREADS")
    if raw_omp is not None:
        try:
            parsed = int(raw_omp)
            if parsed >= 1:
                cpu_threads = min(parsed, _DEFAULT_CPU_THREADS)
        except ValueError:
            pass
    for var in _THREAD_ENV_VARS:
        try:
            current = int(env[var]) if var in env else None
        except ValueError:
            current = None
        if current is None or current < 1 or current > cpu_threads:
            env[var] = str(cpu_threads)
    return cpu_threads


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)


def _is_model_acquisition_error(exc: BaseException) -> bool:
    if isinstance(exc, _NON_ACQUISITION_ERRORS):
        return False
    for current in _iter_exception_chain(exc):
        if isinstance(current, _NON_ACQUISITION_ERRORS):
            continue
        if isinstance(current, _STDLIB_NETWORK_ERRORS):
            return True
        if any(
            (getattr(cls, "__module__", "") or "").split(".", 1)[0]
            in _MODEL_ACQUISITION_EXC_ROOTS
            and cls.__name__ in _MODEL_ACQUISITION_EXC_NAMES
            for cls in type(current).__mro__
        ):
            return True
        lowered = str(current).lower()
        if not any(e in lowered for e in _MODEL_ACQUISITION_MSG_EXCLUSIONS) and any(
            m in lowered for m in _MODEL_ACQUISITION_MSG_MARKERS
        ):
            return True
    return False


def _is_cuda_oom_error(exc: BaseException) -> bool:
    for current in _iter_exception_chain(exc):
        if isinstance(current, MemoryError):
            return True
        if any(cls.__name__ in _OOM_CLASS_NAMES for cls in type(current).__mro__):
            return True
        lowered = str(current).lower()
        if any(marker in lowered for marker in _OOM_MSG_MARKERS):
            return True
    return False


def _map_exception_code(exc: BaseException) -> str:
    if isinstance(exc, _InvalidInputError):
        return "invalid_input"
    if _is_model_acquisition_error(exc):
        return "model_acquisition_failed"
    if _is_cuda_oom_error(exc):
        return "cuda_oom"
    return "worker_error"


def _format_error_message(exc: BaseException) -> str:
    detail = str(exc).strip()
    text = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    if len(text) > _MAX_ERROR_MESSAGE_CHARS:
        return text[: _MAX_ERROR_MESSAGE_CHARS - 3] + "..."
    return text


def _recv_exact(sock: socket.socket, size: int) -> bytearray:
    if size == 0:
        return bytearray()
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        n = sock.recv_into(view[received:])
        if n == 0:
            raise EOFError(f"truncated frame: expected {size} bytes, got {received}")
        received += n
    return buf


def _send_frame(sock: socket.socket, header: Mapping[str, Any], payload: bytes = b"") -> None:
    out_header = dict(header)
    out_header["payload_len"] = len(payload)
    header_bytes = json.dumps(out_header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(header_bytes)) + header_bytes)
    if payload:
        sock.sendall(payload)


def _recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytearray]:
    header_len = struct.unpack("!I", _recv_exact(sock, 4))[0]
    if not (1 <= header_len <= MAX_HEADER_BYTES):
        raise _InvalidInputError(f"invalid header length: {header_len}")
    header_bytes = _recv_exact(sock, header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _InvalidInputError(f"malformed JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise _InvalidInputError("frame header must be a JSON object")
    payload_len = header.get("payload_len", 0)
    if not _is_strict_int(payload_len) or not (0 <= payload_len <= MAX_PAYLOAD_BYTES):
        raise _InvalidInputError(f"invalid payload_len: {payload_len!r}")
    return header, _recv_exact(sock, payload_len)


def _send_error(
    sock: socket.socket,
    *,
    req_id: Any,
    phase: str,
    exc: BaseException,
    device: str,
) -> None:
    _send_frame(
        sock,
        {
            "op": "error",
            "id": req_id,
            "phase": phase,
            "code": _map_exception_code(exc),
            "message": _format_error_message(exc),
            "effective_device": device,
        },
    )


def _extract_ocr_items(prediction: Any) -> list[dict[str, Any]]:
    if prediction is None:
        return []
    results: list[dict[str, Any]] = []
    for item in prediction:
        data = item if isinstance(item, Mapping) and "rec_texts" in item else getattr(item, "res", item)
        if not isinstance(data, Mapping):
            continue
        for text, score in zip(data.get("rec_texts") or (), data.get("rec_scores") or ()):
            if text is None or isinstance(score, bool):
                continue
            try:
                score_val = float(score)
            except (TypeError, ValueError):
                continue
            if math.isfinite(score_val):
                results.append({"text": str(text), "score": score_val})
    return results


def _build_paddle_ocr_kwargs(device: str, cpu_threads: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "lang": "en",
        "device": device,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "cpu_threads": cpu_threads,
        "text_recognition_batch_size": _DEFAULT_REC_BATCH_SIZE,
    }
    if not str(device).startswith("gpu:"):
        kwargs["enable_mkldnn"] = False
    return kwargs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated PaddleOCR worker")
    parser.add_argument("--device", required=True)
    parser.add_argument("--fd", required=True, type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    device = str(args.device)

    _configure_pdeathsig()
    cpu_threads = _configure_runtime_env()

    sock = socket.socket(fileno=args.fd)
    sock.settimeout(None)
    engine: Any = None
    try:
        try:
            import numpy as np
            import paddle
            import paddleocr
            from paddleocr import PaddleOCR

            hello_header = {
                "op": "hello",
                "protocol_version": PROTOCOL_VERSION,
                "device": device,
                "compiled_with_cuda": bool(paddle.is_compiled_with_cuda()),
                "paddle_version": str(getattr(paddle, "__version__", "")),
                "paddleocr_version": str(getattr(paddleocr, "__version__", "")),
                "pid": os.getpid(),
            }
        except Exception as exc:
            try:
                _send_error(sock, req_id=None, phase="init", exc=exc, device=device)
            except OSError:
                pass
            return 1

        _send_frame(sock, hello_header)

        while True:
            try:
                header, payload = _recv_frame(sock)
            except EOFError:
                return 0
            except _InvalidInputError as exc:
                try:
                    _send_error(sock, req_id=None, phase="predict", exc=exc, device=device)
                except OSError:
                    pass
                return 1

            op = header.get("op")
            req_id = header.get("id")

            if op == "shutdown":
                _send_frame(sock, {"op": "shutdown", "id": req_id})
                engine = None
                return 0

            phase = "predict"
            try:
                if op != "predict":
                    raise _InvalidInputError(f"unsupported op: {op!r}")
                width = header.get("width")
                height = header.get("height")
                if (
                    not _is_strict_int(width)
                    or not _is_strict_int(height)
                    or width <= 0
                    or height <= 0
                ):
                    raise _InvalidInputError(
                        f"width and height must be positive integers, got {width!r}x{height!r}"
                    )
                expected_bytes = width * height * 3
                if expected_bytes > MAX_PAYLOAD_BYTES or len(payload) != expected_bytes:
                    raise _InvalidInputError(
                        f"payload size mismatch: expected {expected_bytes} bytes "
                        f"for {width}x{height} RGB, got {len(payload)}"
                    )
                if engine is None:
                    phase = "init"
                    engine = PaddleOCR(**_build_paddle_ocr_kwargs(device, cpu_threads))
                    phase = "predict"
                image = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3))
                prediction = engine.predict(image)
                items = _extract_ocr_items(prediction)
                body = json.dumps(items, separators=(",", ":"), allow_nan=False).encode("utf-8")
                _send_frame(sock, {"op": "result", "id": req_id}, body)
            except Exception as exc:
                _send_error(sock, req_id=req_id, phase=phase, exc=exc, device=device)
    finally:
        engine = None
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
