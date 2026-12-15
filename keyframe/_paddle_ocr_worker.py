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
from collections.abc import Iterable, Mapping, MutableMapping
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


class _ProtocolStreamError(_InvalidInputError):
    """Stream-level framing corruption that desynchronizes the socket."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _configure_pdeathsig() -> None:
    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None)
    libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    if os.getppid() == 1:
        raise SystemExit(1)


def _resolve_cpu_threads(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("OMP_NUM_THREADS")
    if raw is not None:
        try:
            parsed = int(raw)
            if parsed >= 1:
                return min(parsed, _DEFAULT_CPU_THREADS)
        except ValueError:
            pass
    return _DEFAULT_CPU_THREADS


def _configure_runtime_env(environ: MutableMapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    env["FLAGS_use_mkldnn"] = "0"
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    cpu_threads = _resolve_cpu_threads(env)
    for var in _THREAD_ENV_VARS:
        raw = env.get(var)
        try:
            current = int(raw) if raw is not None else None
        except ValueError:
            current = None
        if current is None or current < 1 or current > cpu_threads:
            env[var] = str(cpu_threads)
    return cpu_threads


def _is_model_acquisition_error(exc: BaseException) -> bool:
    if isinstance(exc, _NON_ACQUISITION_ERRORS):
        return False
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if not isinstance(current, _NON_ACQUISITION_ERRORS):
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
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return False


def _is_cuda_oom_error(exc: BaseException) -> bool:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, MemoryError):
            return True
        if any(cls.__name__ in _OOM_CLASS_NAMES for cls in type(current).__mro__):
            return True
        lowered = str(current).lower()
        if any(marker in lowered for marker in _OOM_MSG_MARKERS):
            return True
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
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


def _send_all(sock: socket.socket, data: bytes | bytearray | memoryview) -> None:
    view = memoryview(data).cast("B")
    sent = 0
    total = len(view)
    while sent < total:
        try:
            n = sock.send(view[sent:])
        except InterruptedError:
            continue
        if n == 0:
            raise ConnectionResetError("socket closed while sending frame")
        sent += n


def _recv_exact(sock: socket.socket, size: int, *, allow_clean_eof: bool = False) -> bytearray:
    if size == 0:
        return bytearray()
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        try:
            n = sock.recv_into(view[received:])
        except InterruptedError:
            continue
        if n == 0:
            if allow_clean_eof and received == 0:
                raise EOFError("parent closed socket")
            raise EOFError(f"truncated frame: expected {size} bytes, got {received}")
        received += n
    return buf


def _send_frame(sock: socket.socket, header: Mapping[str, Any], payload: bytes = b"") -> None:
    payload_len = len(payload)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(f"payload exceeds max size ({payload_len} > {MAX_PAYLOAD_BYTES})")
    out_header = dict(header)
    out_header["payload_len"] = payload_len
    header_bytes = json.dumps(out_header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not (1 <= len(header_bytes) <= MAX_HEADER_BYTES):
        raise ValueError(f"header length out of bounds: {len(header_bytes)}")
    _send_all(sock, struct.pack("!I", len(header_bytes)) + header_bytes)
    if payload_len:
        _send_all(sock, payload)


def _recv_frame(sock: socket.socket) -> tuple[dict[str, Any], bytearray]:
    prefix = _recv_exact(sock, 4, allow_clean_eof=True)
    header_len = struct.unpack("!I", prefix)[0]
    if not (1 <= header_len <= MAX_HEADER_BYTES):
        raise _ProtocolStreamError(f"invalid header length: {header_len}")
    header_bytes = _recv_exact(sock, header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _ProtocolStreamError(f"malformed JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise _ProtocolStreamError("frame header must be a JSON object")
    payload_len = header.get("payload_len", 0)
    if not _is_strict_int(payload_len) or not (0 <= payload_len <= MAX_PAYLOAD_BYTES):
        raise _ProtocolStreamError(f"invalid payload_len: {payload_len!r}")
    payload = _recv_exact(sock, payload_len)
    return header, payload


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


def _get_field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except TypeError:
            pass
    return getattr(obj, key, None)


def _extract_ocr_items(prediction: Any) -> list[dict[str, Any]]:
    if prediction is None:
        return []
    if isinstance(prediction, (Mapping, str, bytes)) or not isinstance(prediction, Iterable):
        raw_items: list[Any] = [prediction]
    else:
        raw_items = list(prediction)

    results: list[dict[str, Any]] = []
    stack = list(reversed(raw_items))
    while stack:
        item = stack.pop()
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
            continue
        rec_texts = _get_field(item, "rec_texts")
        rec_scores = _get_field(item, "rec_scores")
        if rec_texts is None and rec_scores is None:
            nested = _get_field(item, "res")
            if nested is not None and nested is not item:
                rec_texts = _get_field(nested, "rec_texts")
                rec_scores = _get_field(nested, "rec_scores")
        if rec_texts is None or rec_scores is None:
            continue
        for text, score in zip(rec_texts, rec_scores):
            if text is None or isinstance(score, bool):
                continue
            try:
                score_val = float(score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score_val):
                continue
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
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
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
            except _ProtocolStreamError as exc:
                try:
                    _send_error(sock, req_id=None, phase="predict", exc=exc, device=device)
                except OSError:
                    pass
                return 1

            op = header.get("op")
            req_id = header.get("id")

            if op == "shutdown":
                if payload:
                    _send_error(
                        sock,
                        req_id=req_id,
                        phase="predict",
                        exc=_InvalidInputError("shutdown must not include a payload"),
                        device=device,
                    )
                    continue
                _send_frame(sock, {"op": "shutdown", "id": req_id})
                engine = None
                return 0

            if op != "predict":
                _send_error(
                    sock,
                    req_id=req_id,
                    phase="predict",
                    exc=_InvalidInputError(f"unsupported op: {op!r}"),
                    device=device,
                )
                continue

            width = header.get("width")
            height = header.get("height")
            if (
                not _is_strict_int(width)
                or not _is_strict_int(height)
                or width <= 0
                or height <= 0
            ):
                _send_error(
                    sock,
                    req_id=req_id,
                    phase="predict",
                    exc=_InvalidInputError(
                        f"width and height must be positive integers, got {width!r}x{height!r}"
                    ),
                    device=device,
                )
                continue

            expected_bytes = width * height * 3
            if expected_bytes > MAX_PAYLOAD_BYTES or len(payload) != expected_bytes:
                _send_error(
                    sock,
                    req_id=req_id,
                    phase="predict",
                    exc=_InvalidInputError(
                        f"payload size mismatch: expected {expected_bytes} bytes "
                        f"for {width}x{height} RGB, got {len(payload)}"
                    ),
                    device=device,
                )
                continue

            phase = "init" if engine is None else "predict"
            try:
                if engine is None:
                    engine = PaddleOCR(**_build_paddle_ocr_kwargs(device, cpu_threads))
                phase = "predict"
                image = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3))
                prediction = engine.predict(image)
                items = _extract_ocr_items(prediction)
                body = json.dumps(items, separators=(",", ":"), allow_nan=False).encode("utf-8")
                _send_frame(sock, {"op": "result", "id": req_id}, body)
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                _send_error(sock, req_id=req_id, phase=phase, exc=exc, device=device)
    finally:
        engine = None
        try:
            sock.close()
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
