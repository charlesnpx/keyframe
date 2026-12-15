"""Parent-side client for the isolated Linux PaddleOCR socketpair worker."""

from __future__ import annotations

import atexit
import json
import math
import os
import signal
import socket
import struct
import subprocess
import time
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 65536
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
DEFAULT_HELLO_TIMEOUT = 60.0
DEFAULT_PREDICT_TIMEOUT = 300.0
DEFAULT_SHUTDOWN_GRACE = 5.0

_UNSET: Any = object()
_DEFAULT_WORKER_SCRIPT = Path(__file__).with_name("_paddle_ocr_worker.py")


class PaddleOCRRuntimeError(RuntimeError):
    """Base runtime error for isolated PaddleOCR operations."""


class PaddleOCRWorkerError(PaddleOCRRuntimeError):
    """Structured error reported by or encountered while communicating with the worker."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "worker_error",
        phase: str = "predict",
        effective_device: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.phase = str(phase)
        self.effective_device = effective_device


class PaddleOCRCudaOOMError(PaddleOCRWorkerError):
    """CUDA out-of-memory error from the isolated PaddleOCR worker."""

    def __init__(
        self,
        message: str,
        *,
        phase: str = "predict",
        effective_device: str | None = None,
    ) -> None:
        text = str(message).strip()
        if "cuda out of memory" not in text.lower():
            text = f"CUDA out of memory: {text}" if text else "CUDA out of memory"
        super().__init__(
            text,
            code="cuda_oom",
            phase=phase,
            effective_device=effective_device,
        )


class PaddleOCRModelAcquisitionError(PaddleOCRWorkerError):
    """PP-OCR model download or remote host access failed inside the worker."""

    def __init__(
        self,
        message: str,
        *,
        phase: str = "predict",
        effective_device: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="model_acquisition_failed",
            phase=phase,
            effective_device=effective_device,
        )


def make_ocr_smoke_image() -> np.ndarray:
    """Return a deterministic high-contrast RGB text image for PaddleOCR smoke checks."""
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (320, 96), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((16, 30), "KEYFRAME OCR 123", fill=(0, 0, 0), font=font)
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_timeout(timeout: float | int | None) -> float | None:
    if timeout is None:
        return None
    if isinstance(timeout, bool):
        raise ValueError("timeout must be a non-negative number or None")
    value = float(timeout)
    if math.isnan(value) or value < 0:
        raise ValueError(f"timeout must be >= 0, got {timeout!r}")
    if value == 0.0 or math.isinf(value):
        return None
    return value


def _apply_socket_deadline(sock: socket.socket, deadline: float | None) -> None:
    if deadline is None:
        sock.settimeout(None)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("socket operation timed out")
    sock.settimeout(max(0.001, remaining))


def _send_all(
    sock: socket.socket,
    data: bytes | bytearray | memoryview,
    deadline: float | None,
) -> None:
    view = memoryview(data).cast("B")
    sent = 0
    total = len(view)
    while sent < total:
        _apply_socket_deadline(sock, deadline)
        try:
            n = sock.send(view[sent:])
        except InterruptedError:
            continue
        except TimeoutError as exc:
            raise TimeoutError("timed out sending frame to OCR worker") from exc
        if n == 0:
            raise ConnectionResetError("socket closed while sending frame to OCR worker")
        sent += n


def _recv_exact(
    sock: socket.socket,
    size: int,
    deadline: float | None,
    *,
    allow_clean_eof: bool = False,
) -> bytes:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        _apply_socket_deadline(sock, deadline)
        try:
            n = sock.recv_into(view[received:])
        except InterruptedError:
            continue
        except TimeoutError as exc:
            raise TimeoutError("timed out receiving frame from OCR worker") from exc
        if n == 0:
            if allow_clean_eof and received == 0:
                raise EOFError("unexpected EOF from OCR worker")
            raise EOFError(f"truncated frame from OCR worker: expected {size} bytes, got {received}")
        received += n
    return bytes(buf)


def send_frame(
    sock: socket.socket,
    header: Mapping[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    timeout: float | int | None = None,
) -> None:
    """Send one Protocol v1 binary-framed message enforcing a wall-clock deadline."""
    normalized = _normalize_timeout(timeout)
    deadline = None if normalized is None else time.monotonic() + normalized

    payload_view = memoryview(payload).cast("B")
    payload_len = len(payload_view)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"frame payload length {payload_len} exceeds limit {MAX_PAYLOAD_BYTES}"
        )

    out_header = dict(header)
    if "payload_len" in out_header:
        declared = out_header["payload_len"]
        if not _is_strict_int(declared) or declared != payload_len:
            raise ValueError(
                f"header payload_len ({declared!r}) does not match payload ({payload_len})"
            )
    else:
        out_header["payload_len"] = payload_len

    header_bytes = json.dumps(out_header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not (1 <= len(header_bytes) <= MAX_HEADER_BYTES):
        raise ValueError(
            f"frame header length {len(header_bytes)} outside 1..{MAX_HEADER_BYTES}"
        )

    _send_all(sock, struct.pack("!I", len(header_bytes)) + header_bytes, deadline)
    if payload_len:
        _send_all(sock, payload_view, deadline)


def recv_frame(
    sock: socket.socket,
    *,
    timeout: float | int | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Receive one Protocol v1 binary-framed message enforcing a wall-clock deadline."""
    normalized = _normalize_timeout(timeout)
    deadline = None if normalized is None else time.monotonic() + normalized

    prefix = _recv_exact(sock, 4, deadline, allow_clean_eof=True)
    header_len = struct.unpack("!I", prefix)[0]
    if not (1 <= header_len <= MAX_HEADER_BYTES):
        raise ValueError(
            f"frame header length {header_len} outside 1..{MAX_HEADER_BYTES}"
        )

    header_bytes = _recv_exact(sock, header_len, deadline)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed frame header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("frame header must decode to a JSON object")

    op = header.get("op")
    if not isinstance(op, str) or not op:
        raise ValueError(f"frame header missing valid 'op': {op!r}")

    payload_len = header.get("payload_len")
    if not _is_strict_int(payload_len) or not (0 <= payload_len <= MAX_PAYLOAD_BYTES):
        raise ValueError(
            f"frame payload_len {payload_len!r} outside 0..{MAX_PAYLOAD_BYTES}"
        )

    payload = _recv_exact(sock, payload_len, deadline)
    return header, payload


def _normalize_image(image: Any) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"expected RGB image with shape (H, W, 3), got shape {arr.shape!r}"
            )
        if arr.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB image, got dtype {arr.dtype!r}")
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(
                f"image dimensions must be positive, got {arr.shape[1]}x{arr.shape[0]}"
            )
        if arr.nbytes > MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"image payload {arr.nbytes} bytes exceeds limit {MAX_PAYLOAD_BYTES}"
            )
        arr = np.ascontiguousarray(arr)
    else:
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise ValueError(
                f"expected PIL.Image.Image or uint8 RGB numpy.ndarray, got {type(image).__name__}"
            )
        rgb = image.convert("RGB")
        arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"invalid image shape after RGB conversion: {arr.shape!r}")

    if arr.nbytes > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"image payload {arr.nbytes} bytes exceeds limit {MAX_PAYLOAD_BYTES}"
        )
    return arr


def _parse_result_payload(payload: bytes) -> list[dict[str, Any]]:
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed result JSON payload: {exc}") from exc
    if not isinstance(decoded, list):
        raise ValueError(f"result payload must be a JSON list, got {type(decoded).__name__}")
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(decoded):
        if not isinstance(entry, dict):
            raise ValueError(f"result item {idx} must be a JSON object")
        text = entry.get("text")
        score = entry.get("score")
        if not isinstance(text, str):
            raise ValueError(f"result item {idx} has non-string 'text': {text!r}")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"result item {idx} has non-numeric 'score': {score!r}")
        score_val = float(score)
        if not math.isfinite(score_val):
            raise ValueError(f"result item {idx} has non-finite 'score': {score!r}")
        items.append({"text": text, "score": score_val})
    return items


def _error_from_header(
    header: Mapping[str, Any],
    *,
    default_phase: str,
    default_device: str,
) -> PaddleOCRWorkerError:
    code = str(header.get("code") or "worker_error")
    phase = str(header.get("phase") or default_phase)
    effective_device_raw = header.get("effective_device")
    effective_device = (
        str(effective_device_raw) if effective_device_raw is not None else default_device
    )
    message = str(header.get("message") or f"OCR worker failed with code {code!r}")
    if code == "model_acquisition_failed":
        return PaddleOCRModelAcquisitionError(
            message,
            phase=phase,
            effective_device=effective_device,
        )
    if code == "cuda_oom":
        return PaddleOCRCudaOOMError(
            message,
            phase=phase,
            effective_device=effective_device,
        )
    return PaddleOCRWorkerError(
        message,
        code=code,
        phase=phase,
        effective_device=effective_device,
    )


_LIVE_CLIENTS: set[weakref.ref[PaddleOCRClient]] = set()
_ATEXIT_REGISTERED = False


def _cleanup_live_clients() -> None:
    for ref in list(_LIVE_CLIENTS):
        client = ref()
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
    _LIVE_CLIENTS.clear()


def _register_atexit() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_live_clients)
        _ATEXIT_REGISTERED = True


class PaddleOCRClient:
    """Lifecycle, framing, and GPU->CPU fallback client for `_paddle_ocr_worker.py`."""

    def __init__(
        self,
        worker_python: str | Path,
        device: str = "cpu",
        *,
        worker_script: str | Path | None = None,
        propagate_cuda_oom: bool = False,
        timeout: float | None = DEFAULT_PREDICT_TIMEOUT,
        hello_timeout: float | None = _UNSET,
        shutdown_grace: float = DEFAULT_SHUTDOWN_GRACE,
        ensure_cpu_worker: Callable[[], str | Path] | None = None,
        on_gpu_fallback: Callable[[str, str], None] | None = None,
        allow_fallback: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._worker_python = Path(worker_python)
        self._device = str(device or "cpu")
        self._worker_script = (
            _DEFAULT_WORKER_SCRIPT if worker_script is None else Path(worker_script)
        )
        self.propagate_cuda_oom = bool(propagate_cuda_oom)
        self._timeout = _normalize_timeout(timeout)
        if hello_timeout is _UNSET:
            if self._timeout is None:
                self._hello_timeout: float | None = None
            else:
                self._hello_timeout = min(DEFAULT_HELLO_TIMEOUT, self._timeout)
        else:
            self._hello_timeout = _normalize_timeout(hello_timeout)
        normalized_grace = _normalize_timeout(shutdown_grace)
        self._shutdown_grace = (
            DEFAULT_SHUTDOWN_GRACE if normalized_grace is None else normalized_grace
        )
        self._ensure_cpu_worker = ensure_cpu_worker
        self._on_gpu_fallback = on_gpu_fallback
        self._allow_fallback = bool(allow_fallback)
        self._env = None if env is None else dict(env)

        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._hello_info: dict[str, Any] | None = None
        self._verified = False
        self._gpu_fallback_reason: str | None = None
        self._fallback_attempted = False
        self._prediction_count = 0
        self._next_request_id = 1

        _register_atexit()
        self._weak_ref: weakref.ref[PaddleOCRClient] = weakref.ref(
            self, _LIVE_CLIENTS.discard
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def worker_python(self) -> str:
        return str(self._worker_python)

    @property
    def hello_info(self) -> dict[str, Any] | None:
        return None if self._hello_info is None else dict(self._hello_info)

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        if self.is_alive and self._proc is not None:
            return self._proc.pid
        return None

    @property
    def verified(self) -> bool:
        return self._verified

    @property
    def gpu_fallback_reason(self) -> str | None:
        return self._gpu_fallback_reason

    def __enter__(self) -> PaddleOCRClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _next_id(self) -> int:
        req_id = self._next_request_id
        self._next_request_id += 1
        return req_id

    def _resolve_call_timeout(self, timeout: float | None) -> float | None:
        if timeout is _UNSET:
            return self._timeout
        return _normalize_timeout(timeout)

    def _close_socket(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _terminate_and_reap(self, *, wait_briefly: bool = False) -> int | None:
        self._close_socket()
        proc = self._proc
        self._proc = None
        _LIVE_CLIENTS.discard(self._weak_ref)
        if proc is None:
            return None

        returncode = proc.poll()
        if returncode is None and wait_briefly:
            try:
                returncode = proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                returncode = None

        if returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
            try:
                returncode = proc.wait(timeout=min(0.5, max(0.1, self._shutdown_grace)))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                try:
                    returncode = proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    returncode = proc.poll()
        else:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        return returncode

    def _spawn_worker(self, worker_python: Path, device: str) -> None:
        self._terminate_and_reap(wait_briefly=False)
        self._hello_info = None

        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        cmd = [
            str(worker_python),
            "-I",
            "-B",
            str(self._worker_script),
            "--device",
            device,
            "--fd",
            str(child_sock.fileno()),
        ]
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=None,
                    start_new_session=True,
                    pass_fds=(child_sock.fileno(),),
                    env=self._env,
                )
            finally:
                child_sock.close()
        except OSError as exc:
            try:
                parent_sock.close()
            except OSError:
                pass
            raise PaddleOCRWorkerError(
                f"failed to spawn OCR worker ({worker_python}): {exc}",
                code="worker_error",
                phase="init",
                effective_device=device,
            ) from exc

        self._proc = proc
        self._sock = parent_sock
        _LIVE_CLIENTS.add(self._weak_ref)

        try:
            header, payload = recv_frame(parent_sock, timeout=self._hello_timeout)
        except TimeoutError as exc:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"OCR worker timed out waiting for hello on {device}: {exc}",
                code="worker_error",
                phase="init",
                effective_device=device,
            ) from exc
        except (EOFError, OSError, ValueError) as exc:
            rc = self._terminate_and_reap(wait_briefly=True)
            exit_detail = f" (exit status {rc})" if rc is not None else ""
            raise PaddleOCRWorkerError(
                f"OCR worker failed during hello on {device}{exit_detail}: {exc}",
                code="worker_error",
                phase="init",
                effective_device=device,
            ) from exc

        op = header.get("op")
        if op == "error":
            self._terminate_and_reap(wait_briefly=True)
            raise _error_from_header(
                header,
                default_phase="init",
                default_device=device,
            )
        if op != "hello" or payload:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"expected 'hello' from OCR worker, got op={op!r} with {len(payload)} payload bytes",
                code="worker_error",
                phase="init",
                effective_device=device,
            )

        proto = header.get("protocol_version")
        if not _is_strict_int(proto) or proto != PROTOCOL_VERSION:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"incompatible OCR worker protocol_version: expected {PROTOCOL_VERSION}, got {proto!r}",
                code="worker_error",
                phase="init",
                effective_device=device,
            )

        compiled_with_cuda = header.get("compiled_with_cuda")
        if not isinstance(compiled_with_cuda, bool):
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"OCR worker hello missing boolean compiled_with_cuda: {compiled_with_cuda!r}",
                code="worker_error",
                phase="init",
                effective_device=device,
            )
        if device.startswith("gpu:") and not compiled_with_cuda:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"OCR worker on {device} is not compiled with CUDA",
                code="worker_error",
                phase="init",
                effective_device=device,
            )

        self._hello_info = dict(header)

    def _ensure_started(self) -> None:
        if self.is_alive and self._sock is not None:
            return
        self._spawn_worker(self._worker_python, self._device)

    def _send_predict(
        self,
        rgb_array: np.ndarray,
        *,
        timeout: float | None,
        device: str,
    ) -> list[dict[str, Any]]:
        sock = self._sock
        if sock is None:
            raise PaddleOCRWorkerError(
                "OCR worker socket is not connected",
                code="worker_error",
                phase="predict",
                effective_device=device,
            )

        height, width, _channels = rgb_array.shape
        payload = rgb_array.tobytes()
        req_id = self._next_id()
        deadline = None if timeout is None else time.monotonic() + timeout

        try:
            send_timeout = (
                None if deadline is None else max(0.001, deadline - time.monotonic())
            )
            send_frame(
                sock,
                {
                    "op": "predict",
                    "id": req_id,
                    "width": int(width),
                    "height": int(height),
                    "payload_len": len(payload),
                },
                payload,
                timeout=send_timeout,
            )
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out waiting for OCR worker reply")
                recv_timeout: float | None = max(0.001, remaining)
            else:
                recv_timeout = None
            resp_header, resp_payload = recv_frame(sock, timeout=recv_timeout)
        except TimeoutError as exc:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"OCR worker predict timed out on {device}: {exc}",
                code="worker_error",
                phase="predict",
                effective_device=device,
            ) from exc
        except (EOFError, OSError, ValueError) as exc:
            rc = self._terminate_and_reap(wait_briefly=True)
            exit_detail = f" (exit status {rc})" if rc is not None else ""
            raise PaddleOCRWorkerError(
                f"OCR worker failed during predict on {device}{exit_detail}: {exc}",
                code="worker_error",
                phase="predict",
                effective_device=device,
            ) from exc

        op = resp_header.get("op")
        resp_id = resp_header.get("id")
        if op == "error":
            if resp_id is not None and (not _is_strict_int(resp_id) or resp_id != req_id):
                self._terminate_and_reap(wait_briefly=False)
                raise PaddleOCRWorkerError(
                    f"OCR worker error id mismatch: expected {req_id}, got {resp_id!r}",
                    code="worker_error",
                    phase="predict",
                    effective_device=device,
                )
            err = _error_from_header(
                resp_header,
                default_phase="predict",
                default_device=device,
            )
            if err.code != "invalid_input":
                self._terminate_and_reap(wait_briefly=True)
            raise err

        if op != "result":
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"expected 'result' from OCR worker, got op={op!r}",
                code="worker_error",
                phase="predict",
                effective_device=device,
            )

        if not _is_strict_int(resp_id) or resp_id != req_id:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"OCR worker result id mismatch: expected {req_id}, got {resp_id!r}",
                code="worker_error",
                phase="predict",
                effective_device=device,
            )

        try:
            return _parse_result_payload(resp_payload)
        except ValueError as exc:
            self._terminate_and_reap(wait_briefly=False)
            raise PaddleOCRWorkerError(
                f"malformed OCR worker result payload on {device}: {exc}",
                code="worker_error",
                phase="predict",
                effective_device=device,
            ) from exc

    def _should_fallback(self, exc: BaseException, *, is_verify: bool) -> bool:
        if not self._allow_fallback or self._fallback_attempted:
            return False
        if not self._device.startswith("gpu:"):
            return False
        if isinstance(exc, PaddleOCRModelAcquisitionError):
            return False
        if getattr(exc, "code", None) == "invalid_input":
            return False
        if isinstance(exc, PaddleOCRCudaOOMError):
            return not self.propagate_cuda_oom
        return is_verify or self._prediction_count == 0

    def _run_cpu_candidate(
        self,
        worker_python: Path,
        *,
        retry_array: np.ndarray | None,
        timeout: float | None,
    ) -> list[dict[str, Any]]:
        self._spawn_worker(worker_python, "cpu")
        smoke_result = self._send_predict(
            make_ocr_smoke_image(),
            timeout=timeout,
            device="cpu",
        )
        if retry_array is None:
            return smoke_result
        return self._send_predict(retry_array, timeout=timeout, device="cpu")

    def _fallback_to_cpu(
        self,
        gpu_error: BaseException,
        *,
        phase: str,
        retry_array: np.ndarray | None,
        timeout: float | None,
        is_oom: bool,
    ) -> list[dict[str, Any]]:
        self._fallback_attempted = True
        self._terminate_and_reap(wait_briefly=False)

        failed_device = self._device
        reason = (
            f"PaddleOCR {phase} failed on {failed_device}: "
            f"{type(gpu_error).__name__}: {gpu_error}"
        )

        step2_error: BaseException | None = None
        try:
            result = self._run_cpu_candidate(
                self._worker_python,
                retry_array=retry_array,
                timeout=timeout,
            )
        except PaddleOCRModelAcquisitionError:
            self._terminate_and_reap(wait_briefly=True)
            raise
        except Exception as exc:
            step2_error = exc
            self._terminate_and_reap(wait_briefly=True)
        else:
            self._device = "cpu"
            self._verified = True
            self._gpu_fallback_reason = reason
            if not is_oom and self._on_gpu_fallback is not None:
                self._on_gpu_fallback(phase, reason)
            return result

        step3_error: BaseException | None = None
        if self._ensure_cpu_worker is not None:
            try:
                cpu_python = Path(self._ensure_cpu_worker())
                result = self._run_cpu_candidate(
                    cpu_python,
                    retry_array=retry_array,
                    timeout=timeout,
                )
            except PaddleOCRModelAcquisitionError:
                self._terminate_and_reap(wait_briefly=True)
                raise
            except Exception as exc:
                step3_error = exc
                self._terminate_and_reap(wait_briefly=True)
            else:
                self._worker_python = cpu_python
                self._device = "cpu"
                self._verified = True
                self._gpu_fallback_reason = reason
                if not is_oom and self._on_gpu_fallback is not None:
                    self._on_gpu_fallback(phase, reason)
                return result

        self._verified = False
        details = [f"GPU ({failed_device}) {type(gpu_error).__name__}: {gpu_error}"]
        if step2_error is not None:
            details.append(f"CPU (same venv) {type(step2_error).__name__}: {step2_error}")
        if step3_error is not None:
            details.append(f"CPU (cpu venv) {type(step3_error).__name__}: {step3_error}")
        final_cause = step3_error or step2_error
        raise PaddleOCRRuntimeError(
            f"PaddleOCR {phase} failed on both GPU and CPU: {'; '.join(details)}"
        ) from final_cause

    def verify(self, timeout: float | None = _UNSET) -> list[dict[str, Any]]:
        """Start the worker if needed and run a live smoke prediction."""
        effective_timeout = self._resolve_call_timeout(timeout)
        smoke_image = make_ocr_smoke_image()
        try:
            self._ensure_started()
            result = self._send_predict(
                smoke_image,
                timeout=effective_timeout,
                device=self._device,
            )
        except Exception as exc:
            if not self._should_fallback(exc, is_verify=True):
                raise
            phase = getattr(exc, "phase", "verify")
            if phase == "predict":
                phase = "verify"
            return self._fallback_to_cpu(
                exc,
                phase=phase,
                retry_array=None,
                timeout=effective_timeout,
                is_oom=isinstance(exc, PaddleOCRCudaOOMError),
            )
        self._verified = True
        return result

    def predict(
        self,
        image: Any,
        *,
        timeout: float | None = _UNSET,
    ) -> list[dict[str, Any]]:
        """Run OCR on one RGB image and return ``[{'text': str, 'score': float}, ...]``."""
        rgb_array = _normalize_image(image)
        effective_timeout = self._resolve_call_timeout(timeout)
        try:
            self._ensure_started()
            result = self._send_predict(
                rgb_array,
                timeout=effective_timeout,
                device=self._device,
            )
        except Exception as exc:
            if not self._should_fallback(exc, is_verify=False):
                raise
            phase = getattr(exc, "phase", "predict")
            result = self._fallback_to_cpu(
                exc,
                phase=phase,
                retry_array=rgb_array,
                timeout=effective_timeout,
                is_oom=isinstance(exc, PaddleOCRCudaOOMError),
            )
            self._prediction_count += 1
            return result
        self._prediction_count += 1
        return result

    def close(self) -> None:
        """Gracefully shut down the worker or force-reap its process group."""
        proc = self._proc
        sock = self._sock
        if proc is None and sock is None:
            _LIVE_CLIENTS.discard(self._weak_ref)
            return

        if proc is not None and sock is not None and proc.poll() is None:
            deadline = time.monotonic() + self._shutdown_grace
            req_id = self._next_id()
            try:
                send_frame(
                    sock,
                    {"op": "shutdown", "id": req_id, "payload_len": 0},
                    timeout=max(0.001, deadline - time.monotonic()),
                )
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    recv_frame(sock, timeout=max(0.001, remaining))
            except Exception:
                pass
            self._close_socket()
            remaining = deadline - time.monotonic()
            if remaining > 0:
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    pass

        self._terminate_and_reap(wait_briefly=False)
