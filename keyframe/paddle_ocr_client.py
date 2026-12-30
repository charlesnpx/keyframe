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
import sys
import time
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NoReturn

import numpy as np


PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 65536
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
# The OCR library copies one large array for each image. Reused memory makes that copy much faster.
WORKER_MEMORY = {
    "NUMPY_MADVISE_HUGEPAGE": "0",
    "MALLOC_MMAP_MAX_": "0",
    "MALLOC_TRIM_THRESHOLD_": "2000000000",
    "MALLOC_TOP_PAD_": "500000000",
}
DEFAULT_HELLO_TIMEOUT = 60.0
DEFAULT_PREDICT_TIMEOUT = 300.0
DEFAULT_SHUTDOWN_GRACE = 5.0

_DEFAULT_WORKER_SCRIPT = Path(__file__).with_name("_paddle_ocr_worker.py")


class PaddleOCRRuntimeError(RuntimeError):
    """Runtime error for isolated PaddleOCR operations."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        phase: str | None = None,
        effective_device: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.phase = phase
        self.effective_device = effective_device


class PaddleOCRCudaOOMError(PaddleOCRRuntimeError):
    """CUDA out-of-memory error from the isolated PaddleOCR worker."""

    def __init__(
        self,
        message: str,
        *,
        phase: str | None = "predict",
        effective_device: str | None = None,
    ) -> None:
        text = str(message).strip()
        if "CUDA out of memory" not in text:
            text = f"CUDA out of memory: {text}" if text else "CUDA out of memory"
        super().__init__(
            text,
            code="cuda_oom",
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
        n = sock.send(view[sent:])
        if n == 0:
            raise ConnectionResetError("socket closed while sending frame to OCR worker")
        sent += n


def _recv_exact(sock: socket.socket, size: int, deadline: float | None) -> bytes:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    while received < size:
        _apply_socket_deadline(sock, deadline)
        n = sock.recv_into(view[received:])
        if n == 0:
            raise EOFError(f"truncated frame from OCR worker: expected {size} bytes, got {received}")
        received += n
    return bytes(buf)


def _send_frame(
    sock: socket.socket,
    header: Mapping[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    deadline: float | None = None,
) -> None:
    payload_view = memoryview(payload).cast("B")
    payload_len = len(payload_view)
    if payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"frame payload length {payload_len} exceeds limit {MAX_PAYLOAD_BYTES}"
        )
    out_header = dict(header)
    out_header["payload_len"] = payload_len
    header_bytes = json.dumps(out_header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if not (1 <= len(header_bytes) <= MAX_HEADER_BYTES):
        raise ValueError(
            f"frame header length {len(header_bytes)} outside 1..{MAX_HEADER_BYTES}"
        )
    _send_all(sock, struct.pack("!I", len(header_bytes)) + header_bytes, deadline)
    if payload_len:
        _send_all(sock, payload_view, deadline)


def _recv_frame(
    sock: socket.socket,
    *,
    deadline: float | None = None,
) -> tuple[dict[str, Any], bytes]:
    header_len = struct.unpack("!I", _recv_exact(sock, 4, deadline))[0]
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
    return header, _recv_exact(sock, payload_len, deadline)


def _normalize_image(image: Any, *, device: str) -> np.ndarray:
    def _invalid(msg: str) -> PaddleOCRRuntimeError:
        return PaddleOCRRuntimeError(
            msg, code="invalid_input", phase="predict", effective_device=device
        )

    if isinstance(image, np.ndarray):
        arr = image
    else:
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise _invalid(
                f"expected PIL.Image.Image or uint8 RGB numpy.ndarray, got {type(image).__name__}"
            )
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise _invalid(f"expected RGB image with shape (H, W, 3), got shape {arr.shape!r}")
    if arr.dtype != np.uint8:
        raise _invalid(f"expected uint8 RGB image, got dtype {arr.dtype!r}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise _invalid(f"image dimensions must be positive, got {arr.shape[1]}x{arr.shape[0]}")
    if arr.nbytes > MAX_PAYLOAD_BYTES:
        raise _invalid(f"image payload {arr.nbytes} bytes exceeds limit {MAX_PAYLOAD_BYTES}")
    return np.ascontiguousarray(arr)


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
        item = {"text": text, "score": score_val}
        box = entry.get("box")
        if box is not None:
            if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
                raise ValueError(f"result item {idx} has an invalid 'box': {box!r}")
            item["box"] = box
        items.append(item)
    return items


def _worker_error(message: str, *, phase: str, device: str) -> PaddleOCRRuntimeError:
    return PaddleOCRRuntimeError(
        message, code="worker_error", phase=phase, effective_device=device
    )


def _error_from_header(
    header: Mapping[str, Any],
    *,
    default_phase: str,
    default_device: str,
) -> PaddleOCRRuntimeError:
    code = str(header.get("code") or "worker_error")
    phase = str(header.get("phase") or default_phase)
    effective_device_raw = header.get("effective_device")
    effective_device = (
        str(effective_device_raw) if effective_device_raw is not None else default_device
    )
    message = str(header.get("message") or f"OCR worker failed with code {code!r}")
    if code == "cuda_oom":
        return PaddleOCRCudaOOMError(
            message,
            phase=phase,
            effective_device=effective_device,
        )
    return PaddleOCRRuntimeError(
        message,
        code=code,
        phase=phase,
        effective_device=effective_device,
    )


_LIVE_CLIENTS: weakref.WeakSet[PaddleOCRClient] = weakref.WeakSet()


def _cleanup_live_clients() -> None:
    for client in list(_LIVE_CLIENTS):
        try:
            client.close()
        except Exception:
            pass
    _LIVE_CLIENTS.clear()


atexit.register(_cleanup_live_clients)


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
        ensure_cpu_worker: Callable[[], str | Path] | None = None,
        on_gpu_fallback: Callable[[str, str], None] | None = None,
        reprovision_worker: Callable[[str], str | Path | tuple[str | Path, str]] | None = None,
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
        self._hello_timeout = (
            None if self._timeout is None else min(DEFAULT_HELLO_TIMEOUT, self._timeout)
        )
        self._ensure_cpu_worker = ensure_cpu_worker
        self._on_gpu_fallback = on_gpu_fallback
        self._reprovision_worker = reprovision_worker
        self._allow_fallback = bool(allow_fallback)
        self._env = {**WORKER_MEMORY, **(os.environ if env is None else env)}

        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._hello_info: dict[str, Any] | None = None
        self._gpu_fallback_reason: str | None = None
        self._fallback_attempted = False
        self._prediction_count = 0
        self._next_request_id = 1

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
        _LIVE_CLIENTS.discard(self)
        if proc is None:
            return None

        returncode = proc.poll()
        if returncode is None and wait_briefly:
            try:
                returncode = proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass

        if returncode is None:
            term_wait = min(0.5, max(0.1, DEFAULT_SHUTDOWN_GRACE))
            for sig, fallback_fn, wait_sec in (
                (signal.SIGTERM, proc.terminate, term_wait),
                (signal.SIGKILL, proc.kill, 5.0),
            ):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    try:
                        fallback_fn()
                    except ProcessLookupError:
                        pass
                try:
                    returncode = proc.wait(timeout=wait_sec)
                    break
                except subprocess.TimeoutExpired:
                    returncode = proc.poll()
                    if returncode is not None:
                        break
        return returncode

    def _handle_worker_failure(
        self,
        exc: BaseException,
        *,
        phase: str,
        op_name: str,
        device: str,
    ) -> NoReturn:
        if isinstance(exc, PaddleOCRRuntimeError):
            if not (phase == "predict" and exc.code == "invalid_input"):
                self._terminate_and_reap(wait_briefly=False)
            raise exc
        if isinstance(exc, TimeoutError):
            self._terminate_and_reap(wait_briefly=False)
            raise _worker_error(
                f"OCR worker {op_name} timed out on {device}: {exc}",
                phase=phase,
                device=device,
            ) from exc
        if isinstance(exc, (EOFError, OSError)):
            rc = self._terminate_and_reap(wait_briefly=True)
            exit_detail = f" (exit status {rc})" if rc is not None else ""
            raise _worker_error(
                f"OCR worker failed during {op_name} on {device}{exit_detail}: {exc}",
                phase=phase,
                device=device,
            ) from exc
        if isinstance(exc, ValueError):
            self._terminate_and_reap(wait_briefly=False)
            raise _worker_error(
                f"malformed OCR worker {op_name} on {device}: {exc}",
                phase=phase,
                device=device,
            ) from exc
        self._terminate_and_reap(wait_briefly=False)
        raise exc

    def _spawn_worker(self, worker_python: Path, device: str) -> Path:
        self._terminate_and_reap(wait_briefly=False)
        self._hello_info = None

        current_python = worker_python
        current_device = device
        reprovisioned = False
        while True:
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            cmd = [
                str(current_python),
                "-I",
                "-B",
                str(self._worker_script),
                "--device",
                current_device,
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
            except OSError:
                try:
                    parent_sock.close()
                except OSError:
                    pass
                if self._reprovision_worker is None or reprovisioned:
                    raise
                reprovisioned = True
                repaired = self._reprovision_worker(current_device)
                if isinstance(repaired, tuple) and len(repaired) == 2:
                    repaired_python, repaired_device = repaired
                    current_python = Path(repaired_python)
                    current_device = str(repaired_device or current_device)
                else:
                    current_python = Path(repaired)
                self._worker_python = current_python
                self._device = current_device
                continue
            except BaseException:
                try:
                    parent_sock.close()
                except OSError:
                    pass
                raise
            break

        self._proc = proc
        self._sock = parent_sock
        _LIVE_CLIENTS.add(self)

        try:
            deadline = None if self._hello_timeout is None else time.monotonic() + self._hello_timeout
            header, payload = _recv_frame(parent_sock, deadline=deadline)
            op = header.get("op")
            if op == "error":
                raise _error_from_header(
                    header, default_phase="init", default_device=current_device
                )
            if op != "hello" or payload:
                raise _worker_error(
                    f"expected 'hello' from OCR worker, got op={op!r} with {len(payload)} payload bytes",
                    phase="init",
                    device=current_device,
                )
            proto = header.get("protocol_version")
            if not _is_strict_int(proto) or proto != PROTOCOL_VERSION:
                raise _worker_error(
                    f"incompatible OCR worker protocol_version: expected {PROTOCOL_VERSION}, got {proto!r}",
                    phase="init",
                    device=current_device,
                )
            compiled_with_cuda = header.get("compiled_with_cuda")
            if not isinstance(compiled_with_cuda, bool):
                raise _worker_error(
                    f"OCR worker hello missing boolean compiled_with_cuda: {compiled_with_cuda!r}",
                    phase="init",
                    device=current_device,
                )
            if current_device.startswith("gpu") and not compiled_with_cuda:
                raise _worker_error(
                    f"OCR worker on {current_device} is not compiled with CUDA",
                    phase="init",
                    device=current_device,
                )
            self._hello_info = dict(header)
        except BaseException as exc:
            self._handle_worker_failure(
                exc, phase="init", op_name="hello", device=current_device
            )
        return current_python

    def _ensure_started(self) -> None:
        if self.is_alive and self._sock is not None:
            return
        self._spawn_worker(self._worker_python, self._device)

    def _send_predict(self, rgb_array: np.ndarray, *, device: str) -> list[dict[str, Any]]:
        sock = self._sock
        assert sock is not None

        height, width, _channels = rgb_array.shape
        payload = memoryview(rgb_array).cast("B")
        req_id = self._next_id()
        deadline = None if self._timeout is None else time.monotonic() + self._timeout

        try:
            _send_frame(
                sock,
                {"op": "predict", "id": req_id, "width": int(width), "height": int(height)},
                payload,
                deadline=deadline,
            )
            resp_header, resp_payload = _recv_frame(sock, deadline=deadline)

            op = resp_header.get("op")
            resp_id = resp_header.get("id")
            if op == "error":
                if resp_id is not None and (not _is_strict_int(resp_id) or resp_id != req_id):
                    raise _worker_error(
                        f"OCR worker error id mismatch: expected {req_id}, got {resp_id!r}",
                        phase="predict",
                        device=device,
                    )
                raise _error_from_header(
                    resp_header, default_phase="predict", default_device=device
                )
            if op != "result":
                raise _worker_error(
                    f"expected 'result' from OCR worker, got op={op!r}",
                    phase="predict",
                    device=device,
                )
            if not _is_strict_int(resp_id) or resp_id != req_id:
                raise _worker_error(
                    f"OCR worker result id mismatch: expected {req_id}, got {resp_id!r}",
                    phase="predict",
                    device=device,
                )
            return _parse_result_payload(resp_payload)
        except BaseException as exc:
            self._handle_worker_failure(exc, phase="predict", op_name="predict", device=device)

    def _should_fallback(self, exc: PaddleOCRRuntimeError, *, is_verify: bool) -> bool:
        if not self._allow_fallback or self._fallback_attempted:
            return False
        if not self._device.startswith("gpu:"):
            return False
        if exc.code in ("model_acquisition_failed", "invalid_input"):
            return False
        if isinstance(exc, PaddleOCRCudaOOMError):
            return not self.propagate_cuda_oom
        return is_verify or self._prediction_count == 0

    def _fallback_to_cpu(
        self,
        gpu_error: PaddleOCRRuntimeError,
        *,
        phase: str,
        retry_array: np.ndarray | None,
        is_oom: bool,
    ) -> list[dict[str, Any]]:
        self._fallback_attempted = True
        self._terminate_and_reap(wait_briefly=False)

        failed_device = self._device
        reason = (
            f"PaddleOCR {phase} failed on {failed_device}: "
            f"{type(gpu_error).__name__}: {gpu_error}"
        )

        smoke_image = make_ocr_smoke_image()
        candidates: list[tuple[str, Callable[[], Path]]] = [
            ("CPU (same venv)", lambda: self._worker_python),
        ]
        if self._ensure_cpu_worker is not None:
            ensure_cpu = self._ensure_cpu_worker
            candidates.append(("CPU (cpu venv)", lambda: Path(ensure_cpu())))

        candidate_errors: list[tuple[str, Exception]] = []
        smoke_result: list[dict[str, Any]] | None = None
        selected_python: Path | None = None

        try:
            for label, get_python in candidates:
                try:
                    candidate_python = get_python()
                    launched_python = self._spawn_worker(candidate_python, "cpu")
                    smoke_result = self._send_predict(smoke_image, device="cpu")
                except Exception as exc:
                    self._terminate_and_reap(wait_briefly=True)
                    if (
                        isinstance(exc, PaddleOCRRuntimeError)
                        and exc.code == "model_acquisition_failed"
                    ):
                        raise
                    candidate_errors.append((label, exc))
                else:
                    selected_python = launched_python
                    break

            if selected_python is None:
                details = [f"GPU ({failed_device}) {type(gpu_error).__name__}: {gpu_error}"]
                details.extend(
                    f"{label} {type(err).__name__}: {err}" for label, err in candidate_errors
                )
                final_cause = candidate_errors[-1][1] if candidate_errors else gpu_error
                raise PaddleOCRRuntimeError(
                    f"PaddleOCR {phase} failed on both GPU and CPU: {'; '.join(details)}"
                ) from final_cause

            self._worker_python = selected_python
            self._device = "cpu"
            self._gpu_fallback_reason = reason
            if not is_oom and self._on_gpu_fallback is not None:
                self._on_gpu_fallback(phase, reason)

            if retry_array is None:
                assert smoke_result is not None
                return smoke_result
            return self._send_predict(retry_array, device="cpu")
        except BaseException as exc:
            if not isinstance(exc, Exception):
                self._terminate_and_reap(wait_briefly=False)
            raise

    def _execute_predict(
        self,
        rgb_array: np.ndarray,
        *,
        is_verify: bool,
    ) -> list[dict[str, Any]]:
        try:
            self._ensure_started()
            try:
                return self._send_predict(rgb_array, device=self._device)
            except PaddleOCRRuntimeError as exc:
                # An optional graph may fail after its files passed validation.
                # Check stock GPU OCR before a CPU fallback can disable future GPU runs.
                if not (
                    self._allow_fallback
                    and self._prediction_count == 0
                    and self._device.startswith("gpu:")
                    and self._hello_info
                    and self._hello_info.get("gpu_top1") is True
                    and exc.code == "worker_error"
                ):
                    raise
                print(
                    f"GPU top-1 OCR failed ({exc}), retrying standard OCR on {self._device}.",
                    file=sys.stderr,
                )
                self._env.pop("KEYFRAME_OCR_TOP1_DIR", None)
                self._spawn_worker(self._worker_python, self._device)
                return self._send_predict(rgb_array, device=self._device)
        except PaddleOCRRuntimeError as exc:
            if not self._should_fallback(exc, is_verify=is_verify):
                raise
            phase = exc.phase or ("verify" if is_verify else "predict")
            if is_verify and phase == "predict":
                phase = "verify"
            return self._fallback_to_cpu(
                exc,
                phase=phase,
                retry_array=None if is_verify else rgb_array,
                is_oom=isinstance(exc, PaddleOCRCudaOOMError),
            )

    def verify(self) -> list[dict[str, Any]]:
        """Start the worker if needed and run a live smoke prediction."""
        return self._execute_predict(make_ocr_smoke_image(), is_verify=True)

    def predict(self, image: Any) -> list[dict[str, Any]]:
        """Run OCR on one RGB image and return ``[{'text': str, 'score': float, 'box': [left, top, right, bottom]}, ...]``."""
        rgb_array = _normalize_image(image, device=self._device)
        result = self._execute_predict(rgb_array, is_verify=False)
        self._prediction_count += 1
        return result

    def close(self) -> None:
        """Gracefully shut down the worker or force-reap its process group."""
        proc = self._proc
        sock = self._sock
        if proc is None and sock is None:
            _LIVE_CLIENTS.discard(self)
            return
        try:
            if proc is not None and sock is not None and proc.poll() is None:
                deadline = time.monotonic() + DEFAULT_SHUTDOWN_GRACE
                try:
                    _send_frame(sock, {"op": "shutdown", "id": self._next_id()}, deadline=deadline)
                    if deadline - time.monotonic() > 0:
                        _recv_frame(sock, deadline=deadline)
                except Exception:
                    pass
                self._close_socket()
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    try:
                        proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            self._terminate_and_reap(wait_briefly=False)
