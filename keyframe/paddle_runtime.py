"""Automatic, transactional Paddle runtime selection for Linux frame OCR."""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import platform
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, NoReturn


PADDLE_VERSION = "3.3.1"
STATE_SCHEMA_VERSION = 1
MINIMUM_COMPUTE_CAPABILITY = (7, 5)
TIMEOUT_ENV_VAR = "KEYFRAME_PADDLE_TIMEOUT"
_TIMEOUT_RETRY_HINT = (
    f"{TIMEOUT_ENV_VAR}=<seconds> keyframe setup-paddle --force "
    "(or 0 for no timeout) or `keyframe setup-paddle --timeout <seconds> --force`"
)
DEFAULT_LOCK_TIMEOUT = 600.0
DEFAULT_VERIFY_TIMEOUT = 300.0
DEFAULT_UV_HTTP_TIMEOUT_SECONDS = 300
DEFAULT_UV_HTTP_RETRIES = 5
_STREAM_TAIL_LIMIT_BYTES = 16 * 1024
_UV_PASSTHROUGH_ENV_VARS = frozenset({
    "UV_HTTP_TIMEOUT",
    "UV_HTTP_CONNECT_TIMEOUT",
    "UV_HTTP_RETRIES",
    "UV_NATIVE_TLS",
    "UV_SYSTEM_CERTS",
    "UV_INSECURE_HOST",
    "UV_LINK_MODE",
    "UV_CONCURRENT_DOWNLOADS",
    "UV_NO_PROGRESS",
})
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])"
)
_DEFAULT_PADDLE_CPU_THREADS = 2
_DEFAULT_PADDLE_REC_BATCH_SIZE = 16
_PADDLE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
PADDLE_INDEXES = {
    "cpu": "https://www.paddlepaddle.org.cn/packages/stable/cpu/",
    "cu118": "https://www.paddlepaddle.org.cn/packages/stable/cu118/",
    "cu126": "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
    "cu129": "https://www.paddlepaddle.org.cn/packages/stable/cu129/",
    "cu130": "https://www.paddlepaddle.org.cn/packages/stable/cu130/",
}
CUDA_FLAVORS = (
    ((13, 0), "cu130"),
    ((12, 9), "cu129"),
    ((12, 6), "cu126"),
    ((11, 8), "cu118"),
)


class PaddleSetupError(RuntimeError):
    """No verified Paddle runtime could be established."""

    def __init__(self, message: str, result: PaddleRuntimeSelection | None = None):
        super().__init__(message)
        self.result = result


class _PaddleCommandTimeoutError(PaddleSetupError):
    """A Paddle setup subprocess exceeded its timeout."""


def _resolve_download_timeout(
    download_timeout: float | int | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[float | None, bool]:
    """Resolve download/install timeout from explicit override or KEYFRAME_PADDLE_TIMEOUT.

    Returns ``(timeout_seconds, timeout_disabled)`` where ``timeout_disabled`` is
    ``True`` only when the caller explicitly configured ``0``.
    """

    if download_timeout is not None:
        raw_value: Any = download_timeout
        source = "download_timeout"
    else:
        env = os.environ if environ is None else environ
        env_raw = env.get(TIMEOUT_ENV_VAR)
        if env_raw is None or not str(env_raw).strip():
            return None, False
        raw_value = str(env_raw)
        source = TIMEOUT_ENV_VAR

    if isinstance(raw_value, str) and not raw_value.strip():
        return None, False

    parsed: float | None = None
    if not isinstance(raw_value, bool):
        if isinstance(raw_value, (int, float)):
            parsed = float(raw_value)
        elif isinstance(raw_value, str):
            try:
                parsed = float(raw_value.strip())
            except ValueError:
                parsed = None

    if parsed is None or not math.isfinite(parsed) or parsed < 0:
        raise PaddleSetupError(
            f"invalid {source}={raw_value!r}: expected a finite non-negative number of seconds "
            "(0 disables the timeout)"
        )
    if parsed == 0:
        return None, True
    return parsed, False


@dataclass(frozen=True)
class NvidiaDevice:
    logical_index: int
    physical_id: str
    name: str
    capability: tuple[int, int]
    uuid: str | None = None
    driver_version: str | None = None


@dataclass(frozen=True)
class NvidiaProbe:
    devices: tuple[NvidiaDevice, ...] = ()
    cuda_version: tuple[int, int] | None = None
    reason: str = "no compatible NVIDIA GPU was detected"
    rocm: bool = False

    @property
    def selected_device(self) -> NvidiaDevice | None:
        compatible = tuple(
            device
            for device in self.devices
            if device.capability >= MINIMUM_COMPUTE_CAPABILITY
        )
        if not compatible:
            return None
        return max(
            compatible,
            key=lambda device: (device.capability, -device.logical_index),
        )


@dataclass(frozen=True)
class PaddleRuntimeSelection:
    schema_version: int
    status: str
    distribution: str | None
    version: str | None
    ocr_device: str | None
    cuda_flavor: str | None
    reason: str
    changed: bool = False
    gpu_failure: str | None = None
    pending_cpu_install: bool = False
    runtime_fingerprint: dict[str, str] | None = None
    runtime_dir: str | None = None
    ocr_verified: bool = False
    state_path: Path | None = field(default=None, compare=False, repr=False)

    @property
    def usable(self) -> bool:
        return self.status in {"gpu", "cpu", "not-applicable"}

    def to_dict(self, *, include_internal: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "status": self.status,
            "distribution": self.distribution,
            "version": self.version,
            "ocr_device": self.ocr_device,
            "cuda_flavor": self.cuda_flavor,
            "changed": self.changed,
            "reason": self.reason,
        }
        if include_internal:
            payload["gpu_failure"] = self.gpu_failure
            payload["pending_cpu_install"] = self.pending_cpu_install
            payload["ocr_verified"] = bool(self.ocr_verified)
            if self.runtime_fingerprint is not None:
                payload["runtime_fingerprint"] = dict(self.runtime_fingerprint)
            if self.runtime_dir is not None:
                payload["runtime_dir"] = self.runtime_dir
        return payload

    def stored_dict(self) -> dict[str, Any]:
        payload = self.to_dict(include_internal=True)
        payload.pop("changed", None)
        return payload


def state_file_path(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    state_home = environ.get("XDG_STATE_HOME")
    root = Path(state_home).expanduser() if state_home else Path.home() / ".local" / "state"
    return root / "keyframe" / "paddle-runtime.json"


def python_abi_tag() -> str:
    return sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"


def uv_cache_dir(
    flavor: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    environ = os.environ if environ is None else environ
    cache_home = environ.get("XDG_CACHE_HOME")
    root = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return root / "keyframe" / "uv" / flavor


def paddle_data_dir(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    data_home = environ.get("XDG_DATA_HOME")
    root = Path(data_home).expanduser() if data_home else Path.home() / ".local" / "share"
    return root / "keyframe" / "paddle"


def activate_paddle_runtime(
    runtime_dir: Path | str | None,
    *,
    sys_path: list[str] | None = None,
    data_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Append an isolated Paddle target directory after site-packages on sys.path."""

    path_list = sys.path if sys_path is None else sys_path
    target: Path | None = (
        Path(runtime_dir).expanduser().resolve()
        if runtime_dir is not None and str(runtime_dir).strip()
        else None
    )
    managed_root = (data_dir or paddle_data_dir(environ)).expanduser().resolve()

    new_path: list[str] = []
    target_present = False
    for entry in path_list:
        resolved: Path | None = None
        if entry:
            try:
                resolved = Path(entry).expanduser().resolve()
            except OSError:
                resolved = None
        if resolved is not None and resolved.is_relative_to(managed_root):
            if target is None or resolved != target or target_present:
                continue
            target_present = True
        elif target is not None and resolved == target:
            if target_present:
                continue
            target_present = True
        new_path.append(entry)

    if target is not None and not target_present:
        new_path.append(str(target))

    if new_path != path_list:
        path_list[:] = new_path
        if sys_path is None:
            importlib.invalidate_caches()
    return target


def _paddle_distributions_in_paths(paths: Sequence[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for dist in importlib_metadata.distributions(path=list(paths)):
        raw_name = dist.metadata.get("Name") if dist.metadata else None
        if not raw_name:
            continue
        normalized = raw_name.lower().replace("_", "-")
        if normalized in ("paddlepaddle", "paddlepaddle-gpu"):
            found.setdefault(normalized, dist.version)
    return found


def _distributions_in_dir(target_dir: Path) -> dict[str, str]:
    if not target_dir.is_dir():
        return {}
    return _paddle_distributions_in_paths([str(target_dir)])


def _parse_version(value: Any) -> tuple[int, int] | None:
    match = re.search(r"(?<!\d)(\d+)\.(\d+)", str(value or ""))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _parse_capability(value: Any) -> tuple[int, int] | None:
    parsed = _parse_version(value)
    if parsed is None or parsed[0] < 1 or parsed[1] < 0:
        return None
    return parsed


def cuda_flavor_for_version(version: tuple[int, int] | str | None) -> str | None:
    parsed = _parse_version(version) if not isinstance(version, tuple) else version
    if parsed is None:
        return None
    for minimum, flavor in CUDA_FLAVORS:
        if parsed >= minimum:
            return flavor
    return None


_FINGERPRINT_KEYS = (
    "distribution_version",
    "python_executable",
    "cuda_visible_devices",
    "gpu_uuid",
    "driver_version",
    "cuda_flavor",
)


def _normalize_python_executable(executable: str) -> str:
    raw = str(executable or "")
    if not raw:
        return ""
    path = Path(raw)
    if path.is_absolute() or path.exists() or path.is_symlink():
        return str(path.parent.resolve() / path.name)
    return raw


def _normalize_cuda_visible_devices(environ: Mapping[str, str]) -> str:
    if "CUDA_VISIBLE_DEVICES" not in environ:
        return "<unset>"
    tokens = visible_cuda_tokens(environ)
    if not tokens:
        return "<none>"
    return ",".join(tokens)


def _build_runtime_fingerprint(
    *,
    distribution: str,
    version: str,
    python_executable: str,
    environ: Mapping[str, str],
    gpu_uuid: str | None,
    driver_version: str | None,
    cuda_flavor: str | None,
) -> dict[str, str] | None:
    if not gpu_uuid or not driver_version or not cuda_flavor:
        return None
    return {
        "distribution_version": f"{distribution}=={version}",
        "python_executable": _normalize_python_executable(python_executable),
        "cuda_visible_devices": _normalize_cuda_visible_devices(environ),
        "gpu_uuid": str(gpu_uuid),
        "driver_version": str(driver_version),
        "cuda_flavor": str(cuda_flavor),
    }


def _parse_runtime_fingerprint(raw: Any) -> dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    parsed: dict[str, str] = {}
    for key in _FINGERPRINT_KEYS:
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            return None
        parsed[key] = value
    return parsed


def visible_cuda_tokens(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...] | None:
    env = os.environ if environ is None else environ
    if "CUDA_VISIBLE_DEVICES" not in env:
        return None
    raw = env.get("CUDA_VISIBLE_DEVICES", "")
    tokens = tuple(token.strip() for token in raw.split(",") if token.strip())
    if not tokens or tokens == ("-1",):
        return ()
    return tokens


def match_visible_device(
    token: str,
    rows: Sequence[Any],
    *,
    index_getter: Callable[[Any], str] = lambda row: row[0],
    uuid_getter: Callable[[Any], str | None] = lambda row: row[1],
) -> Any | None:
    if token.startswith("-"):
        return None
    if token.isdigit():
        return next((row for row in rows if index_getter(row) == token), None)
    token_lower = token.lower()
    matches = tuple(
        row
        for row in rows
        if (uuid := uuid_getter(row))
        and (uuid.lower() == token_lower or uuid.lower().startswith(token_lower))
    )
    return matches[0] if len(matches) == 1 else None


def parse_nvidia_smi_devices(
    output: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[NvidiaDevice, ...]:
    """Parse queried devices and apply CUDA visibility/remapping semantics."""

    rows: list[tuple[str, str, str, tuple[int, int], str | None]] = []
    for raw_row in csv.reader(output.splitlines()):
        if len(raw_row) not in (4, 5):
            continue
        physical_index = raw_row[0].strip()
        uuid = raw_row[1].strip()
        name = raw_row[2].strip()
        raw_capability = raw_row[3].strip()
        driver_version = raw_row[4].strip() if len(raw_row) == 5 else None
        if driver_version == "":
            driver_version = None
        capability = _parse_capability(raw_capability)
        if not physical_index.isdigit() or not uuid or not name or capability is None:
            continue
        rows.append((physical_index, uuid, name, capability, driver_version))

    tokens = visible_cuda_tokens(os.environ if environ is None else environ)
    if tokens is None:
        visible_rows = rows
    else:
        visible_rows = []
        for token in tokens:
            matched = match_visible_device(token, rows)
            if matched is not None and matched not in visible_rows:
                visible_rows.append(matched)
    return tuple(
        NvidiaDevice(
            logical_index=logical_index,
            physical_id=row[0],
            name=row[2],
            capability=row[3],
            uuid=row[1],
            driver_version=row[4],
        )
        for logical_index, row in enumerate(visible_rows)
    )


def _default_runner(command: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
    return subprocess.run(command, **kwargs)


def _clean_terminal_output(text: str) -> str:
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n")
    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        stripped = _ANSI_ESCAPE_RE.sub("", raw_line)
        if "\r" in stripped:
            stripped = stripped.rsplit("\r", 1)[-1]
        if stripped.strip():
            cleaned_lines.append(stripped.rstrip())
    if not cleaned_lines:
        for raw_line in normalized.split("\n"):
            stripped = _ANSI_ESCAPE_RE.sub("", raw_line)
            for part in reversed(stripped.split("\r")):
                if part.strip():
                    cleaned_lines.append(part.rstrip())
                    break
    return "\n".join(cleaned_lines).strip()


def _is_uv_timeout_error(detail: str) -> bool:
    lowered = detail.lower()
    return "operation timed out" in lowered or "timed out" in lowered


def _append_bounded_tail(
    buffer: bytearray,
    chunk: bytes,
    limit: int = _STREAM_TAIL_LIMIT_BYTES,
) -> None:
    if not chunk:
        return
    if len(chunk) >= limit:
        buffer[:] = chunk[-limit:]
        return
    buffer.extend(chunk)
    overflow = len(buffer) - limit
    if overflow > 0:
        del buffer[:overflow]


def _run_streaming_to_stderr(
    command: Sequence[str],
    *,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
    stderr_stream: Any = None,
) -> subprocess.CompletedProcess:
    stream = sys.stderr if stderr_stream is None else stderr_stream
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if env is not None:
        popen_kwargs["env"] = dict(env)
    proc = subprocess.Popen(tuple(command), **popen_kwargs)
    assert proc.stdout is not None and proc.stderr is not None
    open_fds = {proc.stdout.fileno(): "stdout", proc.stderr.fileno(): "stderr"}
    stdout_tail = bytearray()
    stderr_tail = bytearray()
    deadline = None if timeout is None else time.monotonic() + timeout
    stream_buffer = getattr(stream, "buffer", None)
    utf8_decoder = None
    if stream_buffer is None:
        import codecs

        utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def _terminate_child() -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except OSError:
            pass

    def _forward_stderr(chunk: bytes) -> None:
        try:
            if stream_buffer is not None:
                stream.flush()
                stream_buffer.write(chunk)
                stream_buffer.flush()
            elif utf8_decoder is not None:
                decoded = utf8_decoder.decode(chunk, final=False)
                if decoded:
                    stream.write(decoded)
                    stream.flush()
        except BrokenPipeError:
            pass

    try:
        while open_fds:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_child()
                    raise subprocess.TimeoutExpired(
                        tuple(command),
                        timeout if timeout is not None else 0.0,
                        output=bytes(stdout_tail).decode("utf-8", errors="replace"),
                        stderr=bytes(stderr_tail).decode("utf-8", errors="replace"),
                    )
                wait_seconds = min(0.25, remaining)
            else:
                wait_seconds = 0.25
            ready, _, _ = select.select(list(open_fds), [], [], wait_seconds)
            for fd in ready:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    chunk = b""
                if not chunk:
                    open_fds.pop(fd, None)
                    continue
                if open_fds[fd] == "stderr":
                    _append_bounded_tail(stderr_tail, chunk)
                    _forward_stderr(chunk)
                else:
                    _append_bounded_tail(stdout_tail, chunk)
        if utf8_decoder is not None:
            trailing = utf8_decoder.decode(b"", final=True)
            if trailing:
                try:
                    stream.write(trailing)
                    stream.flush()
                except BrokenPipeError:
                    pass
        if deadline is not None:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                _terminate_child()
                raise subprocess.TimeoutExpired(
                    tuple(command),
                    timeout if timeout is not None else 0.0,
                    output=bytes(stdout_tail).decode("utf-8", errors="replace"),
                    stderr=bytes(stderr_tail).decode("utf-8", errors="replace"),
                ) from None
        else:
            returncode = proc.wait()
    except BaseException:
        _terminate_child()
        raise
    finally:
        proc.stdout.close()
        proc.stderr.close()

    return subprocess.CompletedProcess(
        tuple(command),
        returncode,
        bytes(stdout_tail).decode("utf-8", errors="replace"),
        bytes(stderr_tail).decode("utf-8", errors="replace"),
    )


_TORCH_PROBE_SCRIPT = r"""
import json
payload = {"cuda_available": False, "cuda_version": None, "hip": None, "devices": []}
try:
    import torch
    payload["hip"] = getattr(torch.version, "hip", None)
    payload["cuda_version"] = getattr(torch.version, "cuda", None)
    payload["cuda_available"] = bool(torch.cuda.is_available())
    if payload["cuda_available"]:
        for index in range(torch.cuda.device_count()):
            payload["devices"].append({
                "logical_index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
            })
except Exception as exc:
    payload["error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(payload))
"""


def _run_probe(
    runner: Callable[..., subprocess.CompletedProcess],
    command: Sequence[str],
    *,
    timeout: float,
) -> subprocess.CompletedProcess | None:
    try:
        return runner(
            tuple(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError, TimeoutError):
        return None


def query_nvidia_smi_devices(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
    environ: Mapping[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[NvidiaDevice, ...]:
    env = os.environ if environ is None else environ
    if visible_cuda_tokens(env) == ():
        return ()
    query = _run_probe(
        runner,
        (
            "nvidia-smi",
            "--query-gpu=index,uuid,name,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ),
        timeout=timeout,
    )
    if query is None or query.returncode != 0:
        return ()
    return parse_nvidia_smi_devices(query.stdout, environ=env)


def probe_nvidia(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
    environ: Mapping[str, str] | None = None,
    python_executable: str = sys.executable,
    timeout: float = 5.0,
) -> NvidiaProbe:
    """Probe NVIDIA visibility without importing Torch or Paddle in this process."""

    environ = os.environ if environ is None else environ
    if visible_cuda_tokens(environ) == ():
        return NvidiaProbe(reason="CUDA_VISIBLE_DEVICES hides all NVIDIA devices")

    smi_devices = query_nvidia_smi_devices(
        runner=runner,
        environ=environ,
        timeout=timeout,
    )
    smi_driver = next(
        (device.driver_version for device in smi_devices if device.driver_version),
        None,
    )

    torch_result = _run_probe(
        runner,
        (python_executable, "-c", _TORCH_PROBE_SCRIPT),
        timeout=timeout,
    )
    torch_payload: Mapping[str, Any] = {}
    if torch_result is not None and torch_result.returncode == 0:
        try:
            loaded = json.loads(torch_result.stdout)
            if isinstance(loaded, Mapping):
                torch_payload = loaded
        except (TypeError, json.JSONDecodeError):
            pass
    if torch_payload.get("hip"):
        return NvidiaProbe(
            reason="Torch reports a ROCm runtime; Paddle GPU selection supports NVIDIA CUDA only",
            rocm=True,
        )

    smi_by_logical = {device.logical_index: device for device in smi_devices}
    torch_devices: list[NvidiaDevice] = []
    if torch_payload.get("cuda_available"):
        raw_devices = torch_payload.get("devices")
        if isinstance(raw_devices, list):
            for item in raw_devices:
                if not isinstance(item, Mapping):
                    continue
                index = item.get("logical_index")
                raw_capability = item.get("capability")
                if (
                    type(index) is not int
                    or not isinstance(raw_capability, (list, tuple))
                    or len(raw_capability) != 2
                    or not all(type(part) is int for part in raw_capability)
                ):
                    continue
                name = str(item.get("name") or f"NVIDIA GPU {index}")
                capability = (raw_capability[0], raw_capability[1])
                smi_candidate = smi_by_logical.get(index)
                smi_match = (
                    smi_candidate
                    if smi_candidate is not None
                    and smi_candidate.name == name
                    and smi_candidate.capability == capability
                    else None
                )
                torch_devices.append(
                    NvidiaDevice(
                        logical_index=index,
                        physical_id=(
                            smi_match.physical_id if smi_match is not None else str(index)
                        ),
                        name=name,
                        capability=capability,
                        uuid=smi_match.uuid if smi_match is not None else None,
                        driver_version=(
                            smi_match.driver_version
                            if smi_match is not None
                            else smi_driver
                        ),
                    )
                )

    devices = tuple(torch_devices) if torch_devices else smi_devices
    torch_cuda = _parse_version(torch_payload.get("cuda_version"))
    smi_cuda: tuple[int, int] | None = None
    if devices:
        summary = _run_probe(runner, ("nvidia-smi",), timeout=timeout)
        if summary is not None and summary.returncode == 0:
            match = re.search(r"CUDA\s+Version\s*:\s*([0-9.]+)", summary.stdout)
            if match is not None:
                smi_cuda = _parse_version(match.group(1))
    versions = tuple(version for version in (smi_cuda, torch_cuda) if version is not None)
    cuda_version = min(versions) if versions else None
    if not devices:
        return NvidiaProbe(
            cuda_version=cuda_version,
            reason="NVIDIA probes found no visible CUDA device",
        )
    compatible = tuple(
        device for device in devices if device.capability >= MINIMUM_COMPUTE_CAPABILITY
    )
    if not compatible:
        capabilities = ", ".join(
            f"{device.name}={device.capability[0]}.{device.capability[1]}"
            for device in devices
        )
        return NvidiaProbe(
            devices=devices,
            cuda_version=cuda_version,
            reason=(
                "visible NVIDIA devices do not meet the minimum compute capability "
                f"7.5 ({capabilities})"
            ),
        )
    if cuda_flavor_for_version(cuda_version) is None:
        rendered = (
            f"{cuda_version[0]}.{cuda_version[1]}"
            if cuda_version is not None
            else "unknown"
        )
        return NvidiaProbe(
            devices=devices,
            cuda_version=cuda_version,
            reason=f"CUDA {rendered} does not support an official pinned Paddle wheel",
        )
    return NvidiaProbe(
        devices=devices,
        cuda_version=cuda_version,
        reason="compatible NVIDIA CUDA device detected",
    )


def _distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _load_state(path: Path) -> PaddleRuntimeSelection | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping) or payload.get("schema_version") != STATE_SCHEMA_VERSION:
        return None
    status = payload.get("status")
    if status not in {"gpu", "cpu", "not-applicable", "error"}:
        return None
    return PaddleRuntimeSelection(
        schema_version=STATE_SCHEMA_VERSION,
        status=status,
        distribution=(
            str(payload["distribution"])
            if payload.get("distribution") is not None
            else None
        ),
        version=(str(payload["version"]) if payload.get("version") is not None else None),
        ocr_device=(
            str(payload["ocr_device"])
            if payload.get("ocr_device") is not None
            else None
        ),
        cuda_flavor=(
            str(payload["cuda_flavor"])
            if payload.get("cuda_flavor") is not None
            else None
        ),
        reason=str(payload.get("reason") or "recorded Paddle runtime selection"),
        gpu_failure=(
            str(payload["gpu_failure"])
            if payload.get("gpu_failure") is not None
            else None
        ),
        pending_cpu_install=bool(payload.get("pending_cpu_install", False)),
        runtime_fingerprint=_parse_runtime_fingerprint(
            payload.get("runtime_fingerprint")
        ),
        runtime_dir=(
            str(payload["runtime_dir"])
            if payload.get("runtime_dir") is not None
            else None
        ),
        ocr_verified=bool(payload.get("ocr_verified", False)),
        state_path=path,
    )


def load_paddle_runtime_state(path: Path | None = None) -> PaddleRuntimeSelection | None:
    return _load_state(path or state_file_path())


def _write_state(path: Path, selection: PaddleRuntimeSelection) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="paddle-runtime-",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(selection.stored_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _InterprocessLock:
    def __init__(self, path: Path, *, timeout: float | None = DEFAULT_LOCK_TIMEOUT):
        self.path = path
        self.timeout = timeout
        self._handle: Any = None

    def __enter__(self) -> _InterprocessLock:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+")
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline:
                    self._handle.close()
                    self._handle = None
                    raise PaddleSetupError(
                        "timed out waiting for another Paddle setup process"
                    )
                time.sleep(0.25)

    def __exit__(self, *_exc: object) -> None:
        if self._handle is None:
            return
        import fcntl

        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None


def _resolve_paddle_cpu_threads() -> int:
    raw = os.environ.get("OMP_NUM_THREADS")
    if raw is not None:
        try:
            parsed = int(raw)
            if parsed >= 1:
                return min(parsed, _DEFAULT_PADDLE_CPU_THREADS)
        except ValueError:
            pass
    return _DEFAULT_PADDLE_CPU_THREADS


def _cap_paddle_thread_env(cpu_threads: int) -> None:
    limit = max(1, int(cpu_threads))
    for var in _PADDLE_THREAD_ENV_VARS:
        raw = os.environ.get(var)
        try:
            current = int(raw) if raw is not None else None
        except ValueError:
            current = None
        if current is None or current < 1 or current > limit:
            os.environ[var] = str(limit)


def _unsupported_paddle_kwargs(
    exc: BaseException,
    active_keys: Sequence[str],
) -> tuple[str, ...]:
    message = str(exc)
    lowered = message.lower()
    if (
        "unexpected keyword argument" not in lowered
        and "unknown argument" not in lowered
    ):
        return ()
    return tuple(key for key in active_keys if key in message)


def make_ocr_smoke_image() -> Any:
    """Return a deterministic high-contrast RGB text image for PaddleOCR smoke checks."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (320, 96), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((16, 30), "KEYFRAME OCR 123", fill=(0, 0, 0), font=font)
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def create_paddle_ocr(device: str) -> Any:
    """Construct a PaddleOCR engine with oneDNN disabled and bounded CPU threads."""
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    resolved_threads = _resolve_paddle_cpu_threads()
    _cap_paddle_thread_env(resolved_threads)
    from paddleocr import PaddleOCR

    kwargs: dict[str, Any] = {
        "lang": "en",
        "device": device,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "cpu_threads": resolved_threads,
        "text_recognition_batch_size": _DEFAULT_PADDLE_REC_BATCH_SIZE,
    }
    optional_keys = ["cpu_threads", "text_recognition_batch_size"]
    if not str(device).startswith("gpu:"):
        kwargs["enable_mkldnn"] = False
        optional_keys.append("enable_mkldnn")
    while True:
        try:
            return PaddleOCR(**kwargs)
        except (TypeError, ValueError) as exc:
            unsupported = _unsupported_paddle_kwargs(exc, optional_keys)
            if not unsupported:
                raise
            for key in unsupported:
                kwargs.pop(key, None)
                optional_keys.remove(key)


def run_ocr_smoke_check(engine: Any) -> list[Any] | None:
    """Run one end-to-end PaddleOCR smoke prediction and consume any iterator result."""
    prediction = engine.predict(make_ocr_smoke_image())
    if prediction is not None and hasattr(prediction, "__iter__"):
        return list(prediction)
    return prediction


_VERIFY_SCRIPT = r"""# KEYFRAME_PADDLE_VERIFY
import json
import os
from pathlib import Path
import sys
mode = sys.argv[1]
device = sys.argv[2]
runtime_dir = sys.argv[3] if len(sys.argv) > 3 else ""
if runtime_dir and runtime_dir not in sys.path:
    sys.path.append(runtime_dir)
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
import torch
import paddle
if runtime_dir:
    paddle_file = getattr(paddle, "__file__", None)
    resolved_runtime = Path(runtime_dir).resolve()
    if not paddle_file:
        raise RuntimeError(
            f"Paddle module has no __file__ and did not load from isolated runtime_dir {resolved_runtime}"
        )
    resolved_paddle = Path(paddle_file).resolve()
    if not resolved_paddle.is_relative_to(resolved_runtime):
        raise RuntimeError(
            f"Paddle imported from {resolved_paddle} instead of isolated runtime_dir {resolved_runtime}"
        )
if mode == "gpu":
    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("Paddle is not compiled with CUDA")
    index = int(device.split(":", 1)[1])
    if paddle.device.cuda.device_count() <= index:
        raise RuntimeError("selected CUDA device is not visible to Paddle")
elif mode == "cpu":
    if paddle.is_compiled_with_cuda():
        raise RuntimeError("Paddle is compiled with CUDA; expected CPU distribution")
paddle.set_device(device)
value = paddle.ones([2, 2], dtype="float32")
if mode == "gpu":
    paddle.device.cuda.synchronize()
if value.numpy().sum() != 4:
    raise RuntimeError("Paddle tensor verification returned the wrong value")
from keyframe.paddle_runtime import create_paddle_ocr, run_ocr_smoke_check
run_ocr_smoke_check(create_paddle_ocr(device))
print(json.dumps({"compiled_with_cuda": bool(paddle.is_compiled_with_cuda()), "device": device, "torch_version": getattr(torch, "__version__", None), "ocr_verified": True}))
"""


class PaddleRuntimeManager:
    """Select, install, verify, and persist exactly one Paddle distribution."""

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        python_abi: str | None = None,
        system: str | None = None,
        machine: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
        distribution_version: Callable[[str], str | None] = _distribution_version,
        gpu_probe: Callable[[], NvidiaProbe] | None = None,
        progress: Callable[[str], None] | None = None,
        python_executable: str = sys.executable,
        uv_executable: str | None = None,
        environ: Mapping[str, str] | None = None,
        download_timeout: float | None = None,
    ) -> None:
        self.state_path = state_path or state_file_path(environ)
        self.python_abi = python_abi or python_abi_tag()
        self.system = system or platform.system()
        self.machine = (machine or platform.machine()).lower()
        self.runner = runner
        self.distribution_version = distribution_version
        self._custom_gpu_probe = gpu_probe is not None
        self._environ = environ
        self.gpu_probe = gpu_probe or (
            lambda: probe_nvidia(
                runner=runner,
                environ=self._current_environ(),
                python_executable=python_executable,
            )
        )
        self.progress = progress or (lambda _message: None)
        self.python_executable = python_executable
        self._configured_uv_executable = uv_executable
        self._uv_executable: str | None = None
        self.download_timeout, self._timeout_disabled = _resolve_download_timeout(
            download_timeout,
            self._current_environ(),
        )

    def _current_environ(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _target_dir(self, flavor: str) -> Path:
        return (
            paddle_data_dir(self._current_environ())
            / self.python_abi
            / f"{PADDLE_VERSION}-{flavor}"
        )

    def _activate(self, runtime_dir: Path | str | None) -> None:
        activate_paddle_runtime(
            runtime_dir,
            environ=self._current_environ(),
        )

    def _remove_target_dir(self, target_dir: Path) -> None:
        self._activate(None)
        shutil.rmtree(target_dir, ignore_errors=True)

    def _has_rocm_signal(self, environ: Mapping[str, str]) -> bool:
        if environ.get("ROCR_VISIBLE_DEVICES") or environ.get("HIP_VISIBLE_DEVICES"):
            return True
        torch_version = self.distribution_version("torch")
        if torch_version and "rocm" in torch_version.lower():
            return True
        return False

    def _installed(self) -> dict[str, str]:
        if self.distribution_version is _distribution_version:
            managed_root = paddle_data_dir(self._current_environ()).expanduser().resolve()
            non_managed_paths: list[str] = []
            for entry in sys.path:
                resolved: Path | None = None
                try:
                    resolved = Path(entry).expanduser().resolve()
                except OSError:
                    resolved = None
                if resolved is not None and resolved.is_relative_to(managed_root):
                    continue
                non_managed_paths.append(entry)
            return _paddle_distributions_in_paths(non_managed_paths)
        return {
            name: version
            for name in ("paddlepaddle", "paddlepaddle-gpu")
            if (version := self.distribution_version(name)) is not None
        }

    def _selection_is_present(self, selection: PaddleRuntimeSelection) -> bool:
        if (
            selection.status not in {"gpu", "cpu"}
            or not selection.distribution
            or not selection.version
        ):
            return False
        expected = {selection.distribution: selection.version}
        if selection.runtime_dir:
            recorded_dir = Path(selection.runtime_dir)
            return (
                recorded_dir.parent.name == self.python_abi
                and _distributions_in_dir(recorded_dir) == expected
            )
        return self._installed() == expected

    def _warn_if_runtime_missing(
        self,
        previous: PaddleRuntimeSelection | None,
    ) -> None:
        if (
            previous is None
            or previous.status not in {"gpu", "cpu"}
            or previous.pending_cpu_install
        ):
            return
        if self._selection_is_present(previous):
            return
        self.progress(
            "Warning: Paddle runtime missing after reinstall; run `keyframe setup-paddle`"
        )

    def _try_cached_gpu(
        self,
        previous: PaddleRuntimeSelection | None,
    ) -> PaddleRuntimeSelection | None:
        if (
            previous is None
            or previous.status != "gpu"
            or previous.gpu_failure
            or not previous.ocr_verified
            or previous.distribution != "paddlepaddle-gpu"
            or previous.version != PADDLE_VERSION
            or not previous.ocr_device
            or not previous.cuda_flavor
            or not previous.runtime_fingerprint
        ):
            return None
        if not self._selection_is_present(previous):
            return None
        if previous.runtime_dir and self._installed():
            return None
        environ = self._current_environ()
        if self._has_rocm_signal(environ):
            return None

        smi_devices = query_nvidia_smi_devices(
            runner=self.runner,
            environ=environ,
        )
        device = NvidiaProbe(devices=smi_devices).selected_device
        if device is None:
            return None
        live_fingerprint = _build_runtime_fingerprint(
            distribution="paddlepaddle-gpu",
            version=PADDLE_VERSION,
            python_executable=self.python_executable,
            environ=environ,
            gpu_uuid=device.uuid,
            driver_version=device.driver_version,
            cuda_flavor=previous.cuda_flavor,
        )
        if (
            f"gpu:{device.logical_index}" == previous.ocr_device
            and live_fingerprint is not None
            and live_fingerprint == previous.runtime_fingerprint
        ):
            self.progress(
                f"Using verified Paddle GPU runtime on {previous.ocr_device} ({previous.cuda_flavor})."
            )
            return replace(previous, changed=False, state_path=self.state_path)
        return None

    def _uv_env(self) -> dict[str, str]:
        env = {
            key: value
            for key, value in self._current_environ().items()
            if key != "VIRTUAL_ENV"
            and (not key.startswith("UV_") or key in _UV_PASSTHROUGH_ENV_VARS)
        }
        if not str(env.get("UV_HTTP_TIMEOUT", "")).strip():
            if self.download_timeout is None:
                timeout_seconds = DEFAULT_UV_HTTP_TIMEOUT_SECONDS
            else:
                timeout_seconds = max(
                    1,
                    min(
                        DEFAULT_UV_HTTP_TIMEOUT_SECONDS,
                        int(math.ceil(self.download_timeout)),
                    ),
                )
            env["UV_HTTP_TIMEOUT"] = str(timeout_seconds)
        if not str(env.get("UV_HTTP_RETRIES", "")).strip():
            env["UV_HTTP_RETRIES"] = str(DEFAULT_UV_HTTP_RETRIES)
        return env

    def _run(
        self,
        command: Sequence[str],
        *,
        timeout: float | None = None,
        stream_output: bool = False,
        timeout_action: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess:
        try:
            if stream_output and self.runner is _default_runner:
                result = _run_streaming_to_stderr(
                    command,
                    timeout=timeout,
                    env=env,
                )
            else:
                run_kwargs: dict[str, Any] = {
                    "check": False,
                    "text": True,
                    "timeout": timeout,
                }
                if env is not None:
                    run_kwargs["env"] = dict(env)
                if stream_output:
                    run_kwargs["stdout"] = subprocess.PIPE
                    run_kwargs["stderr"] = sys.stderr
                else:
                    run_kwargs["capture_output"] = True
                result = self.runner(tuple(command), **run_kwargs)
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            seconds = getattr(exc, "timeout", None)
            if seconds is None:
                seconds = timeout
            limit = f" after {seconds:g}s" if isinstance(seconds, (int, float)) else ""
            if timeout_action is not None:
                raise _PaddleCommandTimeoutError(
                    f"timed out {timeout_action}{limit}; retry with {_TIMEOUT_RETRY_HINT}"
                ) from exc
            raise PaddleSetupError(
                f"command timed out{limit}: {type(exc).__name__}: {exc}"
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise PaddleSetupError(f"command failed: {type(exc).__name__}: {exc}") from exc
        if result.returncode != 0:
            cleaned_stderr = _clean_terminal_output(result.stderr or "")
            cleaned_stdout = _clean_terminal_output(result.stdout or "")
            fallback_detail = "see output above" if stream_output else "no command output"
            detail = cleaned_stderr or cleaned_stdout or fallback_detail
            if timeout_action is not None and _is_uv_timeout_error(cleaned_stderr):
                raise _PaddleCommandTimeoutError(
                    f"timed out {timeout_action}: {detail}; "
                    f"retry with UV_HTTP_TIMEOUT=<seconds> or {_TIMEOUT_RETRY_HINT}"
                )
            raise PaddleSetupError(f"command exited {result.returncode}: {detail}")
        return result

    def _resolve_uv_executable(self) -> str:
        if self._configured_uv_executable is not None:
            configured = str(self._configured_uv_executable).strip()
            if configured:
                return configured
            raise PaddleSetupError(
                "uv is unavailable for Paddle runtime setup (empty uv_executable override); "
                "reinstall keyframe or install uv onto PATH and retry"
            )
        if os.path.dirname(self.python_executable):
            sibling = Path(self.python_executable).parent / "uv"
            if sibling.is_file() and os.access(sibling, os.X_OK):
                return str(sibling)
        try:
            import uv as uv_pkg

            found_uv = uv_pkg.find_uv_bin()
        except (ImportError, FileNotFoundError, OSError, AttributeError):
            found_uv = None
        if found_uv:
            uv_path = Path(found_uv)
            if uv_path.is_file() and os.access(uv_path, os.X_OK):
                return str(uv_path)
        path_env = self._current_environ().get("PATH")
        if path_env:
            which_uv = shutil.which("uv", path=path_env)
            if which_uv:
                return which_uv
        raise PaddleSetupError(
            "uv is unavailable for Paddle runtime setup "
            "(not found next to Python interpreter, via uv package, or on PATH); "
            "reinstall keyframe or install uv onto PATH and retry"
        )

    def _ensure_uv(self) -> str:
        if self._uv_executable is not None:
            return self._uv_executable
        uv_bin = self._resolve_uv_executable()
        try:
            self._run((uv_bin, "--version"), timeout=30.0, env=self._uv_env())
        except PaddleSetupError as exc:
            raise PaddleSetupError(
                f"uv is unavailable for Paddle runtime setup ({uv_bin} --version failed: {exc}); "
                "reinstall keyframe or install uv onto PATH and retry"
            ) from exc
        self._uv_executable = uv_bin
        return uv_bin

    def _uninstall_venv_paddle(self) -> bool:
        installed = self._installed()
        if not installed:
            return False
        packages = tuple(sorted(installed))
        uv_bin = self._ensure_uv()
        self.progress(
            f"Removing conflicting venv Paddle packages ({', '.join(packages)})..."
        )
        self._run(
            (
                uv_bin,
                "pip",
                "uninstall",
                "--no-config",
                "--python",
                self.python_executable,
                *packages,
            ),
            timeout=120.0,
            env=self._uv_env(),
        )
        importlib.invalidate_caches()
        return True

    def _uv_install_to_staged_target(
        self,
        distribution: str,
        flavor: str,
        cache_dir: Path,
        target_dir: Path,
        *,
        offline: bool,
        stream_output: bool,
    ) -> None:
        uv_bin = self._ensure_uv()
        cache_dir.mkdir(parents=True, exist_ok=True)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_dir = Path(
            tempfile.mkdtemp(prefix=f"{target_dir.name}-staging-", dir=target_dir.parent)
        )
        command = (
            uv_bin,
            "pip",
            "install",
            "--no-config",
            "--no-python-downloads",
            *(("--offline",) if offline else ()),
            "--python",
            self.python_executable,
            "--target",
            str(staged_dir),
            "--cache-dir",
            str(cache_dir),
            "--default-index",
            PADDLE_INDEXES[flavor],
            "--only-binary",
            ":all:",
            f"{distribution}=={PADDLE_VERSION}",
        )
        timeout_action = (
            f"installing {distribution}=={PADDLE_VERSION} ({flavor}) from cache"
            if offline
            else f"downloading/installing {distribution}=={PADDLE_VERSION} ({flavor})"
        )
        try:
            self._run(
                command,
                timeout=self.download_timeout,
                stream_output=stream_output,
                timeout_action=timeout_action,
                env=self._uv_env(),
            )
            installed = _distributions_in_dir(staged_dir)
            expected = {distribution: PADDLE_VERSION}
            if installed != expected:
                raise PaddleSetupError(
                    "Paddle transition did not leave exactly the selected distribution: "
                    f"expected {expected}, found {installed}"
                )
            if target_dir.exists():
                shutil.rmtree(target_dir)
            os.replace(staged_dir, target_dir)
        finally:
            if staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)

    def _install_flavor(
        self,
        distribution: str,
        flavor: str,
        target_dir: Path,
        *,
        progress_label: str,
    ) -> None:
        cache_dir = uv_cache_dir(flavor, self._current_environ())
        had_cache = cache_dir.is_dir() and any(cache_dir.iterdir())
        if had_cache:
            self.progress(
                f"Trying cached {distribution}=={PADDLE_VERSION} ({flavor}) install from {cache_dir}..."
            )
            try:
                self._uv_install_to_staged_target(
                    distribution,
                    flavor,
                    cache_dir,
                    target_dir,
                    offline=True,
                    stream_output=False,
                )
                return
            except _PaddleCommandTimeoutError:
                raise
            except PaddleSetupError as exc:
                self.progress(
                    f"Cached {distribution}=={PADDLE_VERSION} ({flavor}) install unavailable "
                    f"({exc}); fetching online..."
                )
        self.progress(progress_label)
        try:
            self._uv_install_to_staged_target(
                distribution,
                flavor,
                cache_dir,
                target_dir,
                offline=False,
                stream_output=True,
            )
        except _PaddleCommandTimeoutError:
            raise
        except PaddleSetupError as exc:
            if not had_cache:
                raise
            self.progress(
                f"Warning: {distribution}=={PADDLE_VERSION} ({flavor}) install failed with "
                f"existing uv cache ({exc}); clearing {cache_dir} and retrying..."
            )
            shutil.rmtree(cache_dir, ignore_errors=True)
            self._uv_install_to_staged_target(
                distribution,
                flavor,
                cache_dir,
                target_dir,
                offline=False,
                stream_output=True,
            )

    def _verify(
        self,
        status: str,
        device: str,
        *,
        runtime_dir: Path | str | None = None,
    ) -> None:
        self.progress(f"Verifying Paddle {status.upper()} runtime on {device}...")
        if self._timeout_disabled:
            verify_timeout: float | None = None
        elif self.download_timeout is not None:
            verify_timeout = max(DEFAULT_VERIFY_TIMEOUT, self.download_timeout)
        else:
            verify_timeout = DEFAULT_VERIFY_TIMEOUT
        self._run(
            (
                self.python_executable,
                "-c",
                _VERIFY_SCRIPT,
                status,
                device,
                "" if runtime_dir is None else str(runtime_dir),
            ),
            timeout=verify_timeout,
            timeout_action=f"verifying Paddle {status} runtime ({device})",
        )

    def _persist(
        self,
        selection: PaddleRuntimeSelection,
        previous: PaddleRuntimeSelection | None,
        *,
        package_changed: bool = False,
    ) -> PaddleRuntimeSelection:
        selection = replace(selection, state_path=self.state_path)
        state_changed = previous is None or previous.stored_dict() != selection.stored_dict()
        result = replace(selection, changed=package_changed or state_changed)
        if state_changed:
            _write_state(self.state_path, selection)
        return result

    def _fail_setup(
        self,
        exc: PaddleSetupError,
        previous: PaddleRuntimeSelection | None,
        *,
        package_changed: bool = False,
        gpu_failure: str | None = None,
    ) -> NoReturn:
        result = PaddleRuntimeSelection(
            schema_version=STATE_SCHEMA_VERSION,
            status="error",
            distribution=None,
            version=None,
            ocr_device=None,
            cuda_flavor=None,
            reason=f"no usable Paddle runtime: {exc}",
            gpu_failure=gpu_failure,
            state_path=self.state_path,
        )
        result = self._persist(result, previous, package_changed=package_changed)
        raise PaddleSetupError(result.reason, result) from exc

    def _ensure_cpu(
        self,
        reason: str,
        previous: PaddleRuntimeSelection | None,
        *,
        gpu_failure: str | None = None,
    ) -> PaddleRuntimeSelection:
        target_dir = self._target_dir("cpu")
        package_changed = False
        runtime_dir: Path | None = None
        verified = False

        if _distributions_in_dir(target_dir) == {"paddlepaddle": PADDLE_VERSION}:
            try:
                package_changed = self._uninstall_venv_paddle()
            except PaddleSetupError as exc:
                self._fail_setup(
                    exc,
                    previous,
                    package_changed=package_changed,
                    gpu_failure=gpu_failure,
                )
            try:
                self._verify("cpu", "cpu", runtime_dir=target_dir)
            except _PaddleCommandTimeoutError as exc:
                self._fail_setup(
                    exc,
                    previous,
                    package_changed=package_changed,
                    gpu_failure=gpu_failure,
                )
            except PaddleSetupError:
                self._remove_target_dir(target_dir)
            else:
                runtime_dir = target_dir
                verified = True
        elif self._installed() == {"paddlepaddle": PADDLE_VERSION}:
            try:
                self._verify("cpu", "cpu", runtime_dir=None)
            except _PaddleCommandTimeoutError as exc:
                self._fail_setup(
                    exc,
                    previous,
                    package_changed=False,
                    gpu_failure=gpu_failure,
                )
            except PaddleSetupError:
                pass
            else:
                verified = True

        if not verified:
            installed_target = False
            try:
                self._ensure_uv()
                self._install_flavor(
                    "paddlepaddle",
                    "cpu",
                    target_dir,
                    progress_label="Installing pinned Paddle CPU fallback...",
                )
                installed_target = True
                package_changed = True
                self._uninstall_venv_paddle()
                self._verify("cpu", "cpu", runtime_dir=target_dir)
            except PaddleSetupError as exc:
                if installed_target:
                    self._remove_target_dir(target_dir)
                self._fail_setup(
                    exc,
                    previous,
                    package_changed=package_changed,
                    gpu_failure=gpu_failure,
                )
            runtime_dir = target_dir

        self.progress("Paddle CPU runtime is ready.")
        return self._persist(
            PaddleRuntimeSelection(
                schema_version=STATE_SCHEMA_VERSION,
                status="cpu",
                distribution="paddlepaddle",
                version=PADDLE_VERSION,
                ocr_device="cpu",
                cuda_flavor=None,
                reason=reason,
                gpu_failure=gpu_failure,
                runtime_dir=str(runtime_dir) if runtime_dir is not None else None,
                ocr_verified=True,
                state_path=self.state_path,
            ),
            previous,
            package_changed=package_changed,
        )

    def _fallback_gpu_to_cpu(
        self,
        exc: PaddleSetupError,
        previous: PaddleRuntimeSelection | None,
        *,
        phase: str,
    ) -> PaddleRuntimeSelection:
        if isinstance(exc, _PaddleCommandTimeoutError):
            failure = f"GPU {phase} timed out: {exc}"
            reason = (
                f"GPU {phase} timed out; using verified CPU Paddle. "
                f"Retry with {_TIMEOUT_RETRY_HINT}"
            )
        else:
            failure = f"GPU {phase} failed: {exc}"
            reason = f"GPU {phase} failed; using verified CPU Paddle"
        self.progress(f"Warning: {failure}; falling back to CPU.")
        return self._ensure_cpu(
            reason,
            previous,
            gpu_failure=failure,
        )

    def _ensure_gpu(
        self,
        probe: NvidiaProbe,
        previous: PaddleRuntimeSelection | None,
    ) -> PaddleRuntimeSelection:
        device = probe.selected_device
        flavor = cuda_flavor_for_version(probe.cuda_version)
        if device is None or flavor is None:
            return self._ensure_cpu(probe.reason, previous)
        ocr_device = f"gpu:{device.logical_index}"
        target_dir = self._target_dir(flavor)
        runtime_fingerprint = _build_runtime_fingerprint(
            distribution="paddlepaddle-gpu",
            version=PADDLE_VERSION,
            python_executable=self.python_executable,
            environ=self._current_environ(),
            gpu_uuid=device.uuid,
            driver_version=device.driver_version,
            cuda_flavor=flavor,
        )
        desired = PaddleRuntimeSelection(
            schema_version=STATE_SCHEMA_VERSION,
            status="gpu",
            distribution="paddlepaddle-gpu",
            version=PADDLE_VERSION,
            ocr_device=ocr_device,
            cuda_flavor=flavor,
            reason=(
                f"selected {device.name} (compute capability "
                f"{device.capability[0]}.{device.capability[1]}) with {flavor}"
            ),
            runtime_fingerprint=runtime_fingerprint,
            runtime_dir=str(target_dir),
            ocr_verified=True,
            state_path=self.state_path,
        )
        recorded_match = (
            previous is not None
            and previous.status == "gpu"
            and previous.version == PADDLE_VERSION
            and previous.cuda_flavor == flavor
            and previous.ocr_device == ocr_device
            and not previous.gpu_failure
        )
        existing_isolated = _distributions_in_dir(target_dir) == {
            "paddlepaddle-gpu": PADDLE_VERSION
        }
        existing_legacy = (
            not existing_isolated
            and recorded_match
            and previous is not None
            and previous.runtime_dir is None
            and self._installed() == {"paddlepaddle-gpu": PADDLE_VERSION}
        )
        if existing_isolated or existing_legacy:
            existing_dir: Path | None = target_dir if existing_isolated else None
            package_changed = False
            if existing_dir is not None and self._installed():
                try:
                    self._ensure_uv()
                except PaddleSetupError as exc:
                    self._fail_setup(exc, previous)
            try:
                if existing_dir is not None:
                    package_changed = self._uninstall_venv_paddle()
                self._verify("gpu", ocr_device, runtime_dir=existing_dir)
                self.progress(f"Paddle GPU runtime is ready on {ocr_device} ({flavor}).")
                return self._persist(
                    replace(
                        desired,
                        runtime_dir=str(existing_dir) if existing_dir is not None else None,
                    ),
                    previous,
                    package_changed=package_changed,
                )
            except PaddleSetupError as exc:
                if existing_dir is not None and not isinstance(
                    exc, _PaddleCommandTimeoutError
                ):
                    self._remove_target_dir(existing_dir)
                return self._fallback_gpu_to_cpu(exc, previous, phase="verification")

        try:
            self._ensure_uv()
        except PaddleSetupError as exc:
            self._fail_setup(exc, previous)

        package_changed = False
        try:
            self._install_flavor(
                "paddlepaddle-gpu",
                flavor,
                target_dir,
                progress_label=f"Installing Paddle GPU {flavor} for {ocr_device}...",
            )
            package_changed = True
            self._uninstall_venv_paddle()
            self._verify("gpu", ocr_device, runtime_dir=target_dir)
        except PaddleSetupError as exc:
            if package_changed:
                self._remove_target_dir(target_dir)
            return self._fallback_gpu_to_cpu(exc, previous, phase="setup")
        self.progress(f"Paddle GPU runtime is ready on {ocr_device} ({flavor}).")
        return self._persist(desired, previous, package_changed=package_changed)

    def ensure(
        self,
        *,
        force: bool = False,
        verify_cached: bool = True,
    ) -> PaddleRuntimeSelection:
        if (self.system, self.machine) == ("Darwin", "arm64"):
            return PaddleRuntimeSelection(
                schema_version=STATE_SCHEMA_VERSION,
                status="not-applicable",
                distribution=None,
                version=None,
                ocr_device=None,
                cuda_flavor=None,
                changed=False,
                reason="macOS frame OCR uses Apple Vision; Paddle setup is not applicable",
            )
        if (self.system, self.machine) != ("Linux", "x86_64"):
            result = PaddleRuntimeSelection(
                schema_version=STATE_SCHEMA_VERSION,
                status="error",
                distribution=None,
                version=None,
                ocr_device=None,
                cuda_flavor=None,
                changed=False,
                reason=(
                    "automatic Paddle setup supports Linux x86-64 only "
                    f"(detected {self.system} {self.machine})"
                ),
            )
            raise PaddleSetupError(result.reason, result)

        self._uv_executable = None
        lock_path = self.state_path.with_name("paddle-runtime.lock")
        lock_timeout = (
            None
            if self.download_timeout is None
            else max(DEFAULT_LOCK_TIMEOUT, self.download_timeout)
        )
        with _InterprocessLock(lock_path, timeout=lock_timeout):
            previous = _load_state(self.state_path)
            self._warn_if_runtime_missing(previous)
            if previous is not None and previous.gpu_failure and not force:
                selection = self._ensure_cpu(
                    "a recorded GPU failure suppresses automatic retry; use keyframe setup-paddle --force",
                    previous,
                    gpu_failure=previous.gpu_failure,
                )
            elif previous is not None and previous.status == "cpu" and not force:
                selection = self._ensure_cpu(previous.reason, previous)
            else:
                cached = (
                    self._try_cached_gpu(previous)
                    if not force and not verify_cached and not self._custom_gpu_probe
                    else None
                )
                if cached is not None:
                    selection = cached
                else:
                    probe = self.gpu_probe()
                    if (
                        probe.rocm
                        or probe.selected_device is None
                        or cuda_flavor_for_version(probe.cuda_version) is None
                    ):
                        selection = self._ensure_cpu(probe.reason, previous)
                    else:
                        selection = self._ensure_gpu(probe, previous)
            self._activate(selection.runtime_dir)
            return selection


def ensure_paddle_runtime(
    *,
    force: bool = False,
    verify_cached: bool = True,
    progress: Callable[[str], None] | None = None,
    state_path: Path | None = None,
    download_timeout: float | None = None,
) -> PaddleRuntimeSelection:
    return PaddleRuntimeManager(
        state_path=state_path,
        progress=progress,
        download_timeout=download_timeout,
    ).ensure(
        force=force,
        verify_cached=verify_cached,
    )


def record_gpu_runtime_failure(
    selection: PaddleRuntimeSelection | None,
    failure: str,
    *,
    state_path: Path | None = None,
) -> PaddleRuntimeSelection | None:
    """Record a successful in-process GPU-to-CPU OCR fallback for the next run."""

    if selection is None or selection.status != "gpu":
        return selection
    path = state_path or selection.state_path or state_file_path()
    fallback = PaddleRuntimeSelection(
        schema_version=STATE_SCHEMA_VERSION,
        status="cpu",
        distribution=selection.distribution,
        version=selection.version,
        ocr_device="cpu",
        cuda_flavor=selection.cuda_flavor,
        reason="PaddleOCR failed on GPU and succeeded on CPU; CPU repair is pending",
        changed=True,
        gpu_failure=failure,
        pending_cpu_install=True,
        state_path=path,
    )
    with _InterprocessLock(path.with_name("paddle-runtime.lock")):
        _write_state(path, fallback)
    return fallback
