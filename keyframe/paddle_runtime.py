"""Automatic, transactional Paddle runtime selection for Linux frame OCR."""

from __future__ import annotations

import codecs
import http.client
import importlib
import json
import math
import os
import platform
import re
import select
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, NoReturn

from keyframe.gpu_probe import (
    CUDA_FLAVORS,
    MINIMUM_COMPUTE_CAPABILITY,
    PADDLE_CUDA_FLAVORS,
    NvidiaDevice,
    NvidiaProbe,
    _default_runner,
    _parse_capability,
    _parse_version,
    _run_probe,
    cuda_flavor_for_version,
    match_visible_device,
    parse_nvidia_smi_devices,
    probe_nvidia,
    query_nvidia_smi_devices,
    visible_cuda_tokens,
)


PADDLE_VERSION = "3.3.1"
PADDLEOCR_VERSION = "3.8.0"
STATE_SCHEMA_VERSION = 2
_LEGACY_STATE_SCHEMA_VERSION = 1
_PADDLE_CONSTRAINTS_NUMPY = "numpy<2.4"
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


class PaddleSetupError(RuntimeError):
    """No verified Paddle runtime could be established."""

    def __init__(
        self,
        message: str,
        result: PaddleRuntimeSelection | PaddleWorkerSelection | None = None,
    ):
        super().__init__(message)
        self.result = result


class _PaddleCommandTimeoutError(PaddleSetupError):
    """A Paddle setup subprocess exceeded its timeout."""


class _PaddleModelAcquisitionError(PaddleSetupError):
    """PP-OCR model download or remote host access failed during verification."""


class _PaddleWorkerCudaOOMError(PaddleSetupError):
    """Worker verification hit CUDA out-of-memory."""


class _PaddleUvUnavailableError(PaddleSetupError):
    """uv binary could not be located or executed."""


class _GpuFallback(Exception):
    def __init__(self, exc: PaddleSetupError, phase: str):
        self.exc = exc
        self.phase = phase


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
    "model hoster", "failed to download", "cannot download",
    "could not resolve host", "name or service not known", "temporary failure in name resolution",
    "nodename nor servname", "network is unreachable", "connection refused", "connection reset",
    "connection timed out", "remote end closed connection", "max retries exceeded",
    "failed to establish a new connection", "offline mode",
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
        raw_value = env.get(TIMEOUT_ENV_VAR)
        source = TIMEOUT_ENV_VAR

    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return None, False

    parsed: float | None = None
    if not isinstance(raw_value, bool):
        try:
            parsed = float(str(raw_value).strip())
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
class PaddleWorkerSelection:
    status: str
    distribution: str | None
    version: str | None
    paddleocr_version: str | None
    ocr_device: str | None
    cuda_flavor: str | None
    worker_python: str | None
    venv_dir: str | None
    changed: bool
    reason: str
    gpu_failure: str | None = None
    schema_version: int = STATE_SCHEMA_VERSION

    @property
    def usable(self) -> bool:
        return (
            self.status in {"gpu", "cpu"}
            and bool(self.worker_python)
            and bool(self.ocr_device)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "distribution": self.distribution,
            "version": self.version,
            "paddleocr_version": self.paddleocr_version,
            "ocr_device": self.ocr_device,
            "cuda_flavor": self.cuda_flavor,
            "worker_python": self.worker_python,
            "venv_dir": self.venv_dir,
            "changed": self.changed,
            "reason": self.reason,
            "gpu_failure": self.gpu_failure,
        }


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


def _xdg_path(
    env_var: str,
    default_parts: tuple[str, ...],
    environ: Mapping[str, str] | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    configured = env.get(env_var)
    return Path(configured).expanduser() if configured else Path.home().joinpath(*default_parts)


def state_file_path(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_STATE_HOME", (".local", "state"), environ) / "keyframe" / "paddle-runtime.json"


def python_abi_tag() -> str:
    return sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"


def uv_cache_dir(
    flavor: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    return _xdg_path("XDG_CACHE_HOME", (".cache",), environ) / "keyframe" / "uv" / flavor


def paddle_uv_cache_dir(
    flavor: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    return _xdg_path("XDG_CACHE_HOME", (".cache",), environ) / "keyframe" / "uv" / f"paddle-{flavor}"


def paddleocr_uv_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_CACHE_HOME", (".cache",), environ) / "keyframe" / "uv" / "paddleocr"


def paddle_data_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_DATA_HOME", (".local", "share"), environ) / "keyframe" / "paddle"


def paddle_venv_root(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_DATA_HOME", (".local", "share"), environ) / "keyframe" / "paddle-venv"


def paddle_venv_dir(
    flavor: str,
    *,
    python_abi: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    abi = python_abi or python_abi_tag()
    return (
        paddle_venv_root(environ)
        / abi
        / f"{PADDLE_VERSION}-ocr{PADDLEOCR_VERSION}-{flavor}"
    )


def paddle_venv_lock_path(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_STATE_HOME", (".local", "state"), environ) / "keyframe" / "paddle-venv.lock"


def gpu_failure_marker_path(environ: Mapping[str, str] | None = None) -> Path:
    return (
        _xdg_path("XDG_STATE_HOME", (".local", "state"), environ)
        / "keyframe"
        / "paddle-gpu-failure.json"
    )


def _filter_non_managed_paths(
    paths: Sequence[str],
    managed_root: Path,
    *,
    exclude: Path | None = None,
) -> list[str]:
    filtered: list[str] = []
    for entry in paths:
        resolved: Path | None = None
        if entry:
            try:
                resolved = Path(entry).expanduser().resolve()
            except OSError:
                resolved = None
        if resolved is not None and (
            resolved.is_relative_to(managed_root)
            or (exclude is not None and resolved == exclude)
        ):
            continue
        filtered.append(entry)
    return filtered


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
    new_path = _filter_non_managed_paths(path_list, managed_root, exclude=target)
    if target is not None:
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


def _run_streaming_to_stderr(
    command: Sequence[str],
    *,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    cmd = tuple(command)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=None if env is None else dict(env),
    )
    assert proc.stderr is not None
    stderr_fd = proc.stderr.fileno()
    stderr_tail = bytearray()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    deadline = None if timeout is None else time.monotonic() + timeout
    forward_failed = False

    def _forward(text: str) -> None:
        nonlocal forward_failed
        if not text or forward_failed:
            return
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except OSError:
            forward_failed = True

    try:
        while True:
            wait_seconds = None if deadline is None else deadline - time.monotonic()
            if wait_seconds is not None and wait_seconds <= 0:
                raise TimeoutError
            ready, _, _ = select.select([stderr_fd], [], [], wait_seconds)
            if not ready:
                continue
            chunk = os.read(stderr_fd, 4096)
            if not chunk:
                break
            stderr_tail.extend(chunk)
            if len(stderr_tail) > _STREAM_TAIL_LIMIT_BYTES:
                del stderr_tail[:-_STREAM_TAIL_LIMIT_BYTES]
            _forward(decoder.decode(chunk, final=False))
        _forward(decoder.decode(b"", final=True))
        returncode = proc.wait(
            timeout=None if deadline is None else max(0.0, deadline - time.monotonic())
        )
    except BaseException as exc:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except OSError:
                pass
        if isinstance(exc, (subprocess.TimeoutExpired, TimeoutError)):
            raise subprocess.TimeoutExpired(
                cmd,
                timeout if timeout is not None else 0.0,
                output="",
                stderr=bytes(stderr_tail).decode("utf-8", errors="replace"),
            ) from None
        raise
    finally:
        proc.stderr.close()

    return subprocess.CompletedProcess(
        cmd,
        returncode,
        "",
        bytes(stderr_tail).decode("utf-8", errors="replace"),
    )


def _distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _write_json_atomic(path: Path, payload: Mapping[str, Any], *, prefix: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=prefix,
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _worker_python_path(venv_dir: Path) -> Path:
    return venv_dir / "bin" / "python"


def _ready_marker_path(target_dir: Path) -> Path:
    return target_dir / "ready.json"


def _expected_ready_payload(
    *,
    flavor: str,
    distribution: str,
    python_abi: str,
) -> dict[str, Any]:
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "flavor": flavor,
        "distribution": distribution,
        "paddle_version": PADDLE_VERSION,
        "paddleocr_version": PADDLEOCR_VERSION,
        "python_abi": python_abi,
        "verified": True,
    }


def _is_worker_python_executable(worker_python: Path) -> bool:
    try:
        return worker_python.is_file() and os.access(worker_python, os.X_OK)
    except OSError:
        return False


def _is_venv_ready(
    target_dir: Path,
    *,
    flavor: str,
    distribution: str,
    python_abi: str,
) -> bool:
    if not _is_worker_python_executable(_worker_python_path(target_dir)):
        return False
    try:
        payload = json.loads(_ready_marker_path(target_dir).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, Mapping):
        return False
    if payload.get("verified") is not True or type(payload.get("schema_version")) is not int:
        return False
    return dict(payload) == _expected_ready_payload(
        flavor=flavor,
        distribution=distribution,
        python_abi=python_abi,
    )


def _venv_site_packages_dirs(venv_dir: Path) -> list[Path]:
    candidates = sorted(
        path
        for pattern in ("lib/python*/site-packages", "lib64/python*/site-packages")
        for path in venv_dir.glob(pattern)
        if path.is_dir()
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _venv_paddle_distributions(venv_dir: Path) -> dict[str, str]:
    site_dirs = _venv_site_packages_dirs(venv_dir)
    if not site_dirs:
        return {}
    return _paddle_distributions_in_paths([str(path) for path in site_dirs])


def load_gpu_failure_marker(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    path = gpu_failure_marker_path(environ)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, Mapping)
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != STATE_SCHEMA_VERSION
    ):
        return None
    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None
    driver_version = payload.get("driver_version")
    gpu_uuid = payload.get("gpu_uuid")
    recorded_at = payload.get("recorded_at")
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "reason": reason,
        "driver_version": str(driver_version) if driver_version is not None else None,
        "gpu_uuid": str(gpu_uuid) if gpu_uuid is not None else None,
        "recorded_at": str(recorded_at) if recorded_at is not None else None,
    }


def record_gpu_worker_failure(
    reason: str,
    *,
    driver_version: str | None = None,
    gpu_uuid: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    payload = {
        "schema_version": STATE_SCHEMA_VERSION,
        "reason": str(reason),
        "driver_version": str(driver_version) if driver_version is not None else None,
        "gpu_uuid": str(gpu_uuid) if gpu_uuid is not None else None,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(
        gpu_failure_marker_path(environ),
        payload,
        prefix="paddle-gpu-failure-",
    )
    return payload


def clear_gpu_failure_marker(environ: Mapping[str, str] | None = None) -> bool:
    path = gpu_failure_marker_path(environ)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _atomic_promote_dir(staged_dir: Path, target_dir: Path) -> None:
    if not os.path.lexists(target_dir):
        os.replace(staged_dir, target_dir)
        return

    backup_dir = Path(
        tempfile.mkdtemp(prefix=f"{target_dir.name}-backup-", dir=target_dir.parent)
    )
    backup_dir.rmdir()
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staged_dir, target_dir)
    except BaseException:
        if os.path.lexists(backup_dir) and not os.path.lexists(target_dir):
            try:
                os.replace(backup_dir, target_dir)
            except OSError:
                pass
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _uv_env(
    environ: Mapping[str, str],
    *,
    download_timeout: float | None = None,
) -> dict[str, str]:
    env = {
        key: value
        for key, value in environ.items()
        if key != "VIRTUAL_ENV"
        and (not key.startswith("UV_") or key in _UV_PASSTHROUGH_ENV_VARS)
    }
    if not str(env.get("UV_HTTP_TIMEOUT", "")).strip():
        if download_timeout is None:
            timeout_seconds = DEFAULT_UV_HTTP_TIMEOUT_SECONDS
        else:
            timeout_seconds = max(
                1,
                min(
                    DEFAULT_UV_HTTP_TIMEOUT_SECONDS,
                    int(math.ceil(download_timeout)),
                ),
            )
        env["UV_HTTP_TIMEOUT"] = str(timeout_seconds)
    if not str(env.get("UV_HTTP_RETRIES", "")).strip():
        env["UV_HTTP_RETRIES"] = str(DEFAULT_UV_HTTP_RETRIES)
    return env


def _find_uv(python_executable: str, environ: Mapping[str, str]) -> str:
    if os.path.dirname(python_executable):
        sibling = Path(python_executable).parent / "uv"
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
    path_env = environ.get("PATH")
    if path_env:
        which_uv = shutil.which("uv", path=path_env)
        if which_uv:
            return which_uv
    raise _PaddleUvUnavailableError(
        "uv is unavailable for Paddle runtime setup "
        "(not found next to Python interpreter, via uv package, or on PATH); "
        "reinstall keyframe or install uv onto PATH and retry"
    )


def _run_subprocess(
    runner: Callable[..., subprocess.CompletedProcess],
    command: Sequence[str],
    *,
    timeout: float | None = None,
    stream_output: bool = False,
    timeout_action: str | None = None,
    env: Mapping[str, str] | None = None,
    model_acquisition_exit_code: int | None = None,
) -> subprocess.CompletedProcess:
    try:
        if stream_output and runner is _default_runner:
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
                "capture_output": True,
            }
            if env is not None:
                run_kwargs["env"] = dict(env)
            result = runner(tuple(command), **run_kwargs)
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
        cleaned_stderr = _ANSI_ESCAPE_RE.sub("", result.stderr or "").strip()
        cleaned_stdout = _ANSI_ESCAPE_RE.sub("", result.stdout or "").strip()
        detail = cleaned_stderr or cleaned_stdout or "no command output"
        if (
            model_acquisition_exit_code is not None
            and result.returncode == model_acquisition_exit_code
        ):
            raise _PaddleModelAcquisitionError(detail)
        if (
            stream_output
            and timeout_action is not None
            and "timed out" in cleaned_stderr.lower()
        ):
            raise _PaddleCommandTimeoutError(
                f"timed out {timeout_action}: {detail}; "
                f"retry with UV_HTTP_TIMEOUT=<seconds> or {_TIMEOUT_RETRY_HINT}"
            )
        raise PaddleSetupError(f"command exited {result.returncode}: {detail}")
    return result


def _verify_worker_with_client(
    worker_python: Path,
    device: str,
    timeout: float | None,
) -> dict[str, Any] | None:
    from keyframe.paddle_ocr_client import (
        PaddleOCRClient,
        PaddleOCRCudaOOMError,
        PaddleOCRRuntimeError,
    )

    client = PaddleOCRClient(
        worker_python=worker_python,
        device=device,
        timeout=timeout,
        allow_fallback=False,
    )
    try:
        client.verify()
        return client.hello_info
    except PaddleOCRCudaOOMError as exc:
        raise _PaddleWorkerCudaOOMError(str(exc)) from exc
    except PaddleOCRRuntimeError as exc:
        if exc.code == "model_acquisition_failed":
            if client.hello_info is not None:
                raise _PaddleModelAcquisitionError(str(exc)) from exc
            raise PaddleSetupError(f"worker verification failed on {device}: {exc}") from exc
        raise
    finally:
        client.close()


def _load_state(path: Path) -> PaddleRuntimeSelection | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping) or payload.get("schema_version") != _LEGACY_STATE_SCHEMA_VERSION:
        return None
    status = payload.get("status")
    if status not in {"gpu", "cpu", "not-applicable", "error"}:
        return None
    return PaddleRuntimeSelection(
        schema_version=_LEGACY_STATE_SCHEMA_VERSION,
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


def configure_paddle_process_env() -> None:
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def create_paddle_ocr(device: str) -> Any:
    """Construct a PaddleOCR engine with oneDNN disabled and bounded CPU threads."""
    configure_paddle_process_env()
    if (
        "paddle" not in sys.modules
        and "paddleocr" not in sys.modules
        and (platform.system(), platform.machine().lower()) == ("Linux", "x86_64")
        and not _paddle_distributions_in_paths(sys.path)
    ):
        saved = load_paddle_runtime_state()
        if (
            saved is not None
            and saved.usable
            and saved.runtime_dir
            and Path(saved.runtime_dir).parent.name == python_abi_tag()
        ):
            activate_paddle_runtime(saved.runtime_dir)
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
from pathlib import Path
import sys
mode = sys.argv[1]
device = sys.argv[2]
runtime_dir = sys.argv[3] if len(sys.argv) > 3 else ""
if runtime_dir and runtime_dir not in sys.path:
    sys.path.append(runtime_dir)
from keyframe.paddle_runtime import (
    _is_model_acquisition_error,
    configure_paddle_process_env,
    create_paddle_ocr,
    run_ocr_smoke_check,
)
configure_paddle_process_env()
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
try:
    engine = create_paddle_ocr(device)
    run_ocr_smoke_check(engine)
except Exception as exc:
    if _is_model_acquisition_error(exc):
        print(f"OCR model acquisition failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(3)
    raise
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
            return _paddle_distributions_in_paths(
                _filter_non_managed_paths(sys.path, managed_root)
            )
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

    def _try_cached_cpu(
        self,
        previous: PaddleRuntimeSelection | None,
    ) -> PaddleRuntimeSelection | None:
        if (
            previous is None
            or previous.status != "cpu"
            or previous.pending_cpu_install
            or not previous.ocr_verified
            or previous.distribution != "paddlepaddle"
            or previous.version != PADDLE_VERSION
            or previous.ocr_device != "cpu"
        ):
            return None
        if not self._selection_is_present(previous):
            return None
        if previous.runtime_dir and self._installed():
            return None
        self.progress("Using verified Paddle CPU runtime.")
        return replace(previous, changed=False, state_path=self.state_path)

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
        return _uv_env(
            self._current_environ(),
            download_timeout=self.download_timeout,
        )

    def _run(
        self,
        command: Sequence[str],
        *,
        timeout: float | None = None,
        stream_output: bool = False,
        timeout_action: str | None = None,
        env: Mapping[str, str] | None = None,
        model_acquisition_exit_code: int | None = None,
    ) -> subprocess.CompletedProcess:
        return _run_subprocess(
            self.runner,
            command,
            timeout=timeout,
            stream_output=stream_output,
            timeout_action=timeout_action,
            env=env,
            model_acquisition_exit_code=model_acquisition_exit_code,
        )

    def _resolve_uv_executable(self) -> str:
        return _find_uv(self.python_executable, self._current_environ())

    def _ensure_uv(self) -> str:
        if self._uv_executable is not None:
            return self._uv_executable
        uv_bin = self._resolve_uv_executable()
        try:
            self._run((uv_bin, "--version"), timeout=30.0, env=self._uv_env())
        except PaddleSetupError as exc:
            raise _PaddleUvUnavailableError(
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

    @staticmethod
    def _promote_staged_dir(staged_dir: Path, target_dir: Path) -> None:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        os.replace(staged_dir, target_dir)

    def _uv_install_to_staged_target(
        self,
        distribution: str,
        flavor: str,
        cache_dir: Path,
        target_dir: Path,
        *,
        offline: bool,
        stream_output: bool,
    ) -> Path:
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
            return staged_dir
        except BaseException:
            if staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)
            raise

    def _install_flavor(
        self,
        distribution: str,
        flavor: str,
        target_dir: Path,
        *,
        progress_label: str,
    ) -> Path:
        cache_dir = uv_cache_dir(flavor, self._current_environ())
        had_cache = cache_dir.is_dir() and any(cache_dir.iterdir())
        if had_cache:
            self.progress(
                f"Trying cached {distribution}=={PADDLE_VERSION} ({flavor}) install from {cache_dir}..."
            )
            try:
                return self._uv_install_to_staged_target(
                    distribution,
                    flavor,
                    cache_dir,
                    target_dir,
                    offline=True,
                    stream_output=False,
                )
            except _PaddleCommandTimeoutError:
                raise
            except PaddleSetupError as exc:
                self.progress(
                    f"Cached {distribution}=={PADDLE_VERSION} ({flavor}) install unavailable "
                    f"({exc}); fetching online..."
                )
        self.progress(progress_label)
        try:
            return self._uv_install_to_staged_target(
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
            return self._uv_install_to_staged_target(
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
        verify_env = {**self._current_environ(), "PYTHONDONTWRITEBYTECODE": "1"}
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
            env=verify_env,
            model_acquisition_exit_code=3,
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
    ) -> NoReturn:
        preserved_gpu_failure = (
            previous.gpu_failure
            if previous is not None and previous.status in {"cpu", "error"}
            else None
        )
        result = PaddleRuntimeSelection(
            schema_version=_LEGACY_STATE_SCHEMA_VERSION,
            status="error",
            distribution=None,
            version=None,
            ocr_device=None,
            cuda_flavor=None,
            reason=f"no usable Paddle runtime: {exc}",
            gpu_failure=preserved_gpu_failure,
            state_path=self.state_path,
        )
        result = self._persist(result, previous, package_changed=package_changed)
        raise PaddleSetupError(result.reason, result) from exc

    def _ensure_target(
        self,
        *,
        status: str,
        distribution: str,
        flavor: str,
        ocr_device: str,
        target_dir: Path,
        previous: PaddleRuntimeSelection | None,
        allow_legacy_venv: bool,
        install_progress_label: str,
        fallback_on_error: bool = False,
    ) -> tuple[Path | None, bool]:
        package_changed = False
        expected = {distribution: PADDLE_VERSION}

        existing_isolated = _distributions_in_dir(target_dir) == expected
        if existing_isolated or allow_legacy_venv:
            existing_dir = target_dir if existing_isolated else None
            if existing_dir is not None:
                try:
                    package_changed = self._uninstall_venv_paddle()
                except PaddleSetupError as exc:
                    self._fail_setup(exc, previous, package_changed=package_changed)
            try:
                self._verify(status, ocr_device, runtime_dir=existing_dir)
            except _PaddleModelAcquisitionError as exc:
                self._fail_setup(exc, previous, package_changed=package_changed)
            except _PaddleCommandTimeoutError as exc:
                if fallback_on_error:
                    raise _GpuFallback(exc, "verification") from exc
                self._fail_setup(exc, previous, package_changed=package_changed)
            except PaddleSetupError as exc:
                if existing_dir is not None:
                    self._remove_target_dir(existing_dir)
                if fallback_on_error:
                    raise _GpuFallback(exc, "verification") from exc
            else:
                return existing_dir, package_changed

        try:
            self._ensure_uv()
        except PaddleSetupError as exc:
            self._fail_setup(exc, previous, package_changed=package_changed)

        staged_dir: Path | None = None
        try:
            try:
                staged_dir = self._install_flavor(
                    distribution,
                    flavor,
                    target_dir,
                    progress_label=install_progress_label,
                )
            except PaddleSetupError as exc:
                if fallback_on_error:
                    raise _GpuFallback(exc, "setup") from exc
                self._fail_setup(exc, previous, package_changed=package_changed)

            try:
                if self._uninstall_venv_paddle():
                    package_changed = True
            except PaddleSetupError as exc:
                self._fail_setup(exc, previous, package_changed=package_changed)

            try:
                self._verify(status, ocr_device, runtime_dir=staged_dir)
            except _PaddleModelAcquisitionError as exc:
                if staged_dir is not None and staged_dir.exists():
                    self._promote_staged_dir(staged_dir, target_dir)
                    package_changed = True
                self._fail_setup(exc, previous, package_changed=package_changed)
            except PaddleSetupError as exc:
                if fallback_on_error:
                    raise _GpuFallback(exc, "setup") from exc
                self._fail_setup(exc, previous, package_changed=package_changed)
            else:
                self._promote_staged_dir(staged_dir, target_dir)
                package_changed = True
        except OSError as exc:
            self._fail_setup(
                PaddleSetupError(f"Paddle runtime filesystem operation failed: {exc}"),
                previous,
                package_changed=package_changed,
            )
        finally:
            if staged_dir is not None and staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)

        return target_dir, package_changed

    def _ensure_cpu(
        self,
        reason: str,
        previous: PaddleRuntimeSelection | None,
        *,
        gpu_failure: str | None = None,
    ) -> PaddleRuntimeSelection:
        runtime_dir, package_changed = self._ensure_target(
            status="cpu",
            distribution="paddlepaddle",
            flavor="cpu",
            ocr_device="cpu",
            target_dir=self._target_dir("cpu"),
            previous=previous,
            allow_legacy_venv=self._installed() == {"paddlepaddle": PADDLE_VERSION},
            install_progress_label="Installing pinned Paddle CPU fallback...",
            fallback_on_error=False,
        )
        self.progress("Paddle CPU runtime is ready.")
        return self._persist(
            PaddleRuntimeSelection(
                schema_version=_LEGACY_STATE_SCHEMA_VERSION,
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
        recorded_match = (
            previous is not None
            and previous.status == "gpu"
            and previous.version == PADDLE_VERSION
            and previous.cuda_flavor == flavor
            and previous.ocr_device == ocr_device
            and not previous.gpu_failure
        )
        try:
            runtime_dir, package_changed = self._ensure_target(
                status="gpu",
                distribution="paddlepaddle-gpu",
                flavor=flavor,
                ocr_device=ocr_device,
                target_dir=target_dir,
                previous=previous,
                allow_legacy_venv=(
                    recorded_match
                    and previous is not None
                    and previous.runtime_dir is None
                    and self._installed() == {"paddlepaddle-gpu": PADDLE_VERSION}
                ),
                install_progress_label=f"Installing Paddle GPU {flavor} for {ocr_device}...",
                fallback_on_error=True,
            )
        except _GpuFallback as fallback:
            return self._fallback_gpu_to_cpu(
                fallback.exc, previous, phase=fallback.phase
            )
        runtime_fingerprint = _build_runtime_fingerprint(
            distribution="paddlepaddle-gpu",
            version=PADDLE_VERSION,
            python_executable=self.python_executable,
            environ=self._current_environ(),
            gpu_uuid=device.uuid,
            driver_version=device.driver_version,
            cuda_flavor=flavor,
        )
        self.progress(f"Paddle GPU runtime is ready on {ocr_device} ({flavor}).")
        return self._persist(
            PaddleRuntimeSelection(
                schema_version=_LEGACY_STATE_SCHEMA_VERSION,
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
                runtime_dir=str(runtime_dir) if runtime_dir is not None else None,
                ocr_verified=True,
                state_path=self.state_path,
            ),
            previous,
            package_changed=package_changed,
        )

    def ensure(
        self,
        *,
        force: bool = False,
        verify_cached: bool = True,
    ) -> PaddleRuntimeSelection:
        if (self.system, self.machine) == ("Darwin", "arm64"):
            return PaddleRuntimeSelection(
                schema_version=_LEGACY_STATE_SCHEMA_VERSION,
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
                schema_version=_LEGACY_STATE_SCHEMA_VERSION,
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
        try:
            with _InterprocessLock(lock_path, timeout=lock_timeout):
                previous = _load_state(self.state_path)
                self._warn_if_runtime_missing(previous)
                cached_cpu = (
                    self._try_cached_cpu(previous)
                    if not force and not verify_cached
                    else None
                )
                if cached_cpu is not None:
                    selection = cached_cpu
                elif previous is not None and previous.gpu_failure and not force:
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
        except OSError as exc:
            raise PaddleSetupError(
                f"Paddle runtime filesystem operation failed: {exc}"
            ) from exc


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
        schema_version=_LEGACY_STATE_SCHEMA_VERSION,
        status="cpu",
        distribution=selection.distribution,
        version=selection.version,
        ocr_device="cpu",
        cuda_flavor=selection.cuda_flavor,
        reason="PaddleOCR failed on GPU and succeeded on CPU; CPU repair is pending",
        changed=True,
        gpu_failure=failure,
        pending_cpu_install=True,
        runtime_dir=selection.runtime_dir,
        state_path=path,
    )
    with _InterprocessLock(path.with_name("paddle-runtime.lock")):
        _write_state(path, fallback)
    return fallback


class PaddleVenvManager:
    """Provision, verify, and reuse isolated Linux PaddleOCR worker virtualenvs."""

    def __init__(
        self,
        *,
        python_abi: str | None = None,
        system: str | None = None,
        machine: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
        gpu_probe: Callable[[], NvidiaProbe] | None = None,
        verifier: Callable[[Path, str, float | None], Any] | None = None,
        progress: Callable[[str], None] | None = None,
        python_executable: str = sys.executable,
        environ: Mapping[str, str] | None = None,
        download_timeout: float | None = None,
    ) -> None:
        self.python_abi = python_abi or python_abi_tag()
        self.system = system or platform.system()
        self.machine = (machine or platform.machine()).lower()
        self.runner = runner
        self._environ = environ
        self.gpu_probe = gpu_probe or (
            lambda: probe_nvidia(
                runner=runner,
                environ=self._current_environ(),
            )
        )
        self._verifier = verifier or _verify_worker_with_client
        self.progress = progress or (lambda _message: None)
        self.python_executable = python_executable
        self._uv_executable: str | None = None
        self.download_timeout, self._timeout_disabled = _resolve_download_timeout(
            download_timeout,
            self._current_environ(),
        )

    def _current_environ(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _venv_dir(self, flavor: str) -> Path:
        return paddle_venv_dir(
            flavor,
            python_abi=self.python_abi,
            environ=self._current_environ(),
        )

    def _uv_env(self) -> dict[str, str]:
        return _uv_env(
            self._current_environ(),
            download_timeout=self.download_timeout,
        )

    def _verify_timeout(self) -> float | None:
        if self._timeout_disabled:
            return None
        if self.download_timeout is not None:
            return self.download_timeout
        return DEFAULT_VERIFY_TIMEOUT

    def _lock_timeout(self) -> float | None:
        if self.download_timeout is None:
            return None
        return max(DEFAULT_LOCK_TIMEOUT, self.download_timeout)

    def _unsupported_selection(self) -> PaddleWorkerSelection:
        return PaddleWorkerSelection(
            status="unsupported",
            distribution=None,
            version=None,
            paddleocr_version=None,
            ocr_device=None,
            cuda_flavor=None,
            worker_python=None,
            venv_dir=None,
            changed=False,
            reason=(
                "isolated PaddleOCR worker supports Linux x86-64 only "
                f"(detected {self.system} {self.machine})"
            ),
        )

    def _error_result(
        self,
        reason: str,
        *,
        changed: bool = False,
        gpu_failure: str | None = None,
    ) -> PaddleWorkerSelection:
        return PaddleWorkerSelection(
            status="error",
            distribution=None,
            version=None,
            paddleocr_version=None,
            ocr_device=None,
            cuda_flavor=None,
            worker_python=None,
            venv_dir=None,
            changed=changed,
            reason=reason,
            gpu_failure=gpu_failure,
        )

    def _run(
        self,
        command: Sequence[str],
        *,
        timeout: float | None = None,
        stream_output: bool = False,
        timeout_action: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess:
        return _run_subprocess(
            self.runner,
            command,
            timeout=timeout,
            stream_output=stream_output,
            timeout_action=timeout_action,
            env=env,
        )

    def _ensure_uv(self) -> str:
        if self._uv_executable is not None:
            return self._uv_executable
        uv_bin = _find_uv(self.python_executable, self._current_environ())
        try:
            self._run((uv_bin, "--version"), timeout=30.0, env=self._uv_env())
        except PaddleSetupError as exc:
            raise _PaddleUvUnavailableError(
                f"uv is unavailable for Paddle runtime setup ({uv_bin} --version failed: {exc}); "
                "reinstall keyframe or install uv onto PATH and retry"
            ) from exc
        self._uv_executable = uv_bin
        return uv_bin

    def _run_cached_uv_pip_step(
        self,
        *,
        label: str,
        cache_dir: Path,
        build_command: Callable[[bool], tuple[str, ...]],
        progress_label: str,
    ) -> None:
        had_cache = cache_dir.is_dir() and any(cache_dir.iterdir())
        cache_dir.mkdir(parents=True, exist_ok=True)
        if had_cache:
            self.progress(f"Trying cached {label} install from {cache_dir}...")
            try:
                self._run(
                    build_command(True),
                    timeout=self.download_timeout,
                    stream_output=False,
                    timeout_action=f"installing {label} from cache",
                    env=self._uv_env(),
                )
                return
            except _PaddleCommandTimeoutError:
                raise
            except PaddleSetupError as exc:
                self.progress(
                    f"Cached {label} install unavailable ({exc}); fetching online..."
                )
        self.progress(progress_label)
        try:
            self._run(
                build_command(False),
                timeout=self.download_timeout,
                stream_output=True,
                timeout_action=f"downloading/installing {label}",
                env=self._uv_env(),
            )
            return
        except _PaddleCommandTimeoutError:
            raise
        except PaddleSetupError as exc:
            if not had_cache:
                raise
            self.progress(
                f"Warning: {label} install failed with existing uv cache ({exc}); "
                f"clearing {cache_dir} and retrying..."
            )
            shutil.rmtree(cache_dir, ignore_errors=True)
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._run(
                build_command(False),
                timeout=self.download_timeout,
                stream_output=True,
                timeout_action=f"downloading/installing {label}",
                env=self._uv_env(),
            )

    def _verify_worker(self, worker_python: Path, device: str) -> None:
        from keyframe.paddle_ocr_client import PaddleOCRCudaOOMError, PaddleOCRRuntimeError

        self.progress(f"Verifying PaddleOCR worker on {device}...")
        timeout = self._verify_timeout()
        try:
            self._verifier(worker_python, device, timeout)
        except (_PaddleModelAcquisitionError, _PaddleWorkerCudaOOMError, _PaddleCommandTimeoutError):
            raise
        except PaddleOCRCudaOOMError as exc:
            raise _PaddleWorkerCudaOOMError(str(exc)) from exc
        except PaddleOCRRuntimeError as exc:
            if exc.code == "model_acquisition_failed" and exc.phase != "init":
                raise _PaddleModelAcquisitionError(str(exc)) from exc
            if exc.code == "cuda_oom":
                raise _PaddleWorkerCudaOOMError(str(exc)) from exc
            if "timed out" in str(exc).lower():
                raise _PaddleCommandTimeoutError(
                    f"timed out verifying PaddleOCR worker ({device}): {exc}; "
                    f"retry with {_TIMEOUT_RETRY_HINT}"
                ) from exc
            raise PaddleSetupError(f"worker verification failed on {device}: {exc}") from exc
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            raise _PaddleCommandTimeoutError(
                f"timed out verifying PaddleOCR worker ({device}): {exc}; "
                f"retry with {_TIMEOUT_RETRY_HINT}"
            ) from exc
        except PaddleSetupError:
            raise
        except Exception as exc:
            raise PaddleSetupError(
                f"worker verification failed on {device}: {type(exc).__name__}: {exc}"
            ) from exc

    def _provision_target(
        self,
        *,
        flavor: str,
        distribution: str,
        ocr_device: str,
        target_dir: Path,
    ) -> Path:
        uv_bin = self._ensure_uv()
        env = self._current_environ()
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_dir = Path(
            tempfile.mkdtemp(prefix=f"{target_dir.name}-staging-", dir=target_dir.parent)
        )
        staged_python = _worker_python_path(staged_dir)

        constraints_fd, constraints_name = tempfile.mkstemp(
            prefix=f"{target_dir.name}-constraints-",
            suffix=".txt",
            dir=target_dir.parent,
        )
        constraints_file = Path(constraints_name)
        try:
            with os.fdopen(constraints_fd, "w", encoding="utf-8") as handle:
                handle.write(f"{distribution}=={PADDLE_VERSION}\n")
                handle.write(f"{_PADDLE_CONSTRAINTS_NUMPY}\n")

            self.progress(f"Creating isolated PaddleOCR worker venv ({flavor})...")
            self._run(
                (
                    uv_bin,
                    "venv",
                    "--no-config",
                    "--no-python-downloads",
                    "--relocatable",
                    "--python",
                    self.python_executable,
                    str(staged_dir),
                ),
                timeout=self.download_timeout,
                timeout_action=f"creating PaddleOCR worker venv ({flavor})",
                env=self._uv_env(),
            )

            paddle_cache_dir = paddle_uv_cache_dir(flavor, env)
            self._run_cached_uv_pip_step(
                label=f"{distribution}=={PADDLE_VERSION} ({flavor})",
                cache_dir=paddle_cache_dir,
                build_command=lambda offline: (
                    uv_bin,
                    "pip",
                    "install",
                    "--no-config",
                    "--no-python-downloads",
                    *(("--offline",) if offline else ()),
                    "--python",
                    str(staged_python),
                    "--cache-dir",
                    str(paddle_cache_dir),
                    "--default-index",
                    PADDLE_INDEXES[flavor],
                    "--constraint",
                    str(constraints_file),
                    "--only-binary",
                    ":all:",
                    f"{distribution}=={PADDLE_VERSION}",
                ),
                progress_label=f"Installing {distribution}=={PADDLE_VERSION} ({flavor})...",
            )

            paddleocr_cache_dir = paddleocr_uv_cache_dir(env)
            self._run_cached_uv_pip_step(
                label=f"paddleocr=={PADDLEOCR_VERSION}",
                cache_dir=paddleocr_cache_dir,
                build_command=lambda offline: (
                    uv_bin,
                    "pip",
                    "install",
                    "--no-config",
                    "--no-python-downloads",
                    *(("--offline",) if offline else ()),
                    "--python",
                    str(staged_python),
                    "--cache-dir",
                    str(paddleocr_cache_dir),
                    "--constraint",
                    str(constraints_file),
                    "--only-binary",
                    ":all:",
                    f"paddleocr=={PADDLEOCR_VERSION}",
                    f"{distribution}=={PADDLE_VERSION}",
                ),
                progress_label=f"Installing paddleocr=={PADDLEOCR_VERSION}...",
            )

            self._run(
                (
                    uv_bin,
                    "pip",
                    "check",
                    "--no-config",
                    "--no-python-downloads",
                    "--python",
                    str(staged_python),
                ),
                timeout=self.download_timeout,
                timeout_action=f"checking PaddleOCR worker dependencies ({flavor})",
                env=self._uv_env(),
            )

            installed = _venv_paddle_distributions(staged_dir)
            expected = {distribution: PADDLE_VERSION}
            if installed != expected:
                raise PaddleSetupError(
                    "Paddle worker venv did not leave exactly the selected distribution: "
                    f"expected {expected}, found {installed}"
                )

            try:
                self._verify_worker(staged_python, ocr_device)
            except _PaddleModelAcquisitionError:
                _atomic_promote_dir(staged_dir, target_dir)
                raise

            _atomic_promote_dir(staged_dir, target_dir)
            _write_json_atomic(
                _ready_marker_path(target_dir),
                _expected_ready_payload(
                    flavor=flavor,
                    distribution=distribution,
                    python_abi=self.python_abi,
                ),
                prefix="ready-",
            )
            return target_dir
        finally:
            constraints_file.unlink(missing_ok=True)
            if staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)

    def _try_unverified_target(
        self,
        *,
        flavor: str,
        distribution: str,
        ocr_device: str,
        target_dir: Path,
    ) -> bool:
        worker_python = _worker_python_path(target_dir)
        if not (
            target_dir.is_dir()
            and _is_worker_python_executable(worker_python)
            and _venv_paddle_distributions(target_dir) == {distribution: PADDLE_VERSION}
        ):
            return False
        self._verify_worker(worker_python, ocr_device)
        _write_json_atomic(
            _ready_marker_path(target_dir),
            _expected_ready_payload(
                flavor=flavor,
                distribution=distribution,
                python_abi=self.python_abi,
            ),
            prefix="ready-",
        )
        return True

    def _ensure_cpu_locked(
        self,
        *,
        reason: str,
        force: bool,
        gpu_failure: str | None,
    ) -> PaddleWorkerSelection:
        target_dir = self._venv_dir("cpu")
        worker_python = _worker_python_path(target_dir)
        if not force and _is_venv_ready(
            target_dir,
            flavor="cpu",
            distribution="paddlepaddle",
            python_abi=self.python_abi,
        ):
            self.progress("Using verified PaddleOCR CPU worker venv.")
            return PaddleWorkerSelection(
                status="cpu",
                distribution="paddlepaddle",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device="cpu",
                cuda_flavor=None,
                worker_python=str(worker_python),
                venv_dir=str(target_dir),
                changed=False,
                reason=reason,
                gpu_failure=gpu_failure,
            )

        if not force:
            try:
                if self._try_unverified_target(
                    flavor="cpu",
                    distribution="paddlepaddle",
                    ocr_device="cpu",
                    target_dir=target_dir,
                ):
                    self.progress("PaddleOCR CPU worker venv is ready.")
                    return PaddleWorkerSelection(
                        status="cpu",
                        distribution="paddlepaddle",
                        version=PADDLE_VERSION,
                        paddleocr_version=PADDLEOCR_VERSION,
                        ocr_device="cpu",
                        cuda_flavor=None,
                        worker_python=str(worker_python),
                        venv_dir=str(target_dir),
                        changed=True,
                        reason=reason,
                        gpu_failure=gpu_failure,
                    )
            except _PaddleModelAcquisitionError as exc:
                err = self._error_result(
                    f"OCR model acquisition failed: {exc}",
                    changed=False,
                    gpu_failure=gpu_failure,
                )
                raise PaddleSetupError(err.reason, err) from exc
            except PaddleSetupError:
                pass

        try:
            self._provision_target(
                flavor="cpu",
                distribution="paddlepaddle",
                ocr_device="cpu",
                target_dir=target_dir,
            )
        except _PaddleModelAcquisitionError as exc:
            err = self._error_result(
                f"OCR model acquisition failed: {exc}",
                changed=True,
                gpu_failure=gpu_failure,
            )
            raise PaddleSetupError(err.reason, err) from exc
        except PaddleSetupError as exc:
            err = self._error_result(
                f"no usable Paddle worker venv: {exc}",
                changed=False,
                gpu_failure=gpu_failure,
            )
            raise PaddleSetupError(err.reason, err) from exc

        self.progress("PaddleOCR CPU worker venv is ready.")
        return PaddleWorkerSelection(
            status="cpu",
            distribution="paddlepaddle",
            version=PADDLE_VERSION,
            paddleocr_version=PADDLEOCR_VERSION,
            ocr_device="cpu",
            cuda_flavor=None,
            worker_python=str(worker_python),
            venv_dir=str(target_dir),
            changed=True,
            reason=reason,
            gpu_failure=gpu_failure,
        )

    def _ensure_gpu_locked(
        self,
        *,
        device: NvidiaDevice,
        flavor: str,
        force: bool,
    ) -> PaddleWorkerSelection:
        ocr_device = f"gpu:{device.logical_index}"
        target_dir = self._venv_dir(flavor)
        worker_python = _worker_python_path(target_dir)
        gpu_reason = (
            f"selected {device.name} (compute capability "
            f"{device.capability[0]}.{device.capability[1]}) with {flavor}"
        )

        if not force and _is_venv_ready(
            target_dir,
            flavor=flavor,
            distribution="paddlepaddle-gpu",
            python_abi=self.python_abi,
        ):
            self.progress(
                f"Using verified PaddleOCR GPU worker venv on {ocr_device} ({flavor})."
            )
            return PaddleWorkerSelection(
                status="gpu",
                distribution="paddlepaddle-gpu",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device=ocr_device,
                cuda_flavor=flavor,
                worker_python=str(worker_python),
                venv_dir=str(target_dir),
                changed=False,
                reason=gpu_reason,
            )

        fallback_exc: PaddleSetupError | None = None
        fallback_is_oom = False
        reused_unverified = False

        if not force:
            try:
                reused_unverified = self._try_unverified_target(
                    flavor=flavor,
                    distribution="paddlepaddle-gpu",
                    ocr_device=ocr_device,
                    target_dir=target_dir,
                )
            except _PaddleModelAcquisitionError as exc:
                err = self._error_result(
                    f"OCR model acquisition failed: {exc}",
                    changed=False,
                    gpu_failure=None,
                )
                raise PaddleSetupError(err.reason, err) from exc
            except _PaddleWorkerCudaOOMError as exc:
                fallback_exc = exc
                fallback_is_oom = True
            except PaddleSetupError as exc:
                fallback_exc = exc

        if reused_unverified:
            self.progress(
                f"PaddleOCR GPU worker venv is ready on {ocr_device} ({flavor})."
            )
            return PaddleWorkerSelection(
                status="gpu",
                distribution="paddlepaddle-gpu",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device=ocr_device,
                cuda_flavor=flavor,
                worker_python=str(worker_python),
                venv_dir=str(target_dir),
                changed=True,
                reason=gpu_reason,
            )

        if fallback_exc is None:
            try:
                self._provision_target(
                    flavor=flavor,
                    distribution="paddlepaddle-gpu",
                    ocr_device=ocr_device,
                    target_dir=target_dir,
                )
            except _PaddleUvUnavailableError as exc:
                err = self._error_result(
                    f"no usable Paddle worker venv: {exc}",
                    changed=False,
                    gpu_failure=None,
                )
                raise PaddleSetupError(err.reason, err) from exc
            except _PaddleModelAcquisitionError as exc:
                err = self._error_result(
                    f"OCR model acquisition failed: {exc}",
                    changed=True,
                    gpu_failure=None,
                )
                raise PaddleSetupError(err.reason, err) from exc
            except _PaddleWorkerCudaOOMError as exc:
                fallback_exc = exc
                fallback_is_oom = True
            except PaddleSetupError as exc:
                fallback_exc = exc
            else:
                self.progress(
                    f"PaddleOCR GPU worker venv is ready on {ocr_device} ({flavor})."
                )
                return PaddleWorkerSelection(
                    status="gpu",
                    distribution="paddlepaddle-gpu",
                    version=PADDLE_VERSION,
                    paddleocr_version=PADDLEOCR_VERSION,
                    ocr_device=ocr_device,
                    cuda_flavor=flavor,
                    worker_python=str(worker_python),
                    venv_dir=str(target_dir),
                    changed=True,
                    reason=gpu_reason,
                )

        if fallback_is_oom:
            failure = f"GPU verification hit CUDA out of memory: {fallback_exc}"
            cpu_reason = "GPU verification hit CUDA out of memory; using verified CPU PaddleOCR worker"
            self.progress(f"Warning: {failure}; falling back to CPU.")
            return self._ensure_cpu_locked(
                reason=cpu_reason,
                force=False,
                gpu_failure=None,
            )

        if isinstance(fallback_exc, _PaddleCommandTimeoutError):
            failure = f"GPU setup timed out: {fallback_exc}"
            cpu_reason = (
                "GPU setup timed out; using verified CPU PaddleOCR worker. "
                f"Retry with {_TIMEOUT_RETRY_HINT}"
            )
        else:
            failure = f"GPU setup failed: {fallback_exc}"
            cpu_reason = "GPU setup failed; using verified CPU PaddleOCR worker"

        self.progress(f"Warning: {failure}; falling back to CPU.")
        cpu_selection = self._ensure_cpu_locked(
            reason=cpu_reason,
            force=False,
            gpu_failure=failure,
        )
        record_gpu_worker_failure(
            failure,
            driver_version=device.driver_version,
            gpu_uuid=device.uuid,
            environ=self._current_environ(),
        )
        return cpu_selection

    def _handle_legacy_paddle_dir(self, *, force: bool, report_legacy: bool) -> None:
        if not report_legacy:
            return
        legacy_dir = paddle_data_dir(self._current_environ())
        if not legacy_dir.exists():
            return
        if force:
            self.progress(f"Removing obsolete legacy Paddle directory: {legacy_dir}")
            shutil.rmtree(legacy_dir)
        else:
            self.progress(
                f"Notice: obsolete legacy Paddle directory found at {legacy_dir}; "
                "run `keyframe setup-paddle --force` to remove it."
            )

    def ensure_cpu(self, *, force: bool = False) -> PaddleWorkerSelection:
        if (self.system, self.machine) != ("Linux", "x86_64"):
            return self._unsupported_selection()
        self._uv_executable = None
        lock_path = paddle_venv_lock_path(self._current_environ())
        try:
            with _InterprocessLock(lock_path, timeout=self._lock_timeout()):
                return self._ensure_cpu_locked(
                    reason="CPU PaddleOCR worker selected",
                    force=force,
                    gpu_failure=None,
                )
        except OSError as exc:
            err = self._error_result(
                f"Paddle worker venv filesystem operation failed: {exc}",
                changed=False,
            )
            raise PaddleSetupError(err.reason, err) from exc

    def reprovision_if_broken(
        self,
        selection: PaddleWorkerSelection,
        *,
        force: bool = False,
    ) -> PaddleWorkerSelection:
        if selection.status not in {"gpu", "cpu"}:
            return selection
        flavor = selection.cuda_flavor if selection.status == "gpu" else "cpu"
        venv_dir = Path(selection.venv_dir) if selection.venv_dir else None
        if (
            not force
            and venv_dir is not None
            and flavor is not None
            and selection.distribution is not None
            and _is_venv_ready(
                venv_dir,
                flavor=flavor,
                distribution=selection.distribution,
                python_abi=self.python_abi,
            )
        ):
            return replace(selection, changed=False)
        if selection.status == "cpu":
            reprovisioned = self.ensure_cpu(force=True)
            if selection.gpu_failure and reprovisioned.gpu_failure is None:
                return replace(reprovisioned, gpu_failure=selection.gpu_failure)
            return reprovisioned
        return self.ensure(force=True)

    def ensure(
        self,
        *,
        force: bool = False,
        report_legacy: bool = False,
    ) -> PaddleWorkerSelection:
        if (self.system, self.machine) != ("Linux", "x86_64"):
            return self._unsupported_selection()

        self._uv_executable = None
        env = self._current_environ()
        lock_path = paddle_venv_lock_path(env)
        try:
            with _InterprocessLock(lock_path, timeout=self._lock_timeout()):
                if force:
                    clear_gpu_failure_marker(env)
                probe = self.gpu_probe()
                device = probe.selected_device
                flavor = cuda_flavor_for_version(probe.cuda_version)
                if probe.rocm or device is None or flavor is None:
                    selection = self._ensure_cpu_locked(
                        reason=probe.reason,
                        force=force,
                        gpu_failure=None,
                    )
                else:
                    marker = None if force else load_gpu_failure_marker(env)
                    if marker is not None:
                        marker_hw = (marker.get("driver_version"), marker.get("gpu_uuid"))
                        live_hw = (device.driver_version, device.uuid)
                        if marker_hw == live_hw:
                            selection = self._ensure_cpu_locked(
                                reason=(
                                    "a recorded GPU failure suppresses automatic retry; "
                                    "use keyframe setup-paddle --force"
                                ),
                                force=False,
                                gpu_failure=marker["reason"],
                            )
                        else:
                            clear_gpu_failure_marker(env)
                            selection = self._ensure_gpu_locked(
                                device=device,
                                flavor=flavor,
                                force=force,
                            )
                    else:
                        selection = self._ensure_gpu_locked(
                            device=device,
                            flavor=flavor,
                            force=force,
                        )
                self._handle_legacy_paddle_dir(
                    force=force,
                    report_legacy=report_legacy,
                )
                return selection
        except OSError as exc:
            err = self._error_result(
                f"Paddle worker venv filesystem operation failed: {exc}",
                changed=False,
            )
            raise PaddleSetupError(err.reason, err) from exc


def ensure_paddle_worker(
    *,
    force: bool = False,
    report_legacy: bool = False,
    progress: Callable[[str], None] | None = None,
    environ: Mapping[str, str] | None = None,
    download_timeout: float | None = None,
) -> PaddleWorkerSelection:
    return PaddleVenvManager(
        progress=progress,
        environ=environ,
        download_timeout=download_timeout,
    ).ensure(
        force=force,
        report_legacy=report_legacy,
    )
