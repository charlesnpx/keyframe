"""Automatic, transactional PaddleOCR worker virtualenv management for Linux frame OCR."""

from __future__ import annotations

import codecs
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
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, NoReturn

from keyframe.gpu_probe import (
    NvidiaDevice,
    NvidiaProbe,
    _default_runner,
    cuda_flavor_for_version,
    probe_nvidia,
)


PADDLE_VERSION = "3.3.1"
PADDLEOCR_VERSION = "3.8.0"
STATE_SCHEMA_VERSION = 2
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
PADDLE_INDEXES = {
    "cpu": "https://www.paddlepaddle.org.cn/packages/stable/cpu/",
    "cu118": "https://www.paddlepaddle.org.cn/packages/stable/cu118/",
    "cu126": "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
    "cu129": "https://www.paddlepaddle.org.cn/packages/stable/cu129/",
    "cu130": "https://www.paddlepaddle.org.cn/packages/stable/cu130/",
}


class PaddleSetupError(RuntimeError):
    """No verified Paddle worker virtualenv could be established."""

    def __init__(
        self,
        message: str,
        result: PaddleWorkerSelection | None = None,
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
    distribution: str | None = None
    version: str | None = None
    paddleocr_version: str | None = None
    ocr_device: str | None = None
    cuda_flavor: str | None = None
    worker_python: str | None = None
    venv_dir: str | None = None
    changed: bool = False
    reason: str = ""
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


def _xdg_path(
    env_var: str,
    default_parts: tuple[str, ...],
    environ: Mapping[str, str] | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    configured = env.get(env_var)
    return Path(configured).expanduser() if configured else Path.home().joinpath(*default_parts)


def python_abi_tag() -> str:
    return sys.implementation.cache_tag or f"py{sys.version_info.major}{sys.version_info.minor}"


def paddle_uv_cache_dir(
    flavor: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    return _xdg_path("XDG_CACHE_HOME", (".cache",), environ) / "keyframe" / "uv" / f"paddle-{flavor}"


def paddleocr_uv_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    return _xdg_path("XDG_CACHE_HOME", (".cache",), environ) / "keyframe" / "uv" / "paddleocr"


uv_paddle_cache_dir = paddle_uv_cache_dir
uv_paddleocr_cache_dir = paddleocr_uv_cache_dir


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
    found: dict[str, str] = {}
    for dist in importlib_metadata.distributions(path=[str(path) for path in site_dirs]):
        raw_name = dist.metadata.get("Name") if dist.metadata else None
        if not raw_name:
            continue
        normalized = raw_name.lower().replace("_", "-")
        if normalized in ("paddlepaddle", "paddlepaddle-gpu"):
            found.setdefault(normalized, dist.version)
    return found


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
    env: Mapping[str, str] | None = None,
) -> None:
    from keyframe.paddle_ocr_client import (
        PaddleOCRClient,
        PaddleOCRRuntimeError,
    )

    with PaddleOCRClient(
        worker_python=worker_python,
        device=device,
        timeout=timeout,
        allow_fallback=False,
        env=env,
    ) as client:
        try:
            client.verify()
        except PaddleOCRRuntimeError as exc:
            if exc.code == "model_acquisition_failed":
                if client.hello_info is not None:
                    raise _PaddleModelAcquisitionError(str(exc)) from exc
                raise PaddleSetupError(f"worker verification failed on {device}: {exc}") from exc
            raise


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
        self._verifier = verifier or (
            lambda worker_python, device, timeout: _verify_worker_with_client(
                worker_python,
                device,
                timeout,
                env=None if self._environ is None else self._environ,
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
            changed=changed,
            reason=reason,
            gpu_failure=gpu_failure,
        )

    def _fail(
        self,
        reason: str,
        exc: BaseException | None = None,
        *,
        changed: bool = False,
        gpu_failure: str | None = None,
    ) -> NoReturn:
        err = self._error_result(
            reason,
            changed=changed,
            gpu_failure=gpu_failure,
        )
        raise PaddleSetupError(err.reason, err) from exc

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
        from keyframe.paddle_ocr_client import PaddleOCRRuntimeError

        self.progress(f"Verifying PaddleOCR worker on {device}...")
        timeout = self._verify_timeout()
        try:
            self._verifier(worker_python, device, timeout)
        except PaddleOCRRuntimeError as exc:
            if exc.code == "model_acquisition_failed":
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
        changed = False
        if not force and _is_venv_ready(
            target_dir,
            flavor="cpu",
            distribution="paddlepaddle",
            python_abi=self.python_abi,
        ):
            self.progress("Using verified PaddleOCR CPU worker venv.")
        else:
            reused_unverified = False
            if not force:
                try:
                    reused_unverified = self._try_unverified_target(
                        flavor="cpu",
                        distribution="paddlepaddle",
                        ocr_device="cpu",
                        target_dir=target_dir,
                    )
                except _PaddleModelAcquisitionError as exc:
                    self._fail(
                        f"OCR model acquisition failed: {exc}",
                        exc,
                        changed=False,
                        gpu_failure=gpu_failure,
                    )
                except PaddleSetupError:
                    pass

            if not reused_unverified:
                try:
                    self._provision_target(
                        flavor="cpu",
                        distribution="paddlepaddle",
                        ocr_device="cpu",
                        target_dir=target_dir,
                    )
                except _PaddleModelAcquisitionError as exc:
                    self._fail(
                        f"OCR model acquisition failed: {exc}",
                        exc,
                        changed=True,
                        gpu_failure=gpu_failure,
                    )
                except PaddleSetupError as exc:
                    self._fail(
                        f"no usable Paddle worker venv: {exc}",
                        exc,
                        changed=False,
                        gpu_failure=gpu_failure,
                    )

            changed = True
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
            changed=changed,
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

        changed = False
        fallback_exc: PaddleSetupError | None = None
        fallback_is_oom = False

        if not force and _is_venv_ready(
            target_dir,
            flavor=flavor,
            distribution="paddlepaddle-gpu",
            python_abi=self.python_abi,
        ):
            self.progress(
                f"Using verified PaddleOCR GPU worker venv on {ocr_device} ({flavor})."
            )
        else:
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
                    self._fail(
                        f"OCR model acquisition failed: {exc}",
                        exc,
                        changed=False,
                    )
                except _PaddleWorkerCudaOOMError as exc:
                    fallback_exc = exc
                    fallback_is_oom = True
                except PaddleSetupError as exc:
                    fallback_exc = exc

            if not reused_unverified and fallback_exc is None:
                try:
                    self._provision_target(
                        flavor=flavor,
                        distribution="paddlepaddle-gpu",
                        ocr_device=ocr_device,
                        target_dir=target_dir,
                    )
                except _PaddleUvUnavailableError as exc:
                    self._fail(
                        f"no usable Paddle worker venv: {exc}",
                        exc,
                        changed=False,
                    )
                except _PaddleModelAcquisitionError as exc:
                    self._fail(
                        f"OCR model acquisition failed: {exc}",
                        exc,
                        changed=True,
                    )
                except _PaddleWorkerCudaOOMError as exc:
                    fallback_exc = exc
                    fallback_is_oom = True
                except PaddleSetupError as exc:
                    fallback_exc = exc

            if fallback_exc is None:
                changed = True
                self.progress(
                    f"PaddleOCR GPU worker venv is ready on {ocr_device} ({flavor})."
                )

        if fallback_exc is None:
            return PaddleWorkerSelection(
                status="gpu",
                distribution="paddlepaddle-gpu",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device=ocr_device,
                cuda_flavor=flavor,
                worker_python=str(worker_python),
                venv_dir=str(target_dir),
                changed=changed,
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
            self._fail(
                f"Paddle worker venv filesystem operation failed: {exc}",
                exc,
            )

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
            self._fail(
                f"Paddle worker venv filesystem operation failed: {exc}",
                exc,
            )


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
