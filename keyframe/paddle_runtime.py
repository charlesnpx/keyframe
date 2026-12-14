"""Automatic, transactional Paddle runtime selection for Linux frame OCR."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any


PADDLE_VERSION = "3.3.1"
STATE_SCHEMA_VERSION = 1
MINIMUM_COMPUTE_CAPABILITY = (7, 5)
TIMEOUT_ENV_VAR = "KEYFRAME_PADDLE_TIMEOUT"
DEFAULT_LOCK_TIMEOUT = 600.0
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

    def __init__(
        self,
        message: str,
        result: PaddleRuntimeSelection | None = None,
        *,
        timeout: float | None = None,
    ):
        super().__init__(message, result)
        self.timeout = timeout


def parse_download_timeout(
    value: float | int | str | None,
    *,
    source: str,
) -> float | None:
    """Parse a timeout in seconds; 0 or empty disables the timeout (returns None)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise PaddleSetupError(
            f"invalid {source}={value!r}: expected a finite non-negative number of seconds "
            "(0 disables the timeout)"
        )
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            parsed = float(raw)
        except ValueError as exc:
            raise PaddleSetupError(
                f"invalid {source}={value!r}: expected a finite non-negative number of seconds "
                "(0 disables the timeout)"
            ) from exc
    elif isinstance(value, (int, float)):
        parsed = float(value)
    else:
        raise PaddleSetupError(
            f"invalid {source}={value!r}: expected a finite non-negative number of seconds "
            "(0 disables the timeout)"
        )
    if not math.isfinite(parsed) or parsed < 0:
        raise PaddleSetupError(
            f"invalid {source}={value!r}: expected a finite non-negative number of seconds "
            "(0 disables the timeout)"
        )
    if parsed == 0:
        return None
    return parsed


def resolve_download_timeout(
    download_timeout: float | int | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> float | None:
    """Resolve download/install timeout from explicit override or KEYFRAME_PADDLE_TIMEOUT."""

    if download_timeout is not None:
        return parse_download_timeout(download_timeout, source="download_timeout")
    env = os.environ if environ is None else environ
    raw = env.get(TIMEOUT_ENV_VAR)
    if raw is None or not str(raw).strip():
        return None
    return parse_download_timeout(str(raw), source=TIMEOUT_ENV_VAR)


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
            if self.runtime_fingerprint is not None:
                payload["runtime_fingerprint"] = dict(self.runtime_fingerprint)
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


def _has_fileno(stream: Any) -> bool:
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return False
    try:
        fileno()
    except (OSError, ValueError, io.UnsupportedOperation):
        return False
    return True


def _default_runner(command: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
    stdout_target = kwargs.get("stdout")
    if (
        stdout_target is not None
        and not isinstance(stdout_target, int)
        and hasattr(stdout_target, "write")
        and not _has_fileno(stdout_target)
    ):
        run_kwargs = dict(kwargs)
        run_kwargs["stdout"] = subprocess.PIPE
        result = subprocess.run(command, **run_kwargs)
        if result.stdout:
            stdout_target.write(result.stdout)
            flush = getattr(stdout_target, "flush", None)
            if callable(flush):
                flush()
        return result
    return subprocess.run(command, **kwargs)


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


_VERIFY_SCRIPT = r"""# KEYFRAME_PADDLE_VERIFY
import json
import sys
import paddle
mode = sys.argv[1]
device = sys.argv[2]
if mode == "gpu":
    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("Paddle is not compiled with CUDA")
    index = int(device.split(":", 1)[1])
    if paddle.device.cuda.device_count() <= index:
        raise RuntimeError("selected CUDA device is not visible to Paddle")
paddle.set_device(device)
value = paddle.ones([2, 2], dtype="float32")
if mode == "gpu":
    paddle.device.cuda.synchronize()
if value.numpy().sum() != 4:
    raise RuntimeError("Paddle tensor verification returned the wrong value")
print(json.dumps({"compiled_with_cuda": bool(paddle.is_compiled_with_cuda()), "device": device}))
"""


class PaddleRuntimeManager:
    """Select, install, verify, and persist exactly one Paddle distribution."""

    def __init__(
        self,
        *,
        state_path: Path | None = None,
        system: str | None = None,
        machine: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] = _default_runner,
        distribution_version: Callable[[str], str | None] = _distribution_version,
        gpu_probe: Callable[[], NvidiaProbe] | None = None,
        progress: Callable[[str], None] | None = None,
        progress_stream: Any = None,
        python_executable: str = sys.executable,
        environ: Mapping[str, str] | None = None,
        download_timeout: float | None = None,
    ) -> None:
        self.state_path = state_path or state_file_path(environ)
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
        self.progress_stream = progress_stream
        self.python_executable = python_executable
        self.download_timeout = resolve_download_timeout(
            download_timeout,
            self._current_environ(),
        )
        self._pip_checked = False

    def _current_environ(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _has_rocm_signal(self, environ: Mapping[str, str]) -> bool:
        if environ.get("ROCR_VISIBLE_DEVICES") or environ.get("HIP_VISIBLE_DEVICES"):
            return True
        torch_version = self.distribution_version("torch")
        if torch_version and "rocm" in torch_version.lower():
            return True
        return False

    def _try_cached_gpu(
        self,
        previous: PaddleRuntimeSelection | None,
    ) -> PaddleRuntimeSelection | None:
        if (
            previous is None
            or previous.status != "gpu"
            or previous.gpu_failure
            or previous.distribution != "paddlepaddle-gpu"
            or previous.version != PADDLE_VERSION
            or not previous.ocr_device
            or not previous.cuda_flavor
            or not previous.runtime_fingerprint
        ):
            return None
        if self._installed() != {"paddlepaddle-gpu": PADDLE_VERSION}:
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

    def _installed(self) -> dict[str, str]:
        return {
            name: version
            for name in ("paddlepaddle", "paddlepaddle-gpu")
            if (version := self.distribution_version(name)) is not None
        }

    def _format_timeout_error(self, action: str, exc: BaseException) -> str:
        seconds = getattr(exc, "timeout", None)
        if seconds is None:
            seconds = self.download_timeout
        limit = f" after {seconds:g}s" if isinstance(seconds, (int, float)) else ""
        return (
            f"timed out {action}{limit}; override with {TIMEOUT_ENV_VAR} "
            "(seconds, or 0 for no timeout) or `keyframe setup-paddle --timeout <seconds>`"
        )

    def _run(
        self,
        command: Sequence[str],
        *,
        timeout: float | None = None,
        stream_output: bool = False,
    ) -> subprocess.CompletedProcess:
        run_kwargs: dict[str, Any] = {
            "check": False,
            "text": True,
            "timeout": timeout,
        }
        if stream_output:
            target_stream = (
                self.progress_stream if self.progress_stream is not None else sys.stderr
            )
            run_kwargs["stdout"] = target_stream
            run_kwargs["stderr"] = subprocess.PIPE
        else:
            run_kwargs["capture_output"] = True
        try:
            result = self.runner(tuple(command), **run_kwargs)
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            seconds = getattr(exc, "timeout", None)
            if seconds is None:
                seconds = timeout
            resolved_seconds = float(seconds) if isinstance(seconds, (int, float)) else None
            limit = f" after {resolved_seconds:g}s" if resolved_seconds is not None else ""
            raise _PaddleCommandTimeoutError(
                f"command timed out{limit}: {type(exc).__name__}: {exc}",
                timeout=resolved_seconds,
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise PaddleSetupError(f"command failed: {type(exc).__name__}: {exc}") from exc
        if result.returncode != 0:
            fallback_detail = "see output above" if stream_output else "no command output"
            detail = (result.stderr or result.stdout or fallback_detail).strip()
            raise PaddleSetupError(f"command exited {result.returncode}: {detail}")
        return result

    def _ensure_pip(self) -> None:
        if self._pip_checked:
            return
        try:
            self._run((self.python_executable, "-m", "pip", "--version"), timeout=60.0)
            self._pip_checked = True
            return
        except PaddleSetupError as first_exc:
            self.progress(
                "pip is missing from the Python environment; bootstrapping with ensurepip..."
            )
            try:
                self._run(
                    (self.python_executable, "-m", "ensurepip", "--default-pip"),
                    timeout=120.0,
                )
            except PaddleSetupError as ensurepip_exc:
                raise PaddleSetupError(
                    f"pip is missing from {self.python_executable} and ensurepip failed "
                    f"({ensurepip_exc}); run `{self.python_executable} -m ensurepip --default-pip` "
                    "or install pip into this Python environment and retry"
                ) from ensurepip_exc
            try:
                self._run((self.python_executable, "-m", "pip", "--version"), timeout=60.0)
            except PaddleSetupError as second_exc:
                raise PaddleSetupError(
                    f"pip is still unavailable in {self.python_executable} after ensurepip "
                    f"({second_exc}; initial check: {first_exc}); run "
                    f"`{self.python_executable} -m ensurepip --default-pip` or install pip "
                    "into this Python environment and retry"
                ) from second_exc
            self._pip_checked = True

    def _download(self, distribution: str, flavor: str, directory: Path) -> Path:
        self._ensure_pip()
        self.progress(
            f"Downloading {distribution}=={PADDLE_VERSION} ({flavor}) from Paddle stable packages..."
        )
        before = set(directory.glob("*.whl"))
        try:
            self._run(
                (
                    self.python_executable,
                    "-m",
                    "pip",
                    "--isolated",
                    "download",
                    "--disable-pip-version-check",
                    "--only-binary=:all:",
                    "--dest",
                    str(directory),
                    "--index-url",
                    PADDLE_INDEXES[flavor],
                    f"{distribution}=={PADDLE_VERSION}",
                ),
                timeout=self.download_timeout,
                stream_output=True,
            )
        except _PaddleCommandTimeoutError as exc:
            raise _PaddleCommandTimeoutError(
                self._format_timeout_error(
                    f"downloading {distribution}=={PADDLE_VERSION} ({flavor})",
                    exc,
                )
            ) from exc
        candidates = tuple(path for path in directory.glob("*.whl") if path not in before)
        if len(candidates) != 1:
            normalized = distribution.replace("-", "_").lower()
            candidates = tuple(
                path
                for path in directory.glob("*.whl")
                if path.name.lower().startswith(normalized + "-")
            )
        if len(candidates) != 1:
            raise PaddleSetupError(
                f"Paddle download did not produce one unambiguous {distribution} wheel"
            )
        return candidates[0]

    def _uninstall_all(self) -> None:
        self._ensure_pip()
        try:
            self._run(
                (
                    self.python_executable,
                    "-m",
                    "pip",
                    "uninstall",
                    "-y",
                    "paddlepaddle",
                    "paddlepaddle-gpu",
                ),
                timeout=self.download_timeout,
            )
        except _PaddleCommandTimeoutError as exc:
            raise _PaddleCommandTimeoutError(
                self._format_timeout_error(
                    "uninstalling existing Paddle distributions",
                    exc,
                )
            ) from exc

    def _install_wheel(self, wheel: Path) -> None:
        self._ensure_pip()
        try:
            self._run(
                (
                    self.python_executable,
                    "-m",
                    "pip",
                    "--isolated",
                    "install",
                    "--disable-pip-version-check",
                    "--no-index",
                    "--find-links",
                    str(wheel.parent),
                    str(wheel),
                ),
                timeout=self.download_timeout,
            )
        except _PaddleCommandTimeoutError as exc:
            raise _PaddleCommandTimeoutError(
                self._format_timeout_error(f"installing {wheel.name}", exc)
            ) from exc

    def _require_single_distribution(self, distribution: str) -> None:
        installed = self._installed()
        expected = {distribution: PADDLE_VERSION}
        if installed != expected:
            raise PaddleSetupError(
                "Paddle transition did not leave exactly the selected distribution: "
                f"expected {expected}, found {installed}"
            )

    def _verify(self, status: str, device: str) -> None:
        self.progress(f"Verifying Paddle {status.upper()} runtime on {device}...")
        self._run(
            (
                self.python_executable,
                "-c",
                _VERIFY_SCRIPT,
                status,
                device,
            ),
            timeout=60.0,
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

    def _cpu_selection(
        self,
        reason: str,
        *,
        gpu_failure: str | None = None,
    ) -> PaddleRuntimeSelection:
        return PaddleRuntimeSelection(
            schema_version=STATE_SCHEMA_VERSION,
            status="cpu",
            distribution="paddlepaddle",
            version=PADDLE_VERSION,
            ocr_device="cpu",
            cuda_flavor=None,
            reason=reason,
            gpu_failure=gpu_failure,
            state_path=self.state_path,
        )

    def _ensure_cpu(
        self,
        reason: str,
        previous: PaddleRuntimeSelection | None,
        *,
        gpu_failure: str | None = None,
        prepared_wheel: Path | None = None,
    ) -> PaddleRuntimeSelection:
        installed = self._installed()
        package_changed = False
        cpu_valid = installed == {"paddlepaddle": PADDLE_VERSION}
        try:
            if not cpu_valid:
                self._ensure_pip()
                with tempfile.TemporaryDirectory(prefix="keyframe-paddle-cpu-") as raw_dir:
                    directory = Path(raw_dir)
                    wheel = prepared_wheel or self._download("paddlepaddle", "cpu", directory)
                    self.progress("Installing pinned Paddle CPU fallback...")
                    package_changed = True
                    self._uninstall_all()
                    self._install_wheel(wheel)
                    self._require_single_distribution("paddlepaddle")
            self._verify("cpu", "cpu")
        except PaddleSetupError as exc:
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
        self.progress("Paddle CPU runtime is ready.")
        return self._persist(
            self._cpu_selection(reason, gpu_failure=gpu_failure),
            previous,
            package_changed=package_changed,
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
            state_path=self.state_path,
        )
        installed = self._installed()
        recorded_match = (
            previous is not None
            and previous.status == "gpu"
            and previous.version == PADDLE_VERSION
            and previous.cuda_flavor == flavor
            and previous.ocr_device == ocr_device
            and not previous.gpu_failure
        )
        if installed == {"paddlepaddle-gpu": PADDLE_VERSION} and recorded_match:
            try:
                self._verify("gpu", ocr_device)
                self.progress(f"Paddle GPU runtime is ready on {ocr_device} ({flavor}).")
                return self._persist(desired, previous)
            except PaddleSetupError as exc:
                failure = f"recorded GPU runtime verification failed: {exc}"
                self.progress(f"Warning: {failure}; falling back to CPU.")
                return self._ensure_cpu(
                    "GPU verification failed; using verified CPU Paddle",
                    previous,
                    gpu_failure=failure,
                )

        try:
            self._ensure_pip()
        except PaddleSetupError as exc:
            result = PaddleRuntimeSelection(
                schema_version=STATE_SCHEMA_VERSION,
                status="error",
                distribution=None,
                version=None,
                ocr_device=None,
                cuda_flavor=None,
                reason=f"no usable Paddle runtime: {exc}",
                state_path=self.state_path,
            )
            result = self._persist(result, previous, package_changed=False)
            raise PaddleSetupError(result.reason, result) from exc

        package_changed = False
        try:
            with tempfile.TemporaryDirectory(prefix="keyframe-paddle-gpu-") as raw_dir:
                directory = Path(raw_dir)
                gpu_wheel = self._download("paddlepaddle-gpu", flavor, directory)
                cpu_rollback = None
                if installed == {"paddlepaddle": PADDLE_VERSION}:
                    cpu_rollback = self._download("paddlepaddle", "cpu", directory)
                try:
                    self.progress(f"Installing Paddle GPU {flavor} for {ocr_device}...")
                    self._uninstall_all()
                    self._install_wheel(gpu_wheel)
                    self._require_single_distribution("paddlepaddle-gpu")
                    package_changed = True
                    self._verify("gpu", ocr_device)
                except PaddleSetupError as exc:
                    failure = f"GPU installation or verification failed: {exc}"
                    self.progress(f"Warning: {failure}; restoring CPU Paddle.")
                    return self._ensure_cpu(
                        "GPU setup failed; using verified CPU Paddle",
                        previous,
                        gpu_failure=failure,
                        prepared_wheel=cpu_rollback,
                    )
        except PaddleSetupError as exc:
            if isinstance(exc, _PaddleCommandTimeoutError):
                failure = f"GPU download timed out: {exc}"
                reason = (
                    "GPU download timed out; using verified CPU Paddle. "
                    f"Override with {TIMEOUT_ENV_VAR} or "
                    "`keyframe setup-paddle --timeout <seconds> --force`"
                )
            else:
                failure = f"GPU setup failed: {exc}"
                reason = "GPU setup failed; using verified CPU Paddle"
            self.progress(f"Warning: {failure}; using CPU Paddle.")
            return self._ensure_cpu(
                reason,
                previous,
                gpu_failure=failure,
            )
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

        self._pip_checked = False
        lock_path = self.state_path.with_name("paddle-runtime.lock")
        lock_timeout = (
            None
            if self.download_timeout is None
            else max(DEFAULT_LOCK_TIMEOUT, self.download_timeout)
        )
        with _InterprocessLock(lock_path, timeout=lock_timeout):
            previous = _load_state(self.state_path)
            if previous is not None and previous.gpu_failure and not force:
                return self._ensure_cpu(
                    "a recorded GPU failure suppresses automatic retry; use keyframe setup-paddle --force",
                    previous,
                    gpu_failure=previous.gpu_failure,
                )
            if previous is not None and previous.status == "cpu" and not force:
                return self._ensure_cpu(previous.reason, previous)
            if not force and not verify_cached and not self._custom_gpu_probe:
                cached = self._try_cached_gpu(previous)
                if cached is not None:
                    return cached
            probe = self.gpu_probe()
            if probe.rocm or probe.selected_device is None or cuda_flavor_for_version(probe.cuda_version) is None:
                return self._ensure_cpu(probe.reason, previous)
            return self._ensure_gpu(probe, previous)


def ensure_paddle_runtime(
    *,
    force: bool = False,
    verify_cached: bool = True,
    progress: Callable[[str], None] | None = None,
    progress_stream: Any = None,
    state_path: Path | None = None,
    download_timeout: float | None = None,
) -> PaddleRuntimeSelection:
    return PaddleRuntimeManager(
        state_path=state_path,
        progress=progress,
        progress_stream=progress_stream,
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
