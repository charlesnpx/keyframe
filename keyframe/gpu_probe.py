"""NVIDIA GPU probing via ``nvidia-smi`` without importing Torch or Paddle."""

from __future__ import annotations

import csv
import os
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


MINIMUM_COMPUTE_CAPABILITY = (7, 5)
PADDLE_CUDA_FLAVORS = (
    ((13, 0), "cu130"),
    ((12, 9), "cu129"),
    ((12, 6), "cu126"),
    ((11, 8), "cu118"),
)
CUDA_FLAVORS = PADDLE_CUDA_FLAVORS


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
    for minimum, flavor in PADDLE_CUDA_FLAVORS:
        if parsed >= minimum:
            return flavor
    return None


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
    python_executable: str | None = None,
    timeout: float = 5.0,
) -> NvidiaProbe:
    """Probe NVIDIA GPU visibility via ``nvidia-smi`` without spawning Torch."""
    del python_executable

    env = os.environ if environ is None else environ
    if visible_cuda_tokens(env) == ():
        return NvidiaProbe(reason="CUDA_VISIBLE_DEVICES hides all NVIDIA devices")

    devices = query_nvidia_smi_devices(
        runner=runner,
        environ=env,
        timeout=timeout,
    )
    if not devices:
        if env.get("ROCR_VISIBLE_DEVICES") or env.get("HIP_VISIBLE_DEVICES"):
            return NvidiaProbe(
                reason=(
                    "ROCm environment detected without a visible NVIDIA CUDA device; "
                    "Paddle GPU selection supports NVIDIA CUDA only"
                ),
                rocm=True,
            )
        return NvidiaProbe(reason="NVIDIA probes found no visible CUDA device")

    cuda_version: tuple[int, int] | None = None
    summary = _run_probe(runner, ("nvidia-smi",), timeout=timeout)
    if summary is not None and summary.returncode == 0:
        match = re.search(r"CUDA\s+Version\s*:\s*([0-9.]+)", summary.stdout)
        if match is not None:
            cuda_version = _parse_version(match.group(1))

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
