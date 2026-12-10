"""Resource admission, worker budgets, and automatic transcription fallback policy."""

from __future__ import annotations

import csv
import importlib
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)

MIB = 1024**2
GIB = 1024**3
MEMORY_HEADROOM_PERCENT = 10
CONCURRENCY_POLICIES = ("auto", "serial", "parallel")
RESOURCE_SOURCES = frozenset(
    {
        "macos-memory-pressure",
        "macos-vm-stat",
        "linux-proc-meminfo",
        "windows-global-memory-status",
        "posix-sysconf",
        "unavailable",
        "injected",
    }
)
GPU_RESOURCE_SOURCES = frozenset(
    {
        "nvidia-smi",
        "injected",
        "unavailable",
    }
)
PHASE_FRAMEWORKS = frozenset({"none", "torch", "ct2", "paddle", "mlx"})
GPU_COSCHEDULE_VRAM_FLOOR_BYTES = 8 * GIB
GPU_COSCHEDULE_MAX_ACTIVE = 2
GPU_VRAM_MIN_SAFETY_MARGIN_BYTES = int(1.5 * GIB)
GPU_VRAM_SAFETY_MARGIN_RATIO = 0.15

PHASE_VRAM_MIB: dict[str, int] = {
    "transcription.whisper": 3584,
    "transcription.faster-whisper": 2048,
    "diarization": 2048,
    "frames.decode_and_metrics": 0,
    "frames.clip_embed": 1024,
    "frames.propose_and_cache": 0,
    "frames.rescue_ocr": 2048,
    "frames.florence_caption": 2048,
    "frames.dedupe_and_export": 0,
}
PHASE_HOST_MEMORY_MIB: dict[str, int] = {
    "transcription.whisper": 3072,
    "transcription.faster-whisper": 2048,
    "diarization": 2560,
    "frames.decode_and_metrics": 1536,
    "frames.clip_embed": 1536,
    "frames.propose_and_cache": 2048,
    "frames.rescue_ocr": 2048,
    "frames.florence_caption": 2048,
    "frames.dedupe_and_export": 1024,
}
TRANSCRIPTION_MEMORY_GIB = {
    "tiny": 3,
    "base": 3,
    "small": 4,
    "medium": 6,
    "large": 11,
}
DIARIZATION_MEMORY_GIB = 4
FRAME_MEMORY_GIB = 6

# Accelerate uses the historical vecLib environment variable for its native
# thread-pool limit. These are set inside each spawned worker, before importing
# Torch or a backend that loads one of the native numerical runtimes.
NATIVE_THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class GpuDeviceResources:
    """Point-in-time VRAM telemetry for one logical GPU accelerator."""

    accelerator: str
    total_vram_bytes: int
    free_vram_bytes: int
    source: str = "injected"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"(?:apple|cuda):\d+", self.accelerator):
            raise ValueError(f"invalid GPU accelerator {self.accelerator!r}")
        if self.total_vram_bytes < 0:
            raise ValueError("total_vram_bytes cannot be negative")
        if self.free_vram_bytes < 0:
            raise ValueError("free_vram_bytes cannot be negative")
        if self.source not in GPU_RESOURCE_SOURCES:
            raise ValueError(f"unknown GPU resource source: {self.source!r}")


@dataclass(frozen=True)
class RuntimeResources:
    """A point-in-time resource probe used for one scheduling decision."""

    cpu_count: int
    available_memory_bytes: int | None
    source: str = "injected"
    gpu_devices: tuple[GpuDeviceResources, ...] = ()

    def __post_init__(self) -> None:
        if self.cpu_count < 1:
            raise ValueError("cpu_count must be at least one")
        if self.available_memory_bytes is not None and self.available_memory_bytes < 0:
            raise ValueError("available_memory_bytes cannot be negative")
        if self.source not in RESOURCE_SOURCES:
            raise ValueError(f"unknown runtime resource source: {self.source!r}")
        normalized_gpus = tuple(self.gpu_devices)
        for device in normalized_gpus:
            if not isinstance(device, GpuDeviceResources):
                raise TypeError("gpu_devices entries must be GpuDeviceResources")
        object.__setattr__(self, "gpu_devices", normalized_gpus)

    def gpu_device(self, accelerator: str) -> GpuDeviceResources | None:
        target = accelerator.strip().lower()
        for device in self.gpu_devices:
            if device.accelerator == target:
                return device
        return None


def _normalize_device_accelerator(device: str) -> str | None:
    normalized = device.strip().lower()
    if normalized in {"mlx", "mps"} or normalized.startswith("mps:"):
        return "apple:0"
    if normalized == "cuda":
        return "cuda:0"
    if re.fullmatch(r"cuda:\d+", normalized):
        return normalized
    if re.fullmatch(r"gpu:\d+", normalized):
        return f"cuda:{int(normalized.split(':', 1)[1])}"
    return None


@dataclass(frozen=True)
class PhaseDemand:
    """Host RAM, VRAM, and framework resource demand for a single pipeline phase."""

    stage: str
    device: str
    host_memory_bytes: int
    vram_bytes: int = 0
    framework: str = "none"
    priority: int = 0
    expected_duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.stage.strip():
            raise ValueError("stage must not be empty")
        if not self.device.strip():
            raise ValueError("device must not be empty")
        if self.host_memory_bytes <= 0:
            raise ValueError("host_memory_bytes must be positive")
        if self.vram_bytes < 0:
            raise ValueError("vram_bytes cannot be negative")
        if self.framework not in PHASE_FRAMEWORKS:
            choices = ", ".join(sorted(PHASE_FRAMEWORKS))
            raise ValueError(
                f"unknown phase framework {self.framework!r}; choose from: {choices}"
            )
        if self.is_cpu and self.vram_bytes > 0:
            raise ValueError("CPU phase cannot request positive vram_bytes")

    @property
    def accelerator(self) -> str | None:
        return _normalize_device_accelerator(self.device)

    @property
    def is_cpu(self) -> bool:
        return self.device.strip().lower() == "cpu"

    @property
    def memory_bytes(self) -> int:
        return self.host_memory_bytes


@dataclass(frozen=True)
class PhaseLease:
    """An active resource lease granted by GpuScheduler."""

    demand: PhaseDemand
    cpu_threads: int
    coscheduled_at_launch: bool
    concurrent_gpu_leases_at_launch: int
    free_vram_at_launch: int | None = None
    exclusive: bool = False

    @property
    def stage(self) -> str:
        return self.demand.stage

    @property
    def accelerator(self) -> str | None:
        return self.demand.accelerator

    @property
    def is_cpu(self) -> bool:
        return self.demand.is_cpu

    @property
    def framework(self) -> str:
        return self.demand.framework

    @property
    def memory_bytes(self) -> int:
        return self.demand.host_memory_bytes


@dataclass(frozen=True)
class StageDemand:
    """The resources conservatively attributed to a disposable stage worker."""

    stage: str
    device: str
    memory_bytes: int
    additional_accelerators: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.stage.strip():
            raise ValueError("stage must not be empty")
        if not self.device.strip():
            raise ValueError("device must not be empty")
        if self.memory_bytes <= 0:
            raise ValueError("memory_bytes must be positive")
        for accelerator in self.additional_accelerators:
            if not re.fullmatch(r"(?:apple|cuda):\d+", accelerator):
                raise ValueError(f"invalid additional accelerator {accelerator!r}")

    @property
    def accelerator(self) -> str | None:
        """Return the exclusive physical accelerator owned by this stage."""

        device = self.device.strip().lower()
        if device in {"mlx", "mps"} or device.startswith("mps:"):
            return "apple:0"
        if device == "cuda":
            return "cuda:0"
        if device.startswith("cuda:"):
            return device
        return None

    @property
    def owned_accelerators(self) -> frozenset[str]:
        accelerator = self.accelerator
        return frozenset(
            (*self.additional_accelerators,)
            if accelerator is None
            else (accelerator, *self.additional_accelerators)
        )

    @property
    def is_cpu(self) -> bool:
        return self.device.strip().lower() == "cpu"


@dataclass(frozen=True)
class WorkerBudget:
    stage: str
    cpu_threads: int


@dataclass(frozen=True)
class ScheduleDecision:
    """An auditable serial/parallel decision and its per-worker CPU budgets."""

    policy: str
    mode: str
    stages: tuple[StageDemand, ...]
    resources: RuntimeResources
    required_memory_bytes: int
    budgets: tuple[WorkerBudget, ...]
    reason: str
    warnings: tuple[str, ...] = ()

    @property
    def parallel(self) -> bool:
        return self.mode == "parallel"

    def cpu_threads_for(self, stage: str) -> int:
        matches = [budget.cpu_threads for budget in self.budgets if budget.stage == stage]
        if len(matches) != 1:
            raise KeyError(f"schedule has no unique CPU budget for stage {stage!r}")
        return matches[0]


@dataclass(frozen=True)
class ActiveStage:
    """A running companion stage that an MLX fallback must account for."""

    demand: StageDemand
    handle: Any


@dataclass(frozen=True)
class TranscriptionExecution:
    """The completed attempt selected by auto mode, including fallback evidence."""

    completion: Any
    handle: Any
    fallback_used: bool
    fallback_schedule: ScheduleDecision | None = None
    waited_for_active_stages: bool = False
    settled_active_stages: tuple[tuple[str, float, str], ...] = ()


def transcription_demand(
    model_name: str,
    *,
    backend: str,
    device: str | None = None,
) -> StageDemand:
    """Build the conservative demand for one effective transcription backend."""

    try:
        memory_gib = TRANSCRIPTION_MEMORY_GIB[model_name]
    except KeyError as exc:
        choices = ", ".join(TRANSCRIPTION_MEMORY_GIB)
        raise ValueError(f"unknown Whisper model {model_name!r}; choose from: {choices}") from exc
    if backend == "mlx":
        if device not in (None, "mlx"):
            raise ValueError("MLX transcription must use the mlx device")
        effective_device = "mlx"
    elif backend == "faster-whisper":
        effective_device = (device or "cuda").strip().lower()
        if effective_device != "cuda" and not effective_device.startswith("cuda:"):
            raise ValueError("faster-whisper transcription must use a cuda device")
    elif backend == "whisper":
        effective_device = (device or "cpu").strip().lower()
        if effective_device != "cpu" and not (
            effective_device == "cuda" or effective_device.startswith("cuda:")
        ):
            raise ValueError("OpenAI Whisper device must be cpu or cuda")
    else:
        raise ValueError(
            "effective transcription backend must be mlx, faster-whisper, or whisper"
        )
    return StageDemand("transcription", effective_device, memory_gib * GIB)


def diarization_demand(device: str) -> StageDemand:
    effective_device = device.strip().lower()
    if (
        effective_device not in {"cpu", "mps", "cuda"}
        and not effective_device.startswith("mps:")
        and not effective_device.startswith("cuda:")
    ):
        raise ValueError("diarization device must be cpu, mps, or cuda")
    return StageDemand("diarization", effective_device, DIARIZATION_MEMORY_GIB * GIB)


def frame_demand(device: str, *, ocr_device: str = "cpu") -> StageDemand:
    effective_device = device.strip().lower()
    if (
        effective_device != "cpu"
        and effective_device != "mps"
        and not effective_device.startswith("mps:")
        and effective_device != "cuda"
        and not effective_device.startswith("cuda:")
    ):
        raise ValueError("frame device must be cpu, mps, or cuda")
    effective_ocr_device = ocr_device.strip().lower()
    if effective_ocr_device == "cpu":
        ocr_accelerators: tuple[str, ...] = ()
    elif re.fullmatch(r"gpu:\d+", effective_ocr_device):
        ocr_accelerators = (
            f"cuda:{int(effective_ocr_device.split(':', 1)[1])}",
        )
    else:
        raise ValueError("Paddle OCR device must be cpu or gpu:N")
    primary = StageDemand("frames", effective_device, FRAME_MEMORY_GIB * GIB)
    additional = tuple(
        accelerator
        for accelerator in ocr_accelerators
        if accelerator not in primary.owned_accelerators
    )
    return StageDemand(
        "frames",
        effective_device,
        FRAME_MEMORY_GIB * GIB,
        additional,
    )


def transcription_phase_demand(
    model_name: str,
    *,
    backend: str,
    device: str | None = None,
    priority: int = 100,
) -> PhaseDemand:
    """Build a phase-level demand for transcription."""

    stage_demand = transcription_demand(model_name, backend=backend, device=device)
    effective_device = stage_demand.device
    accel = _normalize_device_accelerator(effective_device)
    if backend == "faster-whisper":
        framework = "ct2"
        key = "transcription.faster-whisper"
    elif backend == "mlx":
        framework = "mlx"
        key = "transcription.whisper"
    else:
        framework = "torch"
        key = "transcription.whisper"
    host_mib = PHASE_HOST_MEMORY_MIB[key]
    if model_name == "large":
        host_mib = max(host_mib, TRANSCRIPTION_MEMORY_GIB["large"] * 1024 // 2)
    vram_mib = PHASE_VRAM_MIB[key] if accel is not None and accel.startswith("cuda:") else 0
    return PhaseDemand(
        stage="transcription",
        device=effective_device,
        host_memory_bytes=host_mib * MIB,
        vram_bytes=vram_mib * MIB,
        framework=framework if accel is not None else "torch" if backend == "whisper" else "none",
        priority=priority,
    )


def diarization_phase_demand(
    device: str,
    *,
    priority: int = 80,
) -> PhaseDemand:
    """Build a phase-level demand for speaker diarization."""

    stage_demand = diarization_demand(device)
    accel = _normalize_device_accelerator(stage_demand.device)
    vram_mib = (
        PHASE_VRAM_MIB["diarization"]
        if accel is not None and accel.startswith("cuda:")
        else 0
    )
    return PhaseDemand(
        stage="diarization",
        device=stage_demand.device,
        host_memory_bytes=PHASE_HOST_MEMORY_MIB["diarization"] * MIB,
        vram_bytes=vram_mib * MIB,
        framework="torch",
        priority=priority,
    )


def frame_phase_demand(
    phase: str,
    *,
    device: str = "cpu",
    priority: int | None = None,
) -> PhaseDemand:
    """Build a phase-level demand for one frame pipeline phase."""

    if phase not in {
        "frames.decode_and_metrics",
        "frames.clip_embed",
        "frames.propose_and_cache",
        "frames.rescue_ocr",
        "frames.florence_caption",
        "frames.dedupe_and_export",
    }:
        raise ValueError(f"unknown frame phase: {phase!r}")

    cpu_only = phase in {
        "frames.decode_and_metrics",
        "frames.propose_and_cache",
        "frames.dedupe_and_export",
    }
    effective_device = "cpu" if cpu_only else device.strip().lower()
    accel = _normalize_device_accelerator(effective_device)
    is_cuda = accel is not None and accel.startswith("cuda:")
    if cpu_only:
        framework = "none"
    elif phase == "frames.rescue_ocr":
        framework = "paddle" if is_cuda else "none"
    else:
        framework = "torch"
    vram_mib = PHASE_VRAM_MIB[phase] if is_cuda else 0
    default_priorities = {
        "frames.decode_and_metrics": 90,
        "frames.clip_embed": 70,
        "frames.propose_and_cache": 60,
        "frames.rescue_ocr": 50,
        "frames.florence_caption": 40,
        "frames.dedupe_and_export": 30,
    }
    return PhaseDemand(
        stage=phase,
        device=effective_device,
        host_memory_bytes=PHASE_HOST_MEMORY_MIB[phase] * MIB,
        vram_bytes=vram_mib * MIB,
        framework=framework,
        priority=default_priorities[phase] if priority is None else int(priority),
    )


def _visible_cuda_tokens(environ: Mapping[str, str]) -> tuple[str, ...] | None:
    if "CUDA_VISIBLE_DEVICES" not in environ:
        return None
    raw = environ.get("CUDA_VISIBLE_DEVICES", "")
    tokens = tuple(token.strip() for token in raw.split(",") if token.strip())
    if not tokens or tokens == ("-1",):
        return ()
    return tokens


def parse_nvidia_smi_vram_devices(
    output: str,
    *,
    environ: Mapping[str, str] | None = None,
    source: str = "nvidia-smi",
) -> tuple[GpuDeviceResources, ...]:
    """Parse nvidia-smi VRAM CSV rows and apply CUDA_VISIBLE_DEVICES remapping."""

    rows: list[tuple[str, int, int]] = []
    for raw_row in csv.reader(output.splitlines()):
        if len(raw_row) != 3:
            continue
        physical_index = raw_row[0].strip()
        if not physical_index.isdigit():
            continue
        try:
            free_mib = float(raw_row[1].strip())
            total_mib = float(raw_row[2].strip())
        except ValueError:
            continue
        if (
            not math.isfinite(free_mib)
            or not math.isfinite(total_mib)
            or free_mib < 0
            or total_mib <= 0
        ):
            continue
        total_bytes = int(round(total_mib)) * MIB
        free_bytes = min(total_bytes, int(round(free_mib)) * MIB)
        rows.append((physical_index, total_bytes, free_bytes))

    tokens = _visible_cuda_tokens(os.environ if environ is None else environ)
    if tokens is None:
        visible_rows = rows
    elif not tokens:
        visible_rows = []
    else:
        rows_by_index = {row[0]: row for row in rows}
        visible_rows = []
        seen_indices: set[str] = set()
        for token in tokens:
            if token.startswith("-"):
                break
            if not token.isdigit():
                # Without a UUID column we cannot safely map non-numeric tokens.
                return ()
            matched = rows_by_index.get(token)
            if matched is None:
                break
            if matched[0] not in seen_indices:
                seen_indices.add(matched[0])
                visible_rows.append(matched)

    return tuple(
        GpuDeviceResources(
            accelerator=f"cuda:{logical_index}",
            total_vram_bytes=total_bytes,
            free_vram_bytes=free_bytes,
            source=source,
        )
        for logical_index, (_physical_index, total_bytes, free_bytes) in enumerate(
            visible_rows
        )
    )


def probe_gpu_vram_resources(
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
) -> tuple[GpuDeviceResources, ...]:
    """Query live NVIDIA GPU VRAM via nvidia-smi without importing Torch."""

    env = os.environ if environ is None else environ
    tokens = _visible_cuda_tokens(env)
    if tokens is not None and not tokens:
        return ()
    run = subprocess.run if runner is None else runner
    try:
        result = run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return ()
    return parse_nvidia_smi_vram_devices(
        result.stdout,
        environ=env,
        source="nvidia-smi",
    )


def _linux_available_memory() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _macos_vm_stat_available_memory() -> int | None:
    try:
        result = subprocess.run(
            ["vm_stat"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    page_match = re.search(r"page size of\s+(\d+) bytes", result.stdout)
    if page_match is None:
        return None
    page_size = int(page_match.group(1))
    if page_size <= 0:
        return None
    available_pages = 0
    matched_labels = 0
    labels = {
        "Pages free",
        "Pages inactive",
        "Pages speculative",
    }
    for line in result.stdout.splitlines():
        label, separator, value = line.partition(":")
        if separator and label in labels:
            try:
                available_pages += int(value.strip().rstrip("."))
                matched_labels += 1
            except ValueError:
                return None
    return available_pages * page_size if matched_labels else None


def _macos_memory_pressure_available_memory() -> int | None:
    pressure_result = None
    total_result = None
    try:
        pressure_result = subprocess.run(
            ["memory_pressure", "-Q"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        total_result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        pass
    if pressure_result is None or total_result is None:
        return None

    percentage_match = re.search(
        r"System-wide\s+memory\s+free\s+percentage\s*:\s*([+-]?\d+)\s*%",
        pressure_result.stdout,
        flags=re.IGNORECASE,
    )
    if percentage_match is None:
        return None
    try:
        percentage = int(percentage_match.group(1))
        total_physical_bytes = int(total_result.stdout.strip())
    except (TypeError, ValueError):
        return None
    if not 0 <= percentage <= 100 or total_physical_bytes <= 0:
        return None
    return total_physical_bytes * percentage // 100


def _windows_available_memory() -> int | None:
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.available_physical)
    except (AttributeError, OSError, ValueError):
        return None


def _sysconf_available_memory() -> int | None:
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _probe_available_memory() -> tuple[int | None, str]:
    if sys.platform.startswith("linux"):
        available = _linux_available_memory()
        if available is not None:
            return available, "linux-proc-meminfo"
        available = _sysconf_available_memory()
        return (
            (available, "posix-sysconf")
            if available is not None
            else (None, "unavailable")
        )
    if sys.platform == "darwin":
        available = _macos_memory_pressure_available_memory()
        if available is not None:
            return available, "macos-memory-pressure"
        available = _macos_vm_stat_available_memory()
        return (
            (available, "macos-vm-stat")
            if available is not None
            else (None, "unavailable")
        )
    if os.name == "nt":
        available = _windows_available_memory()
        return (
            (available, "windows-global-memory-status")
            if available is not None
            else (None, "unavailable")
        )
    available = _sysconf_available_memory()
    return (
        (available, "posix-sysconf")
        if available is not None
        else (None, "unavailable")
    )


def probe_available_memory_bytes() -> int | None:
    """Return currently available physical memory without importing model stacks."""

    available, _source = _probe_available_memory()
    return available


def probe_runtime_resources(*, probe_cuda: bool = True) -> RuntimeResources:
    available_memory_bytes, source = _probe_available_memory()
    gpu_devices: tuple[GpuDeviceResources, ...] = ()
    if probe_cuda and sys.platform.startswith("linux"):
        gpu_devices = probe_gpu_vram_resources()
    return RuntimeResources(
        cpu_count=max(1, os.cpu_count() or 1),
        available_memory_bytes=available_memory_bytes,
        source=source,
        gpu_devices=gpu_devices,
    )


def required_memory_with_headroom(stages: Iterable[Any]) -> int:
    estimated = sum(stage.memory_bytes for stage in stages)
    return (
        estimated * (100 + MEMORY_HEADROOM_PERCENT) + 99
    ) // 100


def gpu_vram_safety_margin_bytes(total_vram_bytes: int) -> int:
    return max(
        GPU_VRAM_MIN_SAFETY_MARGIN_BYTES,
        int(total_vram_bytes * GPU_VRAM_SAFETY_MARGIN_RATIO),
    )


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Detect PyTorch, CTranslate2, or Paddle CUDA OOM errors without importing torch."""

    visited: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        class_names = {cls.__name__ for cls in type(current).__mro__}
        if "OutOfMemoryError" in class_names:
            return True
        message = str(current).lower()
        if (
            "cuda out of memory" in message
            or "outofmemoryerror" in message
            or "out of memory" in message
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_frame_stage_name(stage: str) -> bool:
    return stage == "frames" or stage.startswith("frames.")


def _unallocated_vram_estimate(
    active_gpu: Sequence[PhaseDemand | PhaseLease],
    current_free_vram_bytes: int,
) -> int:
    reserve = 0
    for entry in active_gpu:
        if isinstance(entry, PhaseLease) and entry.free_vram_at_launch is not None:
            observed_drop = max(0, entry.free_vram_at_launch - current_free_vram_bytes)
            reserve += max(0, entry.demand.vram_bytes - observed_drop)
    return reserve


def _is_cross_framework_mix(
    candidate_framework: str,
    active_gpu: Sequence[PhaseDemand | PhaseLease],
) -> bool:
    if candidate_framework == "paddle":
        return any(entry.framework in {"torch", "ct2"} for entry in active_gpu)
    if candidate_framework in {"torch", "ct2"}:
        return any(entry.framework == "paddle" for entry in active_gpu)
    return False


class GpuScheduler:
    """Phase-level CPU/GPU admission controller with live VRAM guards and OOM retry."""

    def __init__(
        self,
        policy: str = "auto",
        *,
        resource_probe: Callable[[], RuntimeResources] = probe_runtime_resources,
        logger: logging.Logger | None = None,
    ) -> None:
        if policy not in CONCURRENCY_POLICIES:
            choices = ", ".join(CONCURRENCY_POLICIES)
            raise ValueError(
                f"unknown stage concurrency {policy!r}; choose from: {choices}"
            )
        self.policy = policy
        self.resource_probe = resource_probe
        self.logger = logger or LOGGER
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._active_leases: list[PhaseLease] = []
        self._exclusive_waiters: dict[str, int] = {}
        self._oom_retry_count = 0

    @property
    def gpu_oom_serial_retry(self) -> bool:
        with self._lock:
            return self._oom_retry_count > 0

    @property
    def oom_retry_count(self) -> int:
        with self._lock:
            return self._oom_retry_count

    @property
    def active_leases(self) -> tuple[PhaseLease, ...]:
        with self._lock:
            return tuple(self._active_leases)

    def _probe_resources(self, *, needs_cuda: bool) -> RuntimeResources:
        try:
            if self.resource_probe is probe_runtime_resources:
                resources = probe_runtime_resources(probe_cuda=needs_cuda)
            else:
                resources = self.resource_probe()
            if not isinstance(resources, RuntimeResources):
                raise TypeError("resource probe did not return RuntimeResources")
            return resources
        except Exception as exc:
            self.logger.warning(
                "Phase resource admission probe failed; falling back to conservative mode: %s: %s",
                type(exc).__name__,
                exc,
            )
            return RuntimeResources(
                max(1, os.cpu_count() or 1),
                None,
                source="unavailable",
            )

    def _evaluate_admission(
        self,
        demand: PhaseDemand,
        active: Sequence[PhaseDemand | PhaseLease],
        resources: RuntimeResources,
        *,
        exclusive: bool = False,
        pending_exclusive_waiters: int = 0,
    ) -> tuple[bool, str]:
        if self.policy == "serial" and active:
            return False, "stage-concurrency=serial allows at most one active phase"

        if not active:
            return True, "solo phase admitted"

        candidate_accel = demand.accelerator
        if exclusive and candidate_accel is not None:
            if any(entry.accelerator == candidate_accel for entry in active):
                return (
                    False,
                    f"exclusive retry waiting for {candidate_accel} leases to drain",
                )

        if candidate_accel is not None and not exclusive:
            if any(
                isinstance(entry, PhaseLease)
                and entry.exclusive
                and entry.accelerator == candidate_accel
                for entry in active
            ):
                return False, f"{candidate_accel} is held exclusively for OOM retry"
            if pending_exclusive_waiters > 0:
                return False, f"{candidate_accel} has an exclusive OOM retry waiting"

        if candidate_accel == "apple:0":
            if any(entry.accelerator == "apple:0" for entry in active):
                return False, "apple:0 accelerator is strictly exclusive"

        required_host_mem = required_memory_with_headroom((*active, demand))
        available_mem = resources.available_memory_bytes
        if available_mem is None:
            return False, "available host memory could not be determined"
        if required_host_mem > available_mem:
            return (
                False,
                "host memory admission failed: "
                f"required {required_host_mem} bytes with headroom, "
                f"available {available_mem} bytes",
            )

        if demand.is_cpu:
            cpu_phases = [entry for entry in active if entry.is_cpu] + [demand]
            if len(cpu_phases) >= 2:
                if any(_is_frame_stage_name(entry.stage) for entry in cpu_phases):
                    return False, "CPU frame work cannot overlap another CPU stage"
                if {entry.stage for entry in cpu_phases} != {
                    "transcription",
                    "diarization",
                }:
                    return False, "unsupported CPU phase overlap"
                if resources.cpu_count < 4 and self.policy != "parallel":
                    return (
                        False,
                        "CPU stage overlap requires at least four CPUs "
                        f"(detected {resources.cpu_count})",
                    )
            return True, "CPU phase admitted alongside active phases"

        if candidate_accel is not None and candidate_accel.startswith("cuda:"):
            active_gpu = [
                entry for entry in active if entry.accelerator == candidate_accel
            ]
            if not active_gpu:
                return True, f"solo phase on {candidate_accel} admitted"
            gpu = resources.gpu_device(candidate_accel)
            if gpu is None or gpu.source == "unavailable":
                return (
                    False,
                    f"live VRAM probe unavailable for {candidate_accel}; "
                    "falling back to exclusive GPU lock",
                )
            if gpu.total_vram_bytes <= GPU_COSCHEDULE_VRAM_FLOOR_BYTES:
                return (
                    False,
                    f"{candidate_accel} has <= 8 GiB VRAM; co-scheduling disabled",
                )
            if len(active_gpu) >= GPU_COSCHEDULE_MAX_ACTIVE:
                return (
                    False,
                    f"{candidate_accel} reached maximum concurrent GPU phases "
                    f"({GPU_COSCHEDULE_MAX_ACTIVE})",
                )
            safety_margin = gpu_vram_safety_margin_bytes(gpu.total_vram_bytes)
            usable_vram = gpu.free_vram_bytes - safety_margin
            unallocated = _unallocated_vram_estimate(active_gpu, gpu.free_vram_bytes)
            admitted_vram = demand.vram_bytes + unallocated
            if usable_vram <= 0 or admitted_vram > usable_vram:
                return (
                    False,
                    f"insufficient live VRAM headroom on {candidate_accel}: "
                    f"required {admitted_vram} bytes, usable {usable_vram} bytes",
                )
            if _is_cross_framework_mix(demand.framework, active_gpu):
                if admitted_vram * 2 > usable_vram:
                    return (
                        False,
                        "cross-framework allocator guard requires 2x VRAM slack on "
                        f"{candidate_accel}: required {admitted_vram * 2} bytes, "
                        f"usable {usable_vram} bytes",
                    )
            return True, f"CUDA co-scheduling admitted on {candidate_accel}"

        return True, "phase admitted"

    def can_admit(
        self,
        demand: PhaseDemand,
        *,
        active: Sequence[PhaseDemand | PhaseLease] | None = None,
        resources: RuntimeResources | None = None,
        exclusive: bool = False,
    ) -> tuple[bool, str]:
        with self._lock:
            current_active: Sequence[PhaseDemand | PhaseLease] = (
                tuple(self._active_leases) if active is None else tuple(active)
            )
            pending_exclusive = (
                self._exclusive_waiters.get(demand.accelerator, 0)
                if demand.accelerator is not None and active is None
                else 0
            )
        if resources is None:
            needs_cuda = bool(
                demand.accelerator and demand.accelerator.startswith("cuda:")
            )
            resources = self._probe_resources(needs_cuda=needs_cuda)
        return self._evaluate_admission(
            demand,
            current_active,
            resources,
            exclusive=exclusive,
            pending_exclusive_waiters=pending_exclusive,
        )

    def select_runnable(
        self,
        candidates: Sequence[PhaseDemand],
        *,
        active: Sequence[PhaseDemand | PhaseLease] | None = None,
        resources: RuntimeResources | None = None,
    ) -> list[PhaseDemand]:
        if not candidates:
            return []
        ordered = sorted(
            candidates,
            key=lambda item: (-item.priority, -item.expected_duration_seconds),
        )
        with self._lock:
            simulated: list[PhaseDemand | PhaseLease] = (
                list(self._active_leases) if active is None else list(active)
            )
        if resources is None:
            needs_cuda = any(
                item.accelerator is not None and item.accelerator.startswith("cuda:")
                for item in ordered
            )
            resources = self._probe_resources(needs_cuda=needs_cuda)
        admitted: list[PhaseDemand] = []
        for candidate in ordered:
            ok, _reason = self._evaluate_admission(candidate, simulated, resources)
            if ok:
                admitted.append(candidate)
                simulated.append(candidate)
        return admitted

    def acquire_lease(
        self,
        demand: PhaseDemand,
        *,
        timeout: float | None = None,
        exclusive: bool = False,
    ) -> PhaseLease:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        accelerator = demand.accelerator
        needs_cuda = bool(accelerator and accelerator.startswith("cuda:"))

        with self._condition:
            if exclusive and accelerator is not None:
                self._exclusive_waiters[accelerator] = (
                    self._exclusive_waiters.get(accelerator, 0) + 1
                )
            try:
                while True:
                    active_snapshot = tuple(self._active_leases)
                    pending_exclusive = (
                        self._exclusive_waiters.get(accelerator, 0)
                        if accelerator is not None
                        else 0
                    )
                    self._condition.release()
                    try:
                        resources = self._probe_resources(needs_cuda=needs_cuda)
                    finally:
                        self._condition.acquire()

                    if tuple(self._active_leases) != active_snapshot:
                        continue
                    admitted, reason = self._evaluate_admission(
                        demand,
                        self._active_leases,
                        resources,
                        exclusive=exclusive,
                        pending_exclusive_waiters=0 if exclusive else pending_exclusive,
                    )
                    if admitted:
                        active_gpu_count = sum(
                            1
                            for entry in self._active_leases
                            if accelerator is not None
                            and entry.accelerator == accelerator
                        )
                        gpu_info = (
                            resources.gpu_device(accelerator)
                            if accelerator is not None
                            else None
                        )
                        cpu_slots = max(
                            1,
                            sum(1 for entry in self._active_leases if entry.is_cpu)
                            + (1 if demand.is_cpu else 0),
                        )
                        total_slots = max(cpu_slots, len(self._active_leases) + 1)
                        cpu_threads = max(1, resources.cpu_count // total_slots)
                        lease = PhaseLease(
                            demand=demand,
                            cpu_threads=cpu_threads,
                            coscheduled_at_launch=active_gpu_count > 0,
                            concurrent_gpu_leases_at_launch=active_gpu_count,
                            free_vram_at_launch=(
                                gpu_info.free_vram_bytes if gpu_info is not None else None
                            ),
                            exclusive=exclusive,
                        )
                        self._active_leases.append(lease)
                        self.logger.info(
                            "Phase lease acquired: stage=%s device=%s coscheduled=%s reason=%s",
                            demand.stage,
                            demand.device,
                            lease.coscheduled_at_launch,
                            reason,
                        )
                        return lease

                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(
                                f"timed out waiting to admit phase {demand.stage!r}: {reason}"
                            )
                        self._condition.wait(timeout=min(remaining, 0.25))
                    else:
                        self._condition.wait(timeout=0.25)
            finally:
                if exclusive and accelerator is not None:
                    remaining_waiters = self._exclusive_waiters.get(accelerator, 1) - 1
                    if remaining_waiters <= 0:
                        self._exclusive_waiters.pop(accelerator, None)
                    else:
                        self._exclusive_waiters[accelerator] = remaining_waiters
                    self._condition.notify_all()

    def release_lease(self, lease: PhaseLease) -> None:
        with self._condition:
            for index, active in enumerate(self._active_leases):
                if active is lease:
                    self._active_leases.pop(index)
                    break
            self._condition.notify_all()

    def wait_for_gpu_drain(
        self,
        accelerator: str,
        *,
        timeout: float | None = None,
    ) -> None:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while any(entry.accelerator == accelerator for entry in self._active_leases):
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"timed out waiting for active leases on {accelerator} to drain"
                        )
                    self._condition.wait(timeout=remaining)
                else:
                    self._condition.wait(timeout=0.25)

    def run_phase(
        self,
        demand: PhaseDemand,
        fn: Callable[[PhaseLease], Any],
        *,
        cleanup_on_oom: Callable[[], None] | None = None,
    ) -> Any:
        """Execute a phase under a lease, retrying once serially if co-scheduled CUDA OOM occurs."""

        lease = self.acquire_lease(demand)
        try:
            return fn(lease)
        except BaseException as exc:
            should_retry_serially = (
                is_cuda_oom_error(exc)
                and lease.coscheduled_at_launch
                and demand.accelerator is not None
                and demand.accelerator.startswith("cuda:")
            )
            if not should_retry_serially:
                raise
            self.release_lease(lease)
            lease = None
            if cleanup_on_oom is not None:
                try:
                    cleanup_on_oom()
                except Exception:
                    pass
            with self._lock:
                self._oom_retry_count += 1
            self.logger.warning(
                "CUDA OOM during co-scheduled phase %s on %s; waiting for active GPU leases "
                "to drain before retrying once serially: %s",
                demand.stage,
                demand.accelerator,
                exc,
            )
            retry_lease = self.acquire_lease(demand, exclusive=True)
            try:
                return fn(retry_lease)
            finally:
                self.release_lease(retry_lease)
        finally:
            if lease is not None:
                self.release_lease(lease)


def _shared_accelerator(stages: Sequence[StageDemand]) -> str | None:
    owners: set[str] = set()
    for stage in stages:
        for accelerator in sorted(stage.owned_accelerators):
            if accelerator in owners:
                return accelerator
            owners.add(accelerator)
    return None


class StageScheduler:
    """Make conservative, freshly-probed scheduling decisions."""

    def __init__(
        self,
        policy: str = "auto",
        *,
        resource_probe: Callable[[], RuntimeResources] = probe_runtime_resources,
        logger: logging.Logger | None = None,
    ) -> None:
        if policy not in CONCURRENCY_POLICIES:
            choices = ", ".join(CONCURRENCY_POLICIES)
            raise ValueError(f"unknown stage concurrency {policy!r}; choose from: {choices}")
        self.policy = policy
        self.resource_probe = resource_probe
        self.logger = logger or LOGGER

    def decide(self, stages: Iterable[StageDemand]) -> ScheduleDecision:
        stage_tuple = tuple(stages)
        if not stage_tuple:
            raise ValueError("at least one stage is required")
        names = [stage.stage for stage in stage_tuple]
        if len(set(names)) != len(names):
            raise ValueError("stage names must be unique within one scheduling decision")

        probe_warning: str | None = None
        needs_cuda = any(
            accelerator.startswith("cuda:")
            for stage in stage_tuple
            for accelerator in stage.owned_accelerators
        )
        try:
            if self.resource_probe is probe_runtime_resources:
                resources = probe_runtime_resources(probe_cuda=needs_cuda)
            else:
                resources = self.resource_probe()
            if not isinstance(resources, RuntimeResources):
                raise TypeError("resource probe did not return RuntimeResources")
        except Exception as exc:
            resources = RuntimeResources(
                max(1, os.cpu_count() or 1),
                None,
                source="unavailable",
            )
            probe_warning = (
                "resource admission probe failed; memory admission is unavailable: "
                f"{type(exc).__name__}: {exc}"
            )
        required_memory = required_memory_with_headroom(stage_tuple)
        shared_accelerator = _shared_accelerator(stage_tuple)
        cpu_stages = tuple(stage for stage in stage_tuple if stage.is_cpu)
        cpu_overlap_supported = len(cpu_stages) < 2 or (
            len(stage_tuple) == 2
            and {stage.stage for stage in cpu_stages}
            == {"transcription", "diarization"}
        )
        warnings: list[str] = [probe_warning] if probe_warning else []

        if len(stage_tuple) == 1:
            mode = "serial"
            reason = "only one stage is ready"
        elif shared_accelerator is not None:
            mode = "serial"
            reason = f"stages share exclusive accelerator {shared_accelerator}"
            if self.policy == "parallel":
                warnings.append(
                    "stage-concurrency=parallel cannot override shared-accelerator exclusion"
                )
        elif len(cpu_stages) >= 2 and not cpu_overlap_supported:
            mode = "serial"
            reason = "CPU frame work cannot overlap another CPU stage"
            if self.policy == "parallel":
                warnings.append(
                    "stage-concurrency=parallel cannot override CPU frame-stage exclusion"
                )
        elif self.policy == "serial":
            mode = "serial"
            reason = "stage-concurrency=serial was requested"
        else:
            available = resources.available_memory_bytes
            memory_admitted = available is not None and available >= required_memory
            cpu_pair_admitted = (
                cpu_overlap_supported
                and (len(cpu_stages) < 2 or resources.cpu_count >= 4)
            )

            if self.policy == "parallel":
                mode = "parallel"
                bypassed: list[str] = []
                if not cpu_pair_admitted:
                    bypassed.append("automatic CPU-stage admission")
                if available is None:
                    bypassed.append("unavailable memory admission")
                elif not memory_admitted:
                    bypassed.append("the memory headroom check")
                details = ", ".join(bypassed) if bypassed else "automatic admission"
                warnings.append(
                    "stage-concurrency=parallel forces overlap past "
                    f"{details}; shared accelerators remain exclusive"
                )
                reason = "explicit parallel override"
            elif len(cpu_stages) >= 2 and not cpu_pair_admitted:
                mode = "serial"
                reason = (
                    "CPU stage overlap requires at least four CPUs "
                    f"(detected {resources.cpu_count})"
                )
            elif available is None:
                mode = "serial"
                reason = "available memory could not be determined"
            elif not memory_admitted:
                mode = "serial"
                reason = (
                    "memory admission failed: "
                    f"required {required_memory} bytes with headroom, "
                    f"available {available} bytes"
                )
            else:
                mode = "parallel"
                reason = "CPU, memory, and accelerator admission succeeded"

        thread_slots = len(stage_tuple) if mode == "parallel" else 1
        thread_budget = max(1, resources.cpu_count // thread_slots)
        budgets = tuple(WorkerBudget(stage.stage, thread_budget) for stage in stage_tuple)
        decision = ScheduleDecision(
            policy=self.policy,
            mode=mode,
            stages=stage_tuple,
            resources=resources,
            required_memory_bytes=required_memory,
            budgets=budgets,
            reason=reason,
            warnings=tuple(warnings),
        )
        stage_summary = ", ".join(
            f"{stage.stage}={stage.device}/{decision.cpu_threads_for(stage.stage)}t"
            for stage in stage_tuple
        )
        self.logger.info(
            "Stage schedule: policy=%s mode=%s stages=[%s] reason=%s",
            self.policy,
            mode,
            stage_summary,
            reason,
        )
        for warning in warnings:
            self.logger.warning("Stage schedule warning: %s", warning)
        return decision


def configure_worker_thread_budget(cpu_threads: int | None, *, torch_threads: bool) -> None:
    """Best-effort native and Torch limits for one freshly spawned worker."""

    if cpu_threads is None:
        return
    try:
        budget = int(cpu_threads)
    except (TypeError, ValueError) as exc:
        raise ValueError("worker CPU thread budget must be an integer") from exc
    if budget < 1:
        raise ValueError("worker CPU thread budget must be at least one")

    value = str(budget)
    for variable in NATIVE_THREAD_ENVIRONMENT:
        os.environ[variable] = value
    if not torch_threads:
        return
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return
    try:
        torch.set_num_threads(budget)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(budget)
    except Exception:
        pass


def _handle_is_running(handle: Any) -> bool:
    is_running = getattr(handle, "is_running", None)
    if callable(is_running):
        return bool(is_running())
    process = handle.process
    return process.pid is not None and process.is_alive()


def _handle_ended_at(handle: Any, clock: Callable[[], float]) -> float:
    ended_at = getattr(handle, "ended_at", None)
    if (
        isinstance(ended_at, (int, float))
        and not isinstance(ended_at, bool)
        and math.isfinite(float(ended_at))
        and float(ended_at) >= 0
    ):
        return float(ended_at)
    return clock()


def complete_transcription_with_auto_fallback(
    supervisor: Any,
    transcription_handle: Any,
    *,
    scheduler: StageScheduler,
    video_path: str | Path,
    model_name: str,
    requested_backend: str,
    effective_backend: str,
    active_stages: Iterable[ActiveStage] = (),
    final_output_paths: Iterable[str | Path] = (),
    clock: Callable[[], float] = time.monotonic,
) -> TranscriptionExecution:
    """Complete auto mode, relaunching eligible MLX or faster-whisper failures.

    The initial handle is always fully joined by ``StageSupervisor.complete``
    before this function considers fallback. A fresh resource probe then decides
    whether the Whisper fallback may overlap any still-running companion stages.
    """

    from keyframe.stage_supervisor import (
        StageProtocolError,
        StageSupervisorError,
        StageWorkerError,
    )

    try:
        completion = supervisor.complete(transcription_handle)
    except StageWorkerError as exc:
        if (
            requested_backend != "auto"
            or effective_backend not in {"mlx", "faster-whisper"}
            or not exc.fallback_eligible
        ):
            raise
        backend_label = "MLX" if effective_backend == "mlx" else "faster-whisper"
        process = transcription_handle.process
        if process.is_alive() or process.exitcode is None:
            raise StageProtocolError(
                f"{backend_label} worker must exit before starting its Whisper fallback"
            ) from exc

        still_running = tuple(
            active for active in active_stages if _handle_is_running(active.handle)
        )
        fallback_device = (
            "cuda" if effective_backend == "faster-whisper" else "cpu"
        )
        fallback = transcription_demand(
            model_name,
            backend="whisper",
            device=fallback_device,
        )
        fallback_schedule = scheduler.decide(
            (fallback, *(active.demand for active in still_running))
        )
        waited_for_active_stages = bool(still_running) and not fallback_schedule.parallel
        settled_active_stages: list[tuple[str, float, str]] = []
        if waited_for_active_stages:
            for active in still_running:
                outcome = "completed"
                try:
                    active.handle.wait()
                except StageSupervisorError:
                    outcome = "failed"
                    # Preserve the companion's cached failure for its owner. A
                    # diarization failure must not suppress a valid transcript.
                    pass
                finally:
                    settled_active_stages.append(
                        (
                            active.demand.stage,
                            _handle_ended_at(active.handle, clock),
                            outcome,
                        )
                    )

        fallback_label = "CPU Whisper" if fallback_device == "cpu" else "Whisper"
        scheduler.logger.warning(
            "Eligible %s failure (%s); starting fresh %s worker with %s threads",
            backend_label,
            exc.error_type or type(exc).__name__,
            fallback_label,
            fallback_schedule.cpu_threads_for("transcription"),
        )
        try:
            fallback_handle = supervisor.start_transcription(
                video_path,
                model_name=model_name,
                requested_backend="whisper",
                final_output_paths=final_output_paths,
                thread_budget=fallback_schedule.cpu_threads_for("transcription"),
            )
            fallback_completion = supervisor.complete(fallback_handle)
        except BaseException as fallback_exc:
            fallback_exc.settled_active_stages = tuple(settled_active_stages)
            raise
        return TranscriptionExecution(
            completion=fallback_completion,
            handle=fallback_handle,
            fallback_used=True,
            fallback_schedule=fallback_schedule,
            waited_for_active_stages=waited_for_active_stages,
            settled_active_stages=tuple(settled_active_stages),
        )
    return TranscriptionExecution(
        completion=completion,
        handle=transcription_handle,
        fallback_used=False,
    )
