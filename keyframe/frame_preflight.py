"""Supported-platform and import-only frame runtime preflight."""

from __future__ import annotations

import importlib
import os
import platform
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any


class FramePreflightError(ValueError):
    """Frame extraction cannot start on the current installation."""


@dataclass(frozen=True)
class FrameRuntimePlatform:
    system: str
    machine: str
    paddle_runtime: Any | None = field(default=None, compare=False, repr=False)

    @property
    def normalized(self) -> tuple[str, str]:
        return self.system, self.machine.lower()

    @property
    def supports_frames(self) -> bool:
        return self.normalized in {
            ("Darwin", "arm64"),
            ("Linux", "x86_64"),
        }

    @property
    def requires_paddle(self) -> bool:
        return self.normalized == ("Linux", "x86_64")


def current_frame_runtime_platform() -> FrameRuntimePlatform:
    return FrameRuntimePlatform(platform.system(), platform.machine())


def preflight_frame_runtime(
    runtime_platform: FrameRuntimePlatform | None = None,
    *,
    importer: Callable[[str], ModuleType] = importlib.import_module,
    paddle_setup: Callable[..., Any] | None = None,
) -> FrameRuntimePlatform:
    runtime = runtime_platform or current_frame_runtime_platform()
    if not runtime.supports_frames:
        raise FramePreflightError(
            "frame extraction is supported only on Darwin ARM64 and Linux "
            f"x86-64 (detected {runtime.system} {runtime.machine}); use "
            "--transcript-only when the input has usable audio"
        )
    if runtime.requires_paddle and (
        paddle_setup is not None or importer is importlib.import_module
    ):
        from keyframe.paddle_runtime import (
            PaddleSetupError,
            ensure_paddle_worker,
        )

        try:
            setup = paddle_setup or ensure_paddle_worker
            selection = setup(
                force=False,
                progress=lambda message: print(f"Paddle setup: {message}", flush=True),
            )
        except PaddleSetupError as exc:
            raise FramePreflightError(
                f"Linux Paddle runtime setup failed: {exc}. Repair with "
                "`keyframe setup-paddle --force`; transcript-only operation remains available"
            ) from exc
        worker_python = getattr(selection, "worker_python", None)
        usable = getattr(selection, "usable", False)
        worker_path = Path(worker_python) if worker_python else None
        if (
            not usable
            or worker_path is None
            or not worker_path.is_file()
            or not os.access(worker_path, os.X_OK)
        ):
            detail = (
                getattr(selection, "reason", None)
                or f"worker_python={worker_python!r} is missing or not executable"
            )
            raise FramePreflightError(
                f"Linux Paddle worker is unusable: {detail}. Repair with "
                "`keyframe setup-paddle --force`; transcript-only operation remains available"
            )
        runtime = replace(runtime, paddle_runtime=selection)

    try:
        importer("keyframe.frames")
    except Exception as exc:
        platform_name = "Linux" if runtime.requires_paddle else "Darwin ARM64"
        raise FramePreflightError(
            f"{platform_name} frame dependencies are incomplete: "
            f"{type(exc).__name__}: {exc}. Reinstall Keyframe, or rerun with "
            "--transcript-only"
        ) from exc
    return runtime


def resolve_frame_execution_device(
    runtime_platform: FrameRuntimePlatform,
    *,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> str:
    try:
        torch = importer("torch")
        if runtime_platform.normalized == ("Darwin", "arm64"):
            return "mps" if bool(torch.backends.mps.is_available()) else "cpu"
        if runtime_platform.normalized == ("Linux", "x86_64"):
            return "cuda" if bool(torch.cuda.is_available()) else "cpu"
    except Exception as exc:
        raise FramePreflightError(
            "could not resolve the frame execution device during preflight: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    raise FramePreflightError(
        "cannot resolve a frame device for unsupported platform "
        f"{runtime_platform.system} {runtime_platform.machine}"
    )
