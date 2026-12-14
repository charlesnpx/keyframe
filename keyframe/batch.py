"""Persistent warm batch and queue mode (`keyframe batch`).

Runs startup preflight once, reuses a single warm ``ModelPreloader`` across
consecutive videos, and overlaps CPU media probing / Pass 1 frame decode for
Video N+1 with GPU execution for Video N through a bounded depth-1 prefetch
handoff.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
import json
import os
from pathlib import Path
import select
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
from typing import Any, TextIO


_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True)
class BatchItemResult:
    """Outcome record for one video in a batch run."""

    video: str
    status: str  # "ok" | "error" | "cancelled"
    output_dir: str | None = None
    mode: str | None = None
    final_frame_count: int | None = None
    error_type: str | None = None
    error: str | None = None
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "video": self.video,
            "status": self.status,
            "output_dir": self.output_dir,
            "duration_seconds": round(float(self.duration_seconds), 3),
        }
        if self.mode is not None:
            payload["mode"] = self.mode
        if self.final_frame_count is not None:
            payload["final_frame_count"] = int(self.final_frame_count)
        if self.error_type is not None:
            payload["error_type"] = self.error_type
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class BatchRunResult:
    """Aggregate summary of a completed or interrupted batch run."""

    results: tuple[BatchItemResult, ...]
    interrupted: bool = False
    interrupted_signal: int | None = None

    @property
    def succeeded_count(self) -> int:
        return sum(1 for item in self.results if item.status == "ok")

    @property
    def failed_count(self) -> int:
        return sum(1 for item in self.results if item.status == "error")

    @property
    def exit_code(self) -> int:
        if self.interrupted:
            if self.interrupted_signal is not None:
                return 128 + int(self.interrupted_signal)
            return 130
        return 1 if self.failed_count > 0 else 0


@dataclass
class _PrefetchedItem:
    raw_path: str
    video: Path | None = None
    media: Any | None = None
    mode: Any | None = None
    decoded: Any | None = None
    spill_dir: Path | None = None
    error: BaseException | None = None
    _cleaned: bool = False

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        decoded = self.decoded
        self.decoded = None
        if decoded is not None:
            cleanup_fn = getattr(decoded, "cleanup", None)
            if callable(cleanup_fn):
                try:
                    cleanup_fn()
                except Exception:
                    pass
        spill_dir = self.spill_dir
        self.spill_dir = None
        if spill_dir is not None:
            try:
                shutil.rmtree(spill_dir, ignore_errors=True)
            except OSError:
                pass


def _is_selectable_non_regular_fd(stream: TextIO) -> int | None:
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return None
    try:
        fd = int(fileno())
        mode = os.fstat(fd).st_mode
    except (OSError, ValueError, TypeError):
        return None
    if stat.S_ISREG(mode):
        return None
    return fd


def _iter_stdin_paths(
    stream: TextIO,
    stop_event: threading.Event,
) -> Iterator[str]:
    """Yield non-blank paths from stdin while remaining responsive to stop_event."""

    fd = _is_selectable_non_regular_fd(stream)
    if fd is None:
        for raw_line in stream:
            if stop_event.is_set():
                return
            cleaned = raw_line.strip()
            if cleaned:
                yield cleaned
        return

    encoding = getattr(stream, "encoding", None) or "utf-8"
    buffer = bytearray()
    while not stop_event.is_set():
        try:
            readable, _, _ = select.select([fd], [], [], _POLL_INTERVAL_SECONDS)
        except (OSError, ValueError):
            break
        if not readable:
            continue
        try:
            chunk = os.read(fd, 4096)
        except InterruptedError:
            continue
        except OSError:
            break
        if not chunk:
            if buffer:
                cleaned = buffer.decode(encoding, errors="replace").strip()
                if cleaned:
                    yield cleaned
            return
        buffer.extend(chunk)
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            line_bytes = bytes(buffer[:newline])
            del buffer[: newline + 1]
            cleaned = line_bytes.decode(encoding, errors="replace").strip()
            if cleaned:
                yield cleaned
            if stop_event.is_set():
                return


def _iter_video_paths(
    videos: Sequence[str] | Iterable[str] | None,
    *,
    from_stdin: bool,
    stdin_stream: TextIO,
    stop_event: threading.Event,
) -> Iterator[str]:
    if from_stdin:
        yield from _iter_stdin_paths(stdin_stream, stop_event)
        return
    for raw_path in videos or ():
        if stop_event.is_set():
            return
        cleaned = str(raw_path).strip()
        if cleaned:
            yield cleaned


def _pick_unused_out_dir(
    parent: Path,
    stem: str,
    used_output_dirs: set[Path],
) -> Path:
    candidate = parent / f"{stem}_extracted"
    suffix = 2
    while candidate.resolve() in used_output_dirs:
        candidate = parent / f"{stem}_{suffix}_extracted"
        suffix += 1
    return candidate


def _predict_batch_out_dir(
    video: Path,
    output_parent: str | None,
    used_output_dirs: set[Path],
) -> Path:
    """Predict a batch item's output directory without creating it on disk."""

    if output_parent:
        candidate = _pick_unused_out_dir(
            Path(output_parent),
            video.stem,
            used_output_dirs,
        )
        used_output_dirs.add(candidate.resolve())
        return candidate

    preferred = _pick_unused_out_dir(video.parent, video.stem, used_output_dirs)
    if preferred.exists() or os.access(video.parent, os.W_OK):
        used_output_dirs.add(preferred.resolve())
        return preferred
    fallback = _pick_unused_out_dir(Path("/tmp"), video.stem, used_output_dirs)
    used_output_dirs.add(fallback.resolve())
    return fallback


def _resolve_batch_out_dir(
    video: Path,
    output_parent: str | None,
    used_output_dirs: set[Path],
) -> Path:
    """Resolve and create a per-video output directory for a batch item."""

    if output_parent:
        candidate = _pick_unused_out_dir(
            Path(output_parent),
            video.stem,
            used_output_dirs,
        )
        candidate.mkdir(parents=True, exist_ok=True)
        used_output_dirs.add(candidate.resolve())
        return candidate

    preferred = _pick_unused_out_dir(video.parent, video.stem, used_output_dirs)
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        used_output_dirs.add(preferred.resolve())
        return preferred
    except OSError:
        fallback = _pick_unused_out_dir(Path("/tmp"), video.stem, used_output_dirs)
        fallback.mkdir(parents=True, exist_ok=True)
        used_output_dirs.add(fallback.resolve())
        return fallback


def _clone_args_for_video(
    args: argparse.Namespace,
    *,
    video_timing: Any = None,
    paddle_runtime: Any = None,
    ocr_device: str | None = None,
    frame_device: str | None = None,
) -> argparse.Namespace:
    copied = argparse.Namespace(**vars(args))
    setattr(copied, "_video_timing", video_timing)
    if paddle_runtime is not None:
        setattr(copied, "_paddle_runtime", paddle_runtime)
    if ocr_device is not None:
        setattr(copied, "_ocr_device", ocr_device)
    if frame_device is not None:
        setattr(copied, "_frame_device", frame_device)
    return copied


def _is_tainted_gpu_error(exc: BaseException) -> bool:
    from keyframe.stage_scheduler import is_cuda_oom_error

    if is_cuda_oom_error(exc):
        return True
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        name = type(current).__name__
        if name == "PaddleOCRRuntimeError":
            return True
        message = str(current).lower()
        if any(
            marker in message
            for marker in (
                "cuda error",
                "cudnn",
                "cublas",
                "device-side assert",
                "illegal memory access",
                "hip error",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _mode_label(mode: Any) -> str:
    if mode.do_frames and mode.do_transcript:
        return "full"
    if mode.do_frames:
        return "frames_only"
    return "transcript_only"


def _create_warm_preloader(
    *,
    frame_device: str,
    ocr_device: str,
    paddle_runtime: Any,
) -> Any:
    from keyframe.frames import ModelPreloader

    return ModelPreloader(
        device=frame_device,
        need_florence=True,
        need_ocr=True,
        ocr_device=ocr_device,
        paddle_runtime=paddle_runtime,
        keep_warm=True,
    )


def _shutdown_preloader(preloader: Any | None) -> None:
    if preloader is None:
        return
    try:
        preloader.shutdown()
    except Exception:
        pass


def _transcript_uses_cuda(transcript_preflight: Any) -> bool:
    if transcript_preflight is None:
        return False
    from keyframe.stage_scheduler import normalize_device_accelerator

    for device in (
        getattr(transcript_preflight, "transcription_device", None),
        getattr(transcript_preflight, "effective_diarization_device", None),
    ):
        if isinstance(device, str):
            accel = normalize_device_accelerator(device)
            if accel is not None and accel.startswith("cuda:"):
                return True
    return False


def run_batch(
    args: argparse.Namespace,
    *,
    videos: Sequence[str] | Iterable[str] | None = None,
    from_stdin: bool = False,
    stdin_stream: TextIO | None = None,
    stdout_stream: TextIO | None = None,
    stderr_stream: TextIO | None = None,
    preloader: Any | None = None,
    prefetch_decode: Callable[..., Any] | None = None,
    install_signal_handlers: bool = True,
) -> BatchRunResult:
    """Process a sequence or stdin stream of media files with warm models and depth-1 prefetch."""

    from keyframe import cli
    from keyframe.media_preflight import (
        probe_media,
        resolve_extraction_mode,
        resolve_readable_media_file,
    )
    from keyframe.stage_supervisor import SupervisorSignal

    in_stream = sys.stdin if stdin_stream is None else stdin_stream
    status_stream = sys.stdout if stdout_stream is None else stdout_stream
    err_stream = sys.stderr if stderr_stream is None else stderr_stream
    json_lines_mode = bool(from_stdin)

    frames_only = bool(getattr(args, "frames_only", False))
    transcript_only = bool(getattr(args, "transcript_only", False))

    status_lock = threading.Lock()

    def emit_item_status(result: BatchItemResult) -> None:
        if json_lines_mode:
            line = json.dumps(result.to_dict(), sort_keys=True) + "\n"
            with status_lock:
                status_stream.write(line)
                status_stream.flush()
            return
        if result.status == "ok":
            extra = (
                f", {result.final_frame_count} frames"
                if result.final_frame_count is not None
                else ""
            )
            print(
                f"[batch] ok: {result.video} -> {result.output_dir} "
                f"({result.duration_seconds:.1f}s{extra})",
                file=status_stream,
                flush=True,
            )
        else:
            print(
                f"[batch] {result.status}: {result.video}: "
                f"{result.error_type or 'Error'}: {result.error}",
                file=err_stream,
                flush=True,
            )

    redirect_cm = redirect_stdout(err_stream) if json_lines_mode else nullcontext()

    with redirect_cm:
        preflight = cli._preflight_runtime(
            args,
            do_frames=not transcript_only,
            do_transcript=not frames_only,
            err_stream=err_stream,
        )
        transcript_preflight = preflight.transcript_preflight
        paddle_runtime = preflight.paddle_runtime
        ocr_device = preflight.ocr_device
        frame_device = preflight.frame_device

        warm_preloader = preloader

        def _ensure_warm_preloader() -> Any:
            nonlocal warm_preloader
            if warm_preloader is None:
                warm_preloader = _create_warm_preloader(
                    frame_device=frame_device or "cpu",
                    ocr_device=ocr_device,
                    paddle_runtime=paddle_runtime,
                )
            return warm_preloader

        if not transcript_only:
            active_preloader = _ensure_warm_preloader()
            verify_ocr = getattr(active_preloader, "verify_ocr_ready", None)
            if callable(verify_ocr):
                try:
                    verify_ocr()
                except BaseException:
                    _shutdown_preloader(warm_preloader)
                    raise

        stage_concurrency = getattr(args, "stage_concurrency", "auto")
        if transcript_preflight is not None:
            preflight_config = getattr(transcript_preflight, "config", None)
            stage_concurrency = getattr(
                preflight_config,
                "stage_concurrency",
                stage_concurrency,
            )
        serial_mode = stage_concurrency == "serial"

        stop_event = threading.Event()
        handoff_cond = threading.Condition()
        pending_item: _PrefetchedItem | None = None
        consumer_busy = False
        producer_done = False
        spill_parent = (
            Path(args.frame_cache_dir)
            if getattr(args, "frame_cache_dir", None)
            else None
        )

        interrupted = False
        interrupted_signal: int | None = None
        cleaning_up = False
        previous_sigint: Any = None
        previous_sigterm: Any = None
        installed_signals = False

        def _signal_stop() -> None:
            stop_event.set()
            with handoff_cond:
                handoff_cond.notify_all()

        def _clear_pending_item() -> None:
            nonlocal pending_item
            with handoff_cond:
                queued = pending_item
                pending_item = None
                handoff_cond.notify_all()
            if queued is not None:
                queued.cleanup()

        def _handle_signal(signum: int, _frame: Any) -> None:
            nonlocal interrupted, interrupted_signal
            interrupted = True
            interrupted_signal = signum
            _signal_stop()
            if cleaning_up:
                return
            if signum == signal.SIGINT:
                raise KeyboardInterrupt()
            raise SupervisorSignal(signum)

        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            previous_sigint = signal.getsignal(signal.SIGINT)
            previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
            installed_signals = True

        def _prefetch_worker() -> None:
            nonlocal pending_item, producer_done
            from keyframe.artifacts import sampling_checkpoint_path

            prefetch_used_output_dirs: set[Path] = set()
            try:
                for raw_path in _iter_video_paths(
                    videos,
                    from_stdin=from_stdin,
                    stdin_stream=in_stream,
                    stop_event=stop_event,
                ):
                    with handoff_cond:
                        while (
                            pending_item is not None
                            or (serial_mode and consumer_busy)
                        ) and not stop_event.is_set():
                            handoff_cond.wait(timeout=_POLL_INTERVAL_SECONDS)
                        if stop_event.is_set():
                            break
                    item = _PrefetchedItem(raw_path=raw_path)
                    try:
                        video = resolve_readable_media_file(raw_path)
                        item.video = video
                        if stop_event.is_set():
                            item.cleanup()
                            break
                        media = probe_media(video)
                        item.media = media
                        mode = resolve_extraction_mode(
                            media,
                            frames_only=frames_only,
                            transcript_only=transcript_only,
                        )
                        item.mode = mode
                        predicted_out_dir = _predict_batch_out_dir(
                            video,
                            getattr(args, "output", None),
                            prefetch_used_output_dirs,
                        )
                        if mode.do_frames:
                            if stop_event.is_set():
                                item.cleanup()
                                break
                            prefetch_args = _clone_args_for_video(
                                args,
                                video_timing=media.selected_video_timing,
                                paddle_runtime=paddle_runtime,
                                ocr_device=ocr_device,
                                frame_device=frame_device,
                            )
                            checkpoint_ready = False
                            checkpoint_file = sampling_checkpoint_path(predicted_out_dir)
                            if checkpoint_file.is_file():
                                from keyframe.pipeline.sampling_checkpoint import (
                                    has_matching_sampling_checkpoint,
                                )

                                checkpoint_ready = has_matching_sampling_checkpoint(
                                    checkpoint_file,
                                    video_path=video,
                                    config=cli._frame_config(
                                        prefetch_args,
                                        device=frame_device,
                                    ),
                                )
                            if not checkpoint_ready:
                                if spill_parent is not None:
                                    spill_parent.mkdir(parents=True, exist_ok=True)
                                    spill_dir = Path(
                                        tempfile.mkdtemp(
                                            prefix="keyframe-prefetch-",
                                            dir=str(spill_parent),
                                        )
                                    )
                                else:
                                    spill_dir = Path(
                                        tempfile.mkdtemp(prefix="keyframe-prefetch-")
                                    )
                                item.spill_dir = spill_dir
                                if prefetch_decode is not None:
                                    item.decoded = prefetch_decode(
                                        video,
                                        prefetch_args,
                                        frame_device=frame_device,
                                        spill_dir=spill_dir,
                                        stop_event=stop_event,
                                    )
                                else:
                                    item.decoded = cli._run_decode_phase(
                                        video,
                                        prefetch_args,
                                        frame_device=frame_device,
                                        spill_dir=spill_dir,
                                        cancel_event=stop_event,
                                    )
                    except BaseException as exc:
                        if stop_event.is_set() or type(exc).__name__ == "FrameDecodeCancelled":
                            item.cleanup()
                            break
                        item.cleanup()
                        item.error = exc

                    drop_item = False
                    with handoff_cond:
                        if stop_event.is_set():
                            drop_item = True
                        else:
                            pending_item = item
                            handoff_cond.notify_all()
                    if drop_item:
                        item.cleanup()
                        break
            finally:
                with handoff_cond:
                    producer_done = True
                    handoff_cond.notify_all()

        prefetch_thread = threading.Thread(
            target=_prefetch_worker,
            name="keyframe-batch-prefetch",
            daemon=True,
        )
        prefetch_thread.start()

        results: list[BatchItemResult] = []
        used_output_dirs: set[Path] = set()
        active_item: _PrefetchedItem | None = None

        try:
            while True:
                with handoff_cond:
                    while (
                        pending_item is None
                        and not producer_done
                        and not stop_event.is_set()
                    ):
                        handoff_cond.wait(timeout=_POLL_INTERVAL_SECONDS)
                    if stop_event.is_set():
                        interrupted = True
                        break
                    if pending_item is None:
                        break
                    active_item = pending_item
                    pending_item = None
                    if serial_mode:
                        consumer_busy = True
                    else:
                        handoff_cond.notify_all()

                item_started = time.monotonic()
                display_video = (
                    str(active_item.video)
                    if active_item.video is not None
                    else active_item.raw_path
                )
                out_dir: Path | None = None
                mode_name: str | None = None
                try:
                    if stop_event.is_set():
                        interrupted = True
                        break

                    if active_item.error is not None:
                        raise active_item.error

                    assert active_item.video is not None
                    assert active_item.media is not None
                    assert active_item.mode is not None
                    video = active_item.video
                    media = active_item.media
                    mode = active_item.mode
                    mode_name = _mode_label(mode)
                    if mode.notice:
                        print(f"Note: {mode.notice}", flush=True)

                    out_dir = _resolve_batch_out_dir(
                        video,
                        getattr(args, "output", None),
                        used_output_dirs,
                    )
                    if warm_preloader is not None:
                        live_ocr_device = getattr(warm_preloader, "ocr_device", None)
                        if isinstance(live_ocr_device, str) and live_ocr_device:
                            ocr_device = live_ocr_device
                        live_paddle_runtime = getattr(
                            warm_preloader,
                            "paddle_runtime",
                            None,
                        )
                        if live_paddle_runtime is not None:
                            paddle_runtime = live_paddle_runtime
                    video_args = _clone_args_for_video(
                        args,
                        video_timing=media.selected_video_timing,
                        paddle_runtime=paddle_runtime,
                        ocr_device=ocr_device,
                        frame_device=frame_device,
                    )
                    if (
                        mode.do_transcript
                        and warm_preloader is not None
                        and _transcript_uses_cuda(transcript_preflight)
                    ):
                        prepare_fn = getattr(
                            warm_preloader,
                            "prepare_for_external_gpu_work",
                            None,
                        )
                        if callable(prepare_fn):
                            prepare_fn()

                    session_context = (
                        cli._frame_session(out_dir, with_transcript=mode.do_transcript)
                        if mode.do_frames
                        else nullcontext(None)
                    )
                    final_frame_count: int | None = None
                    with session_context as session:
                        if mode.do_frames and mode.do_transcript:
                            if session is None:
                                raise RuntimeError(
                                    "full extraction session was not initialized"
                                )
                            if transcript_preflight is None:
                                raise RuntimeError(
                                    "transcript preflight was not initialized"
                                )
                            active_preloader = _ensure_warm_preloader()
                            full_result = cli._run_full_pipeline(
                                video,
                                out_dir,
                                video_args,
                                transcript_preflight,
                                session,
                                predecoded=active_item.decoded,
                                preloader=active_preloader,
                            )
                            final_frame_count = int(
                                getattr(full_result.frames, "final_frame_count", 0)
                            )
                        elif mode.do_frames:
                            if session is None:
                                raise RuntimeError(
                                    "frame generation session was not initialized"
                                )
                            active_preloader = _ensure_warm_preloader()
                            frame_generation = cli._run_frame_generation(
                                video,
                                out_dir,
                                video_args,
                                session,
                                frame_device=frame_device,
                                predecoded=active_item.decoded,
                                preloader=active_preloader,
                            )
                            promoted = frame_generation.promote()
                            final_frame_count = int(
                                getattr(promoted, "final_frame_count", 0)
                            )
                        elif mode.do_transcript:
                            if transcript_preflight is None:
                                raise RuntimeError(
                                    "transcript preflight was not initialized"
                                )
                            cli._run_transcript(
                                video,
                                out_dir,
                                transcript_preflight,
                            )

                    item_result = BatchItemResult(
                        video=display_video,
                        status="ok",
                        output_dir=str(out_dir.resolve()),
                        mode=mode_name,
                        final_frame_count=final_frame_count,
                        duration_seconds=time.monotonic() - item_started,
                    )
                    results.append(item_result)
                    emit_item_status(item_result)
                except (KeyboardInterrupt, SupervisorSignal) as exc:
                    cleaning_up = True
                    interrupted = True
                    if isinstance(exc, SupervisorSignal):
                        interrupted_signal = exc.signum
                    elif interrupted_signal is None:
                        interrupted_signal = int(signal.SIGINT)
                    _signal_stop()
                    cancelled_result = BatchItemResult(
                        video=display_video,
                        status="cancelled",
                        output_dir=str(out_dir.resolve()) if out_dir is not None else None,
                        mode=mode_name,
                        error_type=type(exc).__name__,
                        error=str(exc) or "batch interrupted",
                        duration_seconds=time.monotonic() - item_started,
                    )
                    results.append(cancelled_result)
                    emit_item_status(cancelled_result)
                    break
                except (SystemExit, Exception) as exc:
                    if isinstance(exc, SystemExit):
                        if exc.code in (None, 0):
                            raise
                        err: BaseException = RuntimeError(
                            f"extraction exited with status {exc.code}"
                        )
                    else:
                        err = exc
                        if _is_tainted_gpu_error(err):
                            _shutdown_preloader(warm_preloader)
                    item_result = BatchItemResult(
                        video=display_video,
                        status="error",
                        output_dir=str(out_dir.resolve()) if out_dir is not None else None,
                        mode=mode_name,
                        error_type=type(err).__name__,
                        error=str(err),
                        duration_seconds=time.monotonic() - item_started,
                    )
                    results.append(item_result)
                    emit_item_status(item_result)
                finally:
                    if active_item is not None:
                        active_item.cleanup()
                        active_item = None
                    if serial_mode:
                        with handoff_cond:
                            consumer_busy = False
                            handoff_cond.notify_all()
        except (KeyboardInterrupt, SupervisorSignal) as exc:
            cleaning_up = True
            interrupted = True
            if isinstance(exc, SupervisorSignal):
                interrupted_signal = exc.signum
            elif interrupted_signal is None:
                interrupted_signal = int(signal.SIGINT)
            _signal_stop()
        finally:
            cleaning_up = True
            try:
                _signal_stop()
                _clear_pending_item()
                prefetch_thread.join()
                _clear_pending_item()
                if active_item is not None:
                    active_item.cleanup()
                    active_item = None
                _shutdown_preloader(warm_preloader)
            finally:
                if installed_signals:
                    signal.signal(signal.SIGINT, previous_sigint)
                    signal.signal(signal.SIGTERM, previous_sigterm)

        return BatchRunResult(
            results=tuple(results),
            interrupted=interrupted,
            interrupted_signal=interrupted_signal,
        )
