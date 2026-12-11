"""Persistent warm batch and queue mode (`keyframe batch`).

Runs startup preflight once, reuses a single warm ``ModelPreloader`` across
consecutive videos, and overlaps CPU media probing / Pass 1 frame decode for
Video N+1 with GPU execution for Video N through a bounded depth-1 prefetch
queue.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import queue
import select
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
from typing import Any, TextIO


_SENTINEL = object()
_POLL_INTERVAL_SECONDS = 0.05


class BatchInterrupted(BaseException):
    """SIGTERM or external cancellation unwinding batch execution cleanly."""

    def __init__(self, signum: int | None = None, message: str | None = None) -> None:
        self.signum = signum
        if message is None:
            message = (
                f"keyframe batch interrupted by signal {signum}"
                if signum is not None
                else "keyframe batch interrupted"
            )
        super().__init__(message)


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


class _PrefetchSlot:
    """Single-slot gate ensuring at most one prefetched item is in flight."""

    def __init__(self, stop_event: threading.Event) -> None:
        self._stop_event = stop_event
        self._condition = threading.Condition()
        self._available = 1

    def acquire(self) -> bool:
        with self._condition:
            while self._available <= 0 and not self._stop_event.is_set():
                self._condition.wait(timeout=_POLL_INTERVAL_SECONDS)
            if self._stop_event.is_set():
                return False
            self._available -= 1
            return True

    def release(self) -> None:
        with self._condition:
            if self._available < 1:
                self._available += 1
            self._condition.notify_all()

    def notify_stop(self) -> None:
        with self._condition:
            self._condition.notify_all()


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


def _resolve_batch_out_dir(
    video: Path,
    output_parent: str | None,
    used_output_dirs: set[Path],
) -> Path:
    """Resolve and create a per-video output directory for a batch item."""

    from keyframe import cli

    if not output_parent:
        out_dir = cli._resolve_out_dir(video, None)
        used_output_dirs.add(out_dir.resolve())
        return out_dir

    parent = Path(output_parent)
    candidate = parent / f"{video.stem}_extracted"
    suffix = 2
    while candidate.resolve() in used_output_dirs:
        candidate = parent / f"{video.stem}_{suffix}_extracted"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=True)
    used_output_dirs.add(candidate.resolve())
    return candidate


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


def _default_decode_for_prefetch(
    video: Path,
    video_args: argparse.Namespace,
    *,
    frame_device: str | None,
    spill_dir: Path,
    stop_event: threading.Event,
) -> Any:
    from keyframe import cli
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.orchestrator import DecodeAndMetricsPhase
    from keyframe.pipeline.trace import NoOpTraceSink

    cfg = cli._frame_config(video_args, device=frame_device)
    phase = DecodeAndMetricsPhase(
        spill_dir=spill_dir,
        cancel_check=stop_event.is_set,
    )
    return phase.run(video, make_context(cfg, NoOpTraceSink()))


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


def _reset_warm_preloader(preloader: Any | None) -> None:
    if preloader is None:
        return
    for method_name in ("release_all", "close", "shutdown"):
        method = getattr(preloader, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            break
    gc.collect()


def _close_warm_preloader(preloader: Any | None) -> None:
    if preloader is None:
        return
    for method_name in ("close", "release_all", "shutdown"):
        method = getattr(preloader, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass
            break
    gc.collect()


def run_batch(
    args: argparse.Namespace,
    *,
    videos: Sequence[str] | Iterable[str] | None = None,
    from_stdin: bool = False,
    stdin_stream: TextIO | None = None,
    stdout_stream: TextIO | None = None,
    stderr_stream: TextIO | None = None,
    emit_json: bool | None = None,
    cancel_event: threading.Event | None = None,
    preloader: Any | None = None,
    prefetch_decode: Callable[..., Any] | None = None,
    install_signal_handlers: bool = True,
) -> BatchRunResult:
    """Process a sequence or stdin stream of media files with warm models and depth-1 prefetch."""

    from keyframe import cli
    from keyframe.media_preflight import (
        MediaPreflightError,
        probe_media,
        resolve_extraction_mode,
        resolve_readable_media_file,
    )
    from keyframe.output_session import OutputSessionError
    from keyframe.stage_supervisor import SupervisorSignal

    in_stream = sys.stdin if stdin_stream is None else stdin_stream
    status_stream = sys.stdout if stdout_stream is None else stdout_stream
    err_stream = sys.stderr if stderr_stream is None else stderr_stream
    json_lines_mode = bool(from_stdin if emit_json is None else emit_json)
    decode_fn = prefetch_decode or _default_decode_for_prefetch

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
        transcript_preflight = None
        if not frames_only:
            from keyframe.transcript import TranscriptionError

            try:
                transcript_preflight = cli._preflight_transcript(args)
            except (ValueError, TranscriptionError) as exc:
                print(f"Error: {exc}", file=err_stream, flush=True)
                raise SystemExit(2) from None

        paddle_runtime = None
        ocr_device = "cpu"
        frame_device: str | None = None
        if not transcript_only:
            from keyframe.frame_preflight import (
                FramePreflightError,
                preflight_frame_runtime,
                resolve_frame_execution_device,
            )

            try:
                print("Frame runtime: loading dependencies...", flush=True)
                runtime = preflight_frame_runtime()
                paddle_runtime = runtime.paddle_runtime
                ocr_device = (
                    paddle_runtime.ocr_device
                    if paddle_runtime is not None
                    and paddle_runtime.ocr_device is not None
                    else "cpu"
                )
                if transcript_preflight is not None:
                    from keyframe.full_pipeline import resolve_frame_device

                    frame_device = resolve_frame_device(transcript_preflight)
                else:
                    frame_device = resolve_frame_execution_device(runtime)
                startup_args = _clone_args_for_video(
                    args,
                    paddle_runtime=paddle_runtime,
                    ocr_device=ocr_device,
                    frame_device=frame_device,
                )
                cli._frame_config(startup_args, device=frame_device)
            except (FramePreflightError, ValueError) as exc:
                print(f"Error: {exc}", file=err_stream, flush=True)
                raise SystemExit(2) from None
        else:
            try:
                cli._frame_config(args)
            except ValueError as exc:
                print(f"Error: {exc}", file=err_stream, flush=True)
                raise SystemExit(2) from None

        stop_event = cancel_event if cancel_event is not None else threading.Event()
        slot = _PrefetchSlot(stop_event)
        ready_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        spill_parent = (
            Path(args.frame_cache_dir)
            if getattr(args, "frame_cache_dir", None)
            else None
        )

        interrupted = False
        interrupted_signal: int | None = None
        previous_sigint: Any = None
        previous_sigterm: Any = None
        installed_signals = False

        def _handle_signal(signum: int, _frame: Any) -> None:
            nonlocal interrupted, interrupted_signal
            interrupted = True
            interrupted_signal = signum
            stop_event.set()
            slot.notify_stop()
            if signum == signal.SIGINT:
                raise KeyboardInterrupt()
            raise BatchInterrupted(signum)

        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            previous_sigint = signal.getsignal(signal.SIGINT)
            previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
            installed_signals = True

        def _put_ready(payload: Any) -> bool:
            while True:
                if payload is not _SENTINEL and stop_event.is_set():
                    return False
                try:
                    ready_queue.put(payload, timeout=_POLL_INTERVAL_SECONDS)
                    return True
                except queue.Full:
                    if stop_event.is_set():
                        return False

        def _prefetch_worker() -> None:
            try:
                for raw_path in _iter_video_paths(
                    videos,
                    from_stdin=from_stdin,
                    stdin_stream=in_stream,
                    stop_event=stop_event,
                ):
                    if not slot.acquire():
                        break
                    if stop_event.is_set():
                        slot.release()
                        break
                    item = _PrefetchedItem(raw_path=raw_path)
                    try:
                        video = resolve_readable_media_file(raw_path)
                        item.video = video
                        if stop_event.is_set():
                            item.cleanup()
                            slot.release()
                            break
                        media = probe_media(video)
                        item.media = media
                        mode = resolve_extraction_mode(
                            media,
                            frames_only=frames_only,
                            transcript_only=transcript_only,
                        )
                        item.mode = mode
                        if mode.do_frames:
                            if stop_event.is_set():
                                item.cleanup()
                                slot.release()
                                break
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
                            prefetch_args = _clone_args_for_video(
                                args,
                                video_timing=media.selected_video_timing,
                                paddle_runtime=paddle_runtime,
                                ocr_device=ocr_device,
                                frame_device=frame_device,
                            )
                            item.decoded = decode_fn(
                                video,
                                prefetch_args,
                                frame_device=frame_device,
                                spill_dir=spill_dir,
                                stop_event=stop_event,
                            )
                    except BaseException as exc:
                        if stop_event.is_set() or type(exc).__name__ == "FrameDecodeCancelled":
                            item.cleanup()
                            slot.release()
                            break
                        item.cleanup()
                        item.error = exc

                    if stop_event.is_set():
                        item.cleanup()
                        slot.release()
                        break
                    if not _put_ready(item):
                        item.cleanup()
                        slot.release()
                        break
            finally:
                _put_ready(_SENTINEL)

        prefetch_thread = threading.Thread(
            target=_prefetch_worker,
            name="keyframe-batch-prefetch",
            daemon=True,
        )
        prefetch_thread.start()

        warm_preloader = preloader
        results: list[BatchItemResult] = []
        used_output_dirs: set[Path] = set()
        active_item: _PrefetchedItem | None = None

        def _ensure_warm_preloader() -> Any:
            nonlocal warm_preloader
            if warm_preloader is None:
                warm_preloader = _create_warm_preloader(
                    frame_device=frame_device or "cpu",
                    ocr_device=ocr_device,
                    paddle_runtime=paddle_runtime,
                )
            return warm_preloader

        def _drain_ready_queue() -> None:
            while True:
                try:
                    queued = ready_queue.get_nowait()
                except queue.Empty:
                    return
                if isinstance(queued, _PrefetchedItem):
                    queued.cleanup()
                    slot.release()

        try:
            while True:
                if stop_event.is_set():
                    interrupted = True
                    break
                try:
                    fetched = ready_queue.get(timeout=_POLL_INTERVAL_SECONDS)
                except queue.Empty:
                    if not prefetch_thread.is_alive() and ready_queue.empty():
                        break
                    continue

                if fetched is _SENTINEL:
                    break

                active_item = fetched
                slot.release()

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
                    video_args = _clone_args_for_video(
                        args,
                        video_timing=media.selected_video_timing,
                        paddle_runtime=paddle_runtime,
                        ocr_device=ocr_device,
                        frame_device=frame_device,
                    )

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
                except (KeyboardInterrupt, BatchInterrupted, SupervisorSignal) as exc:
                    interrupted = True
                    if isinstance(exc, (BatchInterrupted, SupervisorSignal)):
                        interrupted_signal = exc.signum
                    elif interrupted_signal is None:
                        interrupted_signal = int(signal.SIGINT)
                    stop_event.set()
                    slot.notify_stop()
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
                except SystemExit as exc:
                    if exc.code in (None, 0):
                        raise
                    err = RuntimeError(f"extraction exited with status {exc.code}")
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
                except (MediaPreflightError, OutputSessionError, Exception) as exc:
                    if _is_tainted_gpu_error(exc):
                        _reset_warm_preloader(warm_preloader)
                    item_result = BatchItemResult(
                        video=display_video,
                        status="error",
                        output_dir=str(out_dir.resolve()) if out_dir is not None else None,
                        mode=mode_name,
                        error_type=type(exc).__name__,
                        error=str(exc),
                        duration_seconds=time.monotonic() - item_started,
                    )
                    results.append(item_result)
                    emit_item_status(item_result)
                finally:
                    if active_item is not None:
                        active_item.cleanup()
                        active_item = None
        except (KeyboardInterrupt, BatchInterrupted, SupervisorSignal) as exc:
            interrupted = True
            if isinstance(exc, (BatchInterrupted, SupervisorSignal)):
                interrupted_signal = exc.signum
            elif interrupted_signal is None:
                interrupted_signal = int(signal.SIGINT)
            stop_event.set()
            slot.notify_stop()
        finally:
            stop_event.set()
            slot.notify_stop()
            _drain_ready_queue()
            prefetch_thread.join()
            _drain_ready_queue()
            if active_item is not None:
                active_item.cleanup()
                active_item = None
            _close_warm_preloader(warm_preloader)
            if installed_signals:
                signal.signal(signal.SIGINT, previous_sigint)
                signal.signal(signal.SIGTERM, previous_sigterm)

        return BatchRunResult(
            results=tuple(results),
            interrupted=interrupted,
            interrupted_signal=interrupted_signal,
        )


def run_batch_cli(args: argparse.Namespace) -> int:
    """CLI entrypoint for `keyframe batch`."""

    videos = list(getattr(args, "videos", ()) or ())
    from_stdin = bool(getattr(args, "from_stdin", False))
    if not from_stdin and not videos:
        print(
            "Error: keyframe batch requires at least one VIDEO path or --from-stdin",
            file=sys.stderr,
        )
        return 2
    if from_stdin and videos:
        print(
            "Error: keyframe batch cannot combine positional VIDEO paths with --from-stdin",
            file=sys.stderr,
        )
        return 2

    run_result = run_batch(
        args,
        videos=videos,
        from_stdin=from_stdin,
    )
    return run_result.exit_code
