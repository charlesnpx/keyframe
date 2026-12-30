"""Bounded-retention helpers for the frame-extraction pipeline.

Pass one keeps metadata and CLIP vectors, never source-resolution images.  A
second decode writes only the already-selected candidate union to a temporary,
lossless PNG cache.  The cache provider opens one image at a time, so later
model and dedupe stages do not accidentally retain all sampled frames again.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable
import zlib
from queue import Empty

import cv2
import numpy as np
from PIL import Image

from keyframe.media_preflight import VideoTimingMetadata
from keyframe.pipeline.contracts import SampleTable
from keyframe.pipeline.sampling import (
    DecoderTimestampNormalizer,
    DecoderTimingRegression,
    DecoderTimingUnavailable,
    FrameTimingError,
    PRESENTATION_TIME_EPSILON_SECONDS,
    TargetTimeSampler,
)
from keyframe.pipeline.screens import Screen, ScreenTracker
from keyframe.regions import GRID_H, GRID_W


# A sampled frame is briefly present as OpenCV BGR, RGB/PIL, and metric
# workspaces.  Keep the raw RGB ceiling comfortably below the process budget
# so a single pathological source frame is a controlled error rather than an
# OOM before the streaming lifecycle can release it.
_MAX_SINGLE_FRAME_BYTES = 64 * 1024 * 1024
_MAX_CLIP_BATCH_BYTES = 64 * 1024 * 1024
_MIN_TMPFS_HEADROOM_BYTES = 512 * 1024 * 1024
_CLUSTER_WORKER_OVERHEAD_BYTES = 256 * 1024 * 1024
_MIN_CLUSTER_WORKER_TIMEOUT_SECONDS = 30.0
_MAX_CLUSTER_WORKER_TIMEOUT_SECONDS = 600.0
CLIP_CROP_SIZE = 224
DEFAULT_MAX_CLIP_CROP_BUFFER_MB = 512
DEFAULT_CLIP_BATCH_SIZE = 32
TIME_TOLERANCE_SECONDS = 1e-4
SEEK_BACK_SECONDS = (0.1, 2.0, 15.0)
MAX_FORWARD_SECONDS = 1.0


class FramePipelineMemoryError(RuntimeError):
    """A bounded-memory stage cannot safely admit this input."""


class FrameCacheError(RuntimeError):
    """The temporary candidate cache could not be created or verified."""


class ClusteringWorkerError(RuntimeError):
    """The isolated average-linkage worker failed without taking down the run."""


class FrameDecodeCancelled(RuntimeError):
    """The CPU Pass 1 decode phase was cancelled before completion."""


def _prepare_clip_crop(frame: np.ndarray, size: int = CLIP_CROP_SIZE) -> np.ndarray:
    """Resize the shortest edge of a BGR frame to ``size`` and center-crop to RGB uint8."""
    height, width = frame.shape[:2]
    scale = size / min(height, width)
    columns, rows = max(size, int(width * scale)), max(size, int(height * scale))
    small = cv2.resize(frame, (columns, rows), interpolation=cv2.INTER_AREA)
    top, left = round((rows - size) / 2), round((columns - size) / 2)
    return np.ascontiguousarray(small[top:top + size, left:left + size, ::-1])


def frame_checksum(frame: np.ndarray) -> int:
    """Identify all decoded pixels. This takes about 3 ms for a frame of 2560x1400."""
    return zlib.crc32(np.ascontiguousarray(frame))


def _screen_signature(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (GRID_W * 4, GRID_H * 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA)


class ClipCropBuffer:
    """Bounded in-memory buffer for 224x224 RGB uint8 CLIP crops with disk spill."""

    def __init__(
        self,
        *,
        max_buffer_bytes: int = DEFAULT_MAX_CLIP_CROP_BUFFER_MB * 1024 * 1024,
        spill_dir: str | Path | None = None,
        crop_size: int = CLIP_CROP_SIZE,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        if max_buffer_bytes < 0:
            raise ValueError("max_buffer_bytes cannot be negative")
        if crop_size <= 0:
            raise ValueError("crop_size must be positive")
        self.max_buffer_bytes = int(max_buffer_bytes)
        self.crop_size = int(crop_size)
        self._crop_bytes = self.crop_size * self.crop_size * 3
        self._spill_dir = Path(spill_dir) if spill_dir is not None else None
        self._cancel_check = cancel_check
        self._memory_crops: list[np.ndarray] = []
        self._spill_path: Path | None = None
        self._spill_handle: Any | None = None
        self._count = 0
        self._closed = False

    def __len__(self) -> int:
        return self._count

    @property
    def spilled(self) -> bool:
        return self._spill_path is not None

    @property
    def spill_path(self) -> Path | None:
        return self._spill_path

    @property
    def memory_bytes(self) -> int:
        return len(self._memory_crops) * self._crop_bytes

    def _open_spill_file(self) -> None:
        if self._cancel_check is not None and self._cancel_check():
            raise FrameDecodeCancelled("frame decode cancelled before spilling CLIP crops")
        target_dir = self._spill_dir if self._spill_dir is not None else Path(tempfile.gettempdir())
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, raw_path = tempfile.mkstemp(
            prefix="keyframe-clip-crops-",
            suffix=".bin",
            dir=str(target_dir),
        )
        try:
            os.chmod(raw_path, 0o600)
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            Path(raw_path).unlink(missing_ok=True)
            raise
        self._spill_path = Path(raw_path)
        self._spill_handle = handle
        for existing in self._memory_crops:
            self._spill_handle.write(existing.tobytes())
        self._memory_crops.clear()

    def append(self, crop: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("ClipCropBuffer has already been cleaned up")
        arr = np.ascontiguousarray(crop, dtype=np.uint8)
        expected_shape = (self.crop_size, self.crop_size, 3)
        if arr.shape != expected_shape:
            raise ValueError(
                f"CLIP crop shape must be {expected_shape}, got {arr.shape}"
            )
        if self._spill_handle is None:
            next_bytes = (len(self._memory_crops) + 1) * self._crop_bytes
            if next_bytes > self.max_buffer_bytes:
                self._open_spill_file()
        if self._spill_handle is not None:
            self._spill_handle.write(arr.tobytes())
        else:
            self._memory_crops.append(arr)
        self._count += 1

    def iter_batches(self, batch_size: int = DEFAULT_CLIP_BATCH_SIZE) -> Iterator[list[Image.Image]]:
        if self._closed:
            raise RuntimeError("ClipCropBuffer has already been cleaned up")
        step = max(1, int(batch_size))
        if self._count == 0:
            return
        if self._spill_path is None:
            for start in range(0, len(self._memory_crops), step):
                chunk = self._memory_crops[start : start + step]
                yield [Image.fromarray(arr, mode="RGB") for arr in chunk]
            return
        if self._spill_handle is not None:
            self._spill_handle.flush()
            self._spill_handle.close()
            self._spill_handle = None
        expected_total = self._count * self._crop_bytes
        remaining = self._count
        with self._spill_path.open("rb") as reader:
            while remaining > 0:
                take = min(step, remaining)
                raw = reader.read(take * self._crop_bytes)
                if len(raw) != take * self._crop_bytes:
                    raise FrameCacheError(
                        "CLIP crop spill file was truncated "
                        f"(expected {expected_total} bytes for {self._count} frames)"
                    )
                batch_arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (take, self.crop_size, self.crop_size, 3)
                )
                yield [Image.fromarray(batch_arr[idx].copy(), mode="RGB") for idx in range(take)]
                remaining -= take

    def cleanup(self) -> None:
        self._closed = True
        self._memory_crops.clear()
        if self._spill_handle is not None:
            try:
                self._spill_handle.close()
            except OSError:
                pass
            self._spill_handle = None
        if self._spill_path is not None:
            try:
                self._spill_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._spill_path = None


@dataclass
class DecodedVideo:
    timestamps: list[float]
    frame_indices: list[int]
    frame_sizes: list[tuple[int, int]]
    checksums: list[int]
    screens: list[Screen]
    brief: list[tuple[int, int]]
    sampling_timing: dict[str, Any]
    crop_buffer: ClipCropBuffer
    decode_seconds: float = 0.0

    @property
    def samples(self) -> SampleTable:
        timed = self.sampling_timing["source"] == "decoder_presentation_time"
        return SampleTable(
            self.timestamps, self.frame_indices, self.frame_sizes, self.checksums,
            self.sampling_timing["decoder_origin_seconds"] if timed else None,
        )

    def cleanup(self) -> None:
        self.crop_buffer.cleanup()


def _rgb_bytes_digest(payload: bytes) -> str:
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def _rgb_digest(image: Image.Image) -> str:
    return _rgb_bytes_digest(image.tobytes())


def _format_elapsed(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def _frame_bytes(width: int, height: int) -> int:
    if width <= 0 or height <= 0:
        raise FramePipelineMemoryError(f"invalid frame dimensions: {width}x{height}")
    value = int(width) * int(height) * 3
    if value > _MAX_SINGLE_FRAME_BYTES:
        raise FramePipelineMemoryError(
            f"a {width}x{height} frame needs {value / (1024 * 1024):.1f} MiB of RGB memory; "
            "this exceeds the per-frame safety limit"
        )
    return value


def decode_video(
    video_path: str | Path,
    interval_seconds: float,
    *,
    video_timing: VideoTimingMetadata | None = None,
    max_clip_crop_buffer_mb: float = DEFAULT_MAX_CLIP_CROP_BUFFER_MB,
    spill_dir: str | Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> DecodedVideo:
    """CPU-only Pass 1 decode: stable screens, brief states, and bounded CLIP crops."""
    interval_seconds = float(interval_seconds)
    max_crop_buffer_bytes = int(round(float(max_clip_crop_buffer_mb) * 1024 * 1024))

    def decode_once(
        *,
        timing_source: str,
        nominal_rate: float | None = None,
        fallback_reason: str | None = None,
        announce: bool,
    ) -> DecodedVideo:
        t_decode_start = time.monotonic()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width > 0 and height > 0:
            _frame_bytes(width, height)
        duration = (
            float(video_timing.duration_seconds)
            if video_timing is not None and video_timing.duration_seconds is not None
            else total_frames / fps
            if total_frames > 0 and fps > 0
            else 0.0
        )
        if announce:
            fps_text = f"{fps:.3f}" if fps > 0 else "unknown"
            print(f"Video: {video_path}")
            print(
                f"  {width}x{height}, {fps_text} fps, "
                f"{total_frames} frames, {duration:.1f}s"
            )

        timestamps: list[float] = []
        frame_indices: list[int] = []
        frame_sizes: list[tuple[int, int]] = []
        checksums: list[int] = []
        tracker = ScreenTracker()
        crop_buffer = ClipCropBuffer(
            max_buffer_bytes=max_crop_buffer_bytes,
            spill_dir=spill_dir,
            cancel_check=cancel_check,
        )
        target_sampler = TargetTimeSampler(interval_seconds)
        decoder_timing = DecoderTimestampNormalizer()
        decoder_diagnostic_error: str | None = None
        progress_started = time.monotonic()
        progress_last = progress_started
        progress_interval_seconds = 30.0

        frame_idx = 0
        succeeded = False
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    raise FrameDecodeCancelled("frame decode cancelled")
                ok = cap.grab()
                if not ok:
                    break
                raw_decoder_seconds = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                if timing_source == "decoder_presentation_time":
                    timestamp = decoder_timing.observe(raw_decoder_seconds)
                    if timestamp is None:
                        frame_idx += 1
                        continue
                else:
                    if nominal_rate is None or nominal_rate <= 0:
                        raise FrameTimingError(
                            "nominal CFR fallback requires a positive probe rate"
                        )
                    if decoder_diagnostic_error is None:
                        try:
                            decoder_timing.observe(raw_decoder_seconds)
                        except FrameTimingError as exc:
                            decoder_diagnostic_error = str(exc)
                    timestamp = frame_idx / nominal_rate

                decision = target_sampler.consider(timestamp)
                if decision is None:
                    frame_idx += 1
                    continue

                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break

                progress_now = time.monotonic()
                if progress_now - progress_last >= progress_interval_seconds:
                    progress_last = progress_now
                    elapsed_text = _format_elapsed(progress_now - progress_started)
                    if duration > 0:
                        percent = min(100.0, 100.0 * timestamp / duration)
                        position = f"{timestamp:.1f}s / {duration:.1f}s ({percent:.0f}%)"
                    else:
                        position = f"{timestamp:.1f}s"
                    print(
                        f"  Sampling: {position} · {len(timestamps)} samples · "
                        f"{elapsed_text} elapsed",
                        flush=True,
                    )

                height_now, width_now = frame.shape[:2]
                _frame_bytes(int(width_now), int(height_now))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                tracker.observe(float(decision.timestamp), gray, _screen_signature(gray))
                crop_buffer.append(_prepare_clip_crop(frame))
                timestamps.append(float(decision.timestamp))
                frame_indices.append(int(frame_idx))
                frame_sizes.append((int(width_now), int(height_now)))
                checksums.append(frame_checksum(frame))
                frame_idx += 1
            if timing_source == "decoder_presentation_time":
                decoder_timing.finalize()
            if timestamps:
                last = timestamps[-1]
                tracker.finish(duration if duration > last else last + interval_seconds)
            succeeded = True
        finally:
            cap.release()
            if not succeeded:
                crop_buffer.cleanup()

        try:
            print(f"  Sampled {len(timestamps)} frames at {interval_seconds}s intervals")
            probe_metadata = (
                video_timing.to_dict()
                if video_timing is not None
                else {
                    "classification": "unknown",
                    "reason": "no ffprobe timing metadata was supplied",
                    "avg_frame_rate": None,
                    "r_frame_rate": None,
                    "time_base": None,
                    "stream_start_seconds": None,
                    "duration_seconds": duration,
                    "duration_source": None,
                    "duration_ts": None,
                    "nb_frames": total_frames if total_frames > 0 else None,
                    "nominal_frame_rate": fps if fps > 0 else None,
                    "expected_duration_seconds": None,
                    "duration_delta_seconds": None,
                    "duration_tolerance_seconds": None,
                }
            )
            sampling_timing = {
                **probe_metadata,
                "source": timing_source,
                "decode_mode": "cv2_grab",
                "interval_seconds": interval_seconds,
                "epsilon_seconds": PRESENTATION_TIME_EPSILON_SECONDS,
                "decoder_origin_seconds": decoder_timing.origin_seconds,
                "fallback_reason": fallback_reason,
                "decoder_diagnostic_error": decoder_diagnostic_error,
                "decoded_frame_count": frame_idx,
                "sample_count": len(timestamps),
                "second_pass": None,
            }
            return DecodedVideo(
                timestamps=timestamps,
                frame_indices=frame_indices,
                frame_sizes=frame_sizes,
                checksums=checksums,
                screens=tracker.screens,
                brief=tracker.brief,
                sampling_timing=sampling_timing,
                crop_buffer=crop_buffer,
                decode_seconds=time.monotonic() - t_decode_start,
            )
        except BaseException:
            crop_buffer.cleanup()
            raise

    try:
        return decode_once(
            timing_source="decoder_presentation_time",
            announce=True,
        )
    except (DecoderTimingUnavailable, DecoderTimingRegression) as exc:
        confirmed_rate = video_timing.confirmed_cfr_rate if video_timing is not None else None
        if confirmed_rate is None:
            classification = video_timing.classification if video_timing is not None else "unknown"
            raise FrameTimingError(
                "decoder presentation timing is unusable and "
                f"{classification} probe evidence does not permit nominal fallback: {exc}"
            ) from exc
        fallback_rate = confirmed_rate
        fallback_reason = str(exc)

    print(
        "  Decoder presentation timing unavailable; restarting confirmed "
        f"CFR sampling at {fallback_rate:.6f} fps"
    )
    return decode_once(
        timing_source="nominal_source_index_cfr",
        nominal_rate=fallback_rate,
        fallback_reason=fallback_reason,
        announce=False,
    )


def embed_clip_crops(
    decoded: DecodedVideo,
    *,
    embed_images: Callable[[Sequence[Image.Image]], np.ndarray],
    batch_size: int = DEFAULT_CLIP_BATCH_SIZE,
    cleanup_buffer: bool = True,
) -> np.ndarray:
    """GPU Pass 1 embed: embed buffered 224x224 crops in fixed batches."""
    embeddings: list[np.ndarray] = []
    try:
        for batch in decoded.crop_buffer.iter_batches(batch_size=batch_size):
            try:
                encoded = np.asarray(embed_images(batch), dtype=np.float32)
            finally:
                for image in batch:
                    image.close()
            if encoded.ndim != 2 or encoded.shape[0] != len(batch):
                raise RuntimeError("CLIP returned embeddings with an unexpected shape")
            embeddings.append(encoded)
    finally:
        if cleanup_buffer:
            decoded.crop_buffer.cleanup()

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32)
    return np.vstack(embeddings).astype(np.float32, copy=False)


def _linux_tmpfs_memory_available(path: Path) -> int | None:
    """Return available RAM when ``path`` is on Linux tmpfs, else ``None``."""
    mounts = Path("/proc/mounts")
    meminfo = Path("/proc/meminfo")
    if not mounts.exists() or not meminfo.exists():
        return None
    try:
        resolved = path.resolve()
        # A disk-backed mount can be nested under a tmpfs root and vice versa.
        # Only the most specific matching mount determines the cache medium.
        depth = -1
        filesystem = None
        for line in mounts.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            mountpoint = Path(fields[1].replace("\\040", " "))
            try:
                resolved.relative_to(mountpoint)
            except ValueError:
                continue
            if len(mountpoint.parts) >= depth:
                depth = len(mountpoint.parts)
                filesystem = fields[2]
        if filesystem != "tmpfs":
            return None
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class CandidateImageProvider:
    """Lazy, digest-verified access to the bounded candidate image union."""

    is_disk_backed = True

    def __init__(self, paths: Mapping[int, Path], digests: Mapping[int, str]):
        self._paths = dict(paths)
        self._digests = dict(digests)
        self._length = max(self._paths, default=-1) + 1

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, sample_idx: int) -> Image.Image:
        index = int(sample_idx)
        path = self._paths.get(index)
        if path is None:
            raise KeyError(f"sample {index} was not retained in the candidate cache")
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, ValueError) as exc:
            raise FrameCacheError(f"could not read cached candidate {index}: {exc}") from exc
        if _rgb_digest(image) != self._digests[index]:
            image.close()
            raise FrameCacheError(f"cached candidate {index} failed its integrity verification")
        return image


class CandidateFrameCache:
    """Private, per-run disk cache for lossless candidate frames only."""

    def __init__(self, *, cache_root: Path | None, max_bytes: int):
        root = Path(cache_root) if cache_root is not None else Path(tempfile.gettempdir())
        try:
            root.lstat()
        except OSError as exc:
            raise FrameCacheError(f"cannot inspect frame cache directory {root}: {exc}") from exc
        if not root.is_dir() or root.is_symlink():
            raise FrameCacheError(f"frame cache directory must be a real directory: {root}")
        self.root = root
        self.max_bytes = int(max_bytes)
        self.path = Path(tempfile.mkdtemp(prefix="keyframe-frame-cache-", dir=root))
        os.chmod(self.path, 0o700)
        self._paths: dict[int, Path] = {}
        self._digests: dict[int, str] = {}
        self._bytes = 0

    def _admit(self, size: int) -> None:
        self._bytes += size
        if self._bytes > self.max_bytes:
            raise FrameCacheError(
                f"candidate cache requires more than {self._bytes / (1024 * 1024):.1f} MiB, "
                f"above max_frame_cache_mb={self.max_bytes // (1024 * 1024)}"
            )
        if size > shutil.disk_usage(self.path).free:
            raise FrameCacheError(f"no space is left for the candidate cache in {self.root}")
        # A tmpfs cache is disk-shaped but RAM-backed, so keep memory headroom too.
        available = _linux_tmpfs_memory_available(self.path)
        if available is not None and size + _MIN_TMPFS_HEADROOM_BYTES > available:
            raise FrameCacheError(
                f"candidate cache on tmpfs leaves less than "
                f"{_MIN_TMPFS_HEADROOM_BYTES / (1024 * 1024):.0f} MiB of memory headroom; "
                "choose a disk-backed --frame-cache-dir or reduce the candidate cache limit"
            )

    def write(self, sample_idx: int, frame: np.ndarray) -> None:
        """Store one BGR frame as a lossless PNG with the digest of its RGB pixels."""
        encoded, data = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not encoded:
            raise FrameCacheError(f"could not encode cached candidate {sample_idx}")
        self._admit(data.nbytes)
        path = self.path / f"{sample_idx:08d}.png"
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
                output.write(data)
        except OSError as exc:
            raise FrameCacheError(f"could not write cached candidate {sample_idx}: {exc}") from exc
        self._paths[sample_idx] = path
        self._digests[sample_idx] = _rgb_bytes_digest(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())

    def single(self, index: int) -> CandidateImageProvider:
        """Snapshot only the completed entry. Never expose a live dictionary to a reader."""
        return CandidateImageProvider({index: self._paths[index]}, {index: self._digests[index]})

    def provider(self) -> CandidateImageProvider:
        return CandidateImageProvider(self._paths, self._digests)

    def cleanup(self) -> None:
        if self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)


def _first_frame_at(
    cap: cv2.VideoCapture, seconds: float, position: float | None, origin: float,
    stop: Event | None = None,
) -> float | None:
    """Leave the first frame at `seconds` grabbed. Return its time, or None if there is no such frame.

    A seek uses an average rate and can stop at a wrong frame. Therefore start
    before the target, and use the time of each decoded frame to find it.
    """
    near = position is not None and position < seconds <= position + MAX_FORWARD_SECONDS
    for back in (None, *SEEK_BACK_SECONDS) if near else SEEK_BACK_SECONDS:
        if back is not None:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds - origin - back) * 1000)
        first = True
        while cap.grab():
            if stop is not None and stop.is_set():
                raise FrameDecodeCancelled("candidate decoding cancelled")
            now = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if now >= seconds - TIME_TOLERANCE_SECONDS:
                if first and back is not None and seconds - back > origin:
                    break
                if now <= seconds + TIME_TOLERANCE_SECONDS:
                    return now
                return None
            first = False
    return None


def _store_in_sequence(
    video_path: str | Path, frame_indices: Mapping[int, int], samples: SampleTable | None,
    store: Callable[[int, np.ndarray], None], stop: Event | None,
) -> None:
    """Decode from the start, and store each wanted frame by its position in the stream."""
    wanted: dict[int, list[int]] = {}
    for sample_idx, source_idx in frame_indices.items():
        wanted.setdefault(source_idx, []).append(sample_idx)
    cap = cv2.VideoCapture(str(video_path))
    try:
        for source_idx in range(max(wanted) + 1):
            if stop is not None and stop.is_set():
                raise FrameDecodeCancelled("candidate decoding cancelled")
            if not cap.grab():
                raise FrameCacheError(f"video ended before source frame {max(wanted)} could be cached")
            if source_idx not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise FrameCacheError(f"source frame {source_idx} could not be decoded")
            _frame_bytes(frame.shape[1], frame.shape[0])
            for sample_idx in wanted[source_idx]:
                if samples is not None and frame_checksum(frame) != samples.checksums[sample_idx]:
                    raise FrameCacheError(f"source frame {source_idx} does not have the pixels of its first decode")
                store(sample_idx, frame)
    finally:
        cap.release()


def cache_candidate_frames(
    video_path: str | Path, frame_indices: Mapping[int, int], *, cache: CandidateFrameCache,
    samples: SampleTable | None = None,
) -> CandidateImageProvider:
    """Second decode: store each candidate, by sample and source frame index.

    With the sample table, seek by presentation time and verify the pixels against
    the first decode. Frames that a seek cannot verify come from a decode in sequence.
    """
    try:
        _populate_cache(video_path, frame_indices, samples, cache.write, None)
        return cache.provider()
    except Exception:
        cache.cleanup()
        raise


def _populate_cache(
    video_path: str | Path, frame_indices: Mapping[int, int], samples: SampleTable | None,
    store: Callable[[int, np.ndarray], None], stop: Event | None,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not reopen video for candidate cache: {video_path}")
    try:
        if any(source_idx < 0 for source_idx in frame_indices.values()):
            raise FrameCacheError("source frame index is negative")
        unverified = dict(frame_indices)
        if samples is not None and samples.origin_seconds is not None:
            position = None
            for sample_idx in sorted(frame_indices):
                position = _first_frame_at(
                    cap, samples.timestamps[sample_idx] + samples.origin_seconds, position, samples.origin_seconds, stop,
                )
                ok, frame = cap.retrieve() if position is not None else (False, None)
                if ok and frame_checksum(frame) == samples.checksums[sample_idx]:
                    _frame_bytes(frame.shape[1], frame.shape[0])
                    store(sample_idx, frame)
                    del unverified[sample_idx]
            if unverified:
                print(f"  A seek could not verify {len(unverified)} frames. Decoding them in sequence.")
        if unverified:
            _store_in_sequence(video_path, unverified, samples, store, stop)
    finally:
        cap.release()


def overlap_candidate_ocr(video_path, frame_indices, *, cache, samples, consume, timings):
    """One producer. OCR follows the original order, including on a scheduler retry.

    Futures retain file references only. The caller owns cleanup and must keep
    the cache alive until this function has joined the producer.
    """
    entries = {i: Future() for i in frame_indices}
    stop = Event()

    class Pending:
        def __getitem__(self, i):
            return entries[i].result()[i]

    def store(i, frame):
        cache.write(i, frame)
        entries[i].set_result(cache.single(i))

    def produce():
        start = time.monotonic()
        try:
            _populate_cache(video_path, frame_indices, samples, store, stop)
            if any(not entry.done() for entry in entries.values()):
                raise FrameCacheError("missing candidate after decoding")
            return cache.provider(), time.monotonic() - start
        except BaseException as exc:
            for entry in entries.values():
                if not entry.done():
                    entry.set_exception(exc)
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(produce)
        try:
            start = time.monotonic()
            result = consume(Pending())
            elapsed = time.monotonic() - start
            frames, cache_seconds = job.result()
        finally:
            stop.set()
    # Keep the component times, including waits. They overlap and must not be summed.
    timings["candidate_cache"] = round(cache_seconds, 3)
    timings["ocr"] = round(elapsed, 3)
    return frames, result


def _cluster_worker(embeddings: np.ndarray, n_clusters: int, queue: Any) -> None:
    """Run sklearn in a disposable process so a native allocation cannot kill parent state."""
    try:
        from sklearn.cluster import AgglomerativeClustering

        labels = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average",
        ).fit_predict(embeddings)
        queue.put(("ok", labels))
    except BaseException as exc:  # worker exceptions must become controlled failures
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _receive_worker_result(worker: Any, queue: Any, *, timeout_seconds: float) -> tuple[str, Any]:
    """Drain the queue before joining so a large result cannot deadlock exit."""
    deadline = time.monotonic() + float(timeout_seconds)
    while True:
        try:
            return queue.get(timeout=0.25)
        except Empty:
            if not worker.is_alive():
                worker.join()
                raise ClusteringWorkerError(
                    f"average-linkage worker exited unexpectedly (status {worker.exitcode})"
                )
            if time.monotonic() >= deadline:
                raise ClusteringWorkerError(
                    f"average-linkage worker timed out after {timeout_seconds:.1f}s"
                )


def average_linkage_labels(
    embeddings: np.ndarray,
    n_clusters: int,
    *,
    max_memory_mb: int,
) -> np.ndarray:
    """Average-linkage clustering with an explicit admission bound and worker."""
    rows = int(len(embeddings))
    if rows < 2 or n_clusters < 2:
        return np.zeros((rows,), dtype=np.int64)
    if n_clusters > rows:
        raise ClusteringWorkerError("cluster count exceeds available samples")
    # sklearn's average-linkage implementation needs more than the condensed
    # distance representation.  This conservative estimate prevents a known
    # quadratic allocation from being attempted in the parent process.
    estimated = int(embeddings.nbytes) + (rows * rows * 16)
    limit = int(max_memory_mb) * 1024 * 1024
    admitted_peak = estimated + _CLUSTER_WORKER_OVERHEAD_BYTES
    if admitted_peak > limit:
        raise ClusteringWorkerError(
            f"average-linkage for {rows} samples needs about {admitted_peak / (1024 * 1024):.1f} MiB, "
            f"above max_clustering_memory_mb={max_memory_mb}"
        )

    context = mp.get_context("spawn")
    queue = context.Queue(maxsize=1)
    worker = context.Process(
        target=_cluster_worker,
        args=(np.asarray(embeddings, dtype=np.float32), int(n_clusters), queue),
        daemon=True,
    )
    worker.start()
    try:
        timeout_seconds = min(
            _MAX_CLUSTER_WORKER_TIMEOUT_SECONDS,
            max(_MIN_CLUSTER_WORKER_TIMEOUT_SECONDS, 30.0 + rows * 0.02),
        )
        status, payload = _receive_worker_result(
            worker,
            queue,
            timeout_seconds=timeout_seconds,
        )
        worker.join()
        if worker.exitcode != 0:
            raise ClusteringWorkerError(
                f"average-linkage worker exited unexpectedly (status {worker.exitcode})"
            )
        if status != "ok":
            raise ClusteringWorkerError(f"average-linkage worker failed: {payload}")
        return np.asarray(payload, dtype=np.int64)
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join()
        queue.close()
        queue.join_thread()
