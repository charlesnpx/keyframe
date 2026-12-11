"""Bounded-retention helpers for the frame-extraction pipeline.

Pass one keeps metadata and CLIP vectors, never source-resolution images.  A
second decode writes only the already-selected candidate union to a temporary,
lossless PPM cache.  The cache provider opens one image at a time, so later
model and dedupe stages do not accidentally retain all sampled frames again.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import multiprocessing as mp
import os
import errno
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable
from queue import Empty

import cv2
import numpy as np
from PIL import Image

from keyframe.import_safety import defer_optional_pyav_import
from keyframe.media_preflight import VideoTimingMetadata
from keyframe.pipeline.sampling import (
    DecoderTimestampNormalizer,
    DecoderTimingRegression,
    DecoderTimingUnavailable,
    FrameTimingError,
    PRESENTATION_TIME_EPSILON_SECONDS,
    TargetTimeSampler,
)
from keyframe.visual import (
    FrameMetricTable,
    build_compact_frame_metric_table,
    build_frame_metric_table,
    laplacian_sharpness_gray,
)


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


class FramePipelineMemoryError(RuntimeError):
    """A bounded-memory stage cannot safely admit this input."""


class FrameCacheError(RuntimeError):
    """The temporary candidate cache could not be created or verified."""


class ClusteringWorkerError(RuntimeError):
    """The isolated average-linkage worker failed without taking down the run."""


class FrameDecodeCancelled(RuntimeError):
    """The CPU Pass 1 decode phase was cancelled before completion."""


def _prepare_clip_crop(rgb: np.ndarray, size: int = CLIP_CROP_SIZE) -> np.ndarray:
    """Resize shortest edge to ``size`` and center-crop to ``(size, size, 3)`` RGB uint8."""
    height, width = rgb.shape[:2]
    if height == size and width == size:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    if width <= height:
        new_w = size
        new_h = int(size * height / width)
    else:
        new_h = size
        new_w = int(size * width / height)
    image = Image.fromarray(rgb, mode="RGB")
    try:
        resized = image.resize((new_w, new_h), Image.BICUBIC)
        try:
            top = int(round((new_h - size) / 2.0))
            left = int(round((new_w - size) / 2.0))
            cropped = resized.crop((left, top, left + size, top + size))
            try:
                return np.ascontiguousarray(np.asarray(cropped, dtype=np.uint8))
            finally:
                cropped.close()
        finally:
            resized.close()
    finally:
        image.close()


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
class DecodedVideoMetrics:
    timestamps: list[float]
    frame_indices: list[int]
    consumed_targets: list[float]
    next_targets: list[float]
    dhashes: list[int]
    pixel_digests: list[str]
    frame_sizes: list[tuple[int, int]]
    source_sharpness: list[float]
    frame_metrics: FrameMetricTable
    sampling_timing: dict[str, Any]
    detected_scenes: list[tuple[int, int]] | None
    crop_buffer: ClipCropBuffer
    decode_seconds: float = 0.0

    def cleanup(self) -> None:
        self.crop_buffer.cleanup()


@dataclass(frozen=True)
class StreamedFeatures:
    timestamps: list[float]
    frame_indices: list[int]
    consumed_targets: list[float]
    next_targets: list[float]
    dhashes: list[int]
    pixel_digests: list[str]
    frame_sizes: list[tuple[int, int]]
    source_sharpness: list[float]
    clip_embeddings: np.ndarray
    frame_metrics: FrameMetricTable
    sampling_timing: dict[str, Any]
    detected_scenes: list[tuple[int, int]] | None = None


def scene_list_to_sample_ranges(
    scene_list: Sequence[tuple[Any, Any]],
    timestamps: Sequence[float],
) -> list[tuple[int, int]]:
    """Map pySceneDetect (start_tc, end_tc) intervals onto sample indices."""
    if not timestamps:
        return []
    if not scene_list:
        return [(0, len(timestamps) - 1)]

    scenes: list[tuple[int, int]] = []
    for start_tc, end_tc in scene_list:
        start_sec = float(start_tc.seconds) if hasattr(start_tc, "seconds") else float(start_tc.get_seconds())
        end_sec = float(end_tc.seconds) if hasattr(end_tc, "seconds") else float(end_tc.get_seconds())
        s_idx = bisect.bisect_left(timestamps, start_sec)
        e_idx = bisect.bisect_right(timestamps, end_sec) - 1
        s_idx = max(0, min(s_idx, len(timestamps) - 1))
        e_idx = max(s_idx, min(e_idx, len(timestamps) - 1))
        scenes.append((s_idx, e_idx))
    return scenes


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


def _stream_metric_row_from_gray(gray_image: Image.Image) -> tuple[dict[str, float], np.ndarray]:
    """Calculate low-resolution metrics and central content array from grayscale."""
    table = build_frame_metric_table((gray_image,), (0.0,), (0,))
    row = {
        "textline_score": float(table.textline_score[0]),
        "edge_score": float(table.edge_score[0]),
        "entropy": float(table.entropy[0]),
        "dark_ratio": float(table.dark_ratio[0]),
        "bright_ratio": float(table.bright_ratio[0]),
        "visual_stddev": float(table.visual_stddev[0]),
        "visual_edge_score": float(table.visual_edge_score[0]),
        "visual_dark_ratio": float(table.visual_dark_ratio[0]),
        "visual_bright_ratio": float(table.visual_bright_ratio[0]),
        "visual_entropy": float(table.visual_entropy[0]),
        "visual_unique_buckets": float(table.visual_unique_buckets[0]),
        "sharpness": float(table.sharpness[0]),
    }
    return row, table.content_gray_stack[0]


def _decode_video_pass(
    video_path: str | Path,
    interval_seconds: float,
    *,
    embed_images: Callable[[Sequence[Image.Image]], np.ndarray] | None,
    video_timing: VideoTimingMetadata | None = None,
    scene_detect_max_fps: float = 15.0,
    scene_threshold: float = 27.0,
    max_clip_crop_buffer_mb: float = DEFAULT_MAX_CLIP_CROP_BUFFER_MB,
    spill_dir: str | Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> StreamedFeatures | DecodedVideoMetrics:
    from keyframe.dedupe import compute_dhash

    interval_seconds = float(interval_seconds)
    max_crop_buffer_bytes = int(round(float(max_clip_crop_buffer_mb) * 1024 * 1024))

    def decode_once(
        *,
        timing_source: str,
        nominal_rate: float | None = None,
        fallback_reason: str | None = None,
        announce: bool,
    ) -> StreamedFeatures | DecodedVideoMetrics:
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
        consumed_targets: list[float] = []
        next_targets: list[float] = []
        dhashes: list[int] = []
        pixel_digests: list[str] = []
        frame_sizes: list[tuple[int, int]] = []
        source_sharpness: list[float] = []
        metric_rows: list[dict[str, float]] = []
        content_prev_delta: list[float] = []
        content_signatures: list[np.ndarray] = []
        embeddings: list[np.ndarray] = []
        batch: list[Image.Image] = []
        batch_bytes = 0
        crop_buffer: ClipCropBuffer | None = (
            ClipCropBuffer(
                max_buffer_bytes=max_crop_buffer_bytes,
                spill_dir=spill_dir,
                cancel_check=cancel_check,
            )
            if embed_images is None
            else None
        )
        previous_content: np.ndarray | None = None
        target_sampler = TargetTimeSampler(interval_seconds)
        decoder_timing = DecoderTimestampNormalizer()
        decoder_diagnostic_error: str | None = None
        progress_started = time.monotonic()
        progress_last = progress_started
        progress_interval_seconds = 30.0

        if timing_source == "nominal_source_index_cfr":
            scene_fps = (
                float(nominal_rate)
                if nominal_rate is not None and nominal_rate > 0
                else 0.0
            )
        elif fps > 0:
            scene_fps = fps
        elif (
            video_timing is not None
            and video_timing.nominal_frame_rate is not None
            and video_timing.nominal_frame_rate > 0
        ):
            scene_fps = float(video_timing.nominal_frame_rate)
        else:
            scene_fps = 0.0
        scene_stride: int | None = None
        scene_min_interval: float | None = None
        scene_detector: Any = None
        scene_downscale: float | None = None
        scene_cuts: list[Any] = []
        last_scene_ts: float | None = None
        if scene_fps > 0:
            with defer_optional_pyav_import():
                from scenedetect import FrameTimecode
                from scenedetect.detectors import ContentDetector
                from scenedetect.scene_manager import (
                    compute_downscale_factor,
                    get_scenes_from_cuts,
                )

            scene_stride = max(1, round(scene_fps / float(scene_detect_max_fps)))
            scene_min_interval = 1.0 / float(scene_detect_max_fps)
            scene_detector = ContentDetector(threshold=float(scene_threshold))

        def flush_batch() -> None:
            nonlocal batch, batch_bytes
            if not batch or embed_images is None:
                return
            encoded = np.asarray(embed_images(batch), dtype=np.float32)
            if encoded.ndim != 2 or encoded.shape[0] != len(batch):
                raise RuntimeError("CLIP returned embeddings with an unexpected shape")
            embeddings.append(encoded)
            for image in batch:
                image.close()
            batch = []
            batch_bytes = 0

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
                need_scene = (
                    scene_detector is not None
                    and scene_min_interval is not None
                    and (
                        last_scene_ts is None
                        or (timestamp - last_scene_ts) >= scene_min_interval - 1e-9
                    )
                )
                if decision is None and not need_scene:
                    frame_idx += 1
                    continue

                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break

                if need_scene:
                    scene_h, scene_w = frame.shape[:2]
                    if scene_downscale is None:
                        scene_downscale = float(
                            compute_downscale_factor(max(int(scene_w), int(scene_h)))
                        )
                    if scene_downscale > 1.0:
                        small_bgr = cv2.resize(
                            frame,
                            (
                                max(1, round(int(scene_w) / scene_downscale)),
                                max(1, round(int(scene_h) / scene_downscale)),
                            ),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    else:
                        small_bgr = frame
                    scene_tc = FrameTimecode(float(timestamp), scene_fps)
                    scene_cuts.extend(scene_detector.process_frame(scene_tc, small_bgr))
                    last_scene_ts = float(timestamp)

                if decision is None:
                    frame_idx += 1
                    continue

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
                current_bytes = _frame_bytes(int(width_now), int(height_now))
                if embed_images is not None and batch and batch_bytes + current_bytes > _MAX_CLIP_BATCH_BYTES:
                    flush_batch()

                gray_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamps.append(float(decision.timestamp))
                frame_indices.append(int(frame_idx))
                consumed_targets.append(float(decision.consumed_target))
                next_targets.append(float(decision.next_target))
                gray_image = Image.fromarray(gray_u8, mode="L")
                try:
                    dhashes.append(int(compute_dhash(gray_image)))
                    row, content = _stream_metric_row_from_gray(gray_image)
                finally:
                    gray_image.close()
                pixel_digests.append("")
                frame_sizes.append((int(width_now), int(height_now)))
                metric_rows.append(row)
                source_sharpness.append(float(laplacian_sharpness_gray(gray_u8)))
                content_prev_delta.append(
                    float(np.mean(np.abs(previous_content - content))) if previous_content is not None else 0.0
                )
                content_signatures.append(
                    np.clip(np.rint(content[::2, ::2]), 0, 255).astype(np.uint8)
                )
                previous_content = content
                if embed_images is not None:
                    image = Image.fromarray(rgb)
                    batch.append(image)
                    batch_bytes += current_bytes
                    if batch_bytes >= _MAX_CLIP_BATCH_BYTES:
                        flush_batch()
                else:
                    assert crop_buffer is not None
                    crop_buffer.append(_prepare_clip_crop(rgb))
                frame_idx += 1
            if timing_source == "decoder_presentation_time":
                decoder_timing.finalize()
            if embed_images is not None:
                flush_batch()
            succeeded = True
        finally:
            for image in batch:
                image.close()
            cap.release()
            if not succeeded and crop_buffer is not None:
                crop_buffer.cleanup()

        try:
            detected_scenes: list[tuple[int, int]] | None = None
            if scene_detector is not None:
                if last_scene_ts is not None:
                    scene_cuts.extend(
                        scene_detector.post_process(
                            FrameTimecode(float(last_scene_ts), scene_fps)
                        )
                    )
                if timestamps:
                    end_sec = max(
                        float(timestamps[-1]),
                        float(last_scene_ts) if last_scene_ts is not None else 0.0,
                    )
                    scene_list = get_scenes_from_cuts(
                        cut_list=scene_cuts,
                        start_pos=FrameTimecode(0.0, scene_fps),
                        end_pos=FrameTimecode(end_sec, scene_fps),
                    )
                    detected_scenes = scene_list_to_sample_ranges(scene_list, timestamps)
                else:
                    detected_scenes = []

            content_next_delta = [0.0] * len(content_prev_delta)
            if len(content_prev_delta) > 1:
                content_next_delta[:-1] = content_prev_delta[1:]
            metrics = build_compact_frame_metric_table(
                metric_rows,
                timestamps=timestamps,
                frame_indices=frame_indices,
                content_prev_delta=content_prev_delta,
                content_next_delta=content_next_delta,
                content_signature_stack=(
                    np.stack(content_signatures, axis=0)
                    if content_signatures
                    else np.empty((0, 0, 0), dtype=np.uint8)
                ),
            )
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
                "scene_detect_mode": "inline_pass1" if detected_scenes is not None else None,
                "scene_detect_stride": scene_stride,
                "interval_seconds": interval_seconds,
                "epsilon_seconds": PRESENTATION_TIME_EPSILON_SECONDS,
                "decoder_origin_seconds": decoder_timing.origin_seconds,
                "fallback_reason": fallback_reason,
                "decoder_diagnostic_error": decoder_diagnostic_error,
                "decoded_frame_count": frame_idx,
                "sample_count": len(timestamps),
                "second_pass": None,
            }
            if embed_images is None:
                assert crop_buffer is not None
                return DecodedVideoMetrics(
                    timestamps=timestamps,
                    frame_indices=frame_indices,
                    consumed_targets=consumed_targets,
                    next_targets=next_targets,
                    dhashes=dhashes,
                    pixel_digests=pixel_digests,
                    frame_sizes=frame_sizes,
                    source_sharpness=source_sharpness,
                    frame_metrics=metrics,
                    sampling_timing=sampling_timing,
                    detected_scenes=detected_scenes,
                    crop_buffer=crop_buffer,
                    decode_seconds=time.monotonic() - t_decode_start,
                )

            if not embeddings:
                clip_embeddings = np.empty((0, 0), dtype=np.float32)
            else:
                clip_embeddings = np.vstack(embeddings).astype(np.float32, copy=False)
            return StreamedFeatures(
                timestamps=timestamps,
                frame_indices=frame_indices,
                consumed_targets=consumed_targets,
                next_targets=next_targets,
                dhashes=dhashes,
                pixel_digests=pixel_digests,
                frame_sizes=frame_sizes,
                source_sharpness=source_sharpness,
                clip_embeddings=clip_embeddings,
                frame_metrics=metrics,
                sampling_timing=sampling_timing,
                detected_scenes=detected_scenes,
            )
        except BaseException:
            if crop_buffer is not None:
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


def decode_video_metrics(
    video_path: str | Path,
    interval_seconds: float,
    *,
    video_timing: VideoTimingMetadata | None = None,
    scene_detect_max_fps: float = 15.0,
    scene_threshold: float = 27.0,
    max_clip_crop_buffer_mb: float = DEFAULT_MAX_CLIP_CROP_BUFFER_MB,
    spill_dir: str | Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> DecodedVideoMetrics:
    """CPU-only Pass 1 decode: metrics, inline scene detection, and bounded 224x224 crops."""
    result = _decode_video_pass(
        video_path,
        interval_seconds,
        embed_images=None,
        video_timing=video_timing,
        scene_detect_max_fps=scene_detect_max_fps,
        scene_threshold=scene_threshold,
        max_clip_crop_buffer_mb=max_clip_crop_buffer_mb,
        spill_dir=spill_dir,
        cancel_check=cancel_check,
    )
    assert isinstance(result, DecodedVideoMetrics)
    return result


def embed_clip_crops(
    decoded: DecodedVideoMetrics,
    *,
    embed_images: Callable[[Sequence[Image.Image]], np.ndarray],
    batch_size: int = DEFAULT_CLIP_BATCH_SIZE,
    cleanup_buffer: bool = True,
) -> StreamedFeatures:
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
        clip_embeddings = np.empty((0, 0), dtype=np.float32)
    else:
        clip_embeddings = np.vstack(embeddings).astype(np.float32, copy=False)
    return StreamedFeatures(
        timestamps=decoded.timestamps,
        frame_indices=decoded.frame_indices,
        consumed_targets=decoded.consumed_targets,
        next_targets=decoded.next_targets,
        dhashes=decoded.dhashes,
        pixel_digests=decoded.pixel_digests,
        frame_sizes=decoded.frame_sizes,
        source_sharpness=decoded.source_sharpness,
        clip_embeddings=clip_embeddings,
        frame_metrics=decoded.frame_metrics,
        sampling_timing=decoded.sampling_timing,
        detected_scenes=decoded.detected_scenes,
    )


def stream_video_features(
    video_path: str | Path,
    interval_seconds: float,
    *,
    embed_images: Callable[[Sequence[Image.Image]], np.ndarray],
    video_timing: VideoTimingMetadata | None = None,
    scene_detect_max_fps: float = 15.0,
    scene_threshold: float = 27.0,
) -> StreamedFeatures:
    """Decode sampled frames once, retaining compact metadata only.

    ``embed_images`` is called with a byte-bounded batch.  It is intentionally
    passed in from the model wrapper so this module remains inexpensive to
    import in tests and clustering workers.
    """
    result = _decode_video_pass(
        video_path,
        interval_seconds,
        embed_images=embed_images,
        video_timing=video_timing,
        scene_detect_max_fps=scene_detect_max_fps,
        scene_threshold=scene_threshold,
    )
    assert isinstance(result, StreamedFeatures)
    return result


def _ppm_header(width: int, height: int) -> bytes:
    return f"P6\n{width} {height}\n255\n".encode("ascii")


def _cache_file_size(width: int, height: int) -> int:
    return len(_ppm_header(width, height)) + _frame_bytes(width, height)


def _linux_tmpfs_memory_available(path: Path) -> int | None:
    """Return available RAM when ``path`` is on Linux tmpfs, else ``None``."""
    mounts = Path("/proc/mounts")
    meminfo = Path("/proc/meminfo")
    if not mounts.exists() or not meminfo.exists():
        return None
    try:
        resolved = path.resolve()
        candidates: list[Path] = []
        for line in mounts.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 3 or fields[2] != "tmpfs":
                continue
            mountpoint = Path(fields[1].replace("\\040", " "))
            try:
                resolved.relative_to(mountpoint)
            except ValueError:
                continue
            candidates.append(mountpoint)
        if not candidates:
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
        self._sizes: dict[int, int] = {}

    def reserve(self, frame_sizes: Mapping[int, tuple[int, int]]) -> None:
        required = sum(_cache_file_size(width, height) for width, height in frame_sizes.values())
        if required > self.max_bytes:
            raise FrameCacheError(
                f"candidate cache requires {required / (1024 * 1024):.1f} MiB, "
                f"above max_frame_cache_mb={self.max_bytes // (1024 * 1024)}"
            )
        available = shutil.disk_usage(self.path).free
        if required > available:
            raise FrameCacheError(
                f"candidate cache requires {required / (1024 * 1024):.1f} MiB but only "
                f"{available / (1024 * 1024):.1f} MiB is available in {self.root}"
            )
        # A tmpfs cache is disk-shaped but RAM-backed.  Count its reservation
        # against currently available memory so selecting the OS temp directory
        # cannot silently reintroduce duration × source-resolution pressure.
        tmpfs_available = _linux_tmpfs_memory_available(self.path)
        if tmpfs_available is not None and required + _MIN_TMPFS_HEADROOM_BYTES > tmpfs_available:
            raise FrameCacheError(
                f"candidate cache needs {required / (1024 * 1024):.1f} MiB on tmpfs, leaving less than "
                f"{_MIN_TMPFS_HEADROOM_BYTES / (1024 * 1024):.0f} MiB of memory headroom; "
                "choose a disk-backed --frame-cache-dir or reduce the candidate cache limit"
            )
        try:
            for sample_idx, (width, height) in frame_sizes.items():
                path = self.path / f"{int(sample_idx):08d}.ppm"
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    size = _cache_file_size(width, height)
                    if hasattr(os, "posix_fallocate"):
                        try:
                            os.posix_fallocate(fd, 0, size)
                        except OSError as exc:
                            if exc.errno not in {errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL}:
                                raise
                            os.ftruncate(fd, size)
                    else:
                        # APFS does not expose posix_fallocate through Python.
                        # The preflight free-space admission and the checked write
                        # below provide the equivalent controlled-failure path.
                        os.ftruncate(fd, size)
                finally:
                    os.close(fd)
                self._paths[int(sample_idx)] = path
                self._sizes[int(sample_idx)] = size
        except Exception:
            self.cleanup()
            raise

    def write(self, sample_idx: int, image: Image.Image) -> str | None:
        index = int(sample_idx)
        path = self._paths.get(index)
        if path is None:
            return None
        rgb_image = image if image.mode == "RGB" else image.convert("RGB")
        try:
            payload = rgb_image.tobytes()
            actual_digest = _rgb_bytes_digest(payload)
            header = _ppm_header(*rgb_image.size)
            expected_size = self._sizes[index]
            if len(header) + len(payload) != expected_size:
                raise FrameCacheError(f"candidate {index} changed dimensions between decode passes")
            with path.open("r+b") as output:
                output.write(header)
                output.write(payload)
                output.flush()
            return actual_digest
        except OSError as exc:
            raise FrameCacheError(f"could not write cached candidate {index}: {exc}") from exc
        finally:
            if rgb_image is not image:
                rgb_image.close()

    def provider(self, expected_digests: Mapping[int, str]) -> CandidateImageProvider:
        missing = sorted(set(self._paths) - set(expected_digests))
        if missing:
            raise FrameCacheError(f"cache is missing expected digests for samples: {missing}")
        return CandidateImageProvider(self._paths, expected_digests)

    def cleanup(self) -> None:
        if self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)


def cache_candidate_frames(
    video_path: str | Path,
    interval_seconds: float,
    *,
    candidate_indices: Iterable[int],
    frame_indices: Sequence[int] | None = None,
    frame_sizes: Sequence[tuple[int, int]],
    pixel_digests: Sequence[str],
    cache: CandidateFrameCache,
) -> CandidateImageProvider:
    """Second streaming decode: store just the selected lossless candidate union."""
    wanted = {int(index) for index in candidate_indices}
    if not wanted:
        return CandidateImageProvider({}, {})
    if min(wanted) < 0 or max(wanted) >= len(frame_sizes):
        raise FrameCacheError("candidate index is outside the first-pass sample table")
    if frame_indices is not None and len(frame_indices) != len(frame_sizes):
        raise FrameCacheError("first-pass source frame index table is misaligned")
    if len(pixel_digests) != len(frame_sizes):
        raise FrameCacheError("first-pass pixel digest table is misaligned")
    sizes = {index: frame_sizes[index] for index in wanted}
    cached_digests: dict[int, str] = {}
    cache.reserve(sizes)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not reopen video for candidate cache: {video_path}")
    try:
        if frame_indices is not None:
            for sample_idx in sorted(wanted):
                source_idx = int(frame_indices[sample_idx])
                if source_idx < 0:
                    raise FrameCacheError("source frame index is negative")
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, source_idx):
                    raise FrameCacheError(
                        f"could not seek to source frame {source_idx}"
                    )
                ok, frame = cap.read()
                if not ok:
                    raise FrameCacheError(
                        f"video ended before source frame {source_idx} could be cached"
                    )
                height, width = frame.shape[:2]
                _frame_bytes(int(width), int(height))
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                try:
                    digest = cache.write(sample_idx, image)
                finally:
                    image.close()
                if digest is not None:
                    cached_digests[sample_idx] = digest
            return cache.provider(cached_digests)

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise RuntimeError("video reports an invalid frame rate")
        interval_frames = max(1, int(float(interval_seconds) * fps))
        frame_idx = 0
        sample_idx = 0
        remaining = set(wanted)
        while remaining:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % interval_frames == 0:
                if sample_idx in remaining:
                    height, width = frame.shape[:2]
                    _frame_bytes(int(width), int(height))
                    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    try:
                        digest = cache.write(sample_idx, image)
                    finally:
                        image.close()
                    if digest is not None:
                        cached_digests[sample_idx] = digest
                    remaining.remove(sample_idx)
                sample_idx += 1
            frame_idx += 1
        if remaining:
            raise FrameCacheError(f"video ended before candidate samples could be cached: {sorted(remaining)}")
        return cache.provider(cached_digests)
    except Exception:
        cache.cleanup()
        raise
    finally:
        cap.release()


def _cluster_worker(embeddings: np.ndarray, n_clusters: int, memory_limit_bytes: int, queue: Any) -> None:
    """Run sklearn in a disposable process so a native allocation cannot kill parent state."""
    try:
        try:
            import resource

            # RLIMIT_AS is defence in depth.  The analytic admission below is
            # the portable guard; some platforms do not enforce RSS limits.
            resource.setrlimit(resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes))
        except (ImportError, AttributeError, OSError, ValueError):
            pass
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
        args=(np.asarray(embeddings, dtype=np.float32), int(n_clusters), limit, queue),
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
