"""Durable Pass 1 sampling checkpoint persistence and strict validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import stat
import sys
from typing import Any
import zipfile
import zlib

import numpy as np
from numpy.lib import format as np_format

from keyframe.artifacts import atomic_write_binary, sampling_checkpoint_path
from keyframe.pipeline.config import KeyframeExtractionConfig
from keyframe.pipeline.contracts import (
    FeatureOutput,
    FrameStore,
    SampleTable,
    SamplingOutput,
)
from keyframe.visual import FrameMetricTable


SAMPLING_CHECKPOINT_SCHEMA_VERSION = 1
_FINGERPRINT_CHUNK_BYTES = 64 * 1024
_METADATA_MEMBER = "metadata.json"
_CLIP_EMBEDDINGS_MEMBER = "clip_embeddings.npy"

_TOP_LEVEL_KEYS = frozenset({"schema_version", "video", "settings", "sampling", "features"})
_VIDEO_KEYS = frozenset({"resolved_path", "size_bytes", "mtime_ns", "content_fingerprint"})
_SETTINGS_KEYS = frozenset(
    {"sample_interval", "video_timing", "scene_detect_max_fps", "scene_threshold"}
)
_SAMPLING_KEYS = frozenset({"timestamps", "frame_indices"})
_FEATURES_KEYS = frozenset(
    {
        "dhashes",
        "source_sharpness",
        "pixel_digests",
        "frame_sizes",
        "sampling_timing",
        "detected_scenes",
        "has_clip_embeddings",
        "has_frame_metrics",
    }
)

_METRIC_1D_FIELDS: tuple[str, ...] = (
    "sample_idx",
    "frame_idx",
    "timestamp",
    "textline_score",
    "edge_score",
    "entropy",
    "dark_ratio",
    "bright_ratio",
    "normalized_textline_score",
    "normalized_edge_score",
    "normalized_entropy",
    "blank_penalty",
    "proxy_content_score",
    "content_prev_delta",
    "content_next_delta",
    "content_area_delta_score",
    "visual_stddev",
    "visual_edge_score",
    "visual_dark_ratio",
    "visual_bright_ratio",
    "visual_entropy",
    "visual_unique_buckets",
    "sharpness",
)
_METRIC_3D_FIELDS: tuple[str, ...] = (
    "full_gray_stack",
    "content_gray_stack",
    "content_signature_stack",
)
_ALL_METRIC_FIELDS: tuple[str, ...] = _METRIC_1D_FIELDS + _METRIC_3D_FIELDS


class SamplingCheckpointError(ValueError):
    """A sampling checkpoint file is corrupt, unreadable, or schema-invalid."""


class SamplingCheckpointMismatch(ValueError):
    """A valid sampling checkpoint does not match the current video or Pass 1 settings."""


def resolve_sampling_checkpoint_dir(
    output_dir: str | Path,
    *,
    report_output_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> Path:
    """Resolve the durable output directory for the Pass 1 sampling checkpoint.

    Staged CLI runs pass ``output_dir=<out>/keyframe-run-<id>/frames`` and
    ``report_output_dir=<out>/frames``. Storing the checkpoint in ``<out>``
    keeps it alongside ``transcript.raw.json``, avoids creating ``<out>/frames``
    before promotion, and survives staged frame failure and replacement.
    """
    if checkpoint_dir is not None:
        return Path(checkpoint_dir)
    if report_output_dir is not None:
        report = Path(report_output_dir)
        return report.parent if report.name == "frames" else report
    return Path(output_dir)


def resolve_sampling_checkpoint_path(
    output_dir: str | Path,
    *,
    report_output_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> Path:
    return sampling_checkpoint_path(
        resolve_sampling_checkpoint_dir(
            output_dir,
            report_output_dir=report_output_dir,
            checkpoint_dir=checkpoint_dir,
        )
    )


def _video_content_fingerprint(path: Path, size_bytes: int) -> str:
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(str(size_bytes).encode("ascii"))
    hasher.update(b":")
    with path.open("rb") as handle:
        if size_bytes <= _FINGERPRINT_CHUNK_BYTES * 3:
            hasher.update(handle.read())
        else:
            hasher.update(handle.read(_FINGERPRINT_CHUNK_BYTES))
            mid_offset = max(0, (size_bytes - _FINGERPRINT_CHUNK_BYTES) // 2)
            handle.seek(mid_offset)
            hasher.update(handle.read(_FINGERPRINT_CHUNK_BYTES))
            handle.seek(max(0, size_bytes - _FINGERPRINT_CHUNK_BYTES))
            hasher.update(handle.read(_FINGERPRINT_CHUNK_BYTES))
    return hasher.hexdigest()


def video_identity(video_path: str | Path) -> dict[str, Any]:
    """Compute a strict identity record for a regular video file."""
    resolved = Path(video_path).resolve(strict=True)
    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(f"video path is not a regular file: {resolved}")
    size_bytes = int(st.st_size)
    return {
        "resolved_path": str(resolved),
        "size_bytes": size_bytes,
        "mtime_ns": int(st.st_mtime_ns),
        "content_fingerprint": _video_content_fingerprint(resolved, size_bytes),
    }


def _normalize_video_timing(video_timing: Any) -> dict[str, Any] | None:
    if video_timing is None:
        return None
    if hasattr(video_timing, "to_dict") and callable(video_timing.to_dict):
        raw = video_timing.to_dict()
        if not isinstance(raw, Mapping):
            raise TypeError("video_timing.to_dict() must return a mapping")
        return {str(key): value for key, value in raw.items()}
    if isinstance(video_timing, Mapping):
        return {str(key): value for key, value in video_timing.items()}
    if is_dataclass(video_timing) and not isinstance(video_timing, type):
        return {str(key): value for key, value in asdict(video_timing).items()}
    raise TypeError(f"unsupported video_timing type: {type(video_timing).__name__}")


def pass1_settings_key(config: KeyframeExtractionConfig) -> dict[str, Any]:
    """Return the normalized Pass 1 settings that determine SamplingOutput and FeatureOutput."""
    return {
        "sample_interval": float(config.sample_interval),
        "video_timing": _normalize_video_timing(config.video_timing),
        "scene_detect_max_fps": float(config.scene_detect_max_fps),
        "scene_threshold": float(config.scene_threshold),
    }


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SamplingCheckpointError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise SamplingCheckpointError(f"non-finite JSON number: {value}")


def _require_mapping_keys(
    value: Any,
    expected_keys: frozenset[str],
    *,
    label: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SamplingCheckpointError(f"{label} must be a JSON object")
    actual = set(value)
    if actual != expected_keys:
        raise SamplingCheckpointError(
            f"{label} keys mismatch: expected {sorted(expected_keys)}, got {sorted(actual)}"
        )
    return value


def _require_true_int(value: Any, *, label: str, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise SamplingCheckpointError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise SamplingCheckpointError(f"{label} must be >= {minimum}")
    return value


def _require_finite_float(
    value: Any,
    *,
    label: str,
    positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SamplingCheckpointError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise SamplingCheckpointError(f"{label} must be finite")
    if positive and result <= 0:
        raise SamplingCheckpointError(f"{label} must be positive")
    return result


def _require_bool(value: Any, *, label: str) -> bool:
    if type(value) is not bool:
        raise SamplingCheckpointError(f"{label} must be a boolean")
    return value


def _require_list(value: Any, *, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise SamplingCheckpointError(f"{label} must be a JSON array")
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _validate_and_match_header(
    metadata: Any,
    *,
    expected_video: Mapping[str, Any],
    expected_settings: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    root = _require_mapping_keys(metadata, _TOP_LEVEL_KEYS, label="checkpoint metadata")
    version = _require_true_int(root["schema_version"], label="schema_version")
    if version != SAMPLING_CHECKPOINT_SCHEMA_VERSION:
        raise SamplingCheckpointError(
            f"unsupported sampling checkpoint schema_version {version}"
        )

    saved_video = _require_mapping_keys(root["video"], _VIDEO_KEYS, label="video")
    if not isinstance(saved_video["resolved_path"], str):
        raise SamplingCheckpointError("video.resolved_path must be a string")
    _require_true_int(saved_video["size_bytes"], label="video.size_bytes", minimum=0)
    _require_true_int(saved_video["mtime_ns"], label="video.mtime_ns")
    if not isinstance(saved_video["content_fingerprint"], str) or not saved_video["content_fingerprint"]:
        raise SamplingCheckpointError("video.content_fingerprint must be a non-empty string")

    saved_settings = _require_mapping_keys(root["settings"], _SETTINGS_KEYS, label="settings")
    saved_interval = _require_finite_float(
        saved_settings["sample_interval"],
        label="settings.sample_interval",
        positive=True,
    )
    saved_scene_fps = _require_finite_float(
        saved_settings["scene_detect_max_fps"],
        label="settings.scene_detect_max_fps",
        positive=True,
    )
    saved_scene_threshold = _require_finite_float(
        saved_settings["scene_threshold"],
        label="settings.scene_threshold",
        positive=True,
    )
    saved_video_timing = saved_settings["video_timing"]
    if saved_video_timing is not None and not isinstance(saved_video_timing, Mapping):
        raise SamplingCheckpointError("settings.video_timing must be an object or null")

    if saved_video["resolved_path"] != expected_video["resolved_path"]:
        raise SamplingCheckpointMismatch("video path changed")
    if saved_video["size_bytes"] != expected_video["size_bytes"]:
        raise SamplingCheckpointMismatch("video file size changed")
    if saved_video["mtime_ns"] != expected_video["mtime_ns"]:
        raise SamplingCheckpointMismatch("video modification time changed")
    if saved_video["content_fingerprint"] != expected_video["content_fingerprint"]:
        raise SamplingCheckpointMismatch("video content fingerprint changed")

    if saved_interval != expected_settings["sample_interval"]:
        raise SamplingCheckpointMismatch("sample_interval changed")
    if saved_scene_fps != expected_settings["scene_detect_max_fps"]:
        raise SamplingCheckpointMismatch("scene_detect_max_fps changed")
    if saved_scene_threshold != expected_settings["scene_threshold"]:
        raise SamplingCheckpointMismatch("scene_threshold changed")
    if _canonical_json(saved_video_timing) != _canonical_json(expected_settings["video_timing"]):
        raise SamplingCheckpointMismatch("video_timing changed")

    sampling_meta = _require_mapping_keys(root["sampling"], _SAMPLING_KEYS, label="sampling")
    features_meta = _require_mapping_keys(root["features"], _FEATURES_KEYS, label="features")
    return sampling_meta, features_meta


def _expected_archive_members(
    *,
    has_clip_embeddings: bool,
    has_frame_metrics: bool,
) -> set[str]:
    members = {_METADATA_MEMBER}
    if has_clip_embeddings:
        members.add(_CLIP_EMBEDDINGS_MEMBER)
    if has_frame_metrics:
        members.update(f"frame_metrics/{field_name}.npy" for field_name in _ALL_METRIC_FIELDS)
    return members


def _read_metadata_json(zf: zipfile.ZipFile) -> Any:
    names = zf.namelist()
    if len(names) != len(set(names)):
        raise SamplingCheckpointError("sampling checkpoint archive contains duplicate members")
    if _METADATA_MEMBER not in names:
        raise SamplingCheckpointError("sampling checkpoint archive is missing metadata.json")
    try:
        raw_bytes = zf.read(_METADATA_MEMBER)
        text = raw_bytes.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except SamplingCheckpointError:
        raise
    except (
        KeyError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        zipfile.BadZipFile,
        zlib.error,
        OSError,
        EOFError,
    ) as exc:
        raise SamplingCheckpointError(f"invalid checkpoint metadata.json: {exc}") from exc


def _read_npy_member(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    try:
        with zf.open(name, "r") as entry:
            array = np_format.read_array(entry, allow_pickle=False)
            if entry.read(1):
                raise SamplingCheckpointError(
                    f"sampling checkpoint array {name!r} has trailing bytes"
                )
    except SamplingCheckpointError:
        raise
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        EOFError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise SamplingCheckpointError(
            f"sampling checkpoint array {name!r} is corrupt or unreadable: {exc}"
        ) from exc
    if not isinstance(array, np.ndarray) or array.dtype == object:
        raise SamplingCheckpointError(
            f"sampling checkpoint array {name!r} has invalid dtype"
        )
    return array


def _validate_array_for_write(value: Any, *, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        raise SamplingCheckpointError(f"{label} cannot use object dtype")
    return array


def write_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
    sampling: SamplingOutput,
    features: FeatureOutput,
) -> Path:
    """Atomically write Pass 1 SamplingOutput and FeatureOutput to a durable checkpoint."""
    video_info = video_identity(video_path)
    settings = pass1_settings_key(config)

    timestamps = [
        _require_finite_float(ts, label="sampling.timestamps")
        for ts in sampling.samples.timestamps
    ]
    frame_indices = [
        _require_true_int(int(idx), label="sampling.frame_indices", minimum=0)
        for idx in sampling.samples.frame_indices
    ]
    sample_count = len(timestamps)
    if len(frame_indices) != sample_count:
        raise SamplingCheckpointError(
            "sampling.frame_indices length does not match sampling.timestamps"
        )

    dhashes = [
        _require_true_int(int(h), label="features.dhashes", minimum=0)
        for h in features.dhashes
    ]
    if len(dhashes) != sample_count:
        raise SamplingCheckpointError("features.dhashes length does not match sample count")

    source_sharpness = [
        _require_finite_float(val, label="features.source_sharpness")
        for val in features.source_sharpness
    ]
    if len(source_sharpness) not in (0, sample_count):
        raise SamplingCheckpointError(
            "features.source_sharpness length must be 0 or match sample count"
        )

    pixel_digests = [str(digest) for digest in features.pixel_digests]
    if len(pixel_digests) not in (0, sample_count):
        raise SamplingCheckpointError(
            "features.pixel_digests length must be 0 or match sample count"
        )

    frame_sizes: list[list[int]] = []
    for size in features.frame_sizes:
        if len(size) != 2:
            raise SamplingCheckpointError("features.frame_sizes entries must be 2-tuples")
        w = _require_true_int(int(size[0]), label="features.frame_sizes width", minimum=1)
        h = _require_true_int(int(size[1]), label="features.frame_sizes height", minimum=1)
        frame_sizes.append([w, h])
    if len(frame_sizes) not in (0, sample_count):
        raise SamplingCheckpointError(
            "features.frame_sizes length must be 0 or match sample count"
        )

    if not isinstance(features.sampling_timing, Mapping):
        raise SamplingCheckpointError("features.sampling_timing must be a mapping")
    sampling_timing = dict(features.sampling_timing)

    detected_scenes: list[list[int]] | None
    if features.detected_scenes is None:
        detected_scenes = None
    else:
        detected_scenes = []
        for scene in features.detected_scenes:
            if len(scene) != 2:
                raise SamplingCheckpointError("features.detected_scenes entries must be 2-tuples")
            start_idx = _require_true_int(
                int(scene[0]),
                label="features.detected_scenes start",
                minimum=0,
            )
            end_idx = _require_true_int(
                int(scene[1]),
                label="features.detected_scenes end",
                minimum=start_idx,
            )
            if sample_count == 0 or end_idx >= sample_count:
                raise SamplingCheckpointError("features.detected_scenes index out of range")
            detected_scenes.append([start_idx, end_idx])

    clip_array: np.ndarray | None = None
    if features.clip_embeddings is not None:
        clip_array = _validate_array_for_write(
            features.clip_embeddings,
            label="features.clip_embeddings",
        )
        if clip_array.ndim != 2 or clip_array.shape[0] != sample_count:
            raise SamplingCheckpointError(
                "features.clip_embeddings must be 2D with row count matching sample count"
            )

    metric_arrays: dict[str, np.ndarray] | None = None
    if features.frame_metrics is not None:
        metric_arrays = {}
        for field_name in _METRIC_1D_FIELDS:
            arr = _validate_array_for_write(
                getattr(features.frame_metrics, field_name),
                label=f"frame_metrics.{field_name}",
            )
            if arr.ndim != 1 or arr.shape != (sample_count,):
                raise SamplingCheckpointError(
                    f"frame_metrics.{field_name} must have shape ({sample_count},)"
                )
            metric_arrays[field_name] = arr
        for field_name in _METRIC_3D_FIELDS:
            arr = _validate_array_for_write(
                getattr(features.frame_metrics, field_name),
                label=f"frame_metrics.{field_name}",
            )
            if arr.ndim != 3 or arr.shape[0] not in (0, sample_count):
                raise SamplingCheckpointError(
                    f"frame_metrics.{field_name} must be 3D with leading dim 0 or {sample_count}"
                )
            metric_arrays[field_name] = arr

    metadata = {
        "schema_version": SAMPLING_CHECKPOINT_SCHEMA_VERSION,
        "video": video_info,
        "settings": settings,
        "sampling": {
            "timestamps": timestamps,
            "frame_indices": frame_indices,
        },
        "features": {
            "dhashes": dhashes,
            "source_sharpness": source_sharpness,
            "pixel_digests": pixel_digests,
            "frame_sizes": frame_sizes,
            "sampling_timing": sampling_timing,
            "detected_scenes": detected_scenes,
            "has_clip_embeddings": clip_array is not None,
            "has_frame_metrics": metric_arrays is not None,
        },
    }
    metadata_bytes = json.dumps(
        metadata,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    def _write_archive(handle: Any) -> None:
        with zipfile.ZipFile(handle, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(_METADATA_MEMBER, metadata_bytes)
            if clip_array is not None:
                with zf.open(_CLIP_EMBEDDINGS_MEMBER, "w", force_zip64=True) as entry:
                    np_format.write_array(entry, clip_array, allow_pickle=False)
            if metric_arrays is not None:
                for field_name in _ALL_METRIC_FIELDS:
                    member_name = f"frame_metrics/{field_name}.npy"
                    with zf.open(member_name, "w", force_zip64=True) as entry:
                        np_format.write_array(entry, metric_arrays[field_name], allow_pickle=False)

    return atomic_write_binary(target, _write_archive)


def load_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> tuple[SamplingOutput, FeatureOutput]:
    """Load and strictly validate a Pass 1 sampling checkpoint."""
    checkpoint = Path(path)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if checkpoint.is_dir():
        raise SamplingCheckpointError(f"sampling checkpoint path is a directory: {checkpoint}")

    expected_video = video_identity(video_path)
    expected_settings = pass1_settings_key(config)

    try:
        zf = zipfile.ZipFile(checkpoint, mode="r")
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise SamplingCheckpointError(f"could not open sampling checkpoint archive: {exc}") from exc

    with zf:
        metadata = _read_metadata_json(zf)
        sampling_meta, features_meta = _validate_and_match_header(
            metadata,
            expected_video=expected_video,
            expected_settings=expected_settings,
        )

        has_clip_embeddings = _require_bool(
            features_meta["has_clip_embeddings"],
            label="features.has_clip_embeddings",
        )
        has_frame_metrics = _require_bool(
            features_meta["has_frame_metrics"],
            label="features.has_frame_metrics",
        )

        expected_members = _expected_archive_members(
            has_clip_embeddings=has_clip_embeddings,
            has_frame_metrics=has_frame_metrics,
        )
        actual_members = set(zf.namelist())
        if actual_members != expected_members:
            raise SamplingCheckpointError(
                "sampling checkpoint archive members do not match metadata"
            )

        raw_timestamps = _require_list(sampling_meta["timestamps"], label="sampling.timestamps")
        raw_frame_indices = _require_list(
            sampling_meta["frame_indices"],
            label="sampling.frame_indices",
        )
        timestamps = [
            _require_finite_float(ts, label="sampling.timestamps")
            for ts in raw_timestamps
        ]
        frame_indices = [
            _require_true_int(idx, label="sampling.frame_indices", minimum=0)
            for idx in raw_frame_indices
        ]
        sample_count = len(timestamps)
        if len(frame_indices) != sample_count:
            raise SamplingCheckpointError(
                "sampling.frame_indices length does not match sampling.timestamps"
            )

        raw_dhashes = _require_list(features_meta["dhashes"], label="features.dhashes")
        dhashes = [
            _require_true_int(h, label="features.dhashes", minimum=0)
            for h in raw_dhashes
        ]
        if len(dhashes) != sample_count:
            raise SamplingCheckpointError(
                "features.dhashes length does not match sample count"
            )

        raw_sharpness = _require_list(
            features_meta["source_sharpness"],
            label="features.source_sharpness",
        )
        source_sharpness = [
            _require_finite_float(val, label="features.source_sharpness")
            for val in raw_sharpness
        ]
        if len(source_sharpness) not in (0, sample_count):
            raise SamplingCheckpointError(
                "features.source_sharpness length must be 0 or match sample count"
            )

        raw_digests = _require_list(
            features_meta["pixel_digests"],
            label="features.pixel_digests",
        )
        if not all(isinstance(item, str) for item in raw_digests):
            raise SamplingCheckpointError("features.pixel_digests entries must be strings")
        pixel_digests = list(raw_digests)
        if len(pixel_digests) not in (0, sample_count):
            raise SamplingCheckpointError(
                "features.pixel_digests length must be 0 or match sample count"
            )

        raw_sizes = _require_list(features_meta["frame_sizes"], label="features.frame_sizes")
        frame_sizes: list[tuple[int, int]] = []
        for entry in raw_sizes:
            if not isinstance(entry, list) or len(entry) != 2:
                raise SamplingCheckpointError(
                    "features.frame_sizes entries must be [width, height] pairs"
                )
            w = _require_true_int(entry[0], label="features.frame_sizes width", minimum=1)
            h = _require_true_int(entry[1], label="features.frame_sizes height", minimum=1)
            frame_sizes.append((w, h))
        if len(frame_sizes) not in (0, sample_count):
            raise SamplingCheckpointError(
                "features.frame_sizes length must be 0 or match sample count"
            )

        raw_timing = features_meta["sampling_timing"]
        if not isinstance(raw_timing, Mapping):
            raise SamplingCheckpointError("features.sampling_timing must be a JSON object")
        sampling_timing = dict(raw_timing)

        raw_scenes = features_meta["detected_scenes"]
        detected_scenes: list[tuple[int, int]] | None
        if raw_scenes is None:
            detected_scenes = None
        else:
            scene_list = _require_list(raw_scenes, label="features.detected_scenes")
            detected_scenes = []
            for entry in scene_list:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise SamplingCheckpointError(
                        "features.detected_scenes entries must be [start, end] pairs"
                    )
                start_idx = _require_true_int(
                    entry[0],
                    label="features.detected_scenes start",
                    minimum=0,
                )
                end_idx = _require_true_int(
                    entry[1],
                    label="features.detected_scenes end",
                    minimum=start_idx,
                )
                if sample_count == 0 or end_idx >= sample_count:
                    raise SamplingCheckpointError(
                        "features.detected_scenes index out of range"
                    )
                detected_scenes.append((start_idx, end_idx))

        clip_embeddings: np.ndarray | None = None
        if has_clip_embeddings:
            clip_embeddings = _read_npy_member(zf, _CLIP_EMBEDDINGS_MEMBER)
            if clip_embeddings.ndim != 2 or clip_embeddings.shape[0] != sample_count:
                raise SamplingCheckpointError(
                    "clip_embeddings array shape does not match sample count"
                )

        frame_metrics: FrameMetricTable | None = None
        if has_frame_metrics:
            loaded_metrics: dict[str, np.ndarray] = {}
            for field_name in _METRIC_1D_FIELDS:
                arr = _read_npy_member(zf, f"frame_metrics/{field_name}.npy")
                if arr.ndim != 1 or arr.shape != (sample_count,):
                    raise SamplingCheckpointError(
                        f"frame_metrics.{field_name} shape {arr.shape} does not match ({sample_count},)"
                    )
                loaded_metrics[field_name] = arr
            for field_name in _METRIC_3D_FIELDS:
                arr = _read_npy_member(zf, f"frame_metrics/{field_name}.npy")
                if arr.ndim != 3 or arr.shape[0] not in (0, sample_count):
                    raise SamplingCheckpointError(
                        f"frame_metrics.{field_name} has invalid shape {arr.shape}"
                    )
                loaded_metrics[field_name] = arr
            frame_metrics = FrameMetricTable(**loaded_metrics)

    sampling = SamplingOutput(
        frame_store=FrameStore(frames=[]),
        samples=SampleTable(
            timestamps=timestamps,
            frame_indices=frame_indices,
        ),
    )
    features = FeatureOutput(
        dhashes=dhashes,
        clip_embeddings=clip_embeddings,
        frame_metrics=frame_metrics,
        source_sharpness=source_sharpness,
        pixel_digests=pixel_digests,
        frame_sizes=frame_sizes,
        sampling_timing=sampling_timing,
        detected_scenes=detected_scenes,
    )
    return sampling, features


def has_matching_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> bool:
    """Fast header-only check for whether a valid checkpoint matches video and settings."""
    checkpoint = Path(path)
    if not checkpoint.is_file():
        return False
    try:
        expected_video = video_identity(video_path)
        expected_settings = pass1_settings_key(config)
        with zipfile.ZipFile(checkpoint, mode="r") as zf:
            metadata = _read_metadata_json(zf)
            _sampling_meta, features_meta = _validate_and_match_header(
                metadata,
                expected_video=expected_video,
                expected_settings=expected_settings,
            )
            has_clip_embeddings = _require_bool(
                features_meta["has_clip_embeddings"],
                label="features.has_clip_embeddings",
            )
            has_frame_metrics = _require_bool(
                features_meta["has_frame_metrics"],
                label="features.has_frame_metrics",
            )
            expected_members = _expected_archive_members(
                has_clip_embeddings=has_clip_embeddings,
                has_frame_metrics=has_frame_metrics,
            )
            return set(zf.namelist()) == expected_members
    except (
        OSError,
        zipfile.BadZipFile,
        SamplingCheckpointError,
        SamplingCheckpointMismatch,
        TypeError,
        ValueError,
    ):
        return False


def try_load_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> tuple[SamplingOutput, FeatureOutput] | None:
    """Attempt to load a matching checkpoint, warning on corruption and returning None on miss."""
    checkpoint = Path(path)
    try:
        return load_sampling_checkpoint(
            checkpoint,
            video_path=video_path,
            config=config,
        )
    except FileNotFoundError:
        return None
    except SamplingCheckpointMismatch as exc:
        print(
            f"  Ignoring sampling checkpoint {checkpoint} ({exc}); re-running Pass 1.",
            flush=True,
        )
        return None
    except (SamplingCheckpointError, OSError, zipfile.BadZipFile) as exc:
        print(
            f"Warning: ignoring corrupt or unreadable sampling checkpoint {checkpoint}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None
