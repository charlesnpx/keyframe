"""Durable Pass 1 sampling checkpoint persistence and validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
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
_METRIC_FIELDS: tuple[str, ...] = tuple(FrameMetricTable.__dataclass_fields__)

_VIDEO_MISMATCH_LABELS: tuple[tuple[str, str], ...] = (
    ("resolved_path", "video path changed"),
    ("size_bytes", "video file size changed"),
    ("mtime_ns", "video modification time changed"),
    ("content_fingerprint", "video content fingerprint changed"),
)
_SETTINGS_KEYS: tuple[str, ...] = (
    "sample_interval",
    "scene_detect_max_fps",
    "scene_threshold",
    "video_timing",
)


class SamplingCheckpointError(ValueError):
    """A sampling checkpoint file is corrupt, unreadable, or schema-invalid."""


class SamplingCheckpointMismatch(ValueError):
    """A valid sampling checkpoint does not match the current video or Pass 1 settings."""


def resolve_sampling_checkpoint_path(
    output_dir: str | Path,
    *,
    report_output_dir: str | Path | None = None,
) -> Path:
    """Resolve the durable Pass 1 sampling checkpoint path.

    Staged CLI runs pass ``output_dir=<out>/keyframe-run-<id>/frames`` and
    ``report_output_dir=<out>/frames``. Storing the checkpoint in ``<out>``
    keeps it alongside ``transcript.raw.json``, avoids creating ``<out>/frames``
    before promotion, and survives staged frame failure and replacement.
    """
    if report_output_dir is not None:
        report = Path(report_output_dir)
        base = report.parent if report.name == "frames" else report
    else:
        base = Path(output_dir)
    return sampling_checkpoint_path(base)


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


def pass1_settings_key(config: KeyframeExtractionConfig) -> dict[str, Any]:
    """Return the normalized Pass 1 settings that determine SamplingOutput and FeatureOutput."""
    return {
        "sample_interval": float(config.sample_interval),
        "video_timing": (
            config.video_timing.to_dict() if config.video_timing is not None else None
        ),
        "scene_detect_max_fps": float(config.scene_detect_max_fps),
        "scene_threshold": float(config.scene_threshold),
    }


def _expected_archive_members(
    *,
    has_clip_embeddings: bool,
    has_frame_metrics: bool,
) -> set[str]:
    members = {_METADATA_MEMBER}
    if has_clip_embeddings:
        members.add(_CLIP_EMBEDDINGS_MEMBER)
    if has_frame_metrics:
        members.update(f"frame_metrics/{field_name}.npy" for field_name in _METRIC_FIELDS)
    return members


def _open_and_validate_header(
    checkpoint: Path,
    *,
    expected_video: Mapping[str, Any],
    expected_settings: Mapping[str, Any],
) -> tuple[zipfile.ZipFile, Mapping[str, Any], Mapping[str, Any]]:
    try:
        zf = zipfile.ZipFile(checkpoint, mode="r")
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise SamplingCheckpointError(f"could not open sampling checkpoint archive: {exc}") from exc

    try:
        try:
            metadata = json.loads(zf.read(_METADATA_MEMBER).decode("utf-8"))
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

        if not isinstance(metadata, Mapping):
            raise SamplingCheckpointError("checkpoint metadata must be a JSON object")
        version = metadata.get("schema_version")
        if version != SAMPLING_CHECKPOINT_SCHEMA_VERSION:
            raise SamplingCheckpointError(
                f"unsupported sampling checkpoint schema_version {version}"
            )

        saved_video = metadata.get("video")
        saved_settings = metadata.get("settings")
        sampling_meta = metadata.get("sampling")
        features_meta = metadata.get("features")
        if not (
            isinstance(saved_video, Mapping)
            and isinstance(saved_settings, Mapping)
            and isinstance(sampling_meta, Mapping)
            and isinstance(features_meta, Mapping)
        ):
            raise SamplingCheckpointError("checkpoint metadata sections must be JSON objects")

        for field_name, message in _VIDEO_MISMATCH_LABELS:
            if saved_video.get(field_name) != expected_video[field_name]:
                raise SamplingCheckpointMismatch(message)

        for field_name in _SETTINGS_KEYS:
            if saved_settings.get(field_name) != expected_settings[field_name]:
                raise SamplingCheckpointMismatch(f"{field_name} changed")

        has_clip_embeddings = features_meta.get("has_clip_embeddings")
        has_frame_metrics = features_meta.get("has_frame_metrics")
        if type(has_clip_embeddings) is not bool or type(has_frame_metrics) is not bool:
            raise SamplingCheckpointError("checkpoint feature flags must be booleans")

        expected_members = _expected_archive_members(
            has_clip_embeddings=has_clip_embeddings,
            has_frame_metrics=has_frame_metrics,
        )
        if set(zf.namelist()) != expected_members:
            raise SamplingCheckpointError(
                "sampling checkpoint archive members do not match metadata"
            )
    except BaseException:
        zf.close()
        raise

    return zf, sampling_meta, features_meta


def _read_npy_member(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    try:
        with zf.open(name, "r") as entry:
            return np_format.read_array(entry, allow_pickle=False)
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

    clip_array = (
        None if features.clip_embeddings is None else np.asarray(features.clip_embeddings)
    )
    metric_arrays = (
        None
        if features.frame_metrics is None
        else {
            field_name: np.asarray(getattr(features.frame_metrics, field_name))
            for field_name in _METRIC_FIELDS
        }
    )

    metadata = {
        "schema_version": SAMPLING_CHECKPOINT_SCHEMA_VERSION,
        "video": video_info,
        "settings": settings,
        "sampling": {
            "timestamps": [float(ts) for ts in sampling.samples.timestamps],
            "frame_indices": [int(idx) for idx in sampling.samples.frame_indices],
        },
        "features": {
            "dhashes": [int(h) for h in features.dhashes],
            "source_sharpness": [float(val) for val in features.source_sharpness],
            "pixel_digests": [str(digest) for digest in features.pixel_digests],
            "frame_sizes": [[int(w), int(h)] for w, h in features.frame_sizes],
            "sampling_timing": dict(features.sampling_timing),
            "detected_scenes": (
                None
                if features.detected_scenes is None
                else [[int(s), int(e)] for s, e in features.detected_scenes]
            ),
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
                for field_name in _METRIC_FIELDS:
                    with zf.open(
                        f"frame_metrics/{field_name}.npy", "w", force_zip64=True
                    ) as entry:
                        np_format.write_array(entry, metric_arrays[field_name], allow_pickle=False)

    return atomic_write_binary(target, _write_archive)


def load_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> tuple[SamplingOutput, FeatureOutput]:
    """Load and validate a Pass 1 sampling checkpoint."""
    checkpoint = Path(path)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if checkpoint.is_dir():
        raise SamplingCheckpointError(f"sampling checkpoint path is a directory: {checkpoint}")

    expected_video = video_identity(video_path)
    expected_settings = pass1_settings_key(config)

    zf, sampling_meta, features_meta = _open_and_validate_header(
        checkpoint,
        expected_video=expected_video,
        expected_settings=expected_settings,
    )
    with zf:
        try:
            timestamps = [float(ts) for ts in sampling_meta["timestamps"]]
            frame_indices = [int(idx) for idx in sampling_meta["frame_indices"]]
            dhashes = [int(h) for h in features_meta["dhashes"]]
            source_sharpness = [float(val) for val in features_meta["source_sharpness"]]
            pixel_digests = [str(digest) for digest in features_meta["pixel_digests"]]
            frame_sizes = [(int(w), int(h)) for w, h in features_meta["frame_sizes"]]
            sampling_timing = dict(features_meta["sampling_timing"])
            raw_scenes = features_meta["detected_scenes"]
            detected_scenes = (
                None if raw_scenes is None else [(int(s), int(e)) for s, e in raw_scenes]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SamplingCheckpointError(f"invalid checkpoint payload: {exc}") from exc

        sample_count = len(timestamps)
        if len(frame_indices) != sample_count or len(dhashes) != sample_count:
            raise SamplingCheckpointError("checkpoint sample list lengths do not match")
        if (
            len(source_sharpness) not in (0, sample_count)
            or len(pixel_digests) not in (0, sample_count)
            or len(frame_sizes) not in (0, sample_count)
        ):
            raise SamplingCheckpointError("checkpoint optional list lengths do not match")

        clip_embeddings: np.ndarray | None = None
        if features_meta["has_clip_embeddings"]:
            clip_embeddings = _read_npy_member(zf, _CLIP_EMBEDDINGS_MEMBER)
            if clip_embeddings.ndim != 2 or clip_embeddings.shape[0] != sample_count:
                raise SamplingCheckpointError(
                    "clip_embeddings array shape does not match sample count"
                )

        frame_metrics: FrameMetricTable | None = None
        if features_meta["has_frame_metrics"]:
            loaded_metrics: dict[str, np.ndarray] = {}
            for field_name in _METRIC_FIELDS:
                arr = _read_npy_member(zf, f"frame_metrics/{field_name}.npy")
                if not (
                    (arr.ndim == 1 and arr.shape == (sample_count,))
                    or (arr.ndim == 3 and arr.shape[0] in (0, sample_count))
                ):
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
        zf, _sampling_meta, _features_meta = _open_and_validate_header(
            checkpoint,
            expected_video=video_identity(video_path),
            expected_settings=pass1_settings_key(config),
        )
        with zf:
            pass
        return True
    except (OSError, TypeError, ValueError):
        return False


def sampling_checkpoint_matches(
    out_dir: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig | Callable[[], KeyframeExtractionConfig],
) -> bool:
    checkpoint_file = sampling_checkpoint_path(out_dir)
    if not checkpoint_file.is_file():
        return False
    resolved_config = config() if callable(config) else config
    return has_matching_sampling_checkpoint(
        checkpoint_file,
        video_path=video_path,
        config=resolved_config,
    )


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
