"""Durable Pass 1 sampling checkpoint persistence and validation."""

from __future__ import annotations

from collections.abc import Mapping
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
from keyframe.pipeline.contracts import FeatureOutput, SampleTable
from keyframe.pipeline.screens import Crop, Screen


SAMPLING_CHECKPOINT_SCHEMA_VERSION = 4
_FINGERPRINT_CHUNK_BYTES = 64 * 1024
_METADATA_MEMBER = "metadata.json"
_CLIP_EMBEDDINGS_MEMBER = "clip_embeddings.npy"
_CROPS_MEMBER = "crops.bin"
_MEMBERS = {_METADATA_MEMBER, _CLIP_EMBEDDINGS_MEMBER, _CROPS_MEMBER}

_VIDEO_MISMATCH_LABELS: tuple[tuple[str, str], ...] = (
    ("resolved_path", "video path changed"),
    ("size_bytes", "video file size changed"),
    ("mtime_ns", "video modification time changed"),
    ("content_fingerprint", "video content fingerprint changed"),
)
_SETTINGS_KEYS: tuple[str, ...] = (
    "sample_interval",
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
    """Return the normalized Pass 1 settings that determine the samples and screens."""
    return {
        "sample_interval": float(config.sample_interval),
        "video_timing": (
            config.video_timing.to_dict() if config.video_timing is not None else None
        ),
    }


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

        if set(zf.namelist()) != _MEMBERS:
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
    samples: SampleTable,
    features: FeatureOutput,
) -> Path:
    """Atomically write the Pass 1 samples and screens to a durable checkpoint."""
    video_info = video_identity(video_path)
    settings = pass1_settings_key(config)

    images: list[bytes] = []
    screens = []
    for screen in features.screens:
        crops = []
        for crop in screen.crops:
            images += [crop.before, crop.after]
            crops.append([*crop.area, *crop.origin, len(crop.before), len(crop.after), crop.states, crop.hidden_from])
        screens.append([
            screen.first, screen.last, screen.start, screen.end, screen.sample, screen.base, crops, screen.clear,
        ])
    metadata = {
        "schema_version": SAMPLING_CHECKPOINT_SCHEMA_VERSION,
        "video": video_info,
        "settings": settings,
        "sampling": {
            "timestamps": samples.timestamps,
            "frame_indices": samples.frame_indices,
            "frame_sizes": samples.frame_sizes,
            "checksums": samples.checksums,
            "origin_seconds": samples.origin_seconds,
        },
        "features": {
            "screens": screens,
            "brief": features.brief,
            "sampling_timing": features.sampling_timing,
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
            with zf.open(_CLIP_EMBEDDINGS_MEMBER, "w", force_zip64=True) as entry:
                np_format.write_array(entry, np.asarray(features.clip_embeddings), allow_pickle=False)
            with zf.open(_CROPS_MEMBER, "w", force_zip64=True) as entry:
                for image in images:
                    entry.write(image)

    return atomic_write_binary(target, _write_archive)


def load_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> tuple[SampleTable, FeatureOutput]:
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
        clip_embeddings = _read_npy_member(zf, _CLIP_EMBEDDINGS_MEMBER)
        try:
            data = zf.read(_CROPS_MEMBER)
        except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            raise SamplingCheckpointError(f"sampling checkpoint crops are unreadable: {exc}") from exc

    position = 0

    def take(size: int) -> bytes:
        nonlocal position
        position += size
        return data[position - size:position]

    try:
        samples = SampleTable(
            [float(value) for value in sampling_meta["timestamps"]],
            [int(value) for value in sampling_meta["frame_indices"]],
            [(int(width), int(height)) for width, height in sampling_meta["frame_sizes"]],
            [int(value) for value in sampling_meta["checksums"]],
            None if sampling_meta["origin_seconds"] is None else float(sampling_meta["origin_seconds"]),
        )
        screens = [
            Screen(
                int(first), int(last), float(start), float(end), int(sample),
                None if base is None else int(base),
                tuple(
                    Crop((left, top, right, bottom), take(before), take(after), (x, y),
                         tuple(states) if states else None, hidden_from)
                    for left, top, right, bottom, x, y, before, after, states, hidden_from in crops
                ),
                bool(clear),
            )
            for first, last, start, end, sample, base, crops, clear in features_meta["screens"]
        ]
        brief = [(int(first), int(last)) for first, last in features_meta["brief"]]
        sampling_timing = dict(features_meta["sampling_timing"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SamplingCheckpointError(f"invalid checkpoint payload: {exc}") from exc

    count = samples.sample_count
    if any(len(row) != count for row in (samples.frame_indices, samples.frame_sizes, samples.checksums)):
        raise SamplingCheckpointError("checkpoint sample list lengths do not match")
    if clip_embeddings.ndim != 2 or clip_embeddings.shape[0] != count:
        raise SamplingCheckpointError("clip_embeddings array shape does not match sample count")
    if position != len(data):
        raise SamplingCheckpointError("checkpoint crop data does not match its index")
    ranges = [*brief, *((screen.first, screen.last) for screen in screens)]
    if any(not 0 <= first <= last < count for first, last in ranges) or any(
        not screen.first <= screen.sample <= screen.last
        or (screen.base is not None and not 0 <= screen.base < index)
        for index, screen in enumerate(screens)
    ):
        raise SamplingCheckpointError("checkpoint screen is outside the sample table")
    return samples, FeatureOutput(screens, brief, clip_embeddings, sampling_timing)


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


def try_load_sampling_checkpoint(
    path: str | Path,
    *,
    video_path: str | Path,
    config: KeyframeExtractionConfig,
) -> tuple[SampleTable, FeatureOutput] | None:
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
