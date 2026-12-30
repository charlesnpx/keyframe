#!/usr/bin/env python3
"""
extract_transcript.py

Extracts a timestamped transcript from a video file using OpenAI's Whisper model
(runs locally, no API key needed).

Usage:
    python extract_transcript.py input.mp4 [--model medium] [--output transcript.txt] [--format txt]

Dependencies:
    pip install whisperx openai-whisper

Whisper will download the model on first run (~1.4GB for 'medium').
Models in order of speed -> accuracy:
    tiny, base, small, medium, large
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import io
import itertools
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import unicodedata
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType, MethodType
from typing import Any, Callable

from keyframe.artifacts import atomic_write_json, atomic_write_text, reject_path_aliases


PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"
DIARIZATION_SAMPLE_RATE = 16000
SINGLE_SPEAKER_MIN_SIMILARITY = 0.25
_SINGLE_SPEAKER_MIN_ACTIVE_SECONDS = 0.5
_SINGLE_SPEAKER_MAX_EXTRA_CHUNKS = 3
TRANSCRIPTION_BACKENDS = ("auto", "mlx", "faster-whisper", "whisper")
DIARIZATION_DEVICES = ("auto", "cpu", "mps", "cuda")
FASTER_WHISPER_BATCH_SIZES = (16, 8, 4)
FASTER_WHISPER_BATCH_CHUNK_LENGTH_S = 15
FASTER_WHISPER_BATCH_MAX_SILENCE_GAP_S = 1.0
FASTER_WHISPER_BATCH_MIN_SILENCE_MS = 300
MLX_MINIMUM_MACOS_MAJOR = 14
MLX_MINIMUM_DARWIN_MAJOR = 23
DIARIZATION_SOURCE_IGNORED_FIELDS = frozenset({"label", "segment"})
SPEAKER_DETECTION_SETUP_WARNING = """Warning: no HF_TOKEN found; falling back to transcript without speaker detection.
To enable speaker detection, accept the pyannote model terms at:
https://huggingface.co/pyannote/speaker-diarization-community-1
Then create a Hugging Face access token at:
https://huggingface.co/settings/tokens
and export it as HF_TOKEN."""


@dataclass(frozen=True)
class _PyannoteWarningFingerprint:
    message_prefix: str
    origin_suffix: str
    concise_message: str


_PYANNOTE_WARNING_FINGERPRINTS = (
    _PyannoteWarningFingerprint(
        message_prefix=(
            "torchcodec is not installed correctly so built-in audio decoding "
            "will fail. Solutions are:"
        ),
        origin_suffix="pyannote/audio/core/io.py",
        concise_message=(
            "[diarization] pyannote TorchCodec decoding is unavailable; "
            "Keyframe supplies preloaded audio instead."
        ),
    ),
    _PyannoteWarningFingerprint(
        message_prefix=(
            "std(): degrees of freedom is <= 0. Correction should be strictly "
            "less than the reduction factor"
        ),
        origin_suffix="pyannote/audio/models/blocks/pooling.py",
        concise_message=(
            "[diarization] pyannote encountered a too-short pooling window; "
            "continuing diarization."
        ),
    ),
)


def _normalized_warning_message(message: Warning | str) -> str:
    return " ".join(str(message).split())


def _warning_origin_matches(filename: str, suffix: str) -> bool:
    normalized = str(filename).replace("\\", "/")
    return normalized == suffix or normalized.endswith(f"/{suffix}")


@contextmanager
def _condense_expected_pyannote_warnings() -> Iterator[None]:
    """Condense two exact pyannote warnings and delegate every other warning."""

    emitted: set[_PyannoteWarningFingerprint] = set()
    with warnings.catch_warnings():
        active_showwarning = warnings.showwarning

        def route_warning(
            message: Warning | str,
            category: type[Warning],
            filename: str,
            lineno: int,
            file: Any = None,
            line: str | None = None,
        ) -> None:
            normalized_message = _normalized_warning_message(message)
            for fingerprint in _PYANNOTE_WARNING_FINGERPRINTS:
                if (
                    category is UserWarning
                    and normalized_message.startswith(fingerprint.message_prefix)
                    and _warning_origin_matches(
                        filename,
                        fingerprint.origin_suffix,
                    )
                ):
                    if fingerprint not in emitted:
                        emitted.add(fingerprint)
                        print(
                            fingerprint.concise_message,
                            file=sys.stderr,
                            flush=True,
                        )
                    return
            active_showwarning(
                message,
                category,
                filename,
                lineno,
                file,
                line,
            )

        warnings.showwarning = route_warning
        yield


@dataclass(frozen=True)
class MLXModelSpec:
    repository: str
    revision: str


MLX_MODEL_SPECS = {
    "tiny": MLXModelSpec(
        "mlx-community/whisper-tiny-mlx",
        "6caf9c55601caafbe6508a8b0d216bdf4783c4e8",
    ),
    "base": MLXModelSpec(
        "mlx-community/whisper-base-mlx",
        "1e3e249fb8d01c655324bd6841b1deadffd6d04c",
    ),
    "small": MLXModelSpec(
        "mlx-community/whisper-small-mlx",
        "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
    ),
    "medium": MLXModelSpec(
        "mlx-community/whisper-medium-mlx",
        "7fc08c4eac4c316526498f147dfdee6f6303f975",
    ),
    "large": MLXModelSpec(
        "mlx-community/whisper-large-mlx",
        "9310354911111f2406ead1478e0139d9c6ea3acc",
    ),
}


@dataclass(frozen=True)
class RuntimePlatform:
    system: str
    machine: str
    macos_major: int | None = None
    darwin_major: int | None = None

    @property
    def supports_mlx_whisper(self) -> bool:
        if self.system != "Darwin" or self.machine.lower() != "arm64":
            return False
        if self.macos_major is not None:
            return self.macos_major >= MLX_MINIMUM_MACOS_MAJOR
        return (
            self.darwin_major is not None
            and self.darwin_major >= MLX_MINIMUM_DARWIN_MAJOR
        )

    @property
    def supports_faster_whisper(self) -> bool:
        return self.system == "Linux"


class TranscriptionError(RuntimeError):
    """Base class for stage errors that callers may classify without string parsing."""


class UnsupportedTranscriptionBackendError(TranscriptionError):
    """The requested backend cannot run on the current platform."""


class UnsupportedDiarizationDeviceError(TranscriptionError):
    """The requested diarization device cannot run in the current environment."""


class MPSDiarizationError(TranscriptionError):
    """An MPS compute failure for which automatic diarization may retry on CPU."""


class MPSDiarizationModelLoadError(MPSDiarizationError):
    """The pyannote model could not be initialized on MPS."""


class MPSDiarizationInferenceError(MPSDiarizationError):
    """The initialized pyannote model failed during MPS inference."""


class TranscriptionCancelled(TranscriptionError):
    """The parent explicitly cancelled transcription."""


class TranscriptOutputError(TranscriptionError):
    """Writing an output failed after inference completed."""


class MLXBackendError(TranscriptionError):
    """An MLX failure for which auto mode may start a fresh Whisper process."""


class MLXImportError(MLXBackendError):
    """The pinned MLX runtime could not be imported."""


class MLXModelAcquisitionError(MLXBackendError):
    """The pinned model snapshot could not be acquired."""


class MLXModelLoadError(MLXBackendError):
    """The acquired model could not be loaded into MLX."""


class MLXInferenceError(MLXBackendError):
    """MLX inference failed or returned a malformed result."""


class MLXTranscriptValidationError(MLXInferenceError):
    """MLX returned structurally valid JSON that fails transcript validation."""


class FasterWhisperBackendError(TranscriptionError):
    """A faster-whisper failure for which auto mode may start a fresh Whisper process."""


@dataclass(frozen=True)
class MLXRuntime:
    snapshot_download: Callable[..., str]
    load_model: Callable[[str, Any], Any]
    transcribe: Callable[..., Mapping[str, Any]]
    float16: Any
    local_entry_not_found_error: type[Exception]
    reset_peak_memory: Callable[[], None]
    get_peak_memory: Callable[[], int]


@dataclass(frozen=True)
class TranscriptWord:
    # Keep the backend's punctuation and leading spaces. A null pair marks
    # a word the recognizer couldn't align.
    word: str
    start: float | None
    end: float | None


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: tuple[TranscriptWord, ...] = ()
    mixed: bool = False

    def __post_init__(self) -> None:
        start = float(self.start)
        end = max(float(self.end), start)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "text", str(self.text).strip())
        object.__setattr__(self, "speaker", _normalize_speaker_label(self.speaker))
        object.__setattr__(self, "words", tuple(self.words))

    @property
    def speaker_display(self) -> str:
        if self.mixed:
            return f"{self.speaker or '?'} [mixed]"
        return self.speaker or ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }
        if self.speaker:
            payload["speaker"] = self.speaker
        if self.mixed:
            payload["mixed"] = True
        return payload

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)


@dataclass(frozen=True)
class TranscriptionResult:
    """Internal inference result with reliable, extensible execution evidence."""

    segments: tuple[TranscriptSegment, ...]
    language: str
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "language", str(self.language))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class DiarizationRow:
    start: float
    end: float
    speaker: str


class CheckpointValidationError(ValueError):
    """A transcript-stage checkpoint violates its strict public schema."""


RAW_TRANSCRIPT_FIELDS = frozenset({"start", "end", "text", "words"})
RAW_WORD_FIELDS = frozenset({"word", "start", "end"})
DIARIZATION_FIELDS = frozenset({"start", "end", "speaker"})
MIXED_MIN_SECONDS = 0.75
MIXED_MIN_SHARE = 0.25
UNCERTAIN_MIN_SHARE = 0.5
_TRANSCRIPT_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def format_time(seconds):
    """Format seconds into HH:MM:SS.sss"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def format_srt_time(seconds):
    """SRT uses comma as decimal separator."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def transcript_segments(segments: Iterable[Mapping[str, Any] | TranscriptSegment]) -> tuple[TranscriptSegment, ...]:
    return tuple(_as_transcript_segment(seg) for seg in segments)


def _as_transcript_segment(seg: Mapping[str, Any] | TranscriptSegment) -> TranscriptSegment:
    if isinstance(seg, TranscriptSegment):
        return seg
    return TranscriptSegment(
        start=_coerce_seconds(seg.get("start"), 0.0),
        end=_coerce_seconds(seg.get("end"), _coerce_seconds(seg.get("start"), 0.0)),
        text=str(seg.get("text", "")),
        speaker=seg.get("speaker"),
        words=_inference_words(seg.get("words")),
        mixed=bool(seg.get("mixed", False)),
    )


def write_txt(segments, out_path):
    """Plain text with timestamps."""
    from keyframe.timeline import stamp

    payload = io.StringIO()
    for seg in transcript_segments(segments):
        start = stamp(seg.start)
        end = stamp(seg.end)
        text = seg.text
        speaker = seg.speaker_display
        prefix = f"{speaker}  " if speaker else ""
        payload.write(f"[{start} --> {end}]  {prefix}{text}\n")
    atomic_write_text(out_path, payload.getvalue())


def write_srt(segments, out_path):
    """SubRip subtitle format."""
    payload = io.StringIO()
    for i, seg in enumerate(transcript_segments(segments), 1):
        start = format_srt_time(seg.start)
        end = format_srt_time(seg.end)
        text = _caption_text(seg)
        payload.write(f"{i}\n{start} --> {end}\n{text}\n\n")
    atomic_write_text(out_path, payload.getvalue())


def write_vtt(segments, out_path):
    """WebVTT subtitle format."""
    payload = io.StringIO()
    payload.write("WEBVTT\n\n")
    for seg in transcript_segments(segments):
        start = format_time(seg.start)
        end = format_time(seg.end)
        text = _caption_text(seg)
        payload.write(f"{start} --> {end}\n{text}\n\n")
    atomic_write_text(out_path, payload.getvalue())


def write_json(segments, out_path):
    """JSON with full segment data."""
    data = [
        {
            **seg.to_dict(),
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
        }
        for seg in transcript_segments(segments)
    ]
    atomic_write_json(out_path, data, allow_nan=True)


WRITERS = {
    "txt": write_txt,
    "srt": write_srt,
    "vtt": write_vtt,
    "json": write_json,
}


def _caption_text(seg: Mapping[str, Any] | TranscriptSegment) -> str:
    seg = _as_transcript_segment(seg)
    text = seg.text
    speaker = seg.speaker_display
    return f"{speaker}: {text}" if speaker else text


def _coerce_seconds(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


NULL_SPEAKER_LABELS = {"<na>", "nat", "none", "null", "nan"}


def _normalize_speaker_label(label: Any) -> str | None:
    if label is None:
        return None
    normalized = str(label).strip()
    if not normalized or normalized.lower() in NULL_SPEAKER_LABELS:
        return None
    return normalized


def _finite_seconds(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):
        return None
    return seconds


def normalized_transcript_words(
    segments: Iterable[Mapping[str, Any] | TranscriptSegment],
) -> tuple[str, ...]:
    words: list[str] = []
    for segment in transcript_segments(segments):
        words.extend(
            match.group(0).replace("’", "'").casefold()
            for match in _TRANSCRIPT_WORD_RE.finditer(segment.text)
        )
    return tuple(words)


def has_catastrophic_repetition(
    segments: Iterable[Mapping[str, Any] | TranscriptSegment],
    *,
    ngram_size: int = 5,
    minimum_words: int = 80,
    duplicate_ratio: float = 0.45,
    minimum_repeats: int = 8,
) -> bool:
    words = normalized_transcript_words(segments)
    if len(words) < minimum_words:
        return False
    if ngram_size < 1:
        raise ValueError("ngram_size must be positive")
    counts: dict[tuple[str, ...], int] = {}
    total = max(0, len(words) - ngram_size + 1)
    for index in range(total):
        ngram = words[index:index + ngram_size]
        counts[ngram] = counts.get(ngram, 0) + 1
    if not counts:
        return False
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    most_common = max(counts.values())
    return most_common >= minimum_repeats and repeated / total >= duplicate_ratio


def validate_transcript_segments(
    segments: Iterable[Mapping[str, Any] | TranscriptSegment],
    *,
    detect_repetition: bool = True,
) -> tuple[TranscriptSegment, ...]:
    normalized = tuple(transcript_segments(segments))
    previous_end = 0.0
    for index, segment in enumerate(normalized):
        start = _strict_checkpoint_seconds(
            segment.start,
            row_index=index,
            field="start",
        )
        end = _strict_checkpoint_seconds(
            segment.end,
            row_index=index,
            field="end",
        )
        if end <= start:
            raise CheckpointValidationError(
                f"raw transcript row {index} must have positive duration"
            )
        if index > 0 and start < previous_end:
            raise CheckpointValidationError(
                f"raw transcript row {index} overlaps the previous row"
            )
        if not segment.text.strip():
            raise CheckpointValidationError(
                f"raw transcript row {index} field 'text' must be nonempty"
            )
        previous_end = end
    if detect_repetition and has_catastrophic_repetition(normalized):
        raise CheckpointValidationError(
            "raw transcript appears to contain a catastrophic repetition loop"
        )
    return normalized


def _inference_words(raw_words: Any) -> tuple[TranscriptWord, ...]:
    """Whisper and MLX return dictionaries. Faster-whisper yields Word objects."""
    words = []
    for item in raw_words or ():
        if isinstance(item, Mapping):
            text, start, end = item.get("word"), item.get("start"), item.get("end")
        else:
            text, start, end = item.word, item.start, item.end
        if not isinstance(text, str):
            raise TypeError("transcript word must be a string")
        if not text.strip():
            continue
        start, end = _finite_seconds(start), _finite_seconds(end)
        if start is None or end is None or start < 0 or end <= start:
            start = end = None
        words.append(TranscriptWord(text, start, end))
    return tuple(words)


def _normalize_inference_segments(
    raw_segments: Sequence[Any],
    *,
    backend: str,
) -> tuple[TranscriptSegment, ...]:
    normalized: list[TranscriptSegment] = []
    previous_end = 0.0
    for index, raw_segment in enumerate(raw_segments):
        if isinstance(raw_segment, TranscriptSegment):
            start_value = raw_segment.start
            end_value = raw_segment.end
            text_value = raw_segment.text
            speaker = raw_segment.speaker
        elif isinstance(raw_segment, Mapping):
            start_value = raw_segment.get("start")
            end_value = raw_segment.get("end")
            text_value = raw_segment.get("text", "")
            speaker = raw_segment.get("speaker")
        else:
            raise TypeError(f"{backend} segment {index} is not a mapping")

        start = _finite_seconds(start_value)
        end = _finite_seconds(end_value)
        if start is None or end is None or start < 0 or end < 0 or end < start:
            raise ValueError(f"{backend} segment {index} has invalid timestamps")
        text = str(text_value).strip()
        if not text:
            continue
        if end == start:
            raise ValueError(f"{backend} segment {index} has invalid timestamps")
        if index > 0 and start < previous_end:
            if end <= previous_end:
                raise ValueError(
                    f"{backend} segment {index} does not advance past the "
                    "previous segment"
                )
            start = previous_end
        normalized.append(
            TranscriptSegment(
                start=start,
                end=end,
                text=text,
                speaker=speaker,
                words=_inference_words(raw_segment.get("words")),
            )
        )
        previous_end = end

    return validate_transcript_segments(normalized)


def _strict_checkpoint_seconds(
    value: Any,
    *,
    row_index: int,
    field: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointValidationError(
            f"checkpoint row {row_index} field {field!r} must be a number"
        )
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CheckpointValidationError(
            f"checkpoint row {row_index} field {field!r} must be a finite number"
        ) from exc
    if not math.isfinite(seconds):
        raise CheckpointValidationError(
            f"checkpoint row {row_index} field {field!r} must be finite"
        )
    if seconds < 0:
        raise CheckpointValidationError(
            f"checkpoint row {row_index} field {field!r} must be non-negative"
        )
    return seconds


def _raw_word_checkpoint_row(
    word: Mapping[str, Any] | TranscriptWord,
    row_index: int,
    word_index: int,
) -> dict[str, Any]:
    field = f"words[{word_index}]"
    if isinstance(word, TranscriptWord):
        text, start, end = word.word, word.start, word.end
    elif isinstance(word, Mapping) and set(word) == RAW_WORD_FIELDS:
        text, start, end = word["word"], word["start"], word["end"]
    else:
        raise CheckpointValidationError(
            f"raw transcript row {row_index} {field} must contain exactly {sorted(RAW_WORD_FIELDS)}"
        )
    if not isinstance(text, str) or not text.strip():
        raise CheckpointValidationError(
            f"raw transcript row {row_index} {field} must have nonempty text"
        )
    if start is not None or end is not None:
        start = _strict_checkpoint_seconds(start, row_index=row_index, field=f"{field}.start")
        end = _strict_checkpoint_seconds(end, row_index=row_index, field=f"{field}.end")
        if end <= start:
            raise CheckpointValidationError(
                f"raw transcript row {row_index} {field} must have positive duration"
            )
    return {"word": text, "start": start, "end": end}


def _raw_transcript_checkpoint_row(
    row: Mapping[str, Any] | TranscriptSegment,
    row_index: int,
) -> dict[str, Any]:
    if isinstance(row, TranscriptSegment):
        if row.speaker is not None or row.mixed:
            raise CheckpointValidationError(
                f"raw transcript row {row_index} must not contain a speaker"
            )
        values = {"start": row.start, "end": row.end, "text": row.text, "words": list(row.words)}
    elif isinstance(row, Mapping):
        if set(row) != RAW_TRANSCRIPT_FIELDS:
            raise CheckpointValidationError(
                f"raw transcript row {row_index} must contain exactly "
                f"{sorted(RAW_TRANSCRIPT_FIELDS)}"
            )
        values = row
    else:
        raise CheckpointValidationError(
            f"raw transcript row {row_index} must be an object"
        )

    start = _strict_checkpoint_seconds(values.get("start"), row_index=row_index, field="start")
    end = _strict_checkpoint_seconds(values.get("end"), row_index=row_index, field="end")
    if end <= start:
        raise CheckpointValidationError(
            f"raw transcript row {row_index} must have positive duration"
        )
    text = values.get("text")
    if not isinstance(text, str):
        raise CheckpointValidationError(
            f"raw transcript row {row_index} field 'text' must be a string"
        )
    cleaned = text.strip()
    if not cleaned:
        raise CheckpointValidationError(
            f"raw transcript row {row_index} field 'text' must be nonempty"
        )
    words = values["words"]
    if not isinstance(words, list):
        raise CheckpointValidationError(f"raw transcript row {row_index} words must be an array")
    return {
        "start": start,
        "end": end,
        "text": cleaned,
        "words": [
            _raw_word_checkpoint_row(word, row_index, i) for i, word in enumerate(words)
        ],
    }


def _diarization_checkpoint_row(
    row: Mapping[str, Any] | DiarizationRow,
    row_index: int,
) -> dict[str, Any]:
    if isinstance(row, DiarizationRow):
        values = {"start": row.start, "end": row.end, "speaker": row.speaker}
    elif isinstance(row, Mapping):
        if set(row) != DIARIZATION_FIELDS:
            raise CheckpointValidationError(
                f"diarization row {row_index} must contain exactly "
                f"{sorted(DIARIZATION_FIELDS)}"
            )
        values = row
    else:
        raise CheckpointValidationError(
            f"diarization row {row_index} must be an object"
        )

    start = _strict_checkpoint_seconds(values.get("start"), row_index=row_index, field="start")
    end = _strict_checkpoint_seconds(values.get("end"), row_index=row_index, field="end")
    if end <= start:
        raise CheckpointValidationError(
            f"diarization row {row_index} must have positive duration"
        )
    speaker_value = values.get("speaker")
    if not isinstance(speaker_value, str):
        raise CheckpointValidationError(
            f"diarization row {row_index} field 'speaker' must be a string"
        )
    speaker = _normalize_speaker_label(speaker_value)
    if speaker is None:
        raise CheckpointValidationError(
            f"diarization row {row_index} has an empty speaker label"
        )
    return {"start": start, "end": end, "speaker": speaker}


def _checkpoint_rows(value: Any, *, checkpoint_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise CheckpointValidationError(f"{checkpoint_name} checkpoint must be a JSON array")
    return value


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise CheckpointValidationError(f"duplicate JSON key: {key!r}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise CheckpointValidationError(f"non-finite JSON number: {value}")


def _read_checkpoint_json(path: str | Path) -> Any:
    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointValidationError(f"invalid checkpoint JSON: {exc}") from exc


def write_raw_transcript_checkpoint(
    segments: Iterable[Mapping[str, Any] | TranscriptSegment],
    path: str | Path,
    *,
    final_output_paths: Iterable[str | Path] = (),
) -> Path:
    reject_path_aliases(path, final_output_paths)
    payload = [
        _raw_transcript_checkpoint_row(segment, index)
        for index, segment in enumerate(segments)
    ]
    validate_transcript_segments(payload)
    return atomic_write_json(path, payload, allow_nan=False)


def read_raw_transcript_checkpoint(
    path: str | Path,
    *,
    final_output_paths: Iterable[str | Path] = (),
) -> tuple[TranscriptSegment, ...]:
    reject_path_aliases(path, final_output_paths)
    rows = _checkpoint_rows(
        _read_checkpoint_json(path),
        checkpoint_name="raw transcript",
    )
    normalized = [
        _raw_transcript_checkpoint_row(row, index)
        for index, row in enumerate(rows)
    ]
    return validate_transcript_segments(normalized)


def write_diarization_checkpoint(
    rows: Iterable[Mapping[str, Any] | DiarizationRow],
    path: str | Path,
    *,
    final_output_paths: Iterable[str | Path] = (),
) -> Path:
    reject_path_aliases(path, final_output_paths)
    payload = [
        _diarization_checkpoint_row(row, index)
        for index, row in enumerate(rows)
    ]
    return atomic_write_json(path, payload, allow_nan=False)


def read_diarization_checkpoint(
    path: str | Path,
    *,
    final_output_paths: Iterable[str | Path] = (),
) -> tuple[DiarizationRow, ...]:
    reject_path_aliases(path, final_output_paths)
    rows = _checkpoint_rows(
        _read_checkpoint_json(path),
        checkpoint_name="diarization",
    )
    normalized = [
        _diarization_checkpoint_row(row, index)
        for index, row in enumerate(rows)
    ]
    return tuple(DiarizationRow(**row) for row in normalized)


def _diarization_records(diarization: Any) -> tuple[Mapping[str, Any], ...]:
    if diarization is None:
        return ()
    if (
        isinstance(diarization, tuple)
        and len(diarization) == 2
        and not isinstance(diarization[0], Mapping)
        and (
            hasattr(diarization[0], "to_dict")
            or isinstance(diarization[0], Sequence)
        )
        and (diarization[1] is None or isinstance(diarization[1], Mapping))
    ):
        diarization = diarization[0]
    if hasattr(diarization, "to_dict"):
        try:
            records = diarization.to_dict("records")
        except TypeError:
            records = ()
        return tuple(record for record in records if isinstance(record, Mapping))
    if isinstance(diarization, Mapping):
        return (diarization,)
    if isinstance(diarization, Sequence) and not isinstance(diarization, (str, bytes)):
        return tuple(record for record in diarization if isinstance(record, Mapping))
    return ()


def _valid_diarization_rows(diarization: Any) -> tuple[DiarizationRow, ...]:
    rows = []
    if isinstance(diarization, DiarizationRow):
        rows.append(diarization)
    elif isinstance(diarization, Sequence) and not isinstance(diarization, (str, bytes)):
        rows.extend(row for row in diarization if isinstance(row, DiarizationRow))

    for record in _diarization_records(diarization):
        speaker = _normalize_speaker_label(record.get("speaker"))
        start = _finite_seconds(record.get("start"))
        end = _finite_seconds(record.get("end"))
        if speaker is None or start is None or end is None or end <= start:
            continue
        rows.append(DiarizationRow(start=start, end=end, speaker=speaker))
    normalized_rows = []
    for row in rows:
        speaker = _normalize_speaker_label(row.speaker)
        start = _finite_seconds(row.start)
        end = _finite_seconds(row.end)
        if speaker is None or start is None or end is None or end <= start:
            continue
        normalized_rows.append(DiarizationRow(start=start, end=end, speaker=speaker))
    return tuple(normalized_rows)


def _strict_diarization_rows(diarization: Any) -> tuple[DiarizationRow, ...]:
    """Convert every pyannote row or reject the complete diarization result."""

    if (
        isinstance(diarization, tuple)
        and len(diarization) == 2
        and not isinstance(diarization[0], Mapping)
        and (
            hasattr(diarization[0], "to_dict")
            or isinstance(diarization[0], Sequence)
        )
        and (diarization[1] is None or isinstance(diarization[1], Mapping))
    ):
        diarization = diarization[0]

    if diarization is None:
        records: Sequence[Any] = ()
    elif isinstance(diarization, DiarizationRow):
        records = (diarization,)
    elif hasattr(diarization, "to_dict"):
        try:
            converted = diarization.to_dict("records")
        except Exception as exc:
            raise CheckpointValidationError(
                f"could not convert diarization rows: {exc}"
            ) from exc
        if not isinstance(converted, Sequence) or isinstance(
            converted,
            (str, bytes),
        ):
            raise CheckpointValidationError(
                "diarization conversion must return a row sequence"
            )
        records = converted
    elif isinstance(diarization, Mapping):
        records = (diarization,)
    elif isinstance(diarization, Sequence) and not isinstance(
        diarization,
        (str, bytes),
    ):
        records = diarization
    else:
        raise CheckpointValidationError(
            "diarization result must contain a row sequence"
        )

    normalized_rows = []
    accepted_fields = DIARIZATION_FIELDS | DIARIZATION_SOURCE_IGNORED_FIELDS
    for index, record in enumerate(records):
        if isinstance(record, DiarizationRow):
            normalized = _diarization_checkpoint_row(record, index)
        elif isinstance(record, Mapping):
            fields = set(record)
            missing = DIARIZATION_FIELDS - fields
            unexpected = fields - accepted_fields
            if missing:
                raise CheckpointValidationError(
                    f"diarization row {index} is missing fields: "
                    + ", ".join(sorted(str(field) for field in missing))
                )
            if unexpected:
                raise CheckpointValidationError(
                    f"diarization row {index} has unknown fields: "
                    + ", ".join(sorted(str(field) for field in unexpected))
                )
            normalized = _diarization_checkpoint_row(
                {field: record[field] for field in DIARIZATION_FIELDS},
                index,
            )
        else:
            raise CheckpointValidationError(
                f"diarization row {index} must be an object"
            )
        normalized_rows.append(DiarizationRow(**normalized))
    return tuple(normalized_rows)


def _strongest_speaker(
    start: float,
    end: float,
    turns: Sequence[DiarizationRow],
    *,
    preferred: str | None = None,
) -> str | None:
    support: dict[str, tuple[float, float]] = {}
    for turn in turns:
        left = max(start, turn.start)
        overlap = min(end, turn.end) - left
        if overlap > 0:
            total, first = support.get(turn.speaker, (0.0, left))
            support[turn.speaker] = total + overlap, min(first, left)
    return min(
        support,
        key=lambda name: (-support[name][0], name != preferred, support[name][1], name),
        default=None,
    )


def _overlap_seconds(start: float, end: float, turns: Sequence[DiarizationRow]) -> float:
    """Return how much of an interval has at least two speakers at once."""
    points = sorted({start, end, *(
        point for turn in turns for point in (turn.start, turn.end) if start < point < end
    )})
    return sum(
        right - left for left, right in itertools.pairwise(points)
        if len({turn.speaker for turn in turns if turn.start < right and left < turn.end}) > 1
    )


def _word_offsets(segment: TranscriptSegment) -> list[int] | None:
    """Map tokens back to source text without inventing spaces or losing punctuation."""
    positions = [i for i, char in enumerate(segment.text) if not char.isspace()]
    tokens = ["".join(word.word.split()) for word in segment.words]
    if not all(tokens) or "".join(tokens) != "".join(segment.text.split()):
        return None
    positions.append(len(segment.text))
    return [positions[i] for i in itertools.accumulate(map(len, tokens), initial=0)]


def _mostly_uncertain(
    indices: Sequence[int],
    spans: Sequence[tuple[float, float] | None],
    uncertain: set[int],
    turns: Sequence[DiarizationRow],
) -> bool:
    """Warn only when overlap or missing timing affects a meaningful part of a row."""
    if len(uncertain.intersection(indices)) >= UNCERTAIN_MIN_SHARE * len(indices):
        return True
    timed = [spans[i] for i in indices if spans[i] is not None]
    spoken = sum(end - start for start, end in timed)
    overlap = sum(_overlap_seconds(start, end, turns) for start, end in timed)
    return overlap >= max(MIXED_MIN_SECONDS, MIXED_MIN_SHARE * spoken)


def _split_speaker_turns(
    segment: TranscriptSegment,
    turns: Sequence[DiarizationRow],
) -> list[TranscriptSegment]:
    speaker = _strongest_speaker(segment.start, segment.end, turns)
    if len({turn.speaker for turn in turns}) < 2:
        return [replace(segment, speaker=speaker)]

    offsets = _word_offsets(segment)
    if offsets is None:
        # Preserve the recognizer's full text if it disagrees with its alignment.
        return [replace(segment, speaker=speaker, mixed=True)]

    labels: list[str | None] = []
    spans: list[tuple[float, float] | None] = []
    uncertain: set[int] = set()
    # Some backends give punctuation an independent time spanning a long pause.
    # Keep these tokens with lexical words, never as separate speaker turns.
    punctuation = {
        i for i, word in enumerate(segment.words)
        if all(unicodedata.category(c).startswith("P") for c in word.word.strip())
    }
    cursor = segment.start
    for i, word in enumerate(segment.words):
        label = span = None
        if word.start is not None and word.end is not None:
            start = max(cursor, word.start)
            end = min(segment.end, word.end)
            if start < end:
                span = start, end
                cursor = end
                # Equal support is common in overlaps. Continue the current
                # voice, or break an initial tie with this segment's majority.
                previous = labels[-1] if labels else None
                label = _strongest_speaker(start, end, turns, preferred=previous or speaker)
        labels.append(None if i in punctuation else label)
        spans.append(span)

    if not any(labels):
        return [replace(segment, speaker=speaker, mixed=True)]

    # Bridge missing timestamps only when both neighbours agree. Otherwise
    # retain the text with one neighbour and mark that run as uncertain.
    for missing, group in itertools.groupby(range(len(labels)), lambda i: labels[i] is None):
        if not missing:
            continue
        indices = list(group)
        left = labels[indices[0] - 1] if indices[0] else None
        right = labels[indices[-1] + 1] if indices[-1] + 1 < len(labels) else None
        if left != right:
            uncertain.update(set(indices) - punctuation)
        for i in indices:
            labels[i] = left or right

    # Smooth only a brief A-B-A glitch. Preserve short answers at the start
    # or end of a turn, and isolated words separated by real pauses.
    for i in range(1, len(labels) - 1):
        before, current, after = spans[i - 1:i + 2]
        if (
            labels[i - 1] == labels[i + 1] != labels[i]
            and before and current and after
            and current[1] - current[0] < 0.35
            and after[0] - before[1] < 0.5
        ):
            labels[i] = labels[i - 1]

    runs = []
    for label, group in itertools.groupby(range(len(labels)), labels.__getitem__):
        indices = list(group)
        lo, hi = indices[0], indices[-1] + 1
        timed = [spans[i] for i in indices if spans[i] is not None]
        # Every run includes a timed word after bridging and smoothing.
        runs.append(TranscriptSegment(
            start=timed[0][0] if spans[lo] else segment.start,
            end=timed[-1][1] if spans[hi - 1] else (
                segment.end if hi == len(labels) else spans[hi][0]
            ),
            text=segment.text[offsets[lo]:offsets[hi]],
            speaker=label,
            words=segment.words[lo:hi],
            mixed=_mostly_uncertain(indices, spans, uncertain, turns),
        ))
    return runs


def _assign_speakers(
    segments: Iterable[Mapping[str, Any] | TranscriptSegment],
    diarization: Any,
) -> tuple[TranscriptSegment, ...]:
    turns = _valid_diarization_rows(diarization)
    labeled = []
    for segment in transcript_segments(segments):
        local = [
            turn for turn in turns
            if turn.start < segment.end and segment.start < turn.end
        ]
        labeled.extend(_split_speaker_turns(segment, local))
    return tuple(labeled)


def probe_cuda_available(
    *,
    environ: Mapping[str, str] | None = None,
    timeout: float = 2.0,
) -> bool:
    """Return whether nvidia-smi reports a visible CUDA GPU without importing Torch."""
    from keyframe.gpu_probe import query_nvidia_smi_devices

    return bool(
        query_nvidia_smi_devices(
            runner=subprocess.run,
            environ=environ,
            timeout=timeout,
        )
    )


def cuda_is_available() -> bool:
    try:
        import torch
    except (ImportError, OSError):
        return False
    try:
        return bool(torch.cuda.is_available())
    except (AttributeError, RuntimeError):
        return False


def faster_whisper_is_available() -> bool:
    """Return whether faster_whisper can be imported without importing it or PyAV."""
    if "faster_whisper" in sys.modules:
        return sys.modules["faster_whisper"] is not None
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def mps_is_available() -> bool:
    """Return whether this Torch build can execute on the local MPS backend."""

    try:
        import torch
    except (ImportError, OSError):
        return False
    try:
        backend = torch.backends.mps
        return bool(backend.is_built() and backend.is_available())
    except (AttributeError, RuntimeError):
        return False


def resolve_diarization_device(
    requested: str,
    *,
    cuda_available: bool | None = None,
    mps_available: bool | None = None,
    runtime_platform: RuntimePlatform | None = None,
) -> str:
    if requested not in DIARIZATION_DEVICES:
        choices = ", ".join(DIARIZATION_DEVICES)
        raise ValueError(f"unknown diarization device {requested!r}; choose from: {choices}")
    if requested == "cpu":
        return "cpu"

    runtime_platform = runtime_platform or current_runtime_platform()
    supports_mps = (
        runtime_platform.system == "Darwin"
        and runtime_platform.machine.lower() == "arm64"
    )

    def has_mps() -> bool:
        if not supports_mps:
            return False
        return (
            mps_is_available()
            if mps_available is None
            else bool(mps_available)
        )

    def has_cuda() -> bool:
        return (
            cuda_is_available()
            if cuda_available is None
            else bool(cuda_available)
        )

    if requested == "mps":
        if not has_mps():
            raise UnsupportedDiarizationDeviceError(
                "MPS diarization was requested, but Torch reports no available "
                "MPS device on Darwin ARM64"
            )
        return "mps"
    if requested == "cuda" and not has_cuda():
        raise UnsupportedDiarizationDeviceError(
            "CUDA diarization was requested, but Torch reports no available CUDA device"
        )
    if requested == "cuda":
        return "cuda"
    if supports_mps:
        return "mps" if has_mps() else "cpu"
    return "cuda" if has_cuda() else "cpu"


def _select_whisperx_device(
    requested: str = "auto",
    *,
    cuda_available: bool | None = None,
    mps_available: bool | None = None,
    runtime_platform: RuntimePlatform | None = None,
) -> tuple[str, str]:
    device = resolve_diarization_device(
        requested,
        cuda_available=cuda_available,
        mps_available=mps_available,
        runtime_platform=runtime_platform,
    )
    compute_type = (
        "float16"
        if device == "cuda"
        else "float32"
        if device == "mps"
        else "int8"
    )
    return (device, compute_type)


def is_auto_diarization_fallback_eligible(exc: BaseException) -> bool:
    """Return whether an automatic MPS attempt may be retried once on CPU."""

    return isinstance(exc, MPSDiarizationError)


_MPS_NON_COMPUTE_FAILURE_MARKERS = (
    "access token",
    "acquisition",
    "authenticat",
    "authoriz",
    "checkpoint",
    "codec",
    "credential",
    "data shape",
    "decod",
    "download",
    "ffmpeg",
    "fetch",
    "forbidden",
    "gated",
    "hf token",
    "hf_token",
    "hugging face",
    "invalid shape",
    "malformed shape",
    "network",
    "protocol",
    "repository",
    "revision",
    "shape mismatch",
    "size mismatch",
    "tensor size",
    "tensor shape",
    "timestamp",
    "unauthorized",
)
_MPS_COMPUTE_FAILURE_PATTERNS = (
    re.compile(
        r"\bmps(?:graph)?\s+(?:allocator|backend|command buffer|device|"
        r"execution|graph|kernel|operation|operator)\b"
    ),
    re.compile(
        r"\b(?:allocator|backend|command buffer|device|execution|graph|kernel|"
        r"operation|operator)\b[^\n]*\bmps(?:graph)?\b"
    ),
    re.compile(
        r"\bmetal\s+(?:allocator|backend|command buffer|device|kernel|library|"
        r"performance shaders|pipeline|resource)\b"
    ),
    re.compile(r"\bmps\b[^\n]*\b(?:oom|out of memory)\b"),
    re.compile(
        r"\bmps\b[^\n]*\b(?:does not support|not implemented|not supported|"
        r"unsupported)\b"
    ),
    re.compile(r"\bmpsndarray\b"),
)


def _is_mps_compute_failure(exc: BaseException) -> bool:
    """Exclude authentication, acquisition, decoding, and data-shape failures."""

    if not isinstance(exc, (RuntimeError, NotImplementedError, MemoryError)):
        return False
    message = " ".join(str(exc).lower().split())
    if any(marker in message for marker in _MPS_NON_COMPUTE_FAILURE_MARKERS):
        return False
    return (
        any(pattern.search(message) for pattern in _MPS_COMPUTE_FAILURE_PATTERNS)
        or "placeholder storage" in message
        or "invalid buffer size" in message
    )


def _print_missing_hf_token_warning() -> None:
    print(SPEAKER_DETECTION_SETUP_WARNING, file=sys.stderr)


def _print_speaker_detection_failure(exc: Exception) -> None:
    print(
        "Warning: speaker detection failed; falling back to transcript without speaker detection.",
        file=sys.stderr,
    )
    print(f"Reason: {exc}", file=sys.stderr)
    print(
        "To enable speaker detection, accept the pyannote model terms at:\n"
        f"https://huggingface.co/{PYANNOTE_MODEL}\n"
        "Then create a Hugging Face access token at:\n"
        "https://huggingface.co/settings/tokens\n"
        "and export it as HF_TOKEN.",
        file=sys.stderr,
    )


def _major_version(version: str) -> int | None:
    try:
        return int(version.split(".", 1)[0])
    except (AttributeError, TypeError, ValueError):
        return None


def current_runtime_platform() -> RuntimePlatform:
    macos_version = platform.mac_ver()[0]
    return RuntimePlatform(
        system=platform.system(),
        machine=platform.machine(),
        macos_major=_major_version(macos_version) if macos_version else None,
        darwin_major=_major_version(platform.release()),
    )


def resolve_transcription_backend(
    requested: str,
    runtime_platform: RuntimePlatform | None = None,
    *,
    cuda_probe: Callable[[], bool] | None = None,
    faster_whisper_probe: Callable[[], bool] | None = None,
) -> str:
    if requested not in TRANSCRIPTION_BACKENDS:
        choices = ", ".join(TRANSCRIPTION_BACKENDS)
        raise ValueError(f"unknown transcription backend {requested!r}; choose from: {choices}")

    runtime_platform = runtime_platform or current_runtime_platform()
    probe_faster_whisper = faster_whisper_probe or faster_whisper_is_available
    probe_cuda = cuda_probe or probe_cuda_available

    if requested == "auto":
        if runtime_platform.supports_mlx_whisper:
            return "mlx"
        if (
            runtime_platform.supports_faster_whisper
            and bool(probe_faster_whisper())
            and bool(probe_cuda())
        ):
            return "faster-whisper"
        return "whisper"
    if requested == "mlx":
        if not runtime_platform.supports_mlx_whisper:
            raise UnsupportedTranscriptionBackendError(
                "MLX transcription requires Apple Silicon running macOS 14 or newer "
                f"(detected system={runtime_platform.system!r}, "
                f"machine={runtime_platform.machine!r}, "
                f"macos_major={runtime_platform.macos_major!r}, "
                f"darwin_major={runtime_platform.darwin_major!r})"
            )
        return "mlx"
    if requested == "faster-whisper":
        if not runtime_platform.supports_faster_whisper:
            raise UnsupportedTranscriptionBackendError(
                "faster-whisper transcription requires Linux with an available CUDA GPU "
                f"(detected system={runtime_platform.system!r}, "
                f"machine={runtime_platform.machine!r}); use --transcription-backend auto "
                "or --transcription-backend whisper instead"
            )
        if not bool(probe_faster_whisper()):
            raise UnsupportedTranscriptionBackendError(
                "faster-whisper transcription was requested, but faster_whisper is not "
                "installed or importable; install faster-whisper or rerun with "
                "--transcription-backend whisper"
            )
        if not bool(probe_cuda()):
            raise UnsupportedTranscriptionBackendError(
                "faster-whisper transcription requires an available CUDA GPU, but no "
                "CUDA device was detected; check nvidia-smi and CUDA_VISIBLE_DEVICES "
                "or rerun with --transcription-backend whisper"
            )
        return "faster-whisper"
    return requested


def is_auto_fallback_eligible(exc: BaseException) -> bool:
    return isinstance(exc, (MLXBackendError, FasterWhisperBackendError))


def _load_mlx_runtime() -> MLXRuntime:
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        import mlx.core as mx
        import mlx_whisper
        from mlx_whisper.transcribe import ModelHolder
        reset_peak_memory = mx.reset_peak_memory
        get_peak_memory = mx.get_peak_memory
    except (AttributeError, ImportError, OSError) as exc:
        raise MLXImportError(
            "the pinned MLX runtime could not be imported; reinstall keyframe on a "
            "supported Apple Silicon Mac"
        ) from exc

    return MLXRuntime(
        snapshot_download=snapshot_download,
        load_model=ModelHolder.get_model,
        transcribe=mlx_whisper.transcribe,
        float16=mx.float16,
        local_entry_not_found_error=LocalEntryNotFoundError,
        reset_peak_memory=reset_peak_memory,
        get_peak_memory=get_peak_memory,
    )


def _resolve_mlx_model_snapshot(
    runtime: MLXRuntime,
    model_spec: MLXModelSpec,
) -> tuple[Path, Mapping[str, Any]]:
    """Resolve an immutable MLX snapshot locally before permitting network I/O."""

    started = time.monotonic()
    source = "local-hit"
    print("Resolving cached MLX model...")
    try:
        try:
            resolved = runtime.snapshot_download(
                repo_id=model_spec.repository,
                revision=model_spec.revision,
                local_files_only=True,
            )
        except runtime.local_entry_not_found_error:
            source = "downloaded"
            print("Cached MLX model not found; downloading pinned snapshot...")
            resolved = runtime.snapshot_download(
                repo_id=model_spec.repository,
                revision=model_spec.revision,
            )

        if not isinstance(resolved, (str, os.PathLike)):
            raise TypeError("snapshot resolver returned a non-path result")
        model_path = Path(resolved)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"resolved snapshot is not an existing directory: {model_path}"
            )
    except TranscriptionCancelled:
        raise
    except Exception as exc:
        raise MLXModelAcquisitionError(
            f"failed to acquire {model_spec.repository}@{model_spec.revision}"
        ) from exc

    elapsed = time.monotonic() - started
    if not math.isfinite(elapsed) or elapsed < 0:
        elapsed = 0.0
    return model_path, MappingProxyType(
        {
            "model_repository": model_spec.repository,
            "model_revision": model_spec.revision,
            "model_resolution_source": source,
            "model_resolution_seconds": elapsed,
        }
    )


def _normalize_mlx_result(
    result: Mapping[str, Any],
) -> tuple[tuple[TranscriptSegment, ...], str]:
    if not isinstance(result, Mapping):
        raise TypeError("MLX transcription result is not a mapping")
    raw_segments = result.get("segments")
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
        raise TypeError("MLX transcription result has no segment sequence")

    try:
        segments = _normalize_inference_segments(raw_segments, backend="MLX")
    except CheckpointValidationError as exc:
        raise MLXTranscriptValidationError("MLX transcript failed validation") from exc

    language = result.get("language")
    return segments, str(language) if language else "unknown"


def _extract_with_mlx(
    video: Path,
    model_name: str,
    runtime_platform: RuntimePlatform | None = None,
) -> TranscriptionResult:
    runtime_platform = runtime_platform or current_runtime_platform()
    resolve_transcription_backend("mlx", runtime_platform)
    try:
        model_spec = MLX_MODEL_SPECS[model_name]
    except KeyError as exc:
        raise ValueError(f"unsupported MLX Whisper model size: {model_name!r}") from exc

    print("Importing MLX runtime...")
    runtime = _load_mlx_runtime()
    model_path, execution_metadata = _resolve_mlx_model_snapshot(runtime, model_spec)

    print("Loading MLX model...")
    try:
        runtime.reset_peak_memory()
        runtime.load_model(str(model_path), runtime.float16)
    except TranscriptionCancelled:
        raise
    except Exception as exc:
        raise MLXModelLoadError(
            f"failed to load {model_spec.repository}@{model_spec.revision}"
        ) from exc

    print("Transcribing with MLX (this may take a while on long videos)...")
    try:
        result = runtime.transcribe(
            str(video),
            path_or_hf_repo=str(model_path),
            verbose=False,
            word_timestamps=True,
        )
        segments, language = _normalize_mlx_result(result)
        peak_memory_bytes = runtime.get_peak_memory()
        if isinstance(peak_memory_bytes, bool) or not isinstance(
            peak_memory_bytes,
            int,
        ):
            raise TypeError("MLX peak memory counter did not return an integer")
        if peak_memory_bytes < 0:
            raise ValueError("MLX peak memory counter returned a negative value")
        metadata = dict(execution_metadata)
        metadata["mlx_peak_memory_bytes"] = peak_memory_bytes
        return TranscriptionResult(segments, language, metadata)
    except TranscriptionCancelled:
        raise
    except MLXTranscriptValidationError:
        raise
    except Exception as exc:
        raise MLXInferenceError(
            f"MLX inference failed for {model_spec.repository}@{model_spec.revision}"
        ) from exc


def _load_faster_whisper_classes() -> tuple[Callable[..., Any], Callable[..., Any] | None]:
    try:
        import faster_whisper
    except (AttributeError, ImportError, OSError) as exc:
        raise FasterWhisperBackendError(
            "the faster-whisper runtime could not be imported"
        ) from exc
    whisper_model = getattr(faster_whisper, "WhisperModel", None)
    if not callable(whisper_model):
        raise FasterWhisperBackendError("faster_whisper.WhisperModel is not callable")
    batched_pipeline = getattr(faster_whisper, "BatchedInferencePipeline", None)
    if batched_pipeline is not None and not callable(batched_pipeline):
        batched_pipeline = None
    return whisper_model, batched_pipeline


def _build_faster_whisper_clip_timestamps(
    audio: Any,
    *,
    sample_rate: int = 16000,
    max_chunk_duration_s: float = FASTER_WHISPER_BATCH_CHUNK_LENGTH_S,
    max_silence_gap_s: float = FASTER_WHISPER_BATCH_MAX_SILENCE_GAP_S,
) -> list[dict[str, float]]:
    if getattr(audio, "size", 0) == 0:
        return []
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    vad_options = VadOptions(
        max_speech_duration_s=max_chunk_duration_s,
        min_silence_duration_ms=FASTER_WHISPER_BATCH_MIN_SILENCE_MS,
    )
    speech_chunks = get_speech_timestamps(
        audio,
        vad_options,
        sampling_rate=sample_rate,
    )
    padded_gap_limit_s = max(
        0.0,
        max_silence_gap_s - 2.0 * getattr(vad_options, "speech_pad_ms", 0) / 1000.0,
    )
    total_samples = len(audio)
    max_samples = max(1, int(max_chunk_duration_s * sample_rate))
    clips: list[dict[str, float]] = []
    for chunk in speech_chunks:
        start_sample = max(0, int(chunk["start"]))
        end_sample = min(total_samples, int(chunk["end"]))
        if end_sample <= start_sample:
            continue
        split_long = (end_sample - start_sample) > 30 * sample_rate
        cursor = start_sample
        while cursor < end_sample:
            slice_end = min(end_sample, cursor + max_samples) if split_long else end_sample
            start_s = cursor / sample_rate
            end_s = slice_end / sample_rate
            if int(end_s * sample_rate) > int(start_s * sample_rate):
                if (
                    clips
                    and start_s - clips[-1]["end"] <= padded_gap_limit_s + 1e-9
                    and end_s - clips[-1]["start"] <= max_chunk_duration_s + 1e-9
                ):
                    clips[-1]["end"] = end_s
                else:
                    clips.append({"start": start_s, "end": end_s})
            cursor = slice_end
    return clips


def _materialize_faster_whisper_result(
    transcribe_result: Any,
    *,
    batched: bool = False,
) -> tuple[list[dict[str, Any]], Any]:
    if (
        not isinstance(transcribe_result, Sequence)
        or isinstance(transcribe_result, (str, bytes))
        or len(transcribe_result) != 2
    ):
        raise TypeError(
            "faster-whisper transcription result must be a (segments, info) pair"
        )
    raw_segments_iter, info = transcribe_result
    if not isinstance(raw_segments_iter, Iterable) or isinstance(
        raw_segments_iter, (str, bytes, Mapping)
    ):
        raise TypeError("faster-whisper transcription result has no segment iterable")
    raw_segments: list[dict[str, Any]] = []
    for segment in raw_segments_iter:
        start = segment.start
        end = segment.end
        text = segment.text
        if batched:
            start_sec = _finite_seconds(start)
            end_sec = _finite_seconds(end)
            valid_timestamps = (
                start_sec is not None
                and end_sec is not None
                and start_sec >= 0
                and end_sec >= start_sec
            )
            if valid_timestamps:
                if not str(text).strip() or start_sec == end_sec:
                    continue
                if raw_segments:
                    prev_start = _finite_seconds(raw_segments[-1]["start"])
                    prev_end = _finite_seconds(raw_segments[-1]["end"])
                    if (
                        prev_start is not None
                        and prev_end is not None
                        and prev_start < start_sec < end_sec <= prev_end
                    ):
                        raw_segments[-1]["end"] = start_sec
        raw_segments.append({
            "start": start,
            "end": end,
            "text": text,
            "words": getattr(segment, "words", None),
        })
    return raw_segments, info


def _load_audio_for_faster_whisper(video: Path, sample_rate: int = 16000) -> Any:
    """Decode audio to 16 kHz mono float32 via ffmpeg so faster-whisper never invokes PyAV."""
    import numpy as np

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(video),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr_detail = exc.stderr.decode("utf-8", errors="replace").strip() if exc.stderr else ""
        message = f"ffmpeg failed to decode audio for faster-whisper (exit {exc.returncode})"
        if stderr_detail:
            message = f"{message}: {stderr_detail}"
        raise RuntimeError(message) from exc
    return np.frombuffer(completed.stdout, np.int16).flatten().astype(np.float32) / 32768.0


def _extract_with_faster_whisper(
    video: Path,
    model_name: str,
    runtime_platform: RuntimePlatform | None = None,
) -> TranscriptionResult:
    runtime_platform = runtime_platform or current_runtime_platform()
    if not runtime_platform.supports_faster_whisper:
        raise UnsupportedTranscriptionBackendError(
            "faster-whisper transcription requires Linux with an available CUDA GPU "
            f"(detected system={runtime_platform.system!r}, "
            f"machine={runtime_platform.machine!r}); use --transcription-backend auto "
            "or --transcription-backend whisper instead"
        )
    if model_name not in MLX_MODEL_SPECS:
        raise ValueError(f"unsupported faster-whisper model size: {model_name!r}")

    print("Importing faster-whisper runtime...")
    whisper_model_cls, batched_pipeline_cls = _load_faster_whisper_classes()

    print("Loading faster-whisper model...")
    try:
        model = whisper_model_cls(
            model_name,
            device="cuda",
            compute_type="float16",
        )
    except TranscriptionCancelled:
        raise
    except Exception as exc:
        raise FasterWhisperBackendError(
            f"failed to load faster-whisper model {model_name!r} on CUDA float16"
        ) from exc

    print("Transcribing with faster-whisper (CUDA float16)...")
    try:
        from keyframe.stage_scheduler import is_cuda_oom_error

        audio = _load_audio_for_faster_whisper(video)
        raw_segments: list[dict[str, Any]] | None = None
        info: Any = None
        effective_batch_size = 1

        if batched_pipeline_cls is not None:
            clip_timestamps = _build_faster_whisper_clip_timestamps(audio)
            if not clip_timestamps:
                return TranscriptionResult(
                    (),
                    "unknown",
                    {
                        "device": "cuda",
                        "compute_type": "float16",
                        "batch_size": FASTER_WHISPER_BATCH_SIZES[0],
                    },
                )
            for batch_size in FASTER_WHISPER_BATCH_SIZES:
                # A mid-stream OOM leaves the batcher's word-alignment cursor
                # partway through the file. Retry from a fresh cursor.
                pipeline = batched_pipeline_cls(model)
                transcribe_result = None
                oom_retry = False
                try:
                    transcribe_result = pipeline.transcribe(
                        audio,
                        batch_size=batch_size,
                        beam_size=5,
                        vad_filter=False,
                        clip_timestamps=clip_timestamps,
                        chunk_length=FASTER_WHISPER_BATCH_CHUNK_LENGTH_S,
                        # Decode text tokens only. The separate alignment pass
                        # below still supplies precise per-word timestamps.
                        without_timestamps=True,
                        word_timestamps=True,
                    )
                    raw_segments, info = _materialize_faster_whisper_result(
                        transcribe_result,
                        batched=True,
                    )
                    effective_batch_size = batch_size
                    break
                except TranscriptionCancelled:
                    raise
                except Exception as exc:
                    if not is_cuda_oom_error(exc):
                        raise
                    oom_retry = True
                finally:
                    transcribe_result = None
                if oom_retry:
                    gc.collect()
                    print(
                        f"faster-whisper CUDA OOM at batch_size={batch_size}; "
                        "retrying with a smaller batch...",
                        file=sys.stderr,
                        flush=True,
                    )

        if raw_segments is None:
            transcribe_result = model.transcribe(
                audio,
                beam_size=5,
                vad_filter=False,
                word_timestamps=True,
                condition_on_previous_text=True,
            )
            raw_segments, info = _materialize_faster_whisper_result(transcribe_result)
            effective_batch_size = 1

        try:
            segments = _normalize_inference_segments(
                raw_segments,
                backend="faster-whisper",
            )
        except CheckpointValidationError as exc:
            raise FasterWhisperBackendError(
                "faster-whisper transcript failed validation"
            ) from exc

        language_value = getattr(info, "language", None)
        language = str(language_value) if language_value else "unknown"
        return TranscriptionResult(
            segments,
            language,
            {
                "device": "cuda",
                "compute_type": "float16",
                "batch_size": effective_batch_size,
            },
        )
    except TranscriptionCancelled:
        raise
    except FasterWhisperBackendError:
        raise
    except Exception as exc:
        raise FasterWhisperBackendError(
            f"faster-whisper inference failed for model {model_name!r}"
        ) from exc


def _extract_with_whisper(video: Path, model_name: str) -> TranscriptionResult:
    try:
        import whisper
    except ImportError:
        print("Error: whisper not installed. Run:\n"
              "  pip install openai-whisper\n"
              "(Requires ffmpeg installed on your system too.)",
              file=sys.stderr)
        sys.exit(1)

    print("Loading model...")
    model = whisper.load_model(model_name)

    print("Transcribing (this may take a while on long videos)...")
    result = model.transcribe(
        str(video),
        verbose=False,
        word_timestamps=True,
    )

    if not isinstance(result, Mapping):
        raise TypeError("Whisper transcription result is not a mapping")
    raw_segments = result.get("segments")
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
        raise TypeError("Whisper transcription result has no segment sequence")

    return TranscriptionResult(
        _normalize_inference_segments(raw_segments, backend="Whisper"),
        result.get("language", "unknown"),
        {},
    )


def _extract_with_transcription_backend(
    video: Path,
    model_name: str,
    requested_backend: str,
    runtime_platform: RuntimePlatform | None = None,
    *,
    resolved_backend: str | None = None,
) -> TranscriptionResult:
    runtime_platform = runtime_platform or current_runtime_platform()
    if resolved_backend is not None:
        if resolved_backend not in TRANSCRIPTION_BACKENDS or resolved_backend == "auto":
            raise ValueError(
                f"invalid resolved transcription backend {resolved_backend!r}"
            )
        effective_backend = resolved_backend
    else:
        effective_backend = resolve_transcription_backend(
            requested_backend,
            runtime_platform,
        )
    print(
        "Transcription backend: "
        f"requested={requested_backend}, effective={effective_backend}"
    )
    if effective_backend == "mlx":
        model_spec = MLX_MODEL_SPECS[model_name]
        print(
            "MLX model: "
            f"{model_spec.repository}@{model_spec.revision}"
        )
        return _extract_with_mlx(video, model_name, runtime_platform)
    if effective_backend == "faster-whisper":
        print(f"faster-whisper model: {model_name} (device=cuda, compute_type=float16)")
        return _extract_with_faster_whisper(
            video,
            model_name,
            runtime_platform,
        )
    return _extract_with_whisper(video, model_name)


def _single_speaker_min_pair(embeddings: Any) -> float | None:
    import numpy as np

    embs = np.asarray(embeddings, dtype=np.float32)
    if len(embs) < 2 or not np.isfinite(embs).all():
        return None
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    normalized = embs / np.maximum(norms, 1e-8)
    sim = normalized @ normalized.T
    return float(sim[np.triu_indices(len(normalized), k=1)].min())


def _single_speaker_gate_min_pair(
    inner: Any,
    audio: Any,
) -> float | None:
    import numpy as np
    import torch

    samples = np.ascontiguousarray(audio, dtype=np.float32)
    if samples.size == 0:
        return None
    audio_file = {
        "waveform": torch.from_numpy(samples[None, :]),
        "sample_rate": DIARIZATION_SAMPLE_RATE,
    }

    seg = inner.get_segmentations(audio_file)
    data = np.nan_to_num(seg.data, nan=0.0)
    num_chunks, num_frames, num_local = data.shape
    sw = seg.sliding_window
    frame_dur = sw.duration / num_frames
    active_s = data.sum(axis=1) * frame_dur

    stride = max(1, round(sw.duration / sw.step))
    chunk_set = set(range(0, num_chunks, stride))
    chunk_set.add(num_chunks - 1)
    if num_local >= 2:
        second_s = np.sort(active_s, axis=1)[:, -2]
        for chunk_idx in np.argsort(-second_s)[:_SINGLE_SPEAKER_MAX_EXTRA_CHUNKS]:
            if second_s[chunk_idx] >= _SINGLE_SPEAKER_MIN_ACTIVE_SECONDS:
                chunk_set.add(int(chunk_idx))

    min_num_frames = math.ceil(
        num_frames
        * inner._embedding.min_num_samples
        / (sw.duration * inner._embedding.sample_rate)
    )
    clean_data = data * (1.0 * (data.sum(axis=2, keepdims=True) < 2))

    waveforms = []
    masks = []
    for chunk_idx in sorted(chunk_set):
        slots = [
            slot
            for slot in range(num_local)
            if active_s[chunk_idx, slot] >= _SINGLE_SPEAKER_MIN_ACTIVE_SECONDS
        ]
        if not slots:
            continue
        waveform, _ = inner._audio.crop(audio_file, sw[chunk_idx], mode="pad")
        for slot in slots:
            mask = data[chunk_idx, :, slot].astype(np.float32)
            clean_mask = clean_data[chunk_idx, :, slot].astype(np.float32)
            chosen_mask = clean_mask if clean_mask.sum() > min_num_frames else mask
            waveforms.append(waveform[None])
            masks.append(torch.from_numpy(chosen_mask)[None])

    if not waveforms:
        return None

    batch_size = max(1, int(inner.embedding_batch_size))
    parts = []
    for start in range(0, len(waveforms), batch_size):
        parts.append(
            inner._embedding(
                torch.vstack(waveforms[start : start + batch_size]),
                masks=torch.vstack(masks[start : start + batch_size]),
            )
        )
    return _single_speaker_min_pair(np.vstack(parts))


def _can_wrap_get_embeddings(inner: Any) -> bool:
    method = getattr(type(inner), "get_embeddings", None)
    if method is None:
        return False
    try:
        return (
            list(inspect.signature(method).parameters)
            == list(inspect.signature(_active_slot_get_embeddings).parameters)
        )
    except (TypeError, ValueError):
        return False


def _active_slot_get_embeddings(
    self: Any,
    file: Any,
    binary_segmentations: Any,
    exclude_overlap: bool = False,
    hook: Callable[..., Any] | None = None,
) -> Any:
    import numpy as np
    import torch

    duration = binary_segmentations.sliding_window.duration
    num_chunks, num_frames, num_speakers = binary_segmentations.data.shape

    masks_data = np.nan_to_num(binary_segmentations.data, nan=0.0).astype(np.float32)
    if exclude_overlap:
        min_num_samples = self._embedding.min_num_samples
        num_samples = duration * self._embedding.sample_rate
        min_num_frames = math.ceil(num_frames * min_num_samples / num_samples)

        clean_frames = 1.0 * (
            np.sum(binary_segmentations.data, axis=2, keepdims=True) < 2
        )
        clean_masks_data = np.nan_to_num(
            binary_segmentations.data * clean_frames,
            nan=0.0,
        ).astype(np.float32)
    else:
        min_num_frames = -1
        clean_masks_data = masks_data

    active = np.any(masks_data != 0.0, axis=1)
    active_count = int(active.sum())
    batch_size = self.embedding_batch_size
    batch_count = math.ceil(active_count / batch_size)

    if hook is not None:
        hook("embeddings", None, total=batch_count, completed=0)

    def iter_active_waveform_and_mask():
        for chunk_idx in range(num_chunks):
            active_slots = np.flatnonzero(active[chunk_idx])
            if active_slots.size == 0:
                continue

            chunk = binary_segmentations.sliding_window[chunk_idx]
            waveform, _ = self._audio.crop(
                file,
                chunk,
                mode="pad",
            )
            masks = masks_data[chunk_idx]
            clean_masks = clean_masks_data[chunk_idx]

            for slot_idx in active_slots:
                mask = masks[:, slot_idx]
                clean_mask = clean_masks[:, slot_idx]

                if np.sum(clean_mask) > min_num_frames:
                    used_mask = clean_mask
                else:
                    used_mask = mask

                yield (
                    chunk_idx,
                    int(slot_idx),
                    waveform[None],
                    torch.from_numpy(used_mask)[None],
                )

    embeddings: Any = None
    items = iter_active_waveform_and_mask()

    for i in range(1, batch_count + 1):
        batch = list(itertools.islice(items, batch_size))
        chunk_indices, slot_indices, waveforms, masks = zip(*batch)

        waveform_batch = torch.vstack(waveforms)
        mask_batch = torch.vstack(masks)

        embedding_batch = self._embedding(
            waveform_batch,
            masks=mask_batch,
        )

        if embeddings is None:
            embeddings = np.ones(
                (num_chunks, num_speakers, embedding_batch.shape[1]),
                dtype=embedding_batch.dtype,
            )

        embeddings[list(chunk_indices), list(slot_indices)] = embedding_batch

        if hook is not None:
            hook("embeddings", embedding_batch, total=batch_count, completed=i)

    return embeddings


def _detect_speakers(
    video: Path,
    hf_token: str,
    *,
    device: str = "cpu",
) -> tuple[DiarizationRow, ...]:
    """Detect speakers; supervised CLI workers pass their resolved device."""

    with _condense_expected_pyannote_warnings():
        import whisperx
        from whisperx.diarize import DiarizationPipeline
        from tqdm import tqdm

        if device == "auto":
            device, _compute_type = _select_whisperx_device()
        else:
            device, _compute_type = _select_whisperx_device(device)
        audio = whisperx.load_audio(str(video))

        print("Detecting speakers with pyannote...")
        try:
            diarize_model = DiarizationPipeline(
                PYANNOTE_MODEL,
                token=hf_token,
                device=device,
            )
        except Exception as exc:
            if device == "mps" and _is_mps_compute_failure(exc):
                raise MPSDiarizationModelLoadError(
                    "pyannote model initialization failed on MPS"
                ) from exc
            raise

        inner = getattr(diarize_model, "model", None)
        if inner is not None:
            try:
                min_pair = _single_speaker_gate_min_pair(inner, audio)
            except Exception as exc:
                if device == "mps" and _is_mps_compute_failure(exc):
                    raise MPSDiarizationInferenceError(
                        "pyannote inference failed on MPS"
                    ) from exc
                print(
                    f"Warning: single-speaker pre-check failed ({exc}); running full speaker clustering.",
                    file=sys.stderr,
                )
            else:
                if min_pair is not None and min_pair > SINGLE_SPEAKER_MIN_SIMILARITY:
                    duration_seconds = len(audio) / DIARIZATION_SAMPLE_RATE
                    print("Single speaker detected; skipping full speaker clustering")
                    return (DiarizationRow(0.0, duration_seconds, "SPEAKER_00"),)

                if _can_wrap_get_embeddings(inner):
                    inner.get_embeddings = MethodType(_active_slot_get_embeddings, inner)

        progress = tqdm(
            total=100,
            desc="Detecting speakers",
            unit="%",
            leave=False,
        )
        last_progress = 0.0

        def update_progress(percent: float) -> None:
            nonlocal last_progress
            try:
                bounded = min(100.0, max(last_progress, float(percent)))
            except (TypeError, ValueError):
                return
            if bounded > last_progress:
                progress.update(bounded - last_progress)
            last_progress = bounded

        try:
            try:
                detected = diarize_model(
                    audio,
                    progress_callback=update_progress,
                )
            except Exception as exc:
                if device == "mps" and _is_mps_compute_failure(exc):
                    raise MPSDiarizationInferenceError(
                        "pyannote inference failed on MPS"
                    ) from exc
                raise
            return _strict_diarization_rows(detected)
        finally:
            progress.close()


def extract_transcript(
    video_path,
    model_name="medium",
    output=None,
    fmt="txt",
    speaker_detection=True,
    transcription_backend="whisper",
):
    """
    Run Whisper on a video file and save the timestamped transcript.

    Args:
        video_path:  Path to input video
        model_name:  Whisper model size (tiny/base/small/medium/large)
        output:      Output file path (auto-generated if None)
        fmt:         Output format: txt, srt, vtt, json
        speaker_detection:
                     Attempt pyannote speaker detection when HF_TOKEN is set
        transcription_backend:
                     Transcription backend: auto, mlx, faster-whisper, or whisper

    Returns:
        (segments, language) tuple
    """
    video = Path(video_path)
    if not video.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    if fmt not in WRITERS:
        print(f"Error: unknown format '{fmt}'. Choose from: {', '.join(WRITERS)}",
              file=sys.stderr)
        sys.exit(1)

    if output is None:
        output = video.with_suffix(f".{fmt}")

    print(f"Video: {video_path}")
    print(f"Model: {model_name}")

    result = _extract_with_transcription_backend(
        video,
        model_name,
        transcription_backend,
    )
    segments, language = validate_transcript_segments(result.segments), result.language

    if speaker_detection and segments:
        hf_token = (os.environ.get("HF_TOKEN") or "").strip()
        if not hf_token:
            _print_missing_hf_token_warning()
        else:
            try:
                diarization_rows = _detect_speakers(video, hf_token)
                speaker_segments = _assign_speakers(segments, diarization_rows)
                if not any(seg.speaker for seg in speaker_segments):
                    raise RuntimeError("speaker diarization produced no usable speaker overlaps")
                segments = speaker_segments
            except Exception as exc:
                _print_speaker_detection_failure(exc)

    print(f"Detected language: {language}")
    print(f"Segments: {len(segments)}")

    if segments:
        duration = segments[-1].end
        print(f"Duration covered: {format_time(duration)}")

    WRITERS[fmt](segments, output)
    print(f"Saved: {output}")

    print(f"\n--- Preview (first 10 segments) ---")
    for seg in segments[:10]:
        start = format_time(seg.start)
        text = seg.text
        speaker = seg.speaker_display
        speaker_prefix = f"{speaker} " if speaker else ""
        print(f"  [{start}] {speaker_prefix}{text}")
    if len(segments) > 10:
        print(f"  ... ({len(segments) - 10} more segments)")

    return segments, language


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract a timestamped transcript from a video using Whisper."
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--model", "-m", default="medium",
                        choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model size (default: medium)")
    parser.add_argument("--output", "-o", default=None,
                        help="Output file path (default: same name as video)")
    parser.add_argument("--format", "-f", default="txt",
                        choices=["txt", "srt", "vtt", "json"],
                        help="Output format (default: txt)")
    parser.add_argument("--no-speaker-detection", action="store_true",
                        help="Use Whisper-only transcription even when HF_TOKEN is set")

    args = parser.parse_args()

    extract_transcript(
        video_path=args.video,
        model_name=args.model,
        output=args.output,
        fmt=args.format,
        speaker_detection=not args.no_speaker_detection,
    )
