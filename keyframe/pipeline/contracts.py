from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from keyframe.pipeline.screens import Edit, Screen


def period_contains(start: float, end: float, time: float) -> bool:
    """A period is [start, end). A period without length is one sample, and holds only its own time."""
    return start <= time < end or start == end == time


def period_intersects(start: float, end: float, first: float, last: float) -> bool:
    """Compare a period with a time window that includes both of its ends."""
    return start <= last and (end > first or start == end == first)


@dataclass
class SampleTable:
    """The sampled frames. A checksum and a presentation time identify each one in a later decode.

    `origin_seconds` is the decoder time of the first frame. It is None if the
    decoder has no usable times, and then the frame index identifies the frame.
    """

    timestamps: list[float]
    frame_indices: list[int]
    frame_sizes: list[tuple[int, int]]
    checksums: list[int]
    origin_seconds: float | None

    @property
    def sample_count(self) -> int:
        return len(self.timestamps)


@dataclass
class FeatureOutput:
    """The first pass: stable screens, brief states, and one CLIP vector for each sample."""

    screens: list[Screen]
    brief: list[tuple[int, int]]
    clip_embeddings: Any
    sampling_timing: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Occurrence:
    """One period [start, end) in which a screen was visible, in video seconds.

    The representative describes the period. The candidate timestamp independently
    identifies the source image, which need not be from this period.
    """

    start: float
    end: float
    representative_time: float
    representative_sample_idx: int
    match_reason: str

    def contains(self, time: float) -> bool:
        return period_contains(self.start, self.end, time)


@dataclass(frozen=True)
class Candidate:
    """One image that the pipeline can save, with the periods that it represents."""

    sample_idx: int
    frame_idx: int
    timestamp: float
    source: str
    occurrences: tuple[Occurrence, ...]
    ocr_lines: tuple[str, ...] = ()
    line_boxes: tuple[tuple[int, int, int, int] | None, ...] = ()
    size: tuple[int, int] | None = None
    new_lines: tuple[str, ...] = ()
    root: int | None = None
    edits: tuple[Edit, ...] = ()

    @property
    def duration(self) -> float:
        return sum(occurrence.end - occurrence.start for occurrence in self.occurrences)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        return {**row, **{key: list(row[key]) for key in ("occurrences", "ocr_lines", "line_boxes", "new_lines", "edits")}}


@dataclass(frozen=True)
class CandidateBatch:
    stage: str
    candidates: tuple[Candidate, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OutputArtifacts:
    timeline_path: Path
    manifest_path: Path
    manifest_metadata: dict[str, Any]
