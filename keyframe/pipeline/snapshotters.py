from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from keyframe.pipeline.contracts import Candidate, CandidateBatch, FeatureOutput, SampleTable


def _violations(candidate: Candidate) -> list[dict[str, Any]]:
    """Check that the image time lies in one of the periods that the candidate represents."""
    reasons = []
    contains_capture = False
    seen: set[int] = set()
    for occurrence in candidate.occurrences:
        start, end, representative = occurrence.start, occurrence.end, occurrence.representative_time
        if (
            occurrence.representative_sample_idx < 0 or not occurrence.match_reason
            or not all(math.isfinite(value) for value in (start, end, representative))
            or not occurrence.contains(representative)
        ):
            reasons.append("invalid_occurrence")
            continue
        if occurrence.representative_sample_idx in seen:
            reasons.append("duplicate_occurrence")
        seen.add(occurrence.representative_sample_idx)
        contains_capture |= occurrence.contains(candidate.timestamp)
    if not contains_capture:
        reasons.append("capture_outside_occurrences")
    return [{"sample_idx": candidate.sample_idx, "reason": reason} for reason in reasons]


class SnapshotterRegistry:
    def snapshot(self, stage: str, value: Any) -> dict[str, Any]:
        if isinstance(value, CandidateBatch):
            return {
                "stage": stage,
                "candidate_count": len(value.candidates),
                "candidates": [candidate.to_dict() for candidate in value.candidates],
                "integrity_violations": [
                    violation for candidate in value.candidates for violation in _violations(candidate)
                ],
                **value.metadata,
            }
        if isinstance(value, SampleTable):
            return {
                "stage": stage,
                "sample_count": value.sample_count,
                "timestamps": value.timestamps,
                "frame_indices": value.frame_indices,
            }
        if isinstance(value, FeatureOutput):
            return {
                "stage": stage,
                "screens": [
                    {
                        "first": screen.first, "last": screen.last, "start": screen.start,
                        "end": screen.end, "sample": screen.sample, "base": screen.base,
                        "changed_areas": [list(crop.area) for crop in screen.crops],
                    }
                    for screen in value.screens
                ],
                "brief": value.brief,
            }
        if isinstance(value, Mapping):
            return {"stage": stage, **value}
        raise TypeError(f"no snapshot is defined for {type(value).__name__}")
