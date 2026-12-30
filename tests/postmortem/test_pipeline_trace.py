from dataclasses import replace

import pytest

from keyframe.pipeline.contracts import (
    Candidate, CandidateBatch, FeatureOutput, Occurrence, period_contains, period_intersects,
)
from keyframe.pipeline.qa_targets import build_debug_qa_trace
from keyframe.pipeline.screens import Screen
from keyframe.pipeline.trace import SnapshotTraceSink


def _candidate(sample, *periods):
    return Candidate(sample, sample * 30, sample / 2, "screen", tuple(
        Occurrence(first / 2, last / 2, first / 2, first, "stable_screen") for first, last in periods
    ))


def _causes(screens, ocr, distinct, final, targets):
    sink = SnapshotTraceSink()
    sink.exit("features", FeatureOutput(screens, [], None))
    for stage, candidates in (
        ("evidence.ocr", ocr), ("selection.distinct", distinct), ("selection.final", final),
    ):
        sink.exit(stage, CandidateBatch(stage, tuple(candidates)))
    return build_debug_qa_trace(
        trace_records=sink.records, video="video.mp4",
        targets=[{"time": time, "label": label, "tolerance": 0.5} for label, time in targets.items()],
    )


def test_qa_trace_names_the_step_that_lost_each_target():
    saved = _candidate(20, (20, 24), (60, 64))
    repeated = _candidate(100, (100, 110))
    limited = _candidate(140, (140, 150))
    screens = [
        Screen(first, last, first / 2, last / 2, first)
        for first, last in ((20, 24), (60, 64), (100, 110), (140, 150), (180, 200))
    ]

    trace = _causes(
        screens, [saved, repeated, limited], [saved, limited], [saved],
        {"saved": 10, "again": 31, "same text": 50, "limit": 70, "late image": 95, "short": 120},
    )

    assert {row["label"]: row["cause"] for row in trace["targets"]} == {
        "saved": "captured", "again": "grouped_with_another_screen", "same text": "repeat",
        "limit": "over_limit", "late image": "representative_outside_window", "short": "too_brief",
    }
    assert trace["captured_count"] == 1
    assert trace["integrity_violations"] == []


@pytest.mark.parametrize("change, reason", [
    ({"timestamp": 30.0}, "capture_outside_occurrences"),
    ({"occurrences": (Occurrence(10.0, 9.0, 10.0, 20, "stable_screen"),)}, "invalid_occurrence"),
])
def test_qa_trace_reports_an_image_outside_its_periods(change, reason):
    broken = replace(_candidate(20, (20, 24)), **change)
    trace = _causes([], [broken], [], [], {})
    assert {"sample_idx": 20, "reason": reason} in trace["integrity_violations"]


@pytest.mark.parametrize("start,end,time,tolerance,meets", [
    (0, 1, 1, 0, False), (1, 2, 1, 0, True), (0, 1, 1.5, 0.5, False), (2, 3, 1.5, 0.5, True),
    (1, 1, 1, 0, True), (1, 1, 2, 0.5, False), (0, 1, 0.5, 0, True),
])
def test_a_period_ends_before_its_end_time(start, end, time, tolerance, meets):
    assert period_intersects(start, end, time - tolerance, time + tolerance) is meets
    if not tolerance:
        assert period_contains(start, end, time) is meets
