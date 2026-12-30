"""Interval, single-time and sampling checks for the evidence reader."""
import json
import pytest

from keyframe.evidence import find_evidence, format_evidence
from keyframe.look import parse_time
from keyframe.timeline import lookup_time


@pytest.fixture
def export(tmp_path):
    folder = tmp_path / "diagnostics"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({
        "metadata": {"source": str(tmp_path / "offline.mp4"), "duration": 40, "unsaved": []},
        "frames": [{"filename": "one.webp", "timestamp": 5, "occurrences": [
            {"start": 0, "end": 10, "match_reason": "same_screen"},
            {"start": 12, "end": 15, "match_reason": "same_screen"},
            {"start": 15, "end": 15, "match_reason": "same_text"},
            {"start": 30, "end": 30, "match_reason": "same_text"},
            {"start": 34, "end": 40, "match_reason": "same_screen"},
        ]}],
    }))
    return tmp_path


def has(gap, t):
    return ((t > gap["start"] or (gap["start_inclusive"] and t == gap["start"]))
            and (t < gap["end"] or (gap["end_inclusive"] and t == gap["end"])))


def test_exclusive_period_end_can_be_an_isolated_unlinked_time(export):
    answer = find_evidence(export, 8, 10)
    assert answer["uncovered_intervals"] == [
        {"start": 10, "end": 10, "start_inclusive": True, "end_inclusive": True},
    ]
    assert "no linked image  00:00:10.0" in format_evidence(answer)


def test_point_lead_excluded_from_both_neighboring_gaps(export):
    answer = find_evidence(export, 29, 31)
    assert len(answer["candidates"]) == 1 and not answer["captures"]
    assert answer["candidates"][0]["direct_evidence"] is False
    left, right = answer["uncovered_intervals"]
    assert not left["end_inclusive"] and not right["start_inclusive"]


def test_range_and_point_agree_on_links(export):
    grid = [0, 5, 9.999999, 10, 11, 12, 14.999999, 15, 15.000001, 28, 30, 31, 34, 39]
    answers = {t: find_evidence(export, t, t) for t in grid}
    for index, first in enumerate(grid):
        for last in grid[index:]:
            result = find_evidence(export, first, last)
            for t in grid:
                if first <= t <= last:
                    missing = not (answers[t]["captures"] or answers[t]["candidates"])
                    assert sum(has(g, t) for g in result["uncovered_intervals"]) == int(missing)


def test_no_fictitious_gap_at_exclusive_duration(export):
    assert not find_evidence(export, 34, 40)["uncovered_intervals"]


def test_same_decimal_time_in_minutes_and_seconds():
    assert lookup_time(parse_time("01:00.0323715")) == lookup_time(parse_time("60.0323715")) == 60.032372


def test_guidance_on_negative_claims_is_upfront(export):
    text = format_evidence(find_evidence(export, 4, 6))
    assert "between" in text.splitlines()[1]
    assert "sample" in text.splitlines()[1].lower()
