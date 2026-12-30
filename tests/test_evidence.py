"""Look up a time or a range in a saved extraction."""

from __future__ import annotations

import json

import pytest

from keyframe.evidence import find_evidence, format_evidence


def period(start, end, reason="same_screen"):
    return {"start": start, "end": end, "match_reason": reason}


def change(times, periods, reason, image=None):
    return {
        "time": times[0], "start": periods[0][0], "end": periods[-1][1], "reason": reason, "image": image,
        "area": None, "times": times, "periods": periods,
    }


@pytest.fixture
def folder(tmp_path):
    """F001 covers two periods, and only its text matches at 30 s. F002 covers one period."""
    frames = [
        {"filename": "F001.webp", "timestamp": 5.0, "occurrences": [
            period(0.0, 10.0), period(20.0, 24.0), period(30.0, 30.0, "same_text"),
        ]},
        {"filename": "F002.webp", "timestamp": 12.0, "occurrences": [period(10.0, 14.0)]},
    ]
    unsaved = [
        change([14.5, 18.0], [[14.5, 15.0], [18.0, 18.5]], "brief"),
        change([21.0], [[20.0, 24.0]], "same_screen", 1),
        change([22.0], [[22.0, 23.0]], "possible_change"),
        change([30.0], [[30.0, 30.0]], "same_text", 1),
        change([41.0], [[40.0, 44.0]], "limit", 2),
    ]
    manifest = {"frames": frames, "metadata": {
        "duration": 60.0, "source": str(tmp_path / "moved.mp4"), "unsaved": unsaved,
    }}
    path = tmp_path / "frames/diagnostics/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    return tmp_path


def candidates(found):
    return [(item["image"], item["captured"], item["start"], item["end"], item["basis"]) for item in found["candidates"]]


def test_capture_at_the_time_is_direct_evidence(folder):
    found = find_evidence(folder, 5.0, 5.0)
    assert [(item["image"], item["captured"]) for item in found["captures"]] == [("F001", 5.0)]
    assert not found["candidates"] and not found["changes"] and not found["without_image"]


@pytest.mark.parametrize("time,expected", [
    (2.0, ("F001", 5.0, 0.0, 10.0, "visual")),
    (10.0, ("F002", 12.0, 10.0, 14.0, "visual")),
    (30.0, ("F001", 5.0, 30.0, 30.0, "text")),
])
def test_image_of_another_time_is_a_candidate_with_its_period_and_basis(folder, time, expected):
    found = find_evidence(folder, time, time)
    assert not found["captures"] and candidates(found) == [expected]


def test_change_in_the_period_of_a_candidate_is_a_conflict(folder):
    found = find_evidence(folder, 22.0, 22.0)
    assert [change["reason"] for change in found["candidates"][0]["conflicts"]] == ["possible_change"]
    assert "uncertain: possible change" in format_evidence(found)


def test_time_without_evidence_differs_from_a_time_without_changes(folder):
    nothing = find_evidence(folder, 50.0, 50.0)
    assert not nothing["candidates"] and not nothing["changes"] and nothing["without_image"] == [(50.0, 50.0)]
    assert [item["image"] for item in nothing["nearest"]] == ["F002"]
    omitted = find_evidence(folder, 42.0, 42.0)
    assert [(item["reason"], item["related"]["image"]) for item in omitted["changes"]] == [("limit", "F002")]
    assert not omitted["candidates"] and omitted["without_image"] == [(42.0, 42.0)]


def test_time_between_two_brief_events_is_not_evidence_of_either(folder):
    assert not find_evidence(folder, 16.5, 16.5)["changes"]
    found = find_evidence(folder, 14.0, 20.0)
    assert [(item["time"], item["start"], item["end"]) for item in found["changes"]] == [
        (14.5, 14.5, 15.0), (18.0, 18.0, 18.5),
    ]
    assert found["without_image"] == [(14.0, 20.0)]


@pytest.fixture
def precision_archive(tmp_path):
    source = tmp_path / "source.mp4"
    source.touch()
    manifest = {
        "metadata": {"duration": 2000, "source": str(source), "unsaved": []},
        "frames": [
            {
                "filename": f"F{idx:03}.webp",
                "timestamp": time,
                "occurrences": [{"start": start, "end": end, "match_reason": "same_screen"}],
            }
            for idx, (time, start, end) in enumerate(
                [(2, 0, 5), (5, 5, 10), (1057.566667, 1057.0, 1058.0)], 1
            )
        ],
    }
    path = tmp_path / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    return tmp_path


def test_lookup_before_transition_keeps_requested_instant(precision_archive):
    result = find_evidence(precision_archive, 4.96, 4.96)
    assert not result["captures"] and [c["image"] for c in result["candidates"]] == ["F001"], result


def test_range_entirely_before_transition_must_not_report_next_capture(precision_archive):
    result = find_evidence(precision_archive, 4.96, 4.99)
    assert not result["captures"] and result["start"] < result["end"], result


def test_inspect_suggestion_keeps_exact_time(precision_archive):
    result = find_evidence(precision_archive, 1057.566667, 1057.566667)
    assert float(result["inspect"].split()[-1]) == 1057.566667, result["inspect"]


def test_range_discloses_each_capture_period(precision_archive):
    result = find_evidence(precision_archive, 1.0, 9.0)
    periods = {(c.get("start"), c.get("end")) for c in result["candidates"] + result["captures"]}
    assert {(0, 5), (5, 10)} <= periods, result


def test_exact_verification_command_returns_the_right_frame(tmp_path):
    """The generated video changes red to white for one frame at 10.016667 seconds."""
    import shlex
    import shutil
    import subprocess
    from PIL import Image
    from keyframe.look import look, parse_time

    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires FFmpeg and ffprobe")
    src = tmp_path / "generated.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "color=blue:s=160x96:r=60:d=11",
        "-vf", "drawbox=color=red:t=fill:enable='gte(n,300)',drawbox=color=white:t=fill:enable='eq(n,601)',select='not(eq(n,600))'",
        "-fps_mode", "passthrough", "-threads", "1", "-c:v", "libx264", "-crf", "0", str(src),
    ], check=True)
    (tmp_path / "timeline.txt").write_text("# source " + json.dumps(str(src)) + "\n")

    def read(when):
        result = look(tmp_path, start=when, end=None, limit=1, output=tmp_path)
        frame = result["frames"][0]
        with Image.open(frame["path"]) as im:
            return frame["seconds"], im.getpixel((0, 0))

    target = 10.016667
    t, color = read(target)
    assert t == target and min(color) > 245
    manifest = {
        "metadata": {"duration": 11, "source": str(src), "unsaved": []},
        "frames": [{"filename": "F001.webp", "timestamp": t,
                    "occurrences": [{"start": t, "end": t, "match_reason": "sample"}]}],
    }
    path = tmp_path / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    found = find_evidence(tmp_path, t, t)
    suggested = parse_time(shlex.split(found["inspect"])[-1])
    assert read(suggested) == (t, color), found["inspect"]


def test_printed_time_is_a_lead_not_an_exact_capture(precision_archive):
    result = find_evidence(precision_archive, 1057.6, 1057.6)
    assert not result["captures"]
    assert result["candidates"][0]["captured"] == 1057.566667
    assert "00:17:37.566667" in format_evidence(result)


def test_decoder_times_round_trip_at_the_microsecond(tmp_path):
    from keyframe.timeline import precise_stamp
    from keyframe.look import parse_time

    t = 601 / 60
    path = tmp_path / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "metadata": {"duration": 11, "source": "missing.mp4", "unsaved": []},
        "frames": [{"filename": "F001.webp", "timestamp": t,
                    "occurrences": [{"start": t, "end": t, "match_reason": "sample"}]}],
    }))
    when = parse_time(precise_stamp(t))
    result = find_evidence(tmp_path, when, when)
    assert [c["image"] for c in result["captures"]] == ["F001"]
    assert not result["without_image"]


def test_long_request_mentions_limit_of_suggested_command(precision_archive):
    import shlex

    result = find_evidence(precision_archive, 17.123456, 200.0)
    command = shlex.split(result["inspect"])
    assert list(map(float, command[-2:])) == [17.123456, 77.123456]
    assert "60 seconds" in format_evidence(result)
