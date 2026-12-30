"""Check that a known capture can be looked up again."""
import json
import shutil
import subprocess

from PIL import Image
import pytest

from keyframe.evidence import find_evidence, format_evidence
from keyframe.look import look, parse_time
from keyframe.media_preflight import probe_media
from keyframe.timeline import lookup_time, precise_stamp


def archive(src, t, duration):
    path = src.parent / "diagnostics" / "manifest.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {"source": str(src), "duration": duration, "unsaved": []},
        "frames": [{"filename": "last.webp", "timestamp": t,
                    "occurrences": [{"start": t, "end": t, "match_reason": "sample"}]}],
    }))


def generate(src, rate, duration, filt, *options):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
        "-i", f"color=black:s=320x176:r={rate}:d={duration}", "-vf", filt,
        "-fps_mode", "passthrough", "-threads", "1", "-c:v", "libx264",
        *options, str(src),
    ], check=True)


def white_at(src, start, end=None):
    frames = look(src, start=start, end=end, limit=12, output=src.parent)["frames"]
    result = frames[0] if end is None else frames[1]
    with Image.open(result["path"]) as image:
        assert min(image.getpixel((33, 33))) > 245, result["time"]
    return result["seconds"]


@pytest.mark.parametrize(("seconds", "expected"), [
    (0.5046874999, 0.504687), (0.5046875, 0.504688), (0.5046875001, 0.504688),
    (41 / 640, 0.064063), (-0.5046875, -0.504688),
])
def test_decimal_ties_and_neighbors(seconds, expected):
    assert lookup_time(seconds) == expected


@pytest.mark.parametrize(("duration", "shift", "expected"), [
    (1, 72, 0.504688), (0.51, 64, 0.504167),
])
def test_mp4_range_point_and_saved_capture_agree(tmp_path, duration, shift, expected):
    src = tmp_path / "fraction.mp4"
    generate(src, 60, duration, "drawbox=t=fill:color=white:enable='eq(n,30)',"
             f"settb=expr=1/15360,setpts='PTS+if(eq(N,30),{shift},0)'",
             "-crf", "0", "-video_track_timescale", "15360", "-enc_time_base", "1:15360")
    t = (7680 + shift) / 15360
    nominal = probe_media(src).selected_video_timing.duration_seconds
    archive(src, t, nominal)
    observed = white_at(src, 0, min(nominal, 0.95))
    assert observed == expected
    assert precise_stamp(t) == precise_stamp(observed)
    assert [f["image"] for f in find_evidence(tmp_path, observed, observed)["captures"]] == ["F001"]
    assert white_at(src, observed) == observed


def test_saved_capture_after_nominal_duration(tmp_path):
    # A real observation can outlast an estimated stream duration.
    archive(tmp_path / "offline.mp4", 2.5, 2.466667)
    for start in (2.0, 2.5):
        result = find_evidence(tmp_path, start, 2.5)
        assert [f["image"] for f in result["captures"]] == ["F001"]
    with pytest.raises(ValueError):
        find_evidence(tmp_path, 2.6, 2.6)


def test_normal_mp4_has_no_frame_at_end(tmp_path):
    src = tmp_path / "ordinary.mp4"
    generate(src, 30, 1, "null", "-crf", "0")
    with pytest.raises(ValueError):
        look(src, start=1, end=None, limit=1, output=tmp_path)


def test_range_across_short_nominal_duration_keeps_real_tail_frame(tmp_path, monkeypatch):
    src = tmp_path / "tail.mp4"
    generate(src, 60, 1, "drawbox=t=fill:color=white:enable='eq(n,59)'",
             "-crf", "0", "-video_track_timescale", "15360", "-enc_time_base", "1:15360")
    # Real final frame is at 59/60 = 0.983333 s; simulate nominal duration metadata
    # that stops 0.033333 s earlier (0.95 s), matching real VFR/container drift.
    real_probe = probe_media(src)
    stream = real_probe.selected_video_stream
    timing = stream.video_timing
    short_timing = type(timing)(**{**timing.__dict__, "duration_seconds": 0.95, "duration_ts": 14592})
    short_stream = type(stream)(**{**stream.__dict__, "video_timing": short_timing})
    short_probe = type(real_probe)(streams=tuple(
        short_stream if s is stream else s for s in real_probe.streams
    ))
    monkeypatch.setattr("keyframe.look.probe_media", lambda _p: short_probe)

    last_t = 59 / 60
    archive(src, last_t, 0.95)
    ev = find_evidence(tmp_path, 0.483333, last_t)
    assert [f["image"] for f in ev["captures"]] == ["F001"]
    assert ev["inspect"] is not None
    tokens = ev["inspect"].split()
    rng_start, rng_end = parse_time(tokens[-2]), parse_time(tokens[-1])
    res = look(src, start=rng_start, end=rng_end, limit=12, output=tmp_path)
    assert any(f["seconds"] == 0.983333 for f in res["frames"]), res["frames"]
    assert white_at(src, 0.983333) == 0.983333
    with pytest.raises(ValueError, match="outside video duration"):
        look(src, start=0.0, end=1.2, limit=12, output=tmp_path)


def test_nonzero_fractional_origin_integer_pts_precision(tmp_path):
    src = tmp_path / "nonzero_origin.mp4"
    # Shift all PTS by +7752 ticks (0.5046875 s, an exact microsecond tie origin)
    # and frame 30 by +72 ticks so relative PTS is also 7752/15360 = 0.5046875 s -> 0.504688 s.
    generate(src, 60, 1, "drawbox=t=fill:color=white:enable='eq(n,30)',"
             "settb=expr=1/15360,setpts='PTS+7752+if(eq(N,30),72,0)'",
             "-crf", "0", "-movie_timescale", "15360", "-video_track_timescale", "15360",
             "-enc_time_base", "1:15360", "-avoid_negative_ts", "disabled")
    stream = probe_media(src).selected_video_stream
    assert stream is not None and stream.start_pts == 7752
    observed = white_at(src, 0, 0.95)
    assert observed == 0.504688
    assert white_at(src, observed) == observed


@pytest.mark.parametrize(("capture_t", "expected_intervals", "expected_text"), [
    (1.0, [{"start": 1.0, "end": 2.0, "start_inclusive": False, "end_inclusive": True}], "(00:00:01.0, 00:00:02.0]"),
    (1.5, [
        {"start": 1.0, "end": 1.5, "start_inclusive": True, "end_inclusive": False},
        {"start": 1.5, "end": 2.0, "start_inclusive": False, "end_inclusive": True},
    ], "[00:00:01.0, 00:00:01.5), (00:00:01.5, 00:00:02.0]"),
    (2.0, [{"start": 1.0, "end": 2.0, "start_inclusive": True, "end_inclusive": False}], "[00:00:01.0, 00:00:02.0)"),
])
def test_point_only_capture_wording_and_intervals(tmp_path, capture_t, expected_intervals, expected_text):
    archive(tmp_path / "offline.mp4", capture_t, 5.0)
    found = find_evidence(tmp_path, 1.0, 2.0)
    assert len(found["captures"]) == 1
    assert found["captures"][0]["point_only"] is True
    assert found["uncovered_intervals"] == expected_intervals
    text = format_evidence(found)
    assert "point capture only" in text
    assert f"no linked image  {expected_text}" in text
    assert "no image   00:00:01.0 to 00:00:02.0" not in text
