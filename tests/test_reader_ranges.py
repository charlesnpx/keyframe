"""Source and timeline regression tests. All media and speech examples are generated."""
import json
import shutil
import subprocess

from PIL import Image
import pytest

from keyframe.evidence import find_evidence
from keyframe.look import look, parse_time
from keyframe.timeline import write_indexes, precise_stamp


def video(folder, filters, *, bg="green", rate=60):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    src = folder / "synthetic.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
        "-i", f"color={bg}:s=320x176:r={rate}:d=4", "-vf", filters,
        "-fps_mode", "passthrough", "-threads", "1", "-c:v", "libx264",
        "-crf", "0", "-movie_timescale", "60000", str(src)
    ], check=True)
    return src


def read(src, start, end=3.9, limit=12):
    return look(src, start=start, end=end, limit=limit, output=src.parent)


def pixel(frame):
    with Image.open(frame["path"]) as im:
        return im.getpixel((33, 33))


@pytest.mark.parametrize("color", ["white", "red"])
def test_flash_relative_to_range_start(tmp_path, color):
    src = video(tmp_path, f"drawbox=t=fill:color={color}:enable='between(n,72,83)'")
    aligned = read(src, 0)
    assert [x["seconds"] for x in aligned["frames"]] == [0]
    shifted = read(src, .2)
    assert [x["seconds"] for x in shifted["frames"]] == [.2, 1.2, 1.7]
    assert pixel(shifted["frames"][1]) == pixel(read(src, 1.2, None)["frames"][0])
    assert pixel(shifted["frames"][1])[0] > 245
    assert shifted["sample_times"] == [precise_stamp(0.2 + i / 2) for i in range(8)]
    assert aligned["sample_times"][2] == "00:00:01.0"
    assert any("range start" in s.lower() for s in shifted["notices"])


def test_equal_brightness_color_change_respects_limit(tmp_path):
    src = video(tmp_path, "drawbox=t=fill:color=red:enable='between(n,72,83)'")
    result = read(src, .25, limit=1)
    assert len(result["frames"]) == 1
    assert result["omitted_times"] == ["00:00:01.25", "00:00:01.75"]
    assert pixel(read(src, parse_time(result["omitted_times"][0]), None)["frames"][0])[0] > 245


def test_tiny_color_change_has_precise_hint(tmp_path):
    src = video(tmp_path, "drawbox=x=32:y=32:w=4:h=4:t=fill:color=red:enable='eq(n,34)'")
    result = read(src, .066667, .99)
    assert result["small_change_times"] == ["00:00:00.566667"]
    assert pixel(read(src, .566667, None)["frames"][0])[0] > 245


def test_small_color_noise_does_not_create_changes(tmp_path):
    src = video(tmp_path, "drawbox=t=fill:color=0x038403:enable='gte(n,30)'")
    result = read(src, 0)
    assert len(result["frames"]) == 1
    assert result["omitted_times"] == result["small_change_times"] == []


@pytest.mark.parametrize(("fps", "drop", "origin", "instant"), [
    (60, 30, 1, .516667), (128, 64, 0, .507813)
])
def test_fractional_timestamps_point_range_and_manifest_agree(tmp_path, fps, drop, origin, instant):
    src = video(tmp_path, f"drawbox=t=fill:color=white:enable='eq(n,{drop+1})',"
                f"select='not(eq(n,{drop}))',setpts=PTS+{origin}", bg="black", rate=fps)
    # Extraction stores unrounded source seconds, relative to the first frame.
    t = (drop + 1) / fps
    path = tmp_path / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "metadata": {"source": str(src), "duration": 4, "unsaved": []},
        "frames": [{"timestamp": t, "filename": "x.webp",
                    "occurrences": [{"start": t, "end": t, "match_reason": "sample"}]}],
    }))
    q = find_evidence(tmp_path, t, t)
    point = read(src, float(q["inspect"].split()[-1]), None)["frames"][0]
    ranged = read(src, 0, .99)["frames"][1]
    for frame in (point, ranged):
        assert min(pixel(frame)) > 245
        assert frame["seconds"] == instant
        assert frame["time"] == precise_stamp(t)
        assert len(find_evidence(tmp_path, instant, instant)["captures"]) == 1
    assert max(pixel(read(src, instant + .000001, None)["frames"][0])) < 10


def timeline(folder, spans, frames=()):
    speech = [dict(start=s, end=e, speaker=speaker, text=f"part{i}") for i, (s, e, speaker) in enumerate(spans)]
    images = [dict(timestamp=t, filename="x.webp", ocr_text="") for t in frames]
    return write_indexes(folder, folder / "demo.mp4", 25, images, speech).read_text()


@pytest.mark.parametrize(("speaker", "frames"), [("A", ()), ("B", ()), ("A", (7,))])
def test_gap_visible_irrespective_of_images_or_speaker(tmp_path, speaker, frames):
    out = timeline(tmp_path, [(1, 5.49, "A"), (8.77, 18, speaker)], frames)
    assert "part0 part1" not in out
    assert "S0002" in out
    assert out.count("-- transcript gap") == 1
    assert "00:00:05.49 to 00:00:08.77" in out and "audio unverified" in out
    assert "silence" not in out.lower()


def test_threshold_and_overlapping_speech(tmp_path):
    out = timeline(tmp_path, [(1, 6, "A"), (8, 9, "A")])
    assert "part0 part1" in out and "-- transcript gap" not in out
    out = timeline(tmp_path, [(1, 16, "A"), (2, 3, "B"), (10, 14, "C")])
    assert "-- transcript gap" not in out
    out = timeline(tmp_path, [(1, 5, "A"), (7.001, 9, "A")])
    assert "-- transcript gap" in out
