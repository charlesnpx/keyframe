import json
import re

import pytest
from PIL import Image, ImageChops

from keyframe.timeline import frame_name, stamp, text_hint, write_indexes


def test_tenths_carry_to_minutes_and_hours():
    assert stamp(59.96) == "00:01:00.0"
    assert frame_name(1103, 3599.95) == "F1103_01-00-00.0.webp"
    assert stamp(360000) == "100:00:00.0"
    for invalid in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            stamp(invalid)


def test_hints_prioritize_changed_values_and_short_controls():
    first = ["Dashboard", "Settings", "Batch 10", "Save", "Pending"]
    current = ["Dashboard", "Settings", "A heading", "Save all", "Approved", "Batch 11"]
    hint = text_hint(first, current, "F002")
    assert hint == "new Batch 11 | A heading | Save all | Approved"
    assert text_hint(first, list(reversed(first)), "F002") == "no new OCR text"
    assert text_hint(first, first + ["Save"], "F002") == "new Save"
    assert text_hint(first, [], "F002") == "no OCR text"


def test_partial_hint_includes_lookup_id_and_counts_omissions():
    body = "word " * 100
    hint = text_hint([], ["https://example.org", "Inbox", body], "F001")
    assert hint == "new page? Inbox … (+101 words, see ocr F001)"
    for old, new in [(body+"34", body+"35"), ("a", "x" * 400)]:
        hint = text_hint([old], [new], "F999")
        assert len(hint) <= 120 and hint.endswith("words, see ocr F999)")
        assert new[-2:] in hint


def test_hint_prioritizes_count_and_label_over_tabs_and_address():
    shared = ["All Bookmarks", "Work queue", "Overview", "Tasks", "Archive"]
    old = ["Tab 3 ×", "example.org/app/13", *shared, "Pending"]
    new = ["Tab 4 ×", "example.org/app/14", *shared, "Job 14 complete",
           "12:05:10", "83", "jobs completed successfully", "Open log", "detail " * 20]
    hint = text_hint(old, new, "F013")
    assert hint.startswith("new 83 | jobs completed successfully | Job 14 complete")
    assert "example.org" not in hint and "Tab 4" not in hint and "see ocr F013" in hint
    assert len(hint) <= 120
    assert text_hint([], new, "F001").startswith("new page? Work queue")


def test_hint_shows_a_changed_status_before_repeating_buttons():
    shared = ["Overview", "Jobs", "Settings"]
    extra = ["Show"] * 18 + ["All 18 completed", "Take action"]
    hint = text_hint(shared, shared + extra, "F014")
    assert hint.startswith("new All 18 completed | Show | Take action")
    assert "see ocr F014" in hint and len(hint) <= 120


def test_timeline_has_each_event_once_in_order_and_separate_ocr(tmp_path):
    source = tmp_path / 'demo with "quotes".mp4'
    speech = [dict(start=1.7, end=3.1, text="first\nline", speaker="A"),
              dict(start=90, end=91, text="second", words=["unlisted-word"])]
    rows = [dict(timestamp=t, filename=frame_name(i, t),
                 ocr_text="Label\nID #123", caption="invented")
            for i, t in enumerate([0.1, 2.0, 98.4], 1)]
    path = write_indexes(tmp_path, source, 129, rows, speech)
    text = path.read_text()
    assert json.loads(text.splitlines()[0].removeprefix("# source ")) == str(source)
    assert re.findall(r"^\d\S+  ([SF]\d+)", text, re.M) == [
        "F001", "S0001", "F002", "S0002", "F003"
    ]
    assert "00:00:02.0  -- image gap to 00:01:38.4" in text
    assert "00:01:38.4  -- no further image to 00:02:09.0" in text
    assert "A  first line" in text and "?  second" in text
    assert "unlisted-word" not in text and "invented" not in text
    assert (tmp_path / "ocr.txt").read_text().count("Label ID #123") == 3


def test_speech_rows_join_until_the_speaker_image_gap_or_length_changes(tmp_path):
    speech = [dict(start=start, end=end, text=text, speaker=speaker, mixed=mixed)
              for start, end, text, speaker, mixed in [
                  (0, 4, "a", "A", False), (4, 8, "b", "A", False), (12, 14, "c", "A", False),
                  (14, 16, "d", "B", False), (16, 18, "e", "B", True), (20, 30, "f", "C", False),
                  (30, 41, "g", "C", False), (71, 72, "h", "C", False)]]
    frames = [dict(timestamp=10, filename="F001.webp", ocr_text="Label")]
    text = write_indexes(tmp_path, tmp_path / "demo.mp4", 72, frames, speech).read_text()
    assert re.findall(r"S\d+  to \S+  (.*)", text) == [
        "A  a b", "A  c", "B  d", "B [mixed]  e", "C  f", "C  g", "C  h",
    ]


def test_timeline_lists_unsaved_changes_between_images_within_a_limit(tmp_path):
    frames = [dict(timestamp=time, filename=frame_name(index, time), ocr_text="Label")
              for index, time in enumerate((1, 60), 1)]
    def change(time, seconds, reason, image=None):
        return dict(time=time, start=time, end=time + seconds, reason=reason, image=image, area=None,
                    times=[time], periods=[[time, time + seconds]])

    unsaved = [change(10.0 + index, float(index), "limit") for index in range(5)]
    unsaved += [change(15.0, 9.0, "brief"), change(16.0, 9.0, "possible_change"), change(70.0, 3.0, "same_text", 1)]
    text = write_indexes(tmp_path, tmp_path / "demo.mp4", 80, frames, unsaved=unsaved).read_text()
    assert re.findall(r"-- not saved: (.*) --", text) == [
        ", ".join(f"00:00:1{index}.0 (over image limit)" for index in range(5))
        + ", 2 more in --range 00:00:10.0 00:00:16.0",
        "00:01:10.0 (text only F001)",
    ]


def test_speech_only_silent_recording_still_gets_an_index(tmp_path, monkeypatch):
    from keyframe.transcript_cli import _speech_index

    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: "125.2")
    _speech_index(tmp_path, tmp_path / "empty.wav", [])
    text = (tmp_path / "timeline.txt").read_text()
    assert "0 segments | 0 images" in text
    assert "-- no further image to 00:02:05.2" in text


def test_lossless_webp(tmp_path):
    from keyframe.frames import save_results
    from keyframe.pipeline.contracts import Candidate

    source = Image.effect_noise((100, 90), 100).convert("RGB")
    save_results([Candidate(0, 0, 1.2, "screen", ())], {0: source}, tmp_path)
    with Image.open(tmp_path / "F001_00-00-01.2.webp") as saved:
        assert saved.format == "WEBP"
        assert ImageChops.difference(saved, source).getbbox() is None


def test_summary_range_includes_all_omitted_occurrences(tmp_path):
    from keyframe.evidence import find_evidence
    from keyframe.look import parse_time
    from keyframe.pipeline.selection import _change, _join_repeated
    from keyframe.timeline import _unsaved_rows

    known = [_change(t, t, t + 0.5, "limit") for t in range(5)]
    grouped = _join_repeated([_change(t, t, t + 0.5, "brief") for t in range(5, 10)])
    manifest = {
        "metadata": {"duration": 14, "source": str(tmp_path / "source.mp4"), "unsaved": known + grouped},
        "frames": [{"filename": "F001.webp", "timestamp": 10,
                    "occurrences": [{"start": 10, "end": 14, "match_reason": "same_screen"}]}],
    }
    path = tmp_path / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    rows = _unsaved_rows(known + grouped, [10])
    assert len(rows) == 1
    line = rows[0][1]
    first, last = map(parse_time, line.split("--range ")[1].split()[:2])
    found = find_evidence(tmp_path, first, last)
    recovered = {change["time"] for change in found["changes"]}
    assert {5, 6, 7, 8, 9} <= recovered, (line, sorted(recovered))
