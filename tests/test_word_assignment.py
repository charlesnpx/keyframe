"""Generated examples for the word alignment and speaker assignment boundary."""
import json

import pytest

from keyframe import transcript
from keyframe.transcript import DiarizationRow, TranscriptSegment, TranscriptWord


def _assign(segment, *turns):
    result = transcript._assign_speakers([segment], [DiarizationRow(*row) for row in turns])
    # Preserve both the recognizer's words and every non-whitespace character
    # (including punctuation) in its text. No repeated or invented words.
    assert tuple(word for part in result for word in part.words) == segment.words
    assert "".join("".join(part.text.split()) for part in result) == "".join(segment.text.split())
    assert transcript.validate_transcript_segments(result) == result
    return result


def test_sequential_speakers_split_without_false_mixed_warning(tmp_path):
    source = TranscriptSegment(0, 4, "Tea  please?  Yes, tea.", words=(
        TranscriptWord(" Tea", 0, 1),
        TranscriptWord(" please?", 1.0, 1.9),
        TranscriptWord(" Yes,", 2.1, 3),
        TranscriptWord(" tea.", 3, 4),
    ))
    first, second = _assign(source, (0, 2, "A"), (2, 4, "B"))
    assert first.to_dict() == {"start": 0, "end": 1.9, "text": "Tea  please?", "speaker": "A"}
    assert second.to_dict() == {"start": 2.1, "end": 4, "text": "Yes, tea.", "speaker": "B"}
    assert source.speaker is None
    checkpoint = tmp_path / "raw.json"
    transcript.write_raw_transcript_checkpoint([source], checkpoint)
    restored, = transcript.read_raw_transcript_checkpoint(checkpoint)
    assert _assign(restored, (0, 2, "A"), (2, 4, "B")) == (first, second)


def test_boundary_within_a_single_word_is_not_concurrent_speech():
    source = TranscriptSegment(0, 3, "これは？本。", words=(
        TranscriptWord("これは？", 0, 1.8),
        TranscriptWord("本。", 1.8, 3.0),
    ))
    first, second = _assign(source, (0, 1.6, "A"), (1.6, 3, "B"))
    assert (first.speaker, second.speaker) == ("A", "B")
    assert not first.mixed and not second.mixed


def test_only_turn_with_simultaneous_words_marked_mixed(tmp_path):
    source = TranscriptSegment(0, 3, "First next last", words=(
        TranscriptWord("First", 0, 1),
        TranscriptWord("next", 1.2, 2),
        TranscriptWord("last", 2, 3),
    ))
    first, second = _assign(source, (0, 1, "A"), (1, 3, "B"), (1.3, 2.6, "C"))
    assert not first.mixed
    assert second.mixed and second.speaker == "B"
    for fmt in ["txt", "srt", "vtt", "json"]:
        path = tmp_path / f"output.{fmt}"
        transcript.WRITERS[fmt]([first, second], path)
        rendered = path.read_text()
        assert "words" not in rendered
        if fmt == "json":
            payload = json.loads(rendered)
            assert "mixed" not in payload[0]
            assert payload[1]["mixed"] is True
        else:
            assert "B [mixed]" in rendered and "A [mixed]" not in rendered


def test_brief_overlap_does_not_mark_a_long_turn_mixed():
    source = TranscriptSegment(0, 4, "Maple kettle orbit violin", words=tuple(
        TranscriptWord(word, index, index + 1) for index, word in enumerate(("Maple", " kettle", " orbit", " violin"))
    ))
    saved, = _assign(source, (0, 4, "A"), (1.1, 1.8, "B"))
    assert saved.speaker == "A" and not saved.mixed


def test_smooths_a_short_isolated_flip_but_preserves_a_short_final_reply():
    source = TranscriptSegment(0, 2, "Your new coat? Yes.", words=(
        TranscriptWord("Your", 0, .6),
        TranscriptWord("new", .6, .75),
        TranscriptWord("coat?", .75, 1.7),
        TranscriptWord("Yes.", 1.7, 2),
    ))
    first, second = _assign(
        source, (0, .6, "A"), (.6, .75, "B"), (.75, 1.7, "A"), (1.7, 2, "B")
    )
    assert (first.text, first.speaker) == ("Your new coat?", "A")
    assert (second.text, second.speaker) == ("Yes.", "B")
    assert not first.mixed and not second.mixed


def test_one_word_reply_with_pauses_is_preserved():
    source = TranscriptSegment(0, 3, "Done? Yes. Thanks.", words=(
        TranscriptWord("Done?", 0, .7),
        TranscriptWord("Yes.", 1.4, 1.65),
        TranscriptWord("Thanks.", 2.6, 3),
    ))
    result = _assign(source, (0, .8, "A"), (1, 2, "B"), (2, 3, "A"))
    assert [s.speaker for s in result] == ["A", "B", "A"]
    assert not any(s.mixed for s in result)


def test_missing_word_time_at_speaker_change_is_local_and_not_fabricated(tmp_path):
    rows = [{
        "start": 0,
        "end": 3,
        "text": "Morning all. Hello!",
        "words": [
            {"word": "Morning", "start": 0, "end": .8},
            {"word": " all.", "start": .9, "end": .9},
            {"word": " Hello!", "start": 2, "end": 3},
        ],
    }]
    source, = transcript._normalize_inference_segments(rows, backend="mock")
    path = tmp_path / "raw.json"
    transcript.write_raw_transcript_checkpoint([source], path)
    assert json.loads(path.read_text())[0]["words"][1] == {
        "word": " all.", "start": None, "end": None,
    }
    restored, = transcript.read_raw_transcript_checkpoint(path)
    first, second = _assign(restored, (0, 1, "A"), (1, 3, "B"))
    assert first.mixed and first.text == "Morning all."
    assert not second.mixed and second.text == "Hello!"


def test_differing_backend_token_text_cannot_drop_a_word():
    source = TranscriptSegment(0, 2, "a surprising word", words=(
        TranscriptWord("a", 0, .4),
        TranscriptWord("word", 1, 2),
    ))
    saved, = _assign(source, (0, 1, "A"), (1, 2, "B"))
    assert saved.text == source.text and saved.mixed


def test_no_diarization_leaves_words_in_checkpoint_only(tmp_path):
    source = TranscriptSegment(0, 1, "hi", words=(TranscriptWord(" hi", .1, 1.0),))
    saved, = _assign(source)
    assert saved == source and not saved.mixed and saved.speaker is None
    path = tmp_path / "transcript.json"
    transcript.write_json([source], path)
    assert json.loads(path.read_text()) == [{"start": 0, "end": 1, "text": "hi"}]


@pytest.mark.parametrize("words", [
    "not a list",
    [42],
    [{"word": "x", "start": 0}],
    [{"word": "", "start": 0, "end": 1}],
    [{"word": "x", "start": -1, "end": 1}],
    [{"word": "x", "start": None, "end": 1}],
    [{"word": "x", "start": 2, "end": 1}],
    [{"word": "x", "start": 0, "end": True}],
    [{"word": "x", "start": 0, "end": float("inf")}],
    [{"word": "x", "start": 0, "end": 1, "speaker": "A"}],
])
def test_malformed_word_checkpoint_is_rejected_by_reader_and_writer(tmp_path, words):
    path = tmp_path / "raw.json"
    rows = [{"start": 0, "end": 1, "text": "x", "words": words}]
    path.write_text(json.dumps(rows))
    with pytest.raises(transcript.CheckpointValidationError):
        transcript.read_raw_transcript_checkpoint(path)
    path.write_text("previous")
    with pytest.raises(transcript.CheckpointValidationError):
        transcript.write_raw_transcript_checkpoint(rows, path)
    assert path.read_text() == "previous"


def test_initial_overlap_uses_stronger_turn_instead_of_alphabetical_order():
    source = TranscriptSegment(0, 2, "We can wait.", words=(
        TranscriptWord(" We", 0, .14),
        TranscriptWord(" can", .14, .3),
        TranscriptWord(" wait.", .3, 2),
    ))
    saved, = _assign(source, (0, .18, "A"), (0, 2, "B"))
    assert saved.speaker == "B" and not saved.mixed
    assert saved.text == source.text


def test_timed_punctuation_cannot_form_a_speaker_turn_of_its_own():
    source = TranscriptSegment(0, 2, "Ready?", words=(
        TranscriptWord("Ready", 0, 1),
        TranscriptWord("?", 1, 2),
    ))
    saved, = _assign(source, (0, 1, "A"), (1, 2, "B"))
    assert saved.text == "Ready?" and saved.speaker == "A"
