"""Choose the images to save from the stable screens of a recording.

First decide which candidates show the same state. This does not depend on the
image limit. Then apply the limit to the distinct states, and record every loss.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
import heapq
import math
import re

import numpy as np

from keyframe.pipeline.contracts import Candidate, FeatureOutput, Occurrence, SampleTable
from keyframe.pipeline.screens import MINIMUM_SECONDS, Edit, Screen, ScreenGroup, areas_overlap
from keyframe.text_change import line_value, line_words, new_lines, text_changed, value_changed

SHORT_SECONDS = 2.1
NEARBY_SECONDS = 30.0
CLEAR_SCORE = 0.9
SUBSTITUTES = 8
UNIQUE_WEIGHT = 3
LOADING_SECONDS = 10.0
LOADING_GAP_SECONDS = 1.0
LOADING_SHARE = 0.6
LINK = re.compile(r"https?://\S+$")
LINK_CORNER = (0.05, 0.92)
ADDRESS = re.compile(r"(?:https?://\S+|(?:[\w-]+\.)+[a-z]{2,}(?::\d+)?/\S*)$")


@dataclass(frozen=True)
class Drop:
    candidate: Candidate
    reason: str
    related: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_idx": self.candidate.sample_idx,
            "timestamp": self.candidate.timestamp,
            "reason": self.reason,
            "related_sample_idx": self.related,
        }


def screen_candidates(groups: Sequence[ScreenGroup], samples: SampleTable) -> tuple[Candidate, ...]:
    return tuple(sorted((
        Candidate(
            group.sample, samples.frame_indices[group.sample], samples.timestamps[group.sample], "screen",
            tuple(
                Occurrence(period.start, period.end, samples.timestamps[period.sample], period.sample, "same_screen")
                for period in group.periods
            ),
            root=group.root, edits=group.edits,
        )
        for group in groups
    ), key=lambda candidate: candidate.sample_idx))


def clip_candidates(
    features: FeatureOutput, samples: SampleTable, clusters: int, *, max_memory_mb: int,
) -> tuple[Candidate, ...]:
    """Propose the most typical moment of each CLIP cluster outside the stable screens."""
    from keyframe.pipeline.streaming import average_linkage_labels

    moments = [index for first, last in features.brief for index in range(first, last + 1)]
    clusters = min(clusters, len(moments) // 2)
    if clusters < 1:
        return ()
    vectors = np.asarray(features.clip_embeddings)[moments]
    labels = average_linkage_labels(vectors, clusters, max_memory_mb=max_memory_mb)
    chosen = []
    for label in range(clusters):
        members = np.flatnonzero(labels == label)
        index = moments[members[int(np.argmax(vectors[members] @ vectors[members].mean(0)))]]
        time = samples.timestamps[index]
        chosen.append(Candidate(
            index, samples.frame_indices[index], time, "clip", (Occurrence(time, time, time, index, "sample"),),
        ))
    return tuple(sorted(chosen, key=lambda candidate: candidate.sample_idx))


def _near(left: Candidate, right: Candidate, seconds: float = NEARBY_SECONDS) -> bool:
    return any(
        first.start - seconds <= second.end and second.start <= first.end + seconds
        for first in left.occurrences for second in right.occurrences
    )


def _clear_lines(
    candidates: Sequence[Candidate], scores: Mapping[int, Sequence[float]],
) -> dict[int, list[str]]:
    return {
        candidate.sample_idx: [
            line for line, score in zip(candidate.ocr_lines, scores[candidate.sample_idx], strict=True)
            if score > CLEAR_SCORE
        ]
        for candidate in candidates
    }


Box = tuple[int, int, int, int]


def _boxed(candidate: Candidate) -> list[tuple[str, Box]]:
    return [(line, box) for line, box in zip(candidate.ocr_lines, candidate.line_boxes) if box is not None]


def _link_area(candidate: Candidate) -> Box | None:
    """Find the address that a browser shows in the bottom left corner while the cursor is on a link."""
    if candidate.size is None:
        return None
    width, height = candidate.size
    for line, (left, top, right, bottom) in _boxed(candidate):
        if LINK.match(line) and left <= LINK_CORNER[0] * width and top >= LINK_CORNER[1] * height:
            margin = bottom - top
            return left - margin, top - margin, right + margin, bottom + margin
    return None


def _mostly_inside(box: Box, area: Box) -> bool:
    across, down = min(box[2], area[2]) - max(box[0], area[0]), min(box[3], area[3]) - max(box[1], area[1])
    return min(across, down) > 0 and 2 * across * down > (box[2] - box[0]) * (box[3] - box[1])


def _outside_link(lines: Sequence[str], candidate: Candidate, areas: Sequence[Box]) -> list[str]:
    """Leave out the lines that are only at a link address, which can cover other text."""
    if not areas:
        return list(lines)
    places = _boxed(candidate)
    return [
        line for line in lines
        if not (found := [box for text, box in places if text == line])
        or not all(any(_mostly_inside(box, area) for area in areas) for box in found)
    ]


def _values_moved(first: Candidate, second: Candidate) -> bool:
    """Find numbers that changed places, such as 6 passed and 0 failed, when each number is a line of its own."""
    places = _boxed(second)
    for line, box in _boxed(first):
        value = line_value(line)
        if value is None or not any(
            line_value(other) not in (None, value) and areas_overlap(box, place) for other, place in places
        ):
            continue
        labels = [(text, area) for text, area in _boxed(first) if line_value(text) is None]
        label = min(labels, key=lambda item: _distance(box, item[1]), default=None)
        if label is not None and any(
            areas_overlap(label[1], place) and not text_changed(label[0], other) for other, place in places
        ):
            return True
    return False


def _distance(left: Box, right: Box) -> int:
    return (
        max(0, left[0] - right[2], right[0] - left[2]) + max(0, left[1] - right[3], right[1] - left[3])
    )


def _page_decides(candidate: Candidate, edit: Edit) -> bool:
    """Report whether the text of the full page is sufficient to compare a confirmed change.

    It must include a changed number. For words, it is sufficient that the page has text at the place,
    because a cursor that covers part of a word also gives a wrong text for the small area.
    """
    lines = [line for line, box in _boxed(candidate) if areas_overlap(box, edit.area)]
    words = line_words(edit.after)
    changed = words ^ line_words(edit.before)
    return any(words <= line_words(line) for line in lines) or bool(
        lines and not any(char.isdigit() for word in changed for char in word)
    )


def _certain_edits(candidate: Candidate) -> list[Edit]:
    """Leave out the word changes of a moment, because a moving cursor can cover a part of the words.

    Keep such a change if the full page has no text at its place, because then nothing else shows it.
    """
    return [
        edit for edit in candidate.edits
        if edit.control or candidate.duration >= MINIMUM_SECONDS or value_changed(edit.before, edit.after)
        or not any(areas_overlap(box, edit.area) for _, box in _boxed(candidate))
    ]


def _edits_differ(first: Candidate, second: Candidate) -> bool:
    """Two states of one page are different when a confirmed edit differs, whatever the full text says.

    For two pages, the full text decides only if it includes the place of the edit. It never includes a control.
    """
    if first.root is None or first.root != second.root:
        return any(
            edit.control or (
                not _page_decides(ours, edit) if line_words(edit.after)
                else any(line_words(edit.before) <= line_words(line) for line in theirs.ocr_lines)
            )
            for ours, theirs in ((first, second), (second, first)) for edit in _certain_edits(ours)
        )
    return any(
        not any(edit.same_place(other) and not text_changed(edit.after, other.after) for other in theirs.edits)
        for ours, theirs in ((first, second), (second, first)) for edit in _certain_edits(ours)
    )


def drop_repeats(
    candidates: Sequence[Candidate], scores: Mapping[int, Sequence[float]],
) -> tuple[tuple[Candidate, ...], list[Drop]]:
    """Join a short screen with a nearby one that shows the same text, and drop loading pages.

    The remaining image also gets the time of the joined screen, marked as a match
    of text only. A loading page shows much less text than one nearby image, and
    nothing else. A screen whose text is spread over several images is a state of its own.
    Start with the shortest screen, so that of two similar screens the longer one stays.
    """
    clear = _clear_lines(candidates, scores)
    kept = {candidate.sample_idx: candidate for candidate in candidates}
    drops = []

    def same_text(first: Candidate, second: Candidate) -> bool:
        """Compare all lines, except at the address of a link under the cursor."""
        if _edits_differ(first, second):
            return False
        areas = [area for area in map(_link_area, (first, second)) if area is not None]
        return not any(
            _outside_link(new_lines(clear[left.sample_idx], [right.ocr_lines]), left, areas)
            for left, right in ((first, second), (second, first))
        ) and not _values_moved(first, second)

    def loading(candidate: Candidate, full: Candidate) -> bool:
        lines = clear[candidate.sample_idx]
        return (
            len(lines) < LOADING_SHARE * len(clear[full.sample_idx])
            and (candidate.duration <= SHORT_SECONDS or _near(candidate, full, LOADING_GAP_SECONDS))
            and not _edits_differ(candidate, full)
            and all(ADDRESS.match(line) for line in new_lines(lines, [full.ocr_lines]))
        )

    for candidate in sorted(candidates, key=lambda item: (item.duration, item.sample_idx)):
        index = candidate.sample_idx
        candidate = kept[index]
        others = [other for other in kept.values() if other is not candidate and _near(candidate, other)]
        if candidate.duration <= SHORT_SECONDS:
            same = next((other for other in others if same_text(candidate, other)), None)
            if same is not None:
                periods = (*same.occurrences, *(
                    replace(occurrence, match_reason="same_text") for occurrence in candidate.occurrences
                ))
                kept[same.sample_idx] = replace(
                    same, occurrences=tuple(sorted(periods, key=lambda period: period.start)),
                )
                drops.append(Drop(kept.pop(index), "same_text", same.sample_idx))
                continue
        if candidate.duration <= LOADING_SECONDS:
            full = next((other for other in others if loading(candidate, other)), None)
            if full is not None:
                drops.append(Drop(kept.pop(index), "partial_page", full.sample_idx))
                continue
        kept[index] = replace(candidate, new_lines=new_lines(clear[index], [other.ocr_lines for other in others]))
    return tuple(kept.values()), drops


def apply_limit(
    candidates: Sequence[Candidate], scores: Mapping[int, Sequence[float]], limit: int,
) -> tuple[tuple[Candidate, ...], list[Drop]]:
    """Drop the images that the remaining ones replace best, until the number is within the limit.

    Compare each image with its most similar neighbor. The lines that only one of them
    shows are what a reader would lose, and the time on screen says how much that matters.
    Text that no neighbor shows counts more. The only image of a changed control stays longest,
    because no text can replace it.
    """
    clear = _clear_lines(candidates, scores)
    by_index = {candidate.sample_idx: candidate for candidate in candidates}
    kept = dict(by_index)
    dropped: list[Candidate] = []

    @cache
    def difference(first: int, second: int) -> int:
        left, right = by_index[first], by_index[second]
        return (
            len(new_lines(clear[first], [right.ocr_lines])) + len(new_lines(clear[second], [left.ocr_lines]))
            + _edits_differ(left, right)
        )

    def compared(candidate: Candidate, others: Sequence[Candidate]) -> tuple[int, int | None]:
        nearest = sorted(others, key=lambda other: abs(other.timestamp - candidate.timestamp))[:SUBSTITUTES]
        return min((
            (difference(*sorted((candidate.sample_idx, other.sample_idx))), other.sample_idx) for other in nearest
        ), default=(len(clear[candidate.sample_idx]) + 1, None))

    def loss(candidate: Candidate) -> tuple[bool, float, float, int]:
        others = [other for other in kept.values() if other is not candidate and _near(candidate, other)]
        lines = clear[candidate.sample_idx]
        alone = sum(not ADDRESS.match(line) for line in new_lines(lines, [other.ocr_lines for other in others]))
        control = any(
            edit.control and not any(edit in other.edits for other in others if other.root == candidate.root)
            for edit in candidate.edits
        )
        value = (compared(candidate, others)[0] + UNIQUE_WEIGHT * alone) * math.log2(1 + max(candidate.duration, MINIMUM_SECONDS))
        return (control, value, candidate.duration, candidate.sample_idx)

    if len(kept) > limit:
        queue = [(loss(candidate), index) for index, candidate in kept.items()]
        heapq.heapify(queue)
        while len(kept) > limit:
            _, index = heapq.heappop(queue)
            current = loss(kept[index])
            if queue and current > queue[0][0]:
                heapq.heappush(queue, (current, index))
                continue
            dropped.append(kept.pop(index))
    return tuple(kept.values()), [
        Drop(candidate, "limit", compared(candidate, [other for other in kept.values() if _near(candidate, other)])[1])
        for candidate in sorted(dropped, key=lambda candidate: candidate.sample_idx)
    ]


def possible_changes(
    screens: Sequence[Screen], uncertain: Collection[tuple[int, int]], samples: SampleTable,
) -> list[dict[str, object]]:
    """List each change that pixels show but nothing confirms, with its place."""
    changes = []
    for index, screen in enumerate(screens):
        controls = [crop.area for crop in screen.crops if crop.states]
        for position, crop in enumerate(screen.crops):
            if (index, position) in uncertain and not any(areas_overlap(crop.area, area) for area in controls):
                changes.append(_change(screen.start, screen.start, screen.end, "possible_change", area=crop.area))
            if crop.hidden_from is not None and crop.hidden_from < screen.first:
                start = samples.timestamps[crop.hidden_from]
                changes.append(_change(start, start, screen.start, "hidden_control", area=crop.area))
    return changes


def _join_repeated(changes: Sequence[dict[str, object]], gap: float = SHORT_SECONDS) -> list[dict[str, object]]:
    """Join the changes that follow each other at one place or that match one image, such as a timer.

    `times` and `periods` keep each of them, because the time between them is not evidence of a change.
    """
    joined: list[dict[str, object]] = []
    latest: list[dict[str, object]] = []
    for change in sorted(changes, key=lambda item: item["start"]):
        latest = [row for row in latest if change["start"] <= row["end"] + gap]
        row = next((
            row for row in latest if (row["reason"], row["image"]) == (change["reason"], change["image"])
            and (row["area"] is None or areas_overlap(row["area"], change["area"]))
        ), None)
        if row is None:
            row = {**change, "times": [], "periods": []}
            joined.append(row)
            latest.append(row)
        row["times"].append(change["time"])
        row["periods"].append([change["start"], change["end"]])
        row["end"] = max(row["end"], change["end"])
        if row["area"] is not None:
            row["area"] = [
                *map(min, row["area"][:2], change["area"][:2]), *map(max, row["area"][2:], change["area"][2:]),
            ]
    return joined


def _change(
    time: float, start: float, end: float, reason: str, *, image: int | None = None,
    area: Sequence[int] | None = None,
) -> dict[str, object]:
    return {
        "time": time, "start": start, "end": end, "reason": reason, "image": image,
        "area": None if area is None else list(area), "times": [time],
        "periods": [[start, end]],
    }


def unsaved_changes(
    final: Sequence[Candidate], drops: Sequence[Drop], brief: Sequence[tuple[int, int]],
    timestamps: Sequence[float], possible: Sequence[dict[str, object]] = (),
) -> list[dict[str, object]]:
    """List every period or single sample without its own image, and the reason.

    `image` is the number of a related saved image. For `same_screen` it shows the same screen.
    For `same_text` it shows the same text. For `limit` and `partial_page` it is the most similar one.
    A brief period can include a capture or a text match, which is evidence for that sample only.
    """
    numbers = {candidate.sample_idx: number for number, candidate in enumerate(final, 1)}
    others = [
        _change(period.representative_time, period.start, period.end, period.match_reason, image=number)
        for number, candidate in enumerate(final, 1) for period in candidate.occurrences
        if not period.contains(candidate.timestamp)
    ]
    points = [change for change in others if change["start"] == change["end"]]
    changes = [change for change in others if change["start"] < change["end"]]
    changes += _join_repeated(points, NEARBY_SECONDS)
    changes += [
        _change(period.representative_time, period.start, period.end, drop.reason, image=numbers.get(drop.related))
        for drop in drops if drop.reason != "same_text" for period in drop.candidate.occurrences
    ]
    known = {time for change in changes for time in change["times"]} | {candidate.timestamp for candidate in final}
    moments = []
    for first, last in brief:
        middle = (first + last) / 2
        unknown = [index for index in range(first, last + 1) if timestamps[index] not in known]
        if unknown:
            time = timestamps[min(unknown, key=lambda index: abs(index - middle))]
            moments.append(_change(time, timestamps[first], timestamps[min(last + 1, len(timestamps) - 1)], "brief"))
    changes += _join_repeated(moments)
    return sorted((*changes, *_join_repeated(possible)), key=lambda change: change["time"])
