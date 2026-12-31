"""Decide whether the text on screen really changed, in spite of OCR noise and the cursor."""

from __future__ import annotations

import io
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from keyframe.regions import SMALL_LEVEL

if TYPE_CHECKING:
    from keyframe.pipeline.screens import Crop

LOOKALIKES = str.maketrans({"o": "0", "i": "1", "l": "1", "|": "1", "s": "5", "b": "8", "z": "2"})
CLOCK = re.compile(
    r"\b\d{1,2}\s*[:.]\s*\d{2}\s*:\s*\d{2}(?:\s*(?:left|remaining|ago))?|\b\d{1,2}:\d{2}(?:\s*[ap]\.?m\b\.?)?(?:\s*(?:left|remaining|ago))?"
    r"|\b\d+\s*(?:m|h|mins?|hrs?|minutes?|hours?)\s*(?:left|remaining|ago)\b"
    r"|\b\d+\s*(?:s|secs?|seconds?)\b(?:\s*(?:left|remaining|ago)\b)?"
)
NUMBER = re.compile(r"(?<![a-z])[oil|]?(?:\d[oilsbz|]*)+(?![a-z])|\b[o]{1,2}(?=\d)")
WORD = re.compile(r"\d+|[^\W\d_]+")
SIMILAR = 0.7
OPPOSITES = {"un", "in", "im", "dis", "non", "not", "de"}
ENDINGS = {"d", "ed", "ing"}
NEGATIONS = {"no", "not", "non", "un"}
AMOUNT = re.compile(r"(?:(?<![\w)\]])(?<!\d\s)([-−–]))?[$€£]?(?<![\d.,])(\d[\d.,]*)")
VALUE = re.compile(r"([-−–+]?)[$€£]?(\d{1,6})%?")
IDENTIFIER = re.compile(r"[^\W_]+(?:[-_./#][^\W_]+)*")
SHORT_LETTERS = 4
WORDLESS_SIZE = 128
WORDLESS_DETAIL = 12.0
WORDLESS_MARKS = 0.4
MOVED_SCORE = 0.85
MOVED_SIZE = 8
MOVED_PIXELS = 1
NUDGE_PIXELS = 2
NUDGE_SHARE = 0.5
FILL_MARGIN = 6
FILLED_SHARE = 0.5
CURSOR_SIZE = (40, 48)
CONTROL_SIZE = (48, 20)
SHADE_SHARE = 0.6
WORD_MARGIN = 4
MIN_SCORE = 0.7
SHEET = (1600, 1800)
GUTTER = 24


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple[int, int, int, int]


@lru_cache(maxsize=1 << 17)
def _tokens(text: str) -> tuple[str, ...]:
    text = NUMBER.sub(lambda match: match.group().translate(LOOKALIKES), CLOCK.sub(" ", text.casefold()))
    return tuple(WORD.findall(re.sub(r"(?<!\w)o(?!\w)", "0", text)))


def _words(text: str) -> Counter[str]:
    return Counter(_tokens(text))


def _fold(word: str) -> str:
    return word.translate(LOOKALIKES)


@lru_cache(maxsize=1 << 18)
def _same_word(left: str, right: str) -> bool:
    if _fold(left) == _fold(right):
        return True
    if left.isdigit() or right.isdigit():
        return False
    short, long = sorted((left, right), key=len)
    if len(short) >= 4 and (
        (long.startswith(short) and long[len(short):] in ENDINGS)
        or (long.endswith(short) and long[:-len(short)] in OPPOSITES)
    ):
        return False
    return SequenceMatcher(None, _fold(left), _fold(right)).ratio() >= SIMILAR


def _labels(tokens: Sequence[str], *, number_first: bool) -> Counter[tuple[str, tuple[str, ...]]]:
    """Pair each number with the words after it, or with the words before it."""
    pairs: list[tuple[str, tuple[str, ...]]] = []
    words: list[str] = []
    for token in reversed(tokens) if number_first else tokens:
        if token.isdigit():
            pairs.append((token, tuple(map(_fold, words))))
            words = []
        else:
            words.append(token)
    return Counter(pairs)


def _reordered(before: str, after: str) -> tuple[list[str], list[str]]:
    """Find values that changed places: the same numbers and words, but in other pairs.

    OCR can return the lines of a page in another order. Then the words move with
    their numbers, so only one of the two sequences may differ. When a word occurs
    twice, the numbers must have other labels, whether the labels come first or last.
    """
    left, right = _tokens(before), _tokens(after)
    if [token.isdigit() for token in left] != [token.isdigit() for token in right]:
        return [], []
    numbers, words = ([[token for token in side if token.isdigit() is digits] for side in (left, right)]
                      for digits in (True, False))
    same_words = all(_same_word(one, other) for one, other in zip(*words, strict=True))
    if len(set(words[0])) < len(words[0]) and any(
        _labels(left, number_first=first) == _labels(right, number_first=first) for first in (True, False)
    ):
        return [], []
    if words[0] and same_words and numbers[0] != numbers[1] and Counter(numbers[0]) == Counter(numbers[1]):
        return numbers[0], numbers[1]
    if numbers[0] and numbers[0] == numbers[1] and not same_words and Counter(words[0]) == Counter(words[1]):
        return words[0], words[1]
    return [], []


def _signed(before: str, after: str) -> tuple[list[str], list[str]]:
    """Find an amount that became negative, or positive. A dash after a word or a number is no sign."""
    negative, total = [], []
    for text in (before, after):
        amounts = AMOUNT.findall(CLOCK.sub(" ", text))
        negative.append(Counter(amount.rstrip(".,") for sign, amount in amounts if sign))
        total.append(Counter(amount.rstrip(".,") for _, amount in amounts))
    for amount in total[0].keys() & total[1].keys():
        if total[0][amount] == total[1][amount] and negative[0][amount] != negative[1][amount]:
            pair = [f"-{amount}"], [amount]
            return pair if negative[0][amount] else pair[::-1]
    return [], []


def _negated(text: str) -> Counter[str]:
    tokens = _tokens(text)
    return Counter(_fold(word) for negation, word in zip(tokens, tokens[1:]) if negation in NEGATIONS)


def _opposed(before: str, after: str) -> tuple[list[str], list[str]]:
    """Find a status that became its opposite, such as active and inactive, or linked and not linked."""
    left, right = _words(before), _words(after)
    for one in (left - right).elements():
        for other in (right - left).elements():
            short, long = sorted((one, other), key=len)
            if len(short) >= 4 and long.endswith(short) and long[:-len(short)] in OPPOSITES:
                return [one], [other]
    negated = _negated(before), _negated(after)
    if negated[0] != negated[1]:
        shown = {_fold(word) for word in left}, {_fold(word) for word in right}
        for index, word in ((0, next(iter(negated[0] - negated[1]), "")), (1, next(iter(negated[1] - negated[0]), ""))):
            if word and word in shown[1 - index]:
                pair = [f"not {word}"], [word]
                return pair if index == 0 else pair[::-1]
    return [], []


@lru_cache(maxsize=1 << 16)
def _identifiers(text: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Return the letters and digits of each structured identifier, such as AB-100."""
    found = {}
    for match in IDENTIFIER.finditer(CLOCK.sub(" ", text.casefold())):
        parts = WORD.findall(match.group())
        digits = "".join(part.translate(LOOKALIKES) for part in parts if part.isdigit())
        letters = tuple(part for part in parts if not part.isdigit())
        if digits and letters:
            found[match.group()] = digits, letters
    return found


def _renamed(before: str, after: str) -> tuple[list[str], list[str]]:
    """Find an identifier with other letters. One different letter in a long word is OCR noise."""
    left, right = _identifiers(before), _identifiers(after)
    known = {_letters(name) for name in left} & {_letters(name) for name in right}
    for one, (digits, letters) in left.items():
        for other, (digits_after, letters_after) in right.items():
            if digits != digits_after or len(letters) != len(letters_after):
                continue
            if _letters(one) in known or _letters(other) in known:
                continue
            if any(
                _fold(a) != _fold(b) and min(len(a), len(b)) < SHORT_LETTERS and len(a) == len(b)
                for a, b in zip(letters, letters_after)
            ):
                return [one], [other]
    return [], []


def _without_lookalikes(before: str, after: str) -> tuple[str, str]:
    """Leave out the words that differ only in letters and digits that OCR confuses."""
    left, right = before.split(), after.split()
    shared = Counter(map(_letters, left)) & Counter(map(_letters, right))
    shared = {word for word in shared if len(word) >= 3 and not word.isdigit()}
    return tuple(" ".join(word for word in side if _letters(word) not in shared) for side in (left, right))


def text_changes(before: str, after: str) -> tuple[list[str], list[str]]:
    """Return the removed and added words that OCR noise and running clocks do not explain."""
    for find in (_opposed, _reordered, _renamed, _signed):
        found = find(before, after)
        if any(found):
            return found
    before, after = _without_lookalikes(before, after)
    left, right = _words(before), _words(after)
    removed, added = list((left - right).elements()), list((right - left).elements())
    for word in list(removed):
        match = next((other for other in added if _same_word(word, other)), None)
        if match is not None:
            removed.remove(word)
            added.remove(match)
    joined = [_fold("".join(WORD.findall(text.casefold()))) for text in (before, after)]

    def real(word: str, other_side: str) -> bool:
        return word.isdigit() or (len(word) >= 3 and _fold(word) not in other_side)

    return (
        [word for word in removed if real(word, joined[1])],
        [word for word in added if real(word, joined[0])],
    )


@lru_cache(maxsize=1 << 19)
def text_changed(before: str, after: str) -> bool:
    return any(text_changes(before, after))


@lru_cache(maxsize=1 << 16)
def value_changed(before: str, after: str) -> bool:
    """Report a new number in place of another, a status that became its opposite, or values that changed places.

    A cursor that covers part of a text for a moment does not cause these.
    """
    if any(any(find(before, after)) for find in (_opposed, _reordered, _signed)):
        return True
    removed, added = text_changes(before, after)
    return any(word.isdigit() for word in removed) and any(word.isdigit() for word in added)


def only_clock_changed(before: str, after: str) -> bool:
    """Report a running clock or countdown, so that later changes in its area need no OCR."""
    clocks = [CLOCK.findall(text.casefold()) for text in (before, after)]
    return bool(all(clocks) and clocks[0] != clocks[1] and not text_changed(before, after))


def _touched(lines: Iterable[Line], area: tuple[int, int, int, int]) -> str:
    """Keep the words at the changed pixels. Assume letters of equal width in a line."""
    left, top, right, bottom = area
    kept = []
    for line in lines:
        x0, y0, x1, y1 = line.box
        if min(bottom, y1) - max(top, y0) < 3:
            continue
        clocks = [match.span() for match in CLOCK.finditer(line.text.casefold())]
        width = (x1 - x0) / max(1, len(line.text))
        for match in re.finditer(r"\S+", line.text):
            start, end = next(
                (span for span in clocks if span[0] < match.end() and match.start() < span[1]),
                match.span(),
            )
            if x0 + start * width <= right + WORD_MARGIN and x0 + end * width >= left - WORD_MARGIN:
                kept.append(match.group())
    return " ".join(kept)


def area_changed(area: tuple[int, int, int, int], before: str, after: str) -> bool:
    """Decide for the text at one changed area. The cursor alone can hide a word there."""
    if any(any(find(before, after)) for find in (_opposed, _reordered, _renamed, _signed)):
        return True
    removed, added = text_changes(before, after)
    if not removed and not added:
        return False
    if any(word.isdigit() for word in removed + added):
        return True
    if area[2] - area[0] > CURSOR_SIZE[0] or area[3] - area[1] > CURSOR_SIZE[1]:
        return True
    if not removed or not added:
        return False
    left, right = _fold("".join(removed)), _fold("".join(added))
    return SequenceMatcher(None, left, right).find_longest_match().size < 2


def shade_change(area: tuple[int, int, int, int], before: np.ndarray, after: np.ndarray) -> tuple[str, str] | None:
    """Name the shades of a control that changed between enabled and disabled, or on and off."""
    left, top, right, bottom = area
    if right - left < CONTROL_SIZE[0] or bottom - top < CONTROL_SIZE[1]:
        return None
    old, new = (image[top:bottom, left:right].astype(np.int16) for image in (before, after))
    delta = new - old
    if (np.abs(delta) > SMALL_LEVEL).mean() < SHADE_SHARE:
        return None
    return ("dark", "light") if np.median(delta) > 0 else ("light", "dark")


def read_images(images: Sequence[np.ndarray], predict: Callable[[Image.Image], Any]) -> list[list[Line]]:
    """Read many small images with few OCR calls, by placing them on shared sheets."""
    results: list[list[Line]] = [[] for _ in images]
    order = sorted(range(len(images)), key=lambda index: images[index].shape[0])
    sheets: list[list[tuple[int, int, int]]] = [[]]
    x = y = GUTTER
    row = 0
    for index in order:
        height, width = images[index].shape[:2]
        if x > GUTTER and x + width + GUTTER > SHEET[0]:
            x, y, row = GUTTER, y + row + GUTTER, 0
        if sheets[-1] and y + height + GUTTER > SHEET[1]:
            sheets.append([])
            x, y, row = GUTTER, GUTTER, 0
        sheets[-1].append((index, x, y))
        x += width + GUTTER
        row = max(row, height)
    for sheet in sheets:
        if not sheet:
            continue
        width = max(x + images[index].shape[1] for index, x, _ in sheet) + GUTTER
        height = max(y + images[index].shape[0] for index, _, y in sheet) + GUTTER
        canvas = np.full((height, width), 255, np.uint8)
        for index, x, y in sheet:
            rows, columns = images[index].shape[:2]
            canvas[y:y + rows, x:x + columns] = images[index]
        for item in predict(Image.fromarray(canvas).convert("RGB")) or ():
            if float(item["score"]) <= MIN_SCORE or not item.get("box"):
                continue
            left, top, right, bottom = item["box"]
            middle = (left + right) / 2, (top + bottom) / 2
            for index, x, y in sheet:
                rows, columns = images[index].shape[:2]
                if x <= middle[0] < x + columns and y <= middle[1] < y + rows:
                    results[index].append(Line(str(item["text"]), (left - x, top - y, right - x, bottom - y)))
                    break
    return results


def _inside(area: tuple[int, int, int, int], clock: tuple[int, int, int, int], margin: int = 24) -> bool:
    return (
        area[0] >= clock[0] - margin and area[1] >= clock[1] - margin
        and area[2] <= clock[2] + margin and area[3] <= clock[3] + margin
    )


def _wordless_change(area: tuple[int, int, int, int], images: Sequence[np.ndarray]) -> bool:
    """Report an icon that became another icon.

    The cursor arrives or leaves, so its marks are on one side only. Or it moves
    a little, so the same shape is on both sides at another place.
    """
    left, top, right, bottom = area
    if max(right - left, bottom - top) > WORDLESS_SIZE:
        return False
    before, after = (image[top:bottom, left:right].astype(np.float32) for image in images)
    if min(before.std(), after.std()) < WORDLESS_DETAIL:
        return False
    if _filled(area, images):
        return True
    changed = np.abs(before - after) > SMALL_LEVEL
    if max(before[changed].std(), after[changed].std()) < WORDLESS_DETAIL:
        return False
    marks = [(np.abs(side - np.median(side)) > SMALL_LEVEL)[changed].mean() for side in (before, after)]
    return (
        bool(min(marks) >= WORDLESS_MARKS * max(marks))
        and not _moved(before, after) and not _nudged(area, images, changed)
    )


def _nudged(area: tuple[int, int, int, int], images: Sequence[np.ndarray], changed: np.ndarray) -> bool:
    """Report a line that moved by a pixel or two, as when a timer beside it changes its width."""
    left, top, right, bottom = area
    before, after = (np.pad(image, NUDGE_PIXELS, mode="edge").astype(np.int16) for image in images)
    new = after[top + NUDGE_PIXELS:bottom + NUDGE_PIXELS, left + NUDGE_PIXELS:right + NUDGE_PIXELS]
    remaining = min(
        (np.abs(before[y:y + bottom - top, x:x + right - left] - new) > SMALL_LEVEL).mean()
        for y in range(top, top + 2 * NUDGE_PIXELS + 1) for x in range(left, left + 2 * NUDGE_PIXELS + 1)
    )
    return bool(remaining <= NUDGE_SHARE * changed.mean())


def _filled(area: tuple[int, int, int, int], images: Sequence[np.ndarray]) -> bool:
    """Report an outline that became full, or empty. Its closed outline holds most changed pixels."""
    import cv2

    left, top, right, bottom = area
    view = np.s_[max(0, top - FILL_MARGIN):bottom + FILL_MARGIN, max(0, left - FILL_MARGIN):right + FILL_MARGIN]
    before, after = (image[view].astype(np.int16) for image in images)
    changed = np.abs(before - after) > SMALL_LEVEL
    for side in (before, after):
        plain = (np.abs(side - np.median(side)) <= SMALL_LEVEL).astype(np.uint8)
        plain = np.pad(plain, 1, constant_values=1)
        cv2.floodFill(plain, None, (0, 0), 2, flags=4)
        if (plain[1:-1, 1:-1] == 1)[changed].mean() >= FILLED_SHARE:
            return True
    return False


def _moved(before: np.ndarray, after: np.ndarray) -> bool:
    """Report a change that a shift of one shape explains. Part of the shape can be out of view."""
    import cv2

    marks = (np.abs(after - np.median(after)) > SMALL_LEVEL) & (np.abs(before - after) > SMALL_LEVEL)
    _, _, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    x, y, width, height, _ = max(stats[1:], key=lambda part: part[4], default=(0,) * 5)
    if min(width, height) < MOVED_SIZE:
        return False
    for left, top in ((x, y), (x + width // 4, y), (x, y + height // 4), (x + width // 4, y + height // 4)):
        part = after[top:top + height * 3 // 4, left:left + width * 3 // 4]
        if part.std() < WORDLESS_DETAIL:
            continue
        _, score, _, place = cv2.minMaxLoc(cv2.matchTemplate(before, part, cv2.TM_CCOEFF_NORMED))
        if score >= MOVED_SCORE and max(abs(place[0] - left), abs(place[1] - top)) >= MOVED_PIXELS:
            return True
    return False


def changed_crops(crops: Sequence[Crop], predict: Callable[[Image.Image], Any]) -> dict[int, tuple[str, str]]:
    """Return the state before and after each crop that has a confirmed change."""
    return read_changes(crops, predict)[0]


def read_changes(
    crops: Sequence[Crop], predict: Callable[[Image.Image], Any],
) -> tuple[dict[int, tuple[str, str]], set[int]]:
    """Return the confirmed changes, and the crops with a possible change that has no text.

    Read each place once first. Later changes at a place that holds a clock need no OCR.
    """
    uncertain: set[int] = set()
    clocks: list[tuple[int, int, int, int]] = []
    results: dict[int, tuple[str, str]] = {}
    seen: set[tuple[int, ...]] = set()
    rounds: tuple[list[int], list[int]] = ([], [])
    for index, crop in enumerate(crops):
        if crop.states:
            results[index] = crop.states
            continue
        place = tuple(value // 32 for value in crop.area[:2])
        rounds[place in seen].append(index)
        seen.add(place)
    for indexes in rounds:
        indexes = [index for index in indexes if not any(_inside(crops[index].area, clock) for clock in clocks)]
        images = [
            np.asarray(Image.open(io.BytesIO(data)))
            for index in indexes for data in (crops[index].before, crops[index].after)
        ]
        lines = read_images(images, predict)
        for position, index in enumerate(indexes):
            crop = crops[index]
            before, after = (_touched(lines[2 * position + side], crop.local_area) for side in (0, 1))
            if area_changed(crop.local_area, before, after):
                results[index] = before, after
            elif only_clock_changed(before, after):
                clocks.append(crop.area)
            elif before and after:
                shades = shade_change(crop.local_area, images[2 * position], images[2 * position + 1])
                if shades:
                    results[index] = f"{before} {shades[0]}", f"{after} {shades[1]}"
            elif not before and not after and _wordless_change(
                crop.local_area, images[2 * position:2 * position + 2],
            ):
                uncertain.add(index)
    return results, uncertain


@lru_cache(maxsize=65536)
def line_words(text: str) -> frozenset[str]:
    return frozenset(_fold(word) for word in _words(text))


@lru_cache(maxsize=65536)
def _letters(text: str) -> str:
    return _fold("".join(WORD.findall(text.casefold())))


def line_value(line: str) -> str | None:
    """Return the number of a line with one number only. Compare it by value and by count, because it has no label."""
    match = VALUE.fullmatch(line.strip())
    return match and ("-" if match[1] in "-−–" and match[1] else "") + match[2]


def new_lines(lines: Sequence[str], others: Sequence[Sequence[str]]) -> tuple[str, ...]:
    """Return the lines that none of the other screens show, in spite of OCR noise."""
    known = {line for other in others for line in other}
    values = [Counter(map(line_value, other)) for other in others]
    own = Counter(map(line_value, lines))
    pages = ["".join(_letters(line) for line in other) for other in others]
    result = []
    for line in lines:
        words, letters, value = line_words(line), _letters(line), line_value(line)
        if value is not None:
            if all(own[value] > other[value] for other in values) and line not in result:
                result.append(line)
            continue
        if line in known or not words or len(line.strip()) < 3:
            continue
        if len(letters) >= 8 and any(letters in page for page in pages) and not any(
            text_changed(line, other) for other in known if line_words(other) == words
        ):
            continue
        similar = (
            other for other in known
            if 2 * len(words & line_words(other)) >= len(words)
            or (len(words) <= 2 and abs(len(other) - len(line)) <= 3)
        )
        if all(text_changed(line, other) for other in similar):
            result.append(line)
    return tuple(result)
