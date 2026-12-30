"""Find the stable screens of a recording while it is sampled.

One comparison decides everything: large changes by region, and small changes by
native pixels in 128-pixel tiles. Small changes that persist are kept as crops
from before and after, so that OCR can decide later if the text really changed.
A checkbox, radio button or switch needs no text and no wait: its pixels decide.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from keyframe.pipeline.controls import Control, ControlChange, ControlReader, control_changes
from keyframe.regions import (
    GRID_H, GRID_W, LARGE_CHANGE, SMALL_LEVEL, SMALL_PIXELS, TILE,
    region_change, tile_change_counts, tile_differences,
)

ROWS, COLUMNS = GRID_H // TILE, GRID_W // TILE
MINIMUM_SECONDS = 1.0
MANY_TILES = 33
BUSY_SAMPLES = 120
BUSY_MINIMUM_SAMPLES = 40
BUSY_SHARE = 0.45
BUSY_QUIET_SAMPLES = 4
RECENT_SCREENS = 256
EARLIER_VIEWS = 8
STILL_TILES = 3
POPUP_RESTORED_SHARE = 0.75
CROP_MARGIN = (20, 110)


@dataclass(frozen=True)
class Crop:
    """The surroundings of a changed area, before and after, as lossless PNG data.

    `states` names the states of a control that changed. Such a change is certain without OCR.
    `hidden_from` is the first sample at which something covered that control before the change.
    """

    area: tuple[int, int, int, int]
    before: bytes
    after: bytes
    origin: tuple[int, int] = (0, 0)
    states: tuple[str, str] | None = None
    hidden_from: int | None = None

    @property
    def local_area(self) -> tuple[int, int, int, int]:
        """The changed area in the coordinates of the two images."""
        left, top = self.origin
        return self.area[0] - left, self.area[1] - top, self.area[2] - left, self.area[3] - top


@dataclass(frozen=True)
class Screen:
    """One stable period. `base` is an earlier screen that differs only in `crops`.

    `clear` is False when something covers a control in each sample of the period.
    """

    first: int
    last: int
    start: float
    end: float
    sample: int
    base: int | None = None
    crops: tuple[Crop, ...] = ()
    clear: bool = True

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Edit:
    """A confirmed change of text, or of a control, at one place."""

    area: tuple[int, int, int, int]
    before: str
    after: str
    control: bool = False

    def same_place(self, other: Edit) -> bool:
        return self.control == other.control and areas_overlap(self.area, other.area)


@dataclass(frozen=True)
class ScreenGroup:
    """A distinct screen, and each period in which it was visible.

    `root` is the first screen of the same page. `edits` are the confirmed differences from it.
    Two groups with the same root and different edits are different states, whatever their text.
    """

    sample: int
    periods: tuple[Screen, ...]
    root: int = 0
    edits: tuple[Edit, ...] = ()

    @property
    def duration(self) -> float:
        return sum(period.duration for period in self.periods)


@dataclass
class _Open:
    first: int
    start: float
    base: int | None = None
    crops: tuple[Crop, ...] = ()
    number: int | None = None


@dataclass
class _Popup:
    """The clearest brief state since the last stable screen, until that screen returns."""

    first: int
    stop: int
    gray: np.ndarray
    sig: np.ndarray
    change: float


@dataclass
class ScreenTracker:
    """Observe samples in order. Keep only a few native images at any time."""

    screens: list[Screen] = field(default_factory=list)
    brief: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._previous: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._settled: np.ndarray | None = None
        self._open: _Open | None = None
        self._stable_sig: np.ndarray | None = None
        self._popup: _Popup | None = None
        self._quiet = np.zeros((ROWS, COLUMNS), np.int32)
        self._unchecked = np.zeros((ROWS, COLUMNS), bool)
        self._changed_from = np.zeros((ROWS, COLUMNS), np.int32)
        self._busy = np.zeros((ROWS, COLUMNS), bool)
        self._history: deque[np.ndarray] = deque()
        self._busy_count = np.zeros((ROWS, COLUMNS), np.int32)
        self._recent: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._opening: list[tuple[np.ndarray, np.ndarray]] = []
        self._page_first = 0
        self._times: list[float] = []
        self._motion: list[int] = []
        self._covered: list[bool] = []
        self._controls = ControlReader()

    def observe(self, seconds: float, gray: np.ndarray, sig: np.ndarray) -> None:
        index = len(self._times)
        self._times.append(seconds)
        self._motion.append(0)
        self._covered.append(False)
        if self._previous is None or self._previous.shape != gray.shape:
            if self._open is not None:
                self._close(index)
            self._recent.clear()
            self._controls.clear()
            self._restart(index, gray, sig)
            self._previous = gray
            return
        before = self._previous
        changed = tile_change_counts(before, gray) >= SMALL_PIXELS
        self._previous = gray
        self._quiet = np.where(changed, 0, self._quiet + 1)
        unchecked = self._unchecked
        self._unchecked = unchecked | changed
        self._changed_from[changed & ~unchecked] = index
        busy = self._busy = self._update_busy(changed)
        current = self._open
        moving = self._motion[index] = int(changed[~busy].sum())
        controls = []
        if 0 < moving < MANY_TILES:
            controls = self._controls.observe(index, before, gray, self._last_clear_state, changed & ~busy)
        elif moving:
            self._controls.clear()
        self._covered[index] = self._controls.covered
        for control in controls:
            if control.hidden_from is not None:
                self._covered[control.hidden_from:index] = [True] * (index - control.hidden_from)
        if region_change(self._reference, sig, busy) >= LARGE_CHANGE:
            self._split_last_change(index, before, unchecked & ~busy)
            if controls and current.number is None:
                self._recognize(before, self._reference, busy)
            previous = self._open.number
            self._close(index, busy)
            self._restart(index, gray, sig)
            if controls:
                self._recognize(gray, sig, busy)
                if self._open.base in (None, previous):
                    seen = [crop.area for crop in self._open.crops if crop.states]
                    self._open.crops += _control_crops(before, gray, [
                        control for control in controls if not any(areas_overlap(control.area, area) for area in seen)
                    ])
            else:
                self._recall_popup(index, sig, busy)
            return
        if controls:
            self._split_at_controls(index, before, gray, sig, busy, controls)
            return
        needed = self._samples_for_minimum()
        if current.number is None:
            if index - current.first >= needed:
                self._split_opening(gray, busy)
                self._recognize(gray, sig, busy)
            else:
                self._settled = gray
                self._opening.append((gray, sig))
            return

        stable = self._unchecked & (self._quiet >= needed) & ~busy
        if not stable.any():
            return
        self._unchecked &= ~stable
        differs = stable & (tile_change_counts(self._settled, gray) >= SMALL_PIXELS)
        if not differs.any():
            return
        start = index - needed
        if start <= current.first:
            current.crops += _crops(self._settled, gray, differs)
            self._remember(current.number, gray, sig)
            self._settled = _replace_tiles(self._settled, gray, differs)
            return
        if differs.sum() >= MANY_TILES:
            self._close(start, busy)
            self._restart(start, gray, sig)
            self._recognize(gray, sig, busy)
            return
        crops = _crops(self._settled, gray, differs)
        base = current.number
        self._close(start, busy)
        self._open = _Open(start, self._times[start], base, crops)
        self._open.number = self._store(gray, sig)
        self._settled = _replace_tiles(self._settled, gray, differs)

    def finish(self, end: float) -> None:
        if self._open is not None:
            self._times.append(end)
            stop = len(self._times) - 1
            self._split_last_change(stop, self._previous, self._unchecked & ~self._busy)
            self._close(stop)
            self._times.pop()
        self._previous = self._reference = self._settled = self._open = None
        self._recent.clear()

    def _samples_for_minimum(self) -> int:
        recent = self._times[-9:]
        step = (recent[-1] - recent[0]) / max(1, len(recent) - 1)
        return max(1, round(MINIMUM_SECONDS / step) - 1) if step > 0 else 1

    def _update_busy(self, changed: np.ndarray) -> np.ndarray:
        self._history.append(changed)
        self._busy_count += changed
        if len(self._history) > BUSY_SAMPLES:
            self._busy_count -= self._history.popleft()
        if len(self._history) < BUSY_MINIMUM_SAMPLES:
            return np.zeros_like(changed)
        return (self._busy_count >= BUSY_SHARE * len(self._history)) & (self._quiet < BUSY_QUIET_SAMPLES)

    def _restart(self, index: int, gray: np.ndarray, sig: np.ndarray) -> None:
        self._open = _Open(index, self._times[index])
        self._reference = sig
        self._settled = gray
        self._opening = [(gray, sig)]
        self._page_first = len(self.screens)

    def _split_opening(self, gray: np.ndarray, busy: np.ndarray) -> None:
        """Give the first samples of a new screen a period of their own if they differ from the settled view."""
        first = self._open.first
        for at, (early, sig) in reversed(list(enumerate(self._opening, first))):
            differs = (tile_change_counts(early, gray) >= SMALL_PIXELS) & ~busy
            if not differs.any():
                continue
            self._settled = early
            if differs.sum() < MANY_TILES:
                self._recognize(early, sig, busy)
            self._close(at + 1, busy)
            self._open = _Open(at + 1, self._times[at + 1])
            return

    def _last_clear_state(self, control: Control) -> tuple[str, int] | None:
        """Read a control in the last view of this page that shows it, and find when something covered it."""
        state = control.read(self._settled)
        height, width = self._settled.shape
        if state is not None:
            left, top, right, bottom = control.box
            tiles = np.s_[top * ROWS // height:(bottom - 1) * ROWS // height + 1,
                          left * COLUMNS // width:(right - 1) * COLUMNS // width + 1]
            return state, int(self._changed_from[tiles][self._unchecked[tiles]].min(initial=len(self._times) - 1))
        later = self._open.first
        known = len(self.screens) if self._open.number is None else self._open.number
        for number in range(known - 1, max(self._page_first, known - EARLIER_VIEWS) - 1, -1):
            if number not in self._recent:
                break
            state = control.read(cv2.imdecode(self._recent[number][1], cv2.IMREAD_GRAYSCALE))
            if state is not None:
                return state, later
            later = self.screens[number].first
        return None

    def _recall_popup(self, index: int, sig: np.ndarray, busy: np.ndarray) -> None:
        """Keep a brief state as a screen when the area that it covered comes back."""
        popup = self._popup
        if popup is None:
            return
        covered = (tile_differences(self._stable_sig, popup.sig) >= LARGE_CHANGE) & ~busy
        restored = tile_differences(self._stable_sig, sig) < LARGE_CHANGE
        if not covered.any() or restored[covered].mean() < POPUP_RESTORED_SHARE:
            return
        after = self._open
        self._popup = None
        self.brief = [period for period in self.brief if period[0] != popup.first]
        self._open = _Open(popup.first, self._times[popup.first])
        settled = self._settled
        self._recognize(popup.gray, popup.sig, busy)
        self._close(popup.stop, busy)
        self._open, self._settled = after, settled
        self._reference = self._stable_sig = sig
        self._page_first = len(self.screens)

    def _split_last_change(self, index: int, gray: np.ndarray, tiles: np.ndarray) -> None:
        """Keep a small change that was still too new to check when the next screen came."""
        current = self._open
        start = index - 1
        if current.number is None or start <= current.first or not tiles.any():
            return
        differs = tiles & (tile_change_counts(self._settled, gray) >= SMALL_PIXELS)
        if not differs.any():
            return
        if differs.sum() >= MANY_TILES:
            self._close(start)
            self._open, self._settled = _Open(start, self._times[start]), gray
            return
        crops, base, sig = _crops(self._settled, gray, differs), current.number, self._reference
        self._close(start)
        self._open = _Open(start, self._times[start], base, crops)
        self._open.number = self._store(gray, sig)

    def _split_at_controls(
        self, index: int, before: np.ndarray, gray: np.ndarray, sig: np.ndarray, busy: np.ndarray,
        controls: list[ControlChange],
    ) -> None:
        """Start a new period at once. A person can change a control again before the next second."""
        if self._open.number is None:
            self._recognize(before, self._reference, busy)
        base = self._open.number
        crops = _control_crops(before, gray, controls)
        self._close(index, busy)
        self._open = _Open(index, self._times[index], base, crops)
        self._open.number = self._store(gray, sig)
        self._settled = self._settled.copy()
        for left, top, right, bottom in (control.area for control in controls):
            self._settled[top:bottom, left:right] = gray[top:bottom, left:right]

    def _store(self, gray: np.ndarray, sig: np.ndarray) -> int:
        number = len(self.screens)
        self.screens.append(None)
        self._remember(number, gray, sig)
        return number

    def _remember(self, number: int, gray: np.ndarray, sig: np.ndarray) -> None:
        _, data = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self._recent[number] = (sig, data)
        if len(self._recent) > RECENT_SCREENS:
            self._recent.popitem(last=False)

    def _recognize(self, gray: np.ndarray, sig: np.ndarray, busy: np.ndarray) -> None:
        """Compare a new stable screen with the most similar recent one."""
        current = self._open
        scores = [(region_change(old, sig, busy), number) for number, (old, _) in self._recent.items()]
        for score, number in sorted(scores)[:3]:
            if score >= LARGE_CHANGE:
                break
            old = cv2.imdecode(self._recent[number][1], cv2.IMREAD_GRAYSCALE)
            differs = (tile_change_counts(old, gray) >= SMALL_PIXELS) & ~busy
            if differs.sum() < MANY_TILES:
                current.base = number
                current.crops = _crops(old, gray, differs) + _control_crops(
                    old, gray, control_changes(old, gray, differs),
                )
                break
        current.number = self._store(gray, sig)
        self._reference = sig
        self._settled = gray
        self._unchecked[:] = False

    def _close(self, stop: int, busy: np.ndarray | None = None) -> None:
        """End the open period before sample `stop`."""
        current = self._open
        start, end = current.start, self._times[stop]
        if current.number is None:
            self.brief.append((current.first, stop - 1))
            if self._stable_sig is not None:
                change = region_change(self._stable_sig, self._reference, busy)
                if self._popup is None or change > self._popup.change:
                    self._popup = _Popup(current.first, stop, self._settled, self._reference, change)
            return
        self._stable_sig, self._popup = self._reference, None
        sample = self._clearest(current.first, stop)
        self.screens[current.number] = Screen(
            current.first, stop - 1, start, end, sample, current.base, current.crops, not self._covered[sample],
        )

    def _clearest(self, first: int, stop: int) -> int:
        """Choose a sample that covers no control and that does not move. Of equal ones, take the middle one."""
        def unclear(at: int) -> tuple[bool, int, float]:
            arrives = self._motion[at] if at > first else 0
            leaves = self._motion[at + 1] if at + 1 < stop else 0
            moving = max(arrives, leaves)
            return self._covered[at], min(moving, 1) if moving <= STILL_TILES else moving, abs(at - (first + stop - 1) / 2)

        return min(range(first, stop), key=unclear)


def _replace_tiles(old: np.ndarray, new: np.ndarray, tiles: np.ndarray) -> np.ndarray:
    merged = old.copy()
    height, width = old.shape
    for row, column in np.argwhere(tiles):
        area = np.s_[row * height // ROWS:(row + 1) * height // ROWS,
                     column * width // COLUMNS:(column + 1) * width // COLUMNS]
        merged[area] = new[area]
    return merged


def _cut(before: np.ndarray, after: np.ndarray, area: tuple[int, int, int, int], **details) -> Crop:
    height, width = before.shape
    x0, y0, x1, y1 = area
    top, left = max(0, y0 - CROP_MARGIN[0]), max(0, x0 - CROP_MARGIN[1])
    surroundings = np.s_[top:min(height, y1 + CROP_MARGIN[0]), left:min(width, x1 + CROP_MARGIN[1])]
    return Crop(area, *(
        cv2.imencode(".png", image[surroundings], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        for image in (before, after)
    ), origin=(left, top), **details)


def _control_crops(before: np.ndarray, after: np.ndarray, controls: list[ControlChange]) -> tuple[Crop, ...]:
    return tuple(
        _cut(before, after, control.area, states=(control.before, control.after), hidden_from=control.hidden_from)
        for control in controls
    )


def _crops(before: np.ndarray, after: np.ndarray, tiles: np.ndarray) -> tuple[Crop, ...]:
    """Cut out each connected group of changed tiles, with room for the whole word."""
    height, width = before.shape
    count, labels = cv2.connectedComponents(tiles.astype(np.uint8), connectivity=8)
    crops = []
    for label in range(1, count):
        rows, columns = np.nonzero(labels == label)
        top, bottom = rows.min() * height // ROWS, (rows.max() + 1) * height // ROWS
        left, right = columns.min() * width // COLUMNS, (columns.max() + 1) * width // COLUMNS
        changed = cv2.absdiff(before[top:bottom, left:right], after[top:bottom, left:right]) > SMALL_LEVEL
        ys, xs = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
        if not ys.size:
            continue
        x0, x1, y0, y1 = (int(value) for value in (left + xs[0], left + xs[-1] + 1, top + ys[0], top + ys[-1] + 1))
        crops.append(_cut(before, after, (x0, y0, x1, y1)))
    return tuple(crops)


def areas_overlap(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> bool:
    return left[0] < right[2] and right[0] < left[2] and left[1] < right[3] and right[1] < left[3]


def _apply(edits: tuple[Edit, ...], new: Edit, differs: Callable[[str, str], bool]) -> tuple[Edit, ...]:
    """Add a text change to those since the root screen. Drop it if it restores the first text."""
    old = next((edit for edit in edits if edit.same_place(new)), None)
    if old is None:
        return (*edits, new)
    rest = tuple(edit for edit in edits if edit is not old)
    return (*rest, replace(old, after=new.after)) if differs(old.before, new.after) else rest


def _same_edits(left: tuple[Edit, ...], right: tuple[Edit, ...], differs: Callable[[str, str], bool]) -> bool:
    return len(left) == len(right) and all(
        any(edit.same_place(other) and not differs(edit.after, other.after) for other in right)
        for edit in left
    )


def group_screens(
    screens: Sequence[Screen],
    changes: Mapping[tuple[int, int], tuple[str, str]],
    differs: Callable[[str, str], bool],
) -> list[ScreenGroup]:
    """Join the periods that show the same screen.

    `changes` holds the text before and after each real change, by screen and crop number.
    A control that returns to an earlier text also returns to its earlier group.
    """
    owner: list[int] = []
    states: list[tuple[int, tuple[Edit, ...]]] = []
    groups: list[list[list[Screen]]] = []
    for index, screen in enumerate(screens):
        root, edits = (index, ()) if screen.base is None else states[owner[screen.base]]
        for position, crop in enumerate(screen.crops):
            if (index, position) in changes:
                edits = _apply(
                    edits, Edit(crop.area, *changes[index, position], control=crop.states is not None), differs,
                )
        number = next(
            (number for number, (other, known) in enumerate(states)
             if other == root and _same_edits(edits, known, differs)),
            len(groups),
        )
        if number == len(groups):
            groups.append([])
            states.append((root, edits))
        if groups[number] and groups[number][-1][-1].last + 1 == screen.first:
            groups[number][-1].append(screen)
        else:
            groups[number].append([screen])
        owner.append(number)
    covered = [
        (crop.hidden_from, screen.first) for screen in screens for crop in screen.crops if crop.hidden_from is not None
    ]
    return [_joined(runs, *state, covered) for runs, state in zip(groups, states, strict=True)]


def _joined(
    runs: list[list[Screen]], root: int, edits: tuple[Edit, ...], covered: Sequence[tuple[int, int]],
) -> ScreenGroup:
    """Show each run by its last screen that stayed, so that the image has every unconfirmed change before it.

    Leave out a view with a covered control if the run has a clear one.
    """
    periods = []
    for run in runs:
        first, last = run[0], run[-1]
        clear = [
            screen for screen in run
            if screen.clear and not any(start <= screen.sample < stop for start, stop in covered)
        ]
        views = clear or run
        stayed = [screen for screen in views if screen.duration >= MINIMUM_SECONDS]
        shown = stayed[-1] if stayed else max(views, key=lambda screen: screen.duration)
        periods.append(replace(first, last=last.last, end=last.end, sample=shown.sample, crops=(), clear=bool(clear)))
    best = max(periods, key=lambda period: (period.clear, period.duration))
    return ScreenGroup(best.sample, tuple(periods), root, edits)
