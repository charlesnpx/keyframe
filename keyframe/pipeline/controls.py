"""Find checkboxes, radio buttons and switches that change, by their pixels alone.

An empty control is a small closed outline with a plain interior and a plain
surround. The same place is marked when its interior changes and its surround
and its outline do not. The cursor also covers the surround, so it cannot look like a mark.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

EMPTY, MARKED = "empty", "selected"
LEFT, RIGHT = "switch left", "switch right"
SIZES = (7, 48)
OUTLINE_LEVEL = 20
OUTLINE_KERNEL = np.ones((9, 9), np.uint8)
ROUND_SHARE = 0.7
PLAIN_LEVEL = 10
MARK_SHARE = 0.12
SURROUND_SHARE = 0.06
OUTLINE_SHARE = 0.8
REGION_MARGIN = 56
SWITCH_ASPECT = (1.4, 2.8)
MIRROR_SHARE = 0.7
FORGET_SAMPLES = 120

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class ControlChange:
    """A control with a new state. `hidden_from` is the first sample since the last clear view."""

    area: Box
    before: str
    after: str
    hidden_from: int | None = None


@dataclass
class Control:
    box: Box
    empty: np.ndarray
    contrast: float
    state: str
    hidden_from: int | None = None

    def read(self, image: np.ndarray) -> str | None:
        """Read the state in an image. Return None if something covers the control."""
        patch = _patch(image, self.box)
        changed = cv2.absdiff(patch, self.empty)
        surround, middle = _parts(patch.shape, _gap(self.box))
        level = max(PLAIN_LEVEL, 0.25 * self.contrast)
        if (changed[surround] > level).mean() > SURROUND_SHARE:
            return None
        ground = float(np.median(self.empty[surround]))
        outline = ~surround & (np.abs(self.empty.astype(float) - ground) > 0.5 * self.contrast)
        if (np.abs(patch[outline].astype(float) - ground) > level).mean() < OUTLINE_SHARE:
            return None
        share = (changed[middle] > 0.5 * self.contrast).mean()
        if share >= MARK_SHARE:
            return MARKED
        return EMPTY if (changed[middle] > level).mean() < MARK_SHARE / 2 else None


def _gap(box: Box) -> int:
    return max(2, round(0.2 * max(box[2] - box[0], box[3] - box[1])))


def _patch(image: np.ndarray, box: Box) -> np.ndarray | None:
    """Cut out a control with its surround. A control at the edge of the image has no full surround."""
    gap = _gap(box)
    left, top, right, bottom = box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap
    if left < 0 or top < 0 or right > image.shape[1] or bottom > image.shape[0]:
        return None
    return image[top:bottom, left:right]


def _parts(shape: tuple[int, int], gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Return masks for the surround and for the middle half of the control."""
    surround = np.ones(shape, bool)
    surround[gap - 1:1 - gap, gap - 1:1 - gap] = False
    middle = np.zeros(shape, bool)
    rows, columns = shape[0] - 2 * gap, shape[1] - 2 * gap
    middle[gap + rows // 4:gap + rows - rows // 4, gap + columns // 4:gap + columns - columns // 4] = True
    return surround, middle


def _empty_controls(image: np.ndarray, region: Box) -> Iterator[Control]:
    left, top, right, bottom = region
    view = image[top:bottom, left:right]
    outlines = cv2.max(
        cv2.morphologyEx(view, cv2.MORPH_BLACKHAT, OUTLINE_KERNEL),
        cv2.morphologyEx(view, cv2.MORPH_TOPHAT, OUTLINE_KERNEL),
    )
    contours, tree = cv2.findContours(
        (outlines > OUTLINE_LEVEL).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE,
    )
    for contour, links in zip(contours, tree[0] if tree is not None else (), strict=True):
        if links[3] >= 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if not (SIZES[0] <= min(width, height) and max(width, height) <= SIZES[1]):
            continue
        if min(width, height) < 0.8 * max(width, height):
            continue
        filled = np.zeros((height, width), np.uint8)
        cv2.drawContours(filled, [contour - (x, y)], -1, 1, cv2.FILLED)
        if filled.mean() < ROUND_SHARE:
            continue
        box = left + x, top + y, left + x + width, top + y + height
        patch = _patch(image, box)
        if patch is None:
            continue
        surround, middle = _parts(patch.shape, _gap(box))
        ground = float(np.median(patch[surround]))
        ring = np.abs(patch[~surround & ~middle].astype(float) - ground)
        contrast = float(np.median(ring[ring > OUTLINE_LEVEL])) if (ring > OUTLINE_LEVEL).any() else 0.0
        if contrast < OUTLINE_LEVEL:
            continue
        plain = max(PLAIN_LEVEL, 0.25 * contrast)
        if (np.abs(patch[middle] - ground) > plain).mean() > SURROUND_SHARE:
            continue
        if (np.abs(patch[surround] - ground) > plain).mean() > SURROUND_SHARE:
            continue
        yield Control(box, patch.copy(), contrast, EMPTY)


def _switches(before: np.ndarray, after: np.ndarray, region: Box) -> Iterator[ControlChange]:
    """Find a knob that moved to the other end of a track that did not move."""
    left, top, right, bottom = region
    changed = (cv2.absdiff(before[top:bottom, left:right], after[top:bottom, left:right]) > OUTLINE_LEVEL)
    joined = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 25), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    for x, y, width, height, _ in stats[1:count]:
        if not (SIZES[0] <= height <= SIZES[1] and SWITCH_ASPECT[0] <= width / height <= SWITCH_ASPECT[1]):
            continue
        box = tuple(int(value) for value in (left + x, top + y, left + x + width, top + y + height))
        patches = [_patch(image, box) for image in (before, after)]
        if patches[0] is None:
            continue
        gap = _gap(box)
        surround, _ = _parts(patches[0].shape, gap)
        if (cv2.absdiff(*patches)[surround] > OUTLINE_LEVEL).mean() > SURROUND_SHARE:
            continue
        knobs, sides = [], []
        for patch in patches:
            track = patch[gap:-gap, gap:-gap].astype(float)
            level = np.median(track[:, width // 3:width - width // 3])
            if abs(level - np.median(patch[surround])) < PLAIN_LEVEL:
                break
            core = track[height // 4:height - height // 4]
            knob = np.abs(core - level) > OUTLINE_LEVEL
            knobs.append(knob)
            sides.append(knob[:, :width // 2].mean() - knob[:, width - width // 2:].mean())
        if len(knobs) < 2 or sides[0] * sides[1] >= 0 or min(map(abs, sides)) < 0.3:
            continue
        mirrored = knobs[0][:, ::-1]
        if (mirrored & knobs[1]).sum() >= MIRROR_SHARE * (mirrored | knobs[1]).sum():
            yield ControlChange(box, *((LEFT, RIGHT) if sides[0] > 0 else (RIGHT, LEFT)))


def _regions(tiles: np.ndarray, shape: tuple[int, int]) -> Iterator[Box]:
    """Join adjacent changed tiles, and add a margin for the control and its surround."""
    rows, columns = tiles.shape
    height, width = shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(tiles.astype(np.uint8), connectivity=8)
    for x, y, across, down, _ in stats[1:count]:
        yield (
            max(0, int(x) * width // columns - REGION_MARGIN), max(0, int(y) * height // rows - REGION_MARGIN),
            min(width, int(x + across) * width // columns + REGION_MARGIN),
            min(height, int(y + down) * height // rows + REGION_MARGIN),
        )


def _same_place(left: Box, right: Box) -> bool:
    """Two outlines are one control when they share most of the smaller one."""
    width = min(left[2], right[2]) - max(left[0], right[0])
    height = min(left[3], right[3]) - max(left[1], right[1])
    smaller = min((box[2] - box[0]) * (box[3] - box[1]) for box in (left, right))
    return min(width, height) > 0 and 2 * width * height > smaller


def _within(box: Box, region: Box) -> bool:
    return region[0] <= box[0] and region[1] <= box[1] and box[2] <= region[2] and box[3] <= region[3]


def control_changes(before: np.ndarray, after: np.ndarray, tiles: np.ndarray) -> list[ControlChange]:
    """Compare the controls of two images in the changed tiles."""
    reader = ControlReader()
    return reader.observe(0, before, after, lambda _control: None, tiles)


class ControlReader:
    """Remember the last clear state of each control, because the cursor often covers it during a click."""

    def __init__(self) -> None:
        self._known: list[Control] = []

    def clear(self) -> None:
        self._known.clear()

    @property
    def covered(self) -> bool:
        return any(control.hidden_from is not None for control in self._known)

    def observe(
        self, index: int, before: np.ndarray, after: np.ndarray,
        last_clear: Callable[[Control], tuple[str, int] | None], tiles: np.ndarray,
    ) -> list[ControlChange]:
        """Return the controls whose state changed. Look only near the changed tiles.

        A control is found by its empty outline. If it was marked and then covered, its
        first view here is the empty one, so `last_clear` finds the state before that.
        """
        changes: list[ControlChange] = []
        self._known = [
            control for control in self._known
            if control.hidden_from is None or index - control.hidden_from <= FORGET_SAMPLES
        ]
        for region in _regions(tiles, after.shape):
            for image in (before, after):
                for control in _empty_controls(image, region):
                    if any(_same_place(control.box, known.box) for known in self._known):
                        continue
                    if image is after:
                        state = control.read(before)
                        if state is not None:
                            control.state = state
                        else:
                            control.state, control.hidden_from = last_clear(control) or (EMPTY, None)
                    self._known.append(control)
            for control in self._known:
                if not _within(control.box, region):
                    continue
                state = control.read(after)
                if state is None:
                    if control.hidden_from is None:
                        control.hidden_from = index
                    continue
                if state != control.state:
                    changes.append(ControlChange(control.box, control.state, state, control.hidden_from))
                    control.state = state
                control.hidden_from = None
            changes += _switches(before, after, region)
        return changes
