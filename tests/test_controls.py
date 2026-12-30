"""Controls that change without any text, on generated images."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from keyframe.pipeline.screens import ScreenTracker, _crops, group_screens
from keyframe.pipeline.streaming import _screen_signature
from keyframe.regions import SMALL_PIXELS, tile_change_counts
from keyframe.text_change import read_changes, text_changed

WIDTH, HEIGHT = 1920, 1080
CLOSED_HAND = [(0, 0), (9, 1), (10, 12), (24, 15), (25, 26), (20, 33), (8, 33), (-4, 20), (0, 17)]


def paper(dark: bool) -> np.ndarray:
    return np.full((HEIGHT, WIDTH), 28 if dark else 250, np.uint8)


def checkbox(image: np.ndarray, x: int, y: int, size: int, marked: bool, *, dark: bool = False) -> None:
    ink, ground = (210, 28) if dark else (60, 250)
    cv2.rectangle(image, (x, y), (x + size, y + size), ink, max(1, size // 10))
    if marked:
        points = np.array([(x + size // 4, y + size // 2), (x + size // 2 - 1, y + size * 3 // 4), (x + size * 4 // 5, y + size // 4)])
        cv2.polylines(image, [points], False, ink, max(2, size // 7), cv2.LINE_AA)
    else:
        image[y + size // 4:y + size * 3 // 4, x + size // 4:x + size * 3 // 4] = ground


def radio(image: np.ndarray, x: int, y: int, radius: int, marked: bool, *, dark: bool = False) -> None:
    ink = 210 if dark else 60
    cv2.circle(image, (x, y), radius, ink, max(1, radius // 7), cv2.LINE_AA)
    if marked:
        cv2.circle(image, (x, y), radius // 2, ink, cv2.FILLED, cv2.LINE_AA)


def switch(image: np.ndarray, x: int, y: int, height: int, on: bool) -> None:
    radius = height // 2
    track = 90 if on else 190
    cv2.circle(image, (x + radius, y + radius), radius, track, cv2.FILLED, cv2.LINE_AA)
    cv2.circle(image, (x + height * 2 - radius, y + radius), radius, track, cv2.FILLED, cv2.LINE_AA)
    cv2.rectangle(image, (x + radius, y), (x + 2 * height - radius, y + height), track, cv2.FILLED)
    knob = x + (2 * height - radius if on else radius)
    cv2.circle(image, (knob, y + radius), radius - 3, 252, cv2.FILLED, cv2.LINE_AA)


def cursor(image: np.ndarray, x: int, y: int) -> np.ndarray:
    result = image.copy()
    shape = np.array([(x + dx, y + dy) for dx, dy in CLOSED_HAND])
    cv2.fillPoly(result, [shape], 40, cv2.LINE_AA)
    cv2.polylines(result, [shape], True, 255, 1, cv2.LINE_AA)
    return result


def control_periods(images: list[np.ndarray]) -> list[tuple[float, str]]:
    tracker = ScreenTracker()
    for index, image in enumerate(images):
        tracker.observe(index / 2, image, _screen_signature(image))
    tracker.finish(len(images) / 2)
    return [
        (screen.start, crop.states[1]) for screen in tracker.screens for crop in screen.crops if crop.states
    ]


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("size", [10, 16, 32])
def test_checkbox_of_any_size_and_theme(size, dark):
    pages = [paper(dark), paper(dark)]
    for marked, image in enumerate(pages):
        checkbox(image, 570, 250, size, bool(marked), dark=dark)
    assert control_periods([pages[0]] * 8 + [pages[1]] * 6 + [pages[0]] * 8) == [(4, "selected"), (7, "empty")]


@pytest.mark.parametrize("scale", [0.6, 1.0])
def test_radio_selection_of_one_sample_and_its_reversal(scale):
    def options(chosen: int) -> np.ndarray:
        image = paper(False)
        for option in range(3):
            radio(image, 400 + 300 * option, 500, 10, option == chosen)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        shared = paper(False)
        shared[:small.shape[0], :small.shape[1]] = small
        return shared

    changes = control_periods([options(chosen) for chosen in [0] * 8 + [1, 2, 0, 0, 0, 0, 0, 0]])
    assert [time for time, state in changes if state == "selected"] == [4, 4.5, 5]


@pytest.mark.parametrize("height", [14, 24])
def test_switch_that_moves_its_knob(height):
    pages = [paper(False), paper(False)]
    for on, image in enumerate(pages):
        switch(image, 700, 400, height, bool(on))
    assert control_periods([pages[0]] * 8 + [pages[1]] * 8) == [(4, "switch right")]


def test_click_under_the_cursor_is_found_when_the_cursor_leaves():
    pages = [paper(False), paper(False)]
    for marked, image in enumerate(pages):
        checkbox(image, 570, 250, 16, bool(marked))
    images = [pages[0]] * 6 + [cursor(pages[0], 572, 252)] * 4 + [cursor(pages[1], 572, 252)] * 4 + [pages[1]] * 6
    assert control_periods(images) == [(7, "selected")]


@pytest.mark.parametrize("marked", [False, True])
def test_cursor_that_covers_a_control_and_leaves_changes_nothing_and_is_not_the_image(marked):
    image = paper(False)
    checkbox(image, 570, 250, 16, marked)
    tracker = ScreenTracker()
    for index, view in enumerate([image] * 6 + [cursor(image, 572, 252)] * 8 + [image] * 5):
        tracker.observe(index / 2, view, _screen_signature(view))
    tracker.finish(9.5)
    assert not [crop for screen in tracker.screens for crop in screen.crops if crop.states]
    groups = group_screens(tracker.screens, {}, text_changed)
    assert all(not 6 <= group.sample < 14 for group in groups), groups


def test_control_and_text_that_change_together_share_one_period():
    pages = [paper(False), paper(False)]
    for marked, image in enumerate(pages):
        checkbox(image, 570, 250, 16, bool(marked))
        cv2.putText(image, ("Off", "Approved")[marked], (900, 700), 0, 0.8, 30, 2, cv2.LINE_AA)
    tracker = ScreenTracker()
    for index, image in enumerate([pages[0]] * 8 + [pages[1]] * 8):
        tracker.observe(index / 2, image, _screen_signature(image))
    tracker.finish(8)
    assert [(screen.start, screen.end) for screen in tracker.screens] == [(0, 4), (4, 8)]
    assert len(tracker.screens[1].crops) == 2


@pytest.mark.parametrize("covered", [False, True])
def test_click_that_also_fills_a_side_panel_is_still_a_control_change(covered):
    pages = [paper(False) for _ in range(3)]
    for number, image in enumerate(pages):
        checkbox(image, 570, 250, 16, number == 2)
        if number:
            cv2.rectangle(image, (1200, 300 * number), (1500, 300 * number + 200), 90, cv2.FILLED)
    middle = [cursor(pages[1], 572, 252)] * 3 if covered else [pages[1]] * 3
    changes = control_periods([pages[0]] * 6 + middle + [pages[2]] * 6)
    assert changes == [(4.5, "selected")]


def test_two_quick_clicks_that_also_shade_a_panel_are_both_control_changes():
    pages = [paper(False) for _ in range(3)]
    for clicks, image in enumerate(pages):
        for row in range(2):
            checkbox(image, 570, 250 + 80 * row, 16, row < clicks)
        cv2.rectangle(image, (1200, 300), (1500, 700), 250 - 6 * clicks, cv2.FILLED)
    images = [pages[0]] * 6 + [cursor(pages[1], 572, 332)] + [pages[2]] * 6
    assert control_periods(images) == [(3, "selected"), (3.5, "selected")]


def moving_cursor(image: np.ndarray, index: int) -> np.ndarray:
    return cursor(image, 540 + 7 * (index % 12), 236 + 3 * (index % 5))


def hover(image: np.ndarray, index: int) -> np.ndarray:
    result = image.copy()
    if index % 6 >= 3:
        cv2.rectangle(result, (550, 236), (800, 280), 120, 2)
        cv2.rectangle(result, (570, 250), (586, 266), 20, 2)
    return result


def caret(image: np.ndarray, index: int) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (900, 400), (1300, 440), 120, 1)
    if index % 2:
        result[408:432, 912:914] = 20
    return result


def countdown(image: np.ndarray, index: int) -> np.ndarray:
    result = image.copy()
    cv2.putText(result, f"04:{59 - index // 2:02}", (900, 420), 0, 0.8, 30, 2, cv2.LINE_AA)
    return result


def call_tile(image: np.ndarray, index: int) -> np.ndarray:
    result = image.copy()
    noise = np.random.default_rng(index).integers(60, 200, (15, 20), np.uint8)
    result[600:900, 1500:1900] = cv2.resize(noise, (400, 300), interpolation=cv2.INTER_CUBIC)
    return result


@pytest.mark.parametrize("motion", [moving_cursor, hover, caret, countdown, call_tile])
def test_motion_without_a_new_state_changes_no_control(motion):
    base = paper(False)
    for row in range(4):
        checkbox(base, 570, 250 + 60 * row, 16, row == 2)
    assert control_periods([motion(base, index) for index in range(40)]) == []


def test_scrolling_text_changes_no_control():
    tall = np.full((3000, WIDTH), 250, np.uint8)
    for row in range(90):
        cv2.putText(tall, f"Row {row} of the order list 0 O o D", (300, 40 + 32 * row), 0, 0.7, 30, 1, cv2.LINE_AA)
    assert control_periods([tall[48 * step:48 * step + HEIGHT] for step in range(30)]) == []


def star(image: np.ndarray, filled: bool) -> None:
    angles = np.arange(10) * np.pi / 5 - np.pi / 2
    radii = np.where(np.arange(10) % 2, 7, 17)
    points = np.stack([720 + radii * np.cos(angles), 420 + radii * np.sin(angles)], 1).round().astype(np.int32)
    cv2.fillPoly(image, [points], 60 if filled else 250, cv2.LINE_AA)
    cv2.polylines(image, [points], True, 60, 2, cv2.LINE_AA)


def playback(image: np.ndarray, playing: bool) -> None:
    if playing:
        image[405:435, 706:716] = image[405:435, 724:734] = 60
    else:
        cv2.fillPoly(image, [np.array([(706, 405), (734, 420), (706, 435)])], 60, cv2.LINE_AA)


def wordless(before: np.ndarray, after: np.ndarray) -> bool:
    differs = tile_change_counts(before, after) >= SMALL_PIXELS
    return bool(read_changes(_crops(before, after, differs), lambda _image: [])[1])


@pytest.mark.parametrize("icon", [star, playback])
@pytest.mark.parametrize("states", [(False, True), (True, False)])
def test_icon_without_text_is_a_possible_change(icon, states):
    pages = [paper(False), paper(False)]
    for state, image in zip(states, pages):
        icon(image, state)
    assert wordless(*pages)


@pytest.mark.parametrize("step", [(1, 0), (3, 4), (24, 9)])
def test_moved_pointer_is_not_a_possible_change(step):
    page = paper(False)
    cv2.line(page, (400, 430), (1000, 430), 120, 1)
    assert not wordless(cursor(page, 700, 410), cursor(page, 700 + step[0], 410 + step[1]))
    assert not wordless(page, cursor(page, 700, 410))


def test_label_that_a_timer_pushes_aside_is_not_a_possible_change():
    pages = [paper(False), paper(False)]
    for shift, page in enumerate(pages):
        cv2.putText(page, "SESSION", (700 + shift, 430), 0, 0.6, 60, 1, cv2.LINE_AA)
    assert not wordless(*pages)
