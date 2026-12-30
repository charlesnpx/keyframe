"""Screen detection, small text changes and selection, on generated images."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from keyframe.pipeline.contracts import Candidate, Occurrence, SampleTable
from keyframe.pipeline.screens import Edit, ScreenTracker, group_screens
from keyframe.pipeline.selection import Drop, apply_limit, drop_repeats, screen_candidates, unsaved_changes
from keyframe.pipeline.streaming import _screen_signature
from keyframe.text_change import area_changed, changed_crops, new_lines, text_changed

WIDTH, HEIGHT = 2560, 1400
POPUP_WIDTH, POPUP_HEIGHT = 317, 376
FONT = ImageFont.load_default(28)


def page(number: int) -> np.ndarray:
    random = np.random.default_rng(100 + number)
    image = np.full((HEIGHT, WIDTH), 246, np.uint8)
    image[:70], image[:, :300] = 225, 236
    for top in range(110 + int(random.integers(0, 20)), HEIGHT - 60, int(random.integers(26, 44))):
        if random.random() < 0.25:
            continue
        left = int(random.integers(340, 700))
        length = min(int(random.integers(200, 1700)), WIDTH - left - 80)
        image[top:top + 12, left:left + length][random.random((12, length)) < 0.35] = 80
    return image


def with_popup(image: np.ndarray, left: int, top: int) -> np.ndarray:
    popup = Image.new("L", (POPUP_WIDTH, POPUP_HEIGHT), 255)
    draw = ImageDraw.Draw(popup)
    draw.rectangle((0, 0, POPUP_WIDTH - 1, POPUP_HEIGHT - 1), outline=150, width=2)
    draw.rectangle((16, 16, 170, 32), fill=60)
    for row in range(7):
        for column in range(7):
            x, y = 18 + column * 42, 64 + row * 42
            draw.rectangle((x, y, x + 18, y + 12), fill=90 if row else 160)
    result = image.copy()
    result[top:top + POPUP_HEIGHT, left:left + POPUP_WIDTH] = np.asarray(popup)
    return result


def with_label(image: np.ndarray, text: str, *, fill: int = 246, ink: int = 20) -> np.ndarray:
    result = image.copy()
    label = Image.new("L", (420, 60), fill)
    ImageDraw.Draw(label).text((20, 12), text, font=FONT, fill=ink)
    result[620:680, 1000:1420] = np.asarray(label)
    return result


def track(images: list[np.ndarray]) -> ScreenTracker:
    tracker = ScreenTracker()
    for index, image in enumerate(images):
        tracker.observe(index / 2, image, _screen_signature(image))
    tracker.finish(len(images) / 2)
    return tracker


def groups_of(images: list[np.ndarray], known: dict[bytes, str]):
    """Group the screens. The stand-in OCR knows the text of each label from its pixels."""
    tracker = track(images)
    places = [(index, at) for index, screen in enumerate(tracker.screens) for at in range(len(screen.crops))]
    changes = {}
    for index, at in places:
        crop = tracker.screens[index].crops[at]
        texts = []
        for data in (crop.before, crop.after):
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            left, top = crop.origin
            texts.append(next(
                text for text, full in known.items()
                if np.array_equal(full[top:top + image.shape[0], left:left + image.shape[1]], image)
            ))
        if text_changed(*texts):
            changes[index, at] = tuple(texts)
    return group_screens(tracker.screens, changes, text_changed)


@pytest.mark.parametrize("left", [20, 1100, 2200])
def test_popup_at_any_side_is_its_own_screen(left):
    base = page(0)
    screens = track([base] * 8 + [with_popup(base, left, 500)] * 4 + [base] * 8).screens
    assert [(screen.start, screen.end) for screen in screens] == [(0, 4), (4, 6), (6, 10)]


def test_every_popup_of_two_seconds_or_more_is_kept_with_its_time():
    random = np.random.default_rng(7)
    images, expected = [], []
    for number in range(8):
        base = page(number)
        for _ in range(3):
            images += [base] * int(random.integers(14, 30))
            left = int(random.integers(0, WIDTH - POPUP_WIDTH))
            top = int(random.integers(100, HEIGHT - POPUP_HEIGHT - 10))
            count = int(random.choice([4, 5, 6, 8]))
            expected.append((len(images) / 2, (len(images) + count) / 2))
            images += [with_popup(base, left, top)] * count
        images += [base] * int(random.integers(10, 20))
    periods = {(screen.start, screen.end) for screen in track(images).screens}
    assert set(expected) <= periods


def test_popup_of_one_sample_is_kept_when_the_old_screen_returns():
    base = page(1)
    screens = track([base] * 10 + [with_popup(base, 900, 500)] + [base] * 10).screens
    assert (5.0, 5.5) in {(screen.start, screen.end) for screen in screens}


@pytest.mark.parametrize("before,after", [("6 records", "0 records"), ("CONFIGURED", "NOT CONFIGURED")])
def test_small_text_change_makes_a_new_screen_and_a_return_joins_the_first(before, after):
    base = page(2)
    known = {text: with_label(base, text) for text in (before, after)}
    groups = groups_of([known[before]] * 10 + [known[after]] * 10 + [known[before]] * 10, known)
    assert [[(period.start, period.end) for period in group.periods] for group in groups] == [
        [(0, 5), (10, 15)], [(5, 10)],
    ]


def test_countdown_that_ticks_each_second_stays_one_screen():
    base = page(3)
    known = {f"04:{59 - tick:02} left": with_label(base, f"04:{59 - tick:02} left") for tick in range(40)}
    images = [image for image in known.values() for _ in range(2)]
    assert len(groups_of(images, known)) == 1


def test_repeated_identical_prompt_keeps_each_occurrence_time():
    base = page(4)
    prompt = with_popup(base, 1100, 500)
    groups = groups_of([base] * 10 + [prompt] * 6 + [base] * 10 + [prompt] * 4 + [base] * 10, {})
    samples = SampleTable([index / 2 for index in range(40)], [index * 30 for index in range(40)], [(WIDTH, HEIGHT)] * 40, [0] * 40, 0.0)
    shown = next(c for c in screen_candidates(groups, samples) if len(c.occurrences) == 2)
    assert [(period.start, period.end) for period in shown.occurrences] == [(5, 8), (13, 15)]
    for period in shown.occurrences:
        assert period.start <= period.representative_time < period.end
        assert period.representative_time == samples.timestamps[period.representative_sample_idx]


def test_image_of_joined_periods_shows_the_last_unconfirmed_change():
    base = page(4)
    marked = base.copy()
    marked[300:330, 1400:1440] = 0
    groups = groups_of([base] * 20 + [marked] * 6, {"Orders": base, "orders": marked})
    assert len(groups) == 1 and groups[0].sample >= 20


def with_button(image: np.ndarray, fill: int, ink: int) -> np.ndarray:
    result = image.copy()
    button = Image.new("L", (110, 36), fill)
    ImageDraw.Draw(button).text((10, 0), "Submit", font=FONT, fill=ink)
    result[640:676, 1040:1150] = np.asarray(button)
    return result


def test_control_that_becomes_disabled_is_a_real_change():
    base = page(5)
    images = [with_button(base, 150, 250)] * 8 + [with_button(base, 210, 246)] * 8
    crops = [crop for screen in track(images).screens for crop in screen.crops]

    def predict(sheet):
        pixels = np.asarray(sheet.convert("L"))
        buttons = ((pixels == 150) | (pixels == 210)).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(buttons, connectivity=8)
        return [
            {"text": "Submit", "score": 0.99, "box": [int(left), int(top), int(left + columns), int(top + rows)]}
            for left, top, columns, rows, _ in stats[1:count] if columns > 90 and rows > 30
        ]

    assert len(crops) == 1
    assert changed_crops(crops, predict) == {0: ("Submit dark", "Submit light")}


BODY = " ".join(f"word{index}" for index in range(75))


@pytest.mark.parametrize("before,after", [
    ("7 parcels need a label", "0 parcels need a label"), ("Order 2714", "Order 2768"),
    ("0 approved", "2 approved"), ("purple lantern Enabled", "purple lantern Disabled"),
    ("Confirm and merge", "Merged"), ("", "could not submit proposal session expired"),
])
def test_meaningful_text_change_is_found_after_any_number_of_words(before, after):
    assert text_changed(f"{BODY} {before}", f"{BODY} {after}")


@pytest.mark.parametrize("before,after", [
    ("Proposal l5O8", "Proposal 1508"), ("Settings", "Settlngs"), ("ends in 04:59", "ends in 04:58"),
])
def test_ocr_noise_and_clocks_are_not_text_changes(before, after):
    assert not text_changed(before, after)


def test_cursor_over_a_word_is_not_a_change_but_a_digit_is():
    assert not area_changed((100, 100, 120, 130), "Approve", "Appr")
    assert area_changed((0, 0, 30, 16), "active", "inactive")
    assert area_changed((100, 100, 112, 124), "6", "0")


def candidate(sample: int, seconds: float, lines: tuple[str, ...]) -> Candidate:
    start = sample / 2
    return Candidate(
        sample, sample * 30, start, "screen",
        (Occurrence(start, start + seconds, start, sample, "same_screen"),), lines,
    )


def test_short_screen_is_dropped_only_without_new_text():
    header = ("Records", "Reports", "Settings", "Signed in as Sam")
    full = candidate(10, 20, (*header, "Quarterly review", "14 open items", "Export", "Owner Kim"))
    loading = candidate(60, 1, header)
    notice = candidate(70, 1, (*header, "Session expired"))
    batch = (full, loading, notice)
    kept, drops = drop_repeats(batch, {item.sample_idx: (0.99,) * len(item.ocr_lines) for item in batch})
    assert [item.sample_idx for item in kept] == [10, 70]
    assert [drop.candidate.sample_idx for drop in drops] == [60]
    assert kept[1].new_lines == ("Session expired",)


def test_loading_page_is_dropped_even_with_a_new_address():
    header = ("Records", "Reports", "Settings", "Signed in as Sam")
    rows = tuple(f"Delivery {word}" for word in ("north", "south", "east", "west", "harbour", "station"))
    loading = candidate(40, 4, (*header, "shop.example/orders/12"))
    refused = candidate(90, 4, (*header, "Connection refused"))
    batch = (
        candidate(10, 14, (*header, *rows)), loading, candidate(49, 20, (*header, *rows, "Order 12")), refused,
    )
    kept, drops = drop_repeats(batch, {item.sample_idx: (0.99,) * len(item.ocr_lines) for item in batch})
    assert [item.sample_idx for item in kept] == [10, 49, 90]


def test_dropped_screen_with_the_same_text_adds_its_time_to_the_saved_image():
    prompt = ("Discard the origami draft?", "Cancel", "Continue")
    places = ((900, 500, 1200, 530), (900, 560, 980, 590), (1000, 560, 1110, 590))
    with_link = replace(
        candidate(10, 2, (*prompt, "https://shop.example/orders")), size=(WIDTH, HEIGHT),
        line_boxes=(*places, (4, 1372, 330, 1396)),
    )
    under_link = replace(
        candidate(30, 0.5, (*prompt, "Version notes")), size=(WIDTH, HEIGHT),
        line_boxes=(*places, (8, 1370, 180, 1394)),
    )
    batch = (
        with_link, under_link,
        candidate(40, 20, (*prompt, "Version notes", "Order list", "Delivery address")),
    )
    kept, drops = drop_repeats(batch, {item.sample_idx: (0.99,) * len(item.ocr_lines) for item in batch})
    assert [(period.start, period.match_reason) for period in kept[0].occurrences] == [
        (5.0, "same_screen"), (15.0, "same_text"),
    ]


@pytest.mark.parametrize("place", [(60, 40, 380, 64), (900, 1372, 1220, 1396)], ids=["address-bar", "page-text"])
def test_link_elsewhere_does_not_hide_a_change(place):
    def view(sample, seconds, lines, last):
        return replace(
            candidate(sample, seconds, lines), size=(WIDTH, HEIGHT), line_boxes=((900, 500, 1200, 530), last),
        )

    batch = (
        view(0, 5, ("Checkout", "https://shop.example/orders"), place),
        view(12, 1, ("Checkout", "Request accepted"), (8, 1370, 220, 1394)),
    )
    assert len(drop_repeats(batch, sure(batch))[0]) == 2


def test_numbers_on_their_own_lines_that_change_places_are_a_new_state():
    places = ((100, 100, 120, 130), (130, 100, 230, 130), (400, 100, 420, 130), (430, 100, 520, 130))
    batch = tuple(
        replace(candidate(sample, 1, lines), size=(WIDTH, HEIGHT), line_boxes=places)
        for sample, lines in ((0, ("6", "passed", "0", "failed")), (12, ("0", "passed", "6", "failed")))
    )
    assert len(drop_repeats(batch, sure(batch))[0]) == 2


@pytest.mark.parametrize("place", ["opening", "end"])
def test_one_sample_with_another_value_at_the_edge_of_a_screen_keeps_its_own_time(place):
    short, long = with_label(page(2), "13 messages"), with_label(page(2), "17 messages")
    images = [page(1)] * 6 + ([short] + [long] * 8 if place == "opening" else [long] * 8 + [short])
    index = 6 if place == "opening" else 14
    screens = track(images).screens
    assert [(screen.first, screen.last, screen.sample) for screen in screens if screen.first <= index <= screen.last] == [
        (index, index, index),
    ]


def test_limit_removes_only_images_that_others_replace_and_names_the_substitute():
    call = [candidate(10 + index * 20, 5, ("Mute", "Camera off", "Share screen")) for index in range(3)]
    batch = (*call, candidate(80, 5, ("Order list", "Total 14")))
    scores = {item.sample_idx: (0.99,) * len(item.ocr_lines) for item in batch}
    distinct, repeats = drop_repeats(batch, scores)
    assert len(distinct) == 4 and not repeats
    kept, drops = apply_limit(distinct, scores, 2)
    assert [item.ocr_lines for item in kept] == [call[0].ocr_lines, ("Order list", "Total 14")]
    assert all(drop.reason == "limit" and drop.related is not None for drop in drops)


def sure(batch) -> dict[int, tuple[float, ...]]:
    return {item.sample_idx: (0.99,) * len(item.ocr_lines) for item in batch}


def test_limit_keeps_new_text_before_repeated_screens():
    news = [candidate(index * 4, 2, ("Orders", f"Parcel {index}")) for index in range(20)]
    old = [candidate(2 + index * 16, 3, ("Orders",)) for index in range(4)]
    batch = (*news, *old)
    kept, drops = apply_limit(batch, sure(batch), 21)
    assert len(kept) == 21 and {item.sample_idx for item in news} <= {item.sample_idx for item in kept}
    assert len(drops) == 3 and all(drop.reason == "limit" for drop in drops)


def test_limit_keeps_one_copy_of_a_long_state_before_a_short_garbled_one():
    page = ("Orders", "Parcel list")
    panel = (*page, "Sources", "Invoice", "Price table")
    batch = (
        candidate(0, 20, page), candidate(40, 6, panel), candidate(52, 5, panel),
        *(candidate(64 + index, 0.5, (*page, f"{word} blurred")) for index, word in enumerate(("Tolal", "Mute", "Quene"))),
    )
    kept, _ = apply_limit(batch, sure(batch), 2)
    assert [item.ocr_lines for item in kept] == [page, panel]


@pytest.mark.parametrize("before,after", [
    ("6", "0"), ("6 passed, 0 failed", "0 passed, 6 failed"), ("AB-100", "AC-100"), ("6 items", "0 items"),
    ("Linked, not approved", "Not linked, approved"), ("Balance 10.00", "Balance -10.00"),
    ("6 tests passed, 0 tests failed", "0 tests passed, 6 tests failed"),
])
def test_short_distinct_state_survives_the_final_comparison(before, after):
    batch = (candidate(0, 6, ("Queue", before)), candidate(12, 1, ("Queue", after)))
    kept, drops = drop_repeats(batch, sure(batch))
    assert len(kept) == 2, drops


def test_a_state_whose_text_is_spread_over_two_images_is_not_a_repeat():
    batch = (
        candidate(0, 6, ("Orders", "Parcel north", "Parcel south")), candidate(12, 1, ("Orders", "Parcel south", "Total 14")),
        candidate(14, 6, ("Orders", "Total 14", "Send all")),
    )
    assert len(drop_repeats(batch, sure(batch))[0]) == 3


def test_confirmed_control_change_survives_equal_text_and_a_full_budget():
    text = ("Orders", "Send all")
    ticked = Edit((10, 10, 24, 24), "empty", "selected", control=True)
    batch = (
        replace(candidate(0, 6, text), root=0), replace(candidate(12, 1, text), root=0, edits=(ticked,)),
        replace(candidate(20, 6, text), root=1),
    )
    distinct, repeats = drop_repeats(batch, sure(batch))
    assert len(distinct) == 3 and not repeats
    kept, drops = apply_limit(distinct, sure(batch), 2)
    assert batch[1].sample_idx in {item.sample_idx for item in kept}


def test_confirmed_text_change_survives_a_similar_page_whose_text_misses_it():
    edit = Edit((100, 100, 120, 120), "6", "0")
    batch = (
        replace(candidate(0, 4, ("Orders", "Cart")), root=0),
        replace(candidate(8, 1, ("Orders", "Cart")), root=0, edits=(edit,)),
        replace(candidate(20, 5, ("Orders", "Cart")), root=2),
    )
    assert batch[1].sample_idx in {item.sample_idx for item in drop_repeats(batch, sure(batch))[0]}


@pytest.mark.parametrize("before,after,seconds,images", [
    ("Send for review", "Send for rew", 0.5, 1), ("Send for review", "Sent to Kim", 2, 2), ("2 chosen", "3 chosen", 0.5, 2),
], ids=["cursor-on-a-word", "stable-words", "number"])
def test_momentary_word_change_needs_the_text_of_the_page_but_a_number_does_not(before, after, seconds, images):
    edit = Edit((100, 100, 260, 130), before, after)
    batch = tuple(
        replace(item, root=0, size=(WIDTH, HEIGHT), line_boxes=((100, 40, 200, 70), (100, 100, 260, 130)))
        for item in (candidate(0, 6, ("Orders", "Send all")), candidate(12, seconds, ("Orders", "Send all")))
    )
    batch = (batch[0], replace(batch[1], edits=(edit,)))
    assert len(drop_repeats(batch, sure(batch))[0]) == images


def test_limit_does_not_change_which_states_are_distinct():
    batch = tuple(candidate(index * 6, 2, ("Orders", f"Page {index % 5}", "Send all")) for index in range(30))
    distinct, repeats = drop_repeats(batch, sure(batch))
    results = [apply_limit(distinct, sure(batch), limit) for limit in (5, 1000)]
    for kept, drops in results:
        assert {item.sample_idx for item in kept} | {drop.candidate.sample_idx for drop in drops} == {
            item.sample_idx for item in distinct
        }
        assert all(item in distinct for item in kept)
    assert not results[1][1]


def test_later_capture_does_not_cover_the_period_before_it():
    batch = (candidate(0, 1, ("Queue", "Queued")), candidate(2, 6, ("Queue", "Queued")))
    kept, drops = drop_repeats(batch, sure(batch))
    assert [item.timestamp for item in kept] == [1]
    assert [(row["time"], row["reason"], row["image"]) for row in unsaved_changes(kept, drops, [], [])] == [
        (0, "same_text", 1),
    ]


def test_each_period_without_an_image_is_listed_once():
    times = [index / 2 for index in range(100)]
    saved = Candidate(2, 2, 1.0, "screen", (
        Occurrence(0.0, 3.0, 1.0, 2, "same_screen"), Occurrence(20.0, 24.0, 21.0, 42, "same_screen"),
    ))
    moment = Candidate(60, 60, 30.0, "clip", (Occurrence(30.0, 30.0, 30.0, 60, "sample"),))
    dropped = Candidate(80, 80, 40.0, "screen", (Occurrence(39.0, 41.0, 40.0, 80, "same_screen"),))
    changes = unsaved_changes([saved, moment], [Drop(dropped, "limit", 60)], [(12, 14), (58, 62)], times)
    assert [tuple(change.values()) for change in changes] == [
        (6.5, 6.0, 7.5, "brief", None, None, [6.5], [[6.0, 7.5]]),
        (21.0, 20.0, 24.0, "same_screen", 1, None, [21.0], [[20.0, 24.0]]),
        (29.5, 29.0, 31.5, "brief", None, None, [29.5], [[29.0, 31.5]]),
        (40.0, 39.0, 41.0, "limit", 2, None, [40.0], [[39.0, 41.0]]),
    ]


def test_single_text_matches_stay_separate_and_share_a_row_only_near_each_other():
    page_view = candidate(0, 4, ("Shipping address",))
    points = [
        Candidate(sample, sample, sample / 2, "clip", (Occurrence(sample / 2, sample / 2, sample / 2, sample, "sample"),),
                  page_view.ocr_lines)
        for sample in (12, 20)
    ]
    batch = (page_view, *points)
    kept, drops = drop_repeats(batch, sure(batch))
    assert [(row["reason"], row["image"], row["times"], row["periods"]) for row in unsaved_changes(kept, drops, [], [])] == [
        ("same_text", 1, [6.0, 10.0], [[6.0, 6.0], [10.0, 10.0]]),
    ]


def test_new_lines_compares_whole_lines_in_spite_of_ocr_noise():
    known = [("Total 14 items", "Export report")]
    assert new_lines(("Total 14 items", "Exp0rt report", "Total 15 items"), known) == ("Total 15 items",)
