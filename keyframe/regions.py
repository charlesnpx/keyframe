"""Compare local changes across the entire screen, including both margins."""

import cv2
import numpy as np
from PIL import Image

GRID_W, GRID_H, TILE = 160, 88, 8
LARGE_CHANGE = 10.0


def signature(image: Image.Image) -> np.ndarray:
    """Keep a small, deterministic brightness map for comparisons."""
    return np.asarray(
        image.convert("L").resize((GRID_W, GRID_H), Image.Resampling.BOX),
        dtype=np.uint8,
    )


def tile_differences(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    delta = np.abs(current.astype(np.int16) - previous.astype(np.int16))
    return delta.reshape(GRID_H // TILE, TILE, GRID_W // TILE, TILE).mean((1, 3))


def region_change(previous: np.ndarray, current: np.ndarray, ignored: np.ndarray | None = None) -> float:
    """Average the three largest tile differences on the 0–255 brightness scale."""
    tiles = tile_differences(previous, current)
    if ignored is not None:
        tiles = np.where(ignored, 0, tiles)
    return float(np.partition(tiles.ravel(), -3)[-3:].mean())


SMALL_LEVEL = 40
SMALL_PIXELS = 12


def tile_change_counts(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Count changed native pixels in each tile of the same grid.

    This finds one digit or a checkbox. It also finds the cursor, so a hit is
    a reason to look closer and never proof of a new screen.
    """
    _, changed = cv2.threshold(cv2.absdiff(previous, current), SMALL_LEVEL, 1, cv2.THRESH_BINARY)
    totals = cv2.integral(changed)
    rows, columns = (
        [index * size // count for index in range(count + 1)]
        for size, count in zip(changed.shape, (GRID_H // TILE, GRID_W // TILE))
    )
    return np.diff(np.diff(totals[np.ix_(rows, columns)], axis=0), axis=1)


def small_change(previous: np.ndarray, current: np.ndarray) -> int:
    return int(tile_change_counts(previous, current).max())
