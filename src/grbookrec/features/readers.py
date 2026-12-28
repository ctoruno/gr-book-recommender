"""What describes a reader: the last catalog books they read, and how much each counts.

A visitor of the app is described the same way, by the 5-7 books they pick.
"""

import numpy as np

from grbookrec.models.als import RATING_WEIGHTS

HISTORY = 50
# From the oldest read to the newest, in SQL. Many reads share a day, for example when
# a list was imported, so the order within a day is drawn once and for all.
ORDER = "event_date, md5_number_lower('history:' || user_id || ':' || work_id), work_id"


def latest(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Which reads make up each history, when a reader's go from `start` to `end`.

    There is a row per reader and `HISTORY` columns. Empty places hold -1.
    """
    rows = ends[:, None] - np.arange(1, HISTORY + 1)
    return np.where(rows >= starts[:, None], rows, -1)


def describe(
    rows: np.ndarray, places: np.ndarray, ratings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The books in each history, and their weights. An empty place has weight 0."""
    weights = np.where(rows >= 0, RATING_WEIGHTS[ratings[rows]], 0)
    return np.where(rows >= 0, places[rows], 0).astype(np.int64), weights
