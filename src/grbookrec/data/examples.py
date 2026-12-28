"""Training examples: guess a book from the ones its reader had read before that day."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple

import duckdb
import numpy as np

from grbookrec.data.windows import history
from grbookrec.features.readers import HISTORY, ORDER, describe, latest

MIN_HISTORY = 3
PER_READER = 20
# A day with this many books by one reader is an import. The flag in the clean reads
# can't be used, because it also counts books that were finished after the cutoff.
IMPORT_SIZE = 20
SHORT = (3, 10)


@dataclass(frozen=True)
class Reads:
    """Reads by reader, and from the oldest to the newest. Days count from 1970."""

    reader: np.ndarray
    place: np.ndarray
    rating: np.ndarray
    day: np.ndarray


class Batch(NamedTuple):
    """`known` says which targets of the others each reader has read too."""

    history: np.ndarray
    weights: np.ndarray
    targets: np.ndarray
    known: np.ndarray


def load_reads(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path, one_in: int = 1
) -> Reads:
    """What one 5-core user in `one_in` read of the table `catalog` before the window.

    Books are numbered in the order of their work IDs.
    """
    users = (interim / "split" / window / "users.parquet").as_posix()
    history(db, window, core_only=True, interim=interim).create_view(
        "core", replace=True
    )
    db.execute(f"""
        create or replace temp table places as
        select work_id, row_number() over (order by work_id)::int - 1 as place
        from catalog;
        create or replace temp table numbers as
        select user_id, number // {one_in} as number from (
            select user_id, row_number() over (order by user_id)::int - 1 as number
            from '{users}' where in_core
        ) where number % {one_in} = 0;
    """)
    # As in pipelines/als.py: hold the small tables in memory, not the reads.
    db.execute("set disabled_optimizers = 'join_order,build_side_probe_side'")
    rows = db.sql(f"""
        select number as reader, place, rating,
            (event_date - date '1970-01-01')::int as day
        from core join numbers using (user_id) join places using (work_id)
        order by number, {ORDER}
    """).fetchnumpy()
    db.execute("reset disabled_optimizers")
    return Reads(**{name: np.asarray(values) for name, values in rows.items()})


class Examples:
    """The reads to practice on, and how to draw batches of them."""

    def __init__(
        self, reads: Reads, books: int, cutoff: date, months: int, short_share: float
    ) -> None:
        self.reads, self.books, self.short_share = reads, books, short_share
        rows, readers = np.arange(len(reads.reader)), int(reads.reader.max()) + 1
        # Where the reads of each reader start. The last entry is the end of them all.
        self.starts = np.searchsorted(reads.reader, np.arange(readers + 1))
        new_day = np.ones(len(rows), dtype=bool)
        new_day[1:] = (np.diff(reads.reader) != 0) | (np.diff(reads.day) != 0)
        # Where the day of each read starts, which is where its history ends.
        self.day_start = np.maximum.accumulate(np.where(new_day, rows, 0))
        days = np.cumsum(new_day) - 1
        recent = reads.day >= (_months_before(cutoff, months) - date(1970, 1, 1)).days
        enough = self.day_start - self.starts[reads.reader] >= MIN_HISTORY
        imported = np.bincount(days)[days] >= IMPORT_SIZE
        self.targets = np.flatnonzero(recent & enough & ~imported)

        own = np.bincount(reads.reader[self.targets], minlength=readers)
        drawn = np.minimum(own, PER_READER)
        self.per_epoch = int(drawn.sum())
        # The chance of each target to be in an epoch, added up by book.
        chance = (drawn / np.maximum(own, 1))[reads.reader[self.targets]]
        expected = np.bincount(
            reads.place[self.targets], weights=chance, minlength=books
        )
        with np.errstate(divide="ignore"):
            # The log of each book's share. A book that is never a target gets -inf.
            self.logq = np.log(expected / expected.sum()).astype(np.float32)

    def epoch(self, rng: np.random.Generator) -> np.ndarray:
        """Up to 20 targets of each reader, shuffled."""
        readers = self.reads.reader[self.targets]
        order = np.lexsort((rng.random(len(readers)), readers))
        readers = readers[order]
        turn = np.arange(len(readers)) - np.searchsorted(readers, readers)
        return rng.permutation(self.targets[order[turn < PER_READER]])

    def batch(self, targets: np.ndarray, rng: np.random.Generator) -> Batch:
        starts = self.starts[self.reads.reader[targets]]
        ends = self.day_start[targets]
        rows = latest(starts, ends)
        short = rng.random(len(targets)) < self.short_share
        rows[short] = _some(starts[short], ends[short], rng)
        places, weights = describe(rows, self.reads.place, self.reads.rating)
        return Batch(places, weights, self.reads.place[targets], self._known(targets))

    def _known(self, targets: np.ndarray) -> np.ndarray:
        """Which targets each reader read at any time before the cutoff, but its own."""
        readers, size = self.reads.reader[targets], len(targets)
        books, columns = np.unique(self.reads.place[targets], return_inverse=True)
        column_of = np.full(self.books, -1)
        column_of[books] = np.arange(len(books))
        # Every read of every reader in the batch, next to each other.
        starts, counts = self.starts[readers], np.diff(self.starts)[readers]
        shifts = np.repeat(starts - np.cumsum(counts) + counts, counts)
        rows = np.repeat(np.arange(size), counts)
        found = column_of[self.reads.place[np.arange(len(rows)) + shifts]]
        read = np.zeros((size, len(books)), dtype=bool)
        read[rows[found >= 0], found[found >= 0]] = True
        known = read[:, columns]
        np.fill_diagonal(known, False)
        return known


def _some(starts: np.ndarray, ends: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """3-10 different reads from anywhere between each start and end, or all of them."""
    least, most = SHORT
    sizes = np.minimum(rng.integers(least, most + 1, len(starts)), ends - starts)
    rows = np.full((len(starts), HISTORY), -1)
    # Floyd's way to draw without repeats: each turn has one more read to choose from,
    # and takes that one if its draw was taken before.
    for turn in range(most):
        newest = ends - sizes + turn
        drawn = starts + (rng.random(len(starts)) * (newest - starts + 1)).astype(int)
        taken = (rows[:, :turn] == drawn[:, None]).any(axis=1)
        rows[:, turn] = np.where(turn < sizes, np.where(taken, newest, drawn), -1)
    return rows


def _months_before(day: date, months: int) -> date:
    """The first day of an earlier month."""
    count = day.year * 12 + day.month - 1 - months
    return date(count // 12, count % 12 + 1, 1)
