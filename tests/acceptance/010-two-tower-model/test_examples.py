"""AC3 and AC9-AC12: which books are practiced on, and what is known before each."""

from datetime import date

import numpy as np
import pytest

from grbookrec.data.examples import Batch, Examples, Reads
from grbookrec.features.readers import HISTORY

BOOKS = 400
CUTOFF = date(2015, 11, 1)
SINCE = (date(2015, 5, 1) - date(1970, 1, 1)).days
IMPORTER, FAN, STARTER = 0, 1, 2


def make_reads() -> Reads:
    """An importer, a reader of 200 books, one of 4, and 300 ordinary readers.

    The number of a reader is also their place in the rows. All days are before the
    cutoff.
    """
    rng = np.random.default_rng(0)
    end = (CUTOFF - date(1970, 1, 1)).days
    days = {
        # 20 books on one recent day are an import. 19 on another are not.
        IMPORTER: [*range(end - 900, end - 895), *[end - 40] * 20, *[end - 30] * 19],
        FAN: sorted(rng.integers(end - 300, end, 200)),
        STARTER: [end - 9, end - 8, end - 7, end - 6],
    }
    for reader in range(3, 303):
        size = rng.integers(5, 90)
        days[reader] = sorted(rng.integers(end - 700, end, size))
    rows = [
        (reader, book, rng.integers(0, 6), day)
        for reader, own in days.items()
        for book, day in zip(rng.permutation(BOOKS)[: len(own)], own, strict=True)
    ]
    reader, place, rating, day = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    return Reads(reader=reader, place=place, rating=rating, day=day)


READS = make_reads()
DAYS = {
    (reader, place): day
    for reader, place, day in zip(READS.reader, READS.place, READS.day, strict=True)
}


@pytest.fixture(scope="module")
def examples() -> Examples:
    return Examples(READS, BOOKS, CUTOFF, months=6, short_share=0.4)


@pytest.fixture(scope="module")
def drawn(examples: Examples) -> tuple[np.ndarray, Batch]:
    """One epoch as a single batch, with the reads that are its targets."""
    rng = np.random.default_rng(1)
    targets = examples.epoch(rng)
    return targets, examples.batch(targets, rng)


def test_ac3_known_books_are_marked(drawn: tuple[np.ndarray, Batch]) -> None:
    targets, batch = drawn
    readers = READS.reader[targets]
    some = np.random.default_rng(2).integers(0, len(targets), (20_000, 2))
    for row, column in some:
        read = (readers[row], batch.targets[column]) in DAYS
        assert batch.known[row, column] == (read and row != column)
    # Two readers with the same target: neither is told that the other's is wrong.
    same = batch.targets[:, None] == batch.targets[None, :]
    np.fill_diagonal(same, False)
    assert same.any()
    assert batch.known[same].all()
    assert not batch.known.diagonal().any()


def test_ac9_histories_stop_before_the_day_of_the_target(
    drawn: tuple[np.ndarray, Batch],
) -> None:
    targets, batch = drawn
    assert batch.history.shape == (len(targets), HISTORY) == (len(targets), 50)
    for row, target in enumerate(targets):
        reader, day = READS.reader[target], READS.day[target]
        assert batch.targets[row] == READS.place[target]
        books = batch.history[row][batch.weights[row] > 0]
        assert 3 <= len(books) == len(set(books)) <= 50
        assert max(DAYS[reader, book] for book in books) < day


def test_ac9_ratings_become_weights(drawn: tuple[np.ndarray, Batch]) -> None:
    targets, batch = drawn
    ratings = {
        (reader, place): rating
        for reader, place, rating in zip(
            READS.reader, READS.place, READS.rating, strict=True
        )
    }
    by_rating = [1, 0.25, 0.5, 1, 1.5, 2]
    for row in range(200):
        reader = READS.reader[targets[row]]
        for book, weight in zip(batch.history[row], batch.weights[row], strict=True):
            assert weight in (0, by_rating[ratings.get((reader, book), 0)])


def test_ac10_who_is_a_target(examples: Examples) -> None:
    # Worked out again, one read at a time.
    expected = []
    for row, (reader, day) in enumerate(zip(READS.reader, READS.day, strict=True)):
        own = READS.day[READS.reader == reader]
        if day >= SINCE and (own < day).sum() >= 3 and (own == day).sum() < 20:
            expected.append(row)
    assert examples.targets.tolist() == expected
    of_importer = examples.targets[READS.reader[examples.targets] == IMPORTER]
    assert len(of_importer) == 19
    assert (READS.reader[examples.targets] == STARTER).sum() == 1


def test_ac10_a_longer_period_has_more_targets(examples: Examples) -> None:
    year = Examples(READS, BOOKS, CUTOFF, months=12, short_share=0.4)
    assert set(year.targets) > set(examples.targets)
    first = (date(2014, 11, 1) - date(1970, 1, 1)).days
    assert first <= READS.day[year.targets].min() < SINCE


def test_ac10_at_most_20_per_reader(examples: Examples) -> None:
    rng = np.random.default_rng(1)
    first, second = examples.epoch(rng), examples.epoch(rng)
    available = np.bincount(READS.reader[examples.targets])
    assert available[FAN] > 40
    for epoch in (first, second):
        assert len(epoch) == len(set(epoch)) == examples.per_epoch
        assert set(epoch) <= set(examples.targets)
        drawn = np.bincount(READS.reader[epoch], minlength=len(available))
        assert np.array_equal(drawn, np.minimum(available, 20))
    of_fan = [set(e[READS.reader[e] == FAN]) for e in (first, second)]
    assert of_fan[0] != of_fan[1]


def test_ac11_logq_matches_many_epochs(examples: Examples) -> None:
    rng = np.random.default_rng(1)
    epochs = 2_000
    counts = np.zeros(BOOKS)
    for _ in range(epochs):
        counts += np.bincount(READS.place[examples.epoch(rng)], minlength=BOOKS)
    expected = np.exp(examples.logq)
    assert expected.sum() == pytest.approx(1, abs=1e-5)
    assert counts / counts.sum() == pytest.approx(expected, rel=0.03)
    # Without the limit of 20, it would be clearly off.
    plain = np.bincount(READS.place[examples.targets], minlength=BOOKS)
    assert np.abs(plain / plain.sum() / expected - 1).max() > 0.1
    never = Examples(READS, BOOKS + 1, CUTOFF, months=6, short_share=0.4)
    assert np.isneginf(never.logq[BOOKS])


def test_ac12_some_histories_are_cut(examples: Examples) -> None:
    rng = np.random.default_rng(1)
    targets = np.concatenate([examples.epoch(rng) for _ in range(3)])
    before = np.array(
        [
            ((READS.reader == READS.reader[t]) & (READS.day < READS.day[t])).sum()
            for t in targets
        ]
    )
    # A history of 10 or fewer books can't be told apart.
    targets, before = targets[before > 10], before[before > 10]
    batch = examples.batch(targets, rng)
    sizes = (batch.weights > 0).sum(axis=1)
    cut = sizes <= 10
    assert cut.mean() == pytest.approx(0.4, abs=0.03)
    assert set(sizes[cut]) == set(range(3, 11))
    assert np.array_equal(sizes[~cut], np.minimum(before[~cut], 50))
    old = 0
    for row, target in enumerate(targets):
        reader, day = READS.reader[target], READS.day[target]
        earlier = np.sort(READS.day[(READS.reader == reader) & (READS.day < day)])
        books = batch.history[row][batch.weights[row] > 0]
        days = sorted(DAYS[reader, book] for book in books)
        if cut[row]:
            old += days[0] < earlier[-50:][0]
        else:
            assert days == earlier[-50:].tolist()
    # The cut ones come from the whole history, not only from its last 50 books.
    assert old > 0
