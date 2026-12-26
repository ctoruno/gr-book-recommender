"""AC5-AC11: metrics, slices and intervals, on tables small enough to check by hand."""

from collections.abc import Iterable, Iterator
from math import log2, sqrt

import duckdb
import numpy as np
import pytest

from grbookrec.eval.bootstrap import intervals, paired_difference
from grbookrec.eval.metrics import check_lists, coverage, score_readers

CATALOG = 400
# Reader, book, grade, and the fewest ratings of the book's popularity group.
TARGETS = [
    *((1, work, 1, 50) for work in range(1, 13)),
    *((2, 10, 3, 200), (2, 11, 1, 200)),
    *((3, 11, 2, 200), (3, 300, 3, 10_000)),
    (4, 150, 1, 1_000),
    (5, 5, 1, 50),
    (6, 399, 1, 50),
]
# Readers 1, 2, 3 and 6 get books 1 to 200 in order, reader 4 gets 101 to 200, and
# reader 5 gets nothing.
LISTS = [
    *((reader, rank, rank) for reader in (1, 2, 3, 6) for rank in range(1, 201)),
    *((4, 100 + rank, rank) for rank in range(1, 101)),
]


def make(db: duckdb.DuckDBPyConnection, lists: Iterable[tuple[int, int, int]]) -> None:
    def values(rows: Iterable[tuple[int, ...]]) -> str:
        return ", ".join(map(str, rows))

    db.execute(f"""
        create table catalog as
        select range::int as work_id from range(1, {CATALOG + 1});
        create table readers as select range::int as reader from range(1, 7);
        create table profile as from (values (1, 250), (2, 251)) t(reader, work_id);
        create table targets as from (values {values(TARGETS)})
            t(reader, work_id, grade, popularity_group);
        create table lists as from (values {values(lists)}) t(reader, work_id, rank);
    """)


@pytest.fixture
def db() -> Iterator[duckdb.DuckDBPyConnection]:
    with duckdb.connect() as connection:
        yield connection


def scores(db: duckdb.DuckDBPyConnection) -> dict[int, dict[str, float | None]]:
    result = score_readers(db, lists="lists", readers="readers", targets="targets")
    rows = [dict(zip(result.columns, r, strict=True)) for r in result.fetchall()]
    return {row.pop("reader"): row for row in rows}


def test_ac5_metrics_match_values_worked_out_by_hand(
    db: duckdb.DuckDBPyConnection,
) -> None:
    make(db, LISTS)
    found = scores(db)
    # Recall at 10, 50, 100 and 200, then NDCG at 10, then MRR.
    expected = {
        1: [10 / 12, 1, 1, 1, 1, 1],
        2: [1 / 2, 1, 1, 1, (7 / log2(11)) / (7 + 1 / log2(3)), 1 / 10],
        3: [0, 1 / 2, 1 / 2, 1 / 2, 0, 1 / 11],
        4: [0, 1, 1, 1, 0, 1 / 50],
    }
    names = [f"recall_at_{k}" for k in (10, 50, 100, 200)] + ["ndcg_at_10", "mrr"]
    for reader, values in expected.items():
        assert [found[reader][name] for name in names] == pytest.approx(values), reader
    # The top 10s hold books 1-10 and 101-110, and the full lists hold 1-200.
    assert coverage(db, 10, lists="lists", catalog="catalog") == 20 / CATALOG
    assert coverage(db, 200, lists="lists", catalog="catalog") == 200 / CATALOG


def test_ac5_the_order_of_grades_matters(db: duckdb.DuckDBPyConnection) -> None:
    make(db, LISTS)
    db.execute("delete from targets")
    db.execute("insert into targets values (1, 1, 1, 50), (1, 2, 2, 50), (1, 3, 3, 50)")
    gained = 1 + 3 / log2(3) + 7 / 2
    best = 7 + 3 / log2(3) + 1 / 2
    assert scores(db)[1]["ndcg_at_10"] == pytest.approx(gained / best)


def test_ac6_readers_without_a_hit_or_a_list_score_zero(
    db: duckdb.DuckDBPyConnection,
) -> None:
    make(db, LISTS)
    found = scores(db)
    assert list(found) == [1, 2, 3, 4, 5, 6]
    for reader in (5, 6):
        metrics = {k: v for k, v in found[reader].items() if not k.startswith("group")}
        assert set(metrics.values()) == {0}
    recall = np.array([[row["recall_at_200"]] for row in found.values()], dtype=float)
    assert intervals(recall)[0][0] == pytest.approx((1 + 1 + 0.5 + 1 + 0 + 0) / 6)


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ((4, 101, 150), "same book twice"),
        ((4, 1, 100), "same rank twice"),
        ((4, 1, 0), "rank outside 1-200"),
        ((4, 1, 201), "rank outside 1-200"),
        ((4, CATALOG + 1, 150), "outside the catalog"),
        ((1, 250, 200), "already in the reader's profile"),
        ((7, 1, 1), "unknown reader"),
    ],
)
def test_ac7_invalid_lists_are_refused(
    db: duckdb.DuckDBPyConnection, row: tuple[int, int, int], problem: str
) -> None:
    good = [one for one in LISTS if one[::2] != row[::2] or problem.startswith("same")]
    make(db, good)
    sources = {"readers": "readers", "catalog": "catalog", "profile": "profile"}
    check_lists(db, lists="lists", **sources)
    db.execute("insert into lists values (?, ?, ?)", row)
    with pytest.raises(ValueError, match=problem):
        check_lists(db, lists="lists", **sources)


def test_ac8_popularity_groups_count_only_their_own_books(
    db: duckdb.DuckDBPyConnection,
) -> None:
    make(db, LISTS)
    found = scores(db)
    groups = {
        reader: [row[f"group_{least}"] for least in (50, 200, 1_000, 10_000)]
        for reader, row in found.items()
    }
    assert groups == {
        1: [1, None, None, None],
        2: [None, 1, None, None],
        3: [None, 1, None, 0],
        4: [None, None, 1, None],
        5: [0, None, None, None],
        6: [0, None, None, None],
    }
    rare = np.array([[row["group_50"]] for row in found.values()], dtype=float)
    assert intervals(rare)[0][0] == pytest.approx(1 / 3)


def test_ac10_intervals() -> None:
    rng = np.random.default_rng(0)
    sample = rng.exponential(size=(20_000, 1))
    value, low, high = intervals(sample)
    assert [part.tolist() for part in intervals(sample)] == [
        part.tolist() for part in (value, low, high)
    ]
    assert value[0] == pytest.approx(sample.mean())
    expected = 2 * 1.96 * sample.std() / sqrt(len(sample))
    assert high[0] - low[0] == pytest.approx(expected, rel=0.1)
    _, low, high = intervals(np.full((50, 1), 0.3))
    assert high[0] - low[0] == pytest.approx(0, abs=1e-12)


def test_ac11_paired_difference() -> None:
    first = np.random.default_rng(1).uniform(0, 0.9, 500)
    value, low, high = paired_difference(first + 0.1, first)
    assert value == pytest.approx(0.1)
    assert high - low == pytest.approx(0, abs=1e-12)
    _, lows, highs = intervals(np.column_stack([first, first + 0.1]))
    assert ((highs - lows) > 0.01).all()
