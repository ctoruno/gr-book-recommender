"""AC2-AC5: the model itself, on small matrices."""

import numpy as np
import pytest
from synthetic import planted_reads

from grbookrec.models import als

PARAMS = als.Params(factors=8, alpha=10, regularization=1, iterations=10)


@pytest.fixture(scope="module")
def planted() -> tuple[np.ndarray, np.ndarray]:
    """The works of the planted graph, and the vectors trained on it."""
    rows = planted_reads()
    users = {user: number for number, user in enumerate(sorted({r[0] for r in rows}))}
    works = np.array(sorted({row[1] for row in rows}))
    reads = als.matrix(
        np.array([users[row[0]] for row in rows]),
        np.searchsorted(works, [row[1] for row in rows]),
        np.array([row[2] for row in rows]),
        (len(users), len(works)),
    )
    return works, als.train(reads, PARAMS, seed=1)


def profile(works: np.ndarray, ratings: dict[int, int]) -> als.Matrix:
    columns = np.searchsorted(works, list(ratings))
    rows = np.zeros(len(ratings), dtype=int)
    return als.matrix(rows, columns, np.array(list(ratings.values())), (1, len(works)))


def test_ac2_fold_in_is_the_exact_solution() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(12, 3)).astype(np.float32)
    params = als.Params(factors=3, alpha=7, regularization=0.5, iterations=1)
    weights = {0: 1, 1: 0.25, 2: 0.5, 3: 1, 4: 1.5, 5: 2}
    books, ratings = [0, 3, 4, 7, 9, 11], [0, 1, 2, 3, 4, 5]
    read = als.matrix(
        np.zeros(6, dtype=int), np.array(books), np.array(ratings), (1, 12)
    )
    # Every book has confidence 1 and preference 0, except the ones that were read.
    confidence, preference = np.ones(12), np.zeros(12)
    confidence[books] = [7 * weights[rating] for rating in ratings]
    preference[books] = 1
    left = (vectors.T * confidence) @ vectors + 0.5 * np.eye(3)
    expected = np.linalg.solve(left, vectors.T @ (confidence * preference))
    [found] = als.place(vectors, read, params)
    assert found == pytest.approx(expected, abs=1e-4)


def test_ac3_a_stranger_gets_books_from_their_group(
    planted: tuple[np.ndarray, np.ndarray],
) -> None:
    works, vectors = planted
    for group in (1, 2, 3, 4):
        read = profile(works, {group * 100 + n: 5 for n in range(5)})
        _, columns, _ = als.top(als.place(vectors, read, PARAMS), vectors, read, 10)
        assert np.mean(works[columns] // 100 == group) >= 0.8


def test_ac4_a_high_rating_pulls_harder(
    planted: tuple[np.ndarray, np.ndarray],
) -> None:
    works, vectors = planted
    first, second = [100, 101, 102], [200, 201, 202]
    loved = profile(works, dict.fromkeys(first, 5) | dict.fromkeys(second, 1))
    hated = profile(works, dict.fromkeys(first, 1) | dict.fromkeys(second, 5))
    columns = np.searchsorted(works, first)
    scores = [
        als.place(vectors, read, PARAMS) @ vectors[columns].T for read in (loved, hated)
    ]
    assert scores[0].mean() > scores[1].mean()


def test_ac5_lists_are_ordered_and_leave_out_the_profile() -> None:
    # The score of each book is its only number, times 1 for the first reader and -1
    # for the second.
    vectors = np.array([[3], [1], [2], [1], [1], [5]], dtype=np.float32)
    readers = np.array([[1], [-1]], dtype=np.float32)
    read = als.matrix(np.array([0, 1]), np.array([5, 3]), np.array([5, 1]), (2, 6))

    def lists(depth: int) -> dict[int, list[int]]:
        rows, columns, ranks = als.top(readers, vectors, read, depth)
        found: dict[int, list[int]] = {0: [], 1: []}
        for row, column, rank in sorted(zip(rows, columns, ranks, strict=True)):
            del rank
            found[int(row)].append(int(column))
        for row in (0, 1):
            assert sorted(ranks[rows == row]) == list(range(1, len(found[row]) + 1))
        order = np.lexsort((ranks, rows))
        return {
            row: [
                int(c)
                for r, c in zip(rows[order], columns[order], strict=True)
                if r == row
            ]
            for row in (0, 1)
        }

    assert lists(3) == {0: [0, 2, 1], 1: [1, 4, 2]}
    # Everything but the profile, when the catalog is smaller than the list.
    assert lists(200) == {0: [0, 2, 1, 3, 4], 1: [1, 4, 2, 0, 5]}
