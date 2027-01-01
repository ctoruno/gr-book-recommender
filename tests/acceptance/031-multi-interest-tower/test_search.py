"""AC7-AC9: the search with several points finds exactly the books closest to any."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from grbookrec.models.search import Search

# Books whose scores are closer than this may swap places.
CLOSE = 1e-6


def unit(rng: np.random.Generator, *shape: int) -> np.ndarray:
    rows = rng.normal(size=(*shape, 128))
    rows /= np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows.astype(np.float32)


def find(
    readers: np.ndarray, books: np.ndarray, own: list[np.ndarray], depth: int = 200
) -> list[list[int]]:
    """The books of each reader, by rank. Ranks must be 1, 2, 3 and so on."""
    ends = np.cumsum([0, *(len(known) for known in own)])
    columns = np.concatenate(own)
    ones = np.ones(len(columns), dtype=np.float32)
    profiles = csr_matrix((ones, columns, ends), shape=(len(own), len(books)))
    rows, columns, ranks = Search(books).find(readers, profiles, depth)
    lists = []
    for reader in range(len(readers)):
        mine = rows == reader
        order = np.argsort(ranks[mine])
        assert ranks[mine][order].tolist() == list(range(1, mine.sum() + 1))
        lists.append(columns[mine][order].tolist())
    return lists


def check_exact(
    points: np.ndarray, books: np.ndarray, own: list[np.ndarray]
) -> list[list[int]]:
    """Compare with every book, one reader at a time."""
    lists = find(points, books, own)
    for mine, known, found in zip(points, own, lists, strict=True):
        assert len(set(found)) == len(found)
        assert not set(found) & set(known.tolist())
        scores = (books @ mine.T).max(axis=1).astype(np.float64)
        best = np.sort(np.delete(scores, known))[::-1][:200]
        assert len(found) == len(best)
        assert np.abs(scores[found] - best).max() < CLOSE
    return lists


def test_ac7_one_point_is_the_ordinary_search() -> None:
    rng = np.random.default_rng(0)
    books, readers = unit(rng, 4_000), unit(rng, 700)
    own = [rng.choice(4_000, rng.integers(1, 600), replace=False) for _ in readers]
    ordinary, found = find(readers, books, own), find(readers[:, None], books, own)
    for reader, one, two in zip(readers, ordinary, found, strict=True):
        scores = books @ reader
        assert scores[one] == pytest.approx(scores[two], abs=CLOSE)


@pytest.mark.parametrize("count", [2, 4, 8])
def test_ac8_the_same_as_brute_force(count: int) -> None:
    rng = np.random.default_rng(count)
    books, points = unit(rng, 4_000), unit(rng, 700, count)
    own = [rng.choice(4_000, rng.integers(1, 600), replace=False) for _ in points]
    check_exact(points, books, own)


def test_ac9_the_same_point_twice() -> None:
    rng = np.random.default_rng(1)
    books, one = unit(rng, 1_000), unit(rng, 3, 1)
    lists = check_exact(np.repeat(one, 4, axis=1), books, [np.array([5])] * 3)
    assert all(len(found) == 200 for found in lists)


def test_ac9_own_books_leave_no_gap() -> None:
    rng = np.random.default_rng(2)
    books, points = unit(rng, 1_000), unit(rng, 3, 4)
    nearest = np.argsort(-(points @ books.T).max(axis=1), axis=1)
    # Everything they are closest to is on their shelves already.
    own = [nearest[0, :5], nearest[1, :350], nearest[2, :200]]
    assert all(len(found) == 200 for found in check_exact(points, books, own))


def test_ac9_a_small_catalog() -> None:
    rng = np.random.default_rng(3)
    books, points = unit(rng, 150), unit(rng, 2, 4)
    own = [rng.choice(150, 60, replace=False), np.array([7])]
    lists = check_exact(points, books, own)
    assert [len(found) for found in lists] == [90, 149]
