"""AC1-AC5: the search gives exactly the best books that a reader hasn't read."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from grbookrec.models.search import Search

# Books whose scores are closer than this may swap places.
CLOSE = 1e-6


def unit(rng: np.random.Generator, count: int, size: int = 128) -> np.ndarray:
    rows = rng.normal(size=(count, size))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    return rows.astype(np.float32)


def profiles_of(own: list[np.ndarray], books: int) -> csr_matrix:
    columns = np.concatenate(own)
    ends = np.cumsum([0, *(len(books) for books in own)])
    ones = np.ones(len(columns), dtype=np.float32)
    return csr_matrix((ones, columns, ends), shape=(len(own), books))


def lists_of(
    found: tuple[np.ndarray, np.ndarray, np.ndarray], readers: int
) -> list[list[int]]:
    """The books of each reader, by rank. Ranks must be 1, 2, 3 and so on."""
    rows, columns, ranks = found
    lists = []
    for reader in range(readers):
        mine = rows == reader
        order = np.argsort(ranks[mine])
        assert ranks[mine][order].tolist() == list(range(1, mine.sum() + 1))
        lists.append(columns[mine][order].tolist())
    return lists


def check_exact(
    readers: np.ndarray, books: np.ndarray, own: list[np.ndarray], depth: int
) -> list[list[int]]:
    """Compare with every book, one reader at a time."""
    lists = lists_of(
        Search(books).find(readers, profiles_of(own, len(books)), depth), len(readers)
    )
    for reader, known, found in zip(readers, own, lists, strict=True):
        assert len(set(found)) == len(found)
        assert not set(found) & set(known.tolist())
        scores = (books @ reader).astype(np.float64)
        best = np.sort(np.delete(scores, known))[::-1][:depth]
        assert len(found) == len(best)
        assert np.abs(scores[found] - best).max() < CLOSE
    return lists


def test_ac1_the_same_as_brute_force() -> None:
    rng = np.random.default_rng(0)
    books, readers = unit(rng, 5_000), unit(rng, 1_200)
    own = [rng.choice(5_000, rng.integers(1, 900), replace=False) for _ in readers]
    check_exact(readers, books, own, 200)


def test_ac2_own_books_leave_no_gap() -> None:
    rng = np.random.default_rng(1)
    books, readers = unit(rng, 1_000), unit(rng, 3)
    nearest = np.argsort(-(readers @ books.T), axis=1)
    # Everything they are closest to is on their shelves already.
    own = [nearest[0, :5], nearest[1, :350], nearest[2, :200]]
    for found in check_exact(readers, books, own, 200):
        assert len(found) == 200


def test_ac3_by_hand() -> None:
    books = np.array([[1, 0], [0.8, 0.6], [0, 1], [-1, 0], [0.6, 0.8]], np.float32)
    readers = np.array([[1, 0], [0, 1]], dtype=np.float32)
    own = profiles_of([np.array([0]), np.array([3, 4])], 5)
    # From the right: 0.8, 0.6 and 0, without the first book. From above: 1, 0.6, 0.
    assert lists_of(Search(books).find(readers, own, 3), 2) == [[1, 4, 2], [2, 1, 0]]


def test_ac4_alone_or_in_a_batch() -> None:
    rng = np.random.default_rng(2)
    books, readers = unit(rng, 3_000), unit(rng, 600)
    own = [rng.choice(3_000, rng.integers(5, 400), replace=False) for _ in readers]
    together = check_exact(readers, books, own, 200)
    for number in range(0, 600, 60):
        one = slice(number, number + 1)
        [alone] = check_exact(readers[one], books, own[one], 200)
        scores = books @ readers[number]
        assert scores[alone] == pytest.approx(scores[together[number]], abs=CLOSE)


@pytest.mark.parametrize("known", [1, 60, 149, 150])
def test_ac5_a_small_catalog(known: int) -> None:
    rng = np.random.default_rng(3)
    books, readers = unit(rng, 150), unit(rng, 2)
    own = [rng.choice(150, known, replace=False), np.array([7])]
    if known == 150:
        lists = lists_of(Search(books).find(readers, profiles_of(own, 150), 200), 2)
        assert lists[0] == [] and len(lists[1]) == 149
        return
    lists = check_exact(readers, books, own, 200)
    assert [len(found) for found in lists] == [150 - known, 149]
