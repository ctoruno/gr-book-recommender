"""Exact search: the books closest to each reader, among all those they haven't read.

Books are numbered in the order of their vectors. A reader is one point, or several, and
then the closest one counts.
"""

from typing import Any

import faiss
import numpy as np
from scipy.sparse import csr_matrix

AT_ONCE = 500
PAIRS = 100_000

Array = np.ndarray


class Search:
    def __init__(self, vectors: Array) -> None:
        # The faiss package doesn't declare the types of its Python functions.
        self.index: Any = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def find(
        self, readers: Array, own: csr_matrix, depth: int
    ) -> tuple[Array, Array, Array]:
        """The best books outside each reader's `own`, as rows, columns and ranks.

        `readers` has a row per reader, or a table of points per reader.
        Books whose scores differ only by rounding can come in any order.
        """
        points = readers if readers.ndim == 3 else readers[:, None]
        sizes = np.diff(own.indptr)
        # Readers with about as many books go together, because the search has to go
        # as deep as the longest profile needs.
        order = np.argsort(sizes, kind="stable")
        parts: list[tuple[Array, Array, Array]] = []
        for start in range(0, len(order), AT_ONCE):
            batch = order[start : start + AT_ONCE]
            deepest = min(depth + int(sizes[batch].max()), self.index.ntotal)
            # As deep for each point, because all the best books may be close to one.
            flat = points[batch].reshape(-1, points.shape[2])
            scores, found = self.index.search(flat, deepest)
            found = found.reshape(len(batch), -1)
            known = own[batch].toarray() > 0
            kept = np.ones(found.shape, dtype=bool)
            if points.shape[1] > 1:
                best = np.argsort(-scores.reshape(found.shape), axis=1, kind="stable")
                found = np.take_along_axis(found, best, axis=1)
                kept = _first_times(found)
            kept &= ~np.take_along_axis(known, found, axis=1)
            ranks = kept.cumsum(axis=1)
            rows, places = np.nonzero(kept & (ranks <= depth))
            parts.append((batch[rows], found[rows, places], ranks[rows, places]))
        # 32-bit numbers, because there are tens of millions of rows.
        rows, columns, ranks = (
            np.concatenate(column).astype(np.int32)
            for column in zip(*parts, strict=True)
        )
        return rows, columns, ranks


def _first_times(rows: Array) -> Array:
    """Whether each value is there for the first time in its row."""
    order = np.argsort(rows, axis=1, kind="stable")
    values = np.take_along_axis(rows, order, axis=1)
    first = np.ones(rows.shape, dtype=bool)
    first[:, 1:] = values[:, 1:] != values[:, :-1]
    found = np.empty_like(first)
    np.put_along_axis(found, order, first, axis=1)
    return found


def scores(readers: Array, vectors: Array, rows: Array, columns: Array) -> Array:
    """How close each book is to its reader's closest point, for pairs of the two."""
    points = readers if readers.ndim == 3 else readers[:, None]
    found = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), PAIRS):
        part = slice(start, start + PAIRS)
        products = np.einsum("npd,nd->np", points[rows[part]], vectors[columns[part]])
        found[part] = products.max(axis=1)
    return found
