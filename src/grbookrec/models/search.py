"""Exact search: the books closest to each reader, among all those they haven't read.

Books are numbered in the order of their vectors.
"""

from typing import Any

import faiss
import numpy as np
from scipy.sparse import csr_matrix

AT_ONCE = 500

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

        Books whose scores differ only by rounding can come in any order.
        """
        sizes = np.diff(own.indptr)
        # Readers with about as many books go together, because the search has to go
        # as deep as the longest profile needs.
        order = np.argsort(sizes, kind="stable")
        parts: list[tuple[Array, Array, Array]] = []
        for start in range(0, len(order), AT_ONCE):
            batch = order[start : start + AT_ONCE]
            deepest = min(depth + int(sizes[batch].max()), self.index.ntotal)
            _, found = self.index.search(readers[batch], deepest)
            known = own[batch].toarray() > 0
            kept = ~np.take_along_axis(known, found, axis=1)
            ranks = kept.cumsum(axis=1)
            rows, places = np.nonzero(kept & (ranks <= depth))
            parts.append((batch[rows], found[rows, places], ranks[rows, places]))
        # 32-bit numbers, because there are tens of millions of rows.
        rows, columns, ranks = (
            np.concatenate(column).astype(np.int32)
            for column in zip(*parts, strict=True)
        )
        return rows, columns, ranks
