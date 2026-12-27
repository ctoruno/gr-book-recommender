"""Implicit ALS: learn a vector for every book, and place readers by what they read.

Books are columns, in the order of their work IDs.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from implicit.recommender_base import ModelFitError
from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_matrix

# How much a read counts, by its rating. Without a rating (0), it counts as 3 stars.
RATING_WEIGHTS = np.array([1, 0.25, 0.5, 1, 1.5, 2], dtype=np.float32)
BATCH = 100

Array = np.ndarray
Matrix = csr_matrix


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    factors: int = Field(gt=0)
    alpha: float = Field(gt=0)
    regularization: float = Field(ge=0)
    iterations: int = Field(gt=0)


def matrix(rows: Array, columns: Array, ratings: Array, shape: Any) -> Matrix:
    """Reads as a table of readers by books, holding the weight of each read."""
    reads = csr_matrix((RATING_WEIGHTS[ratings], (rows, columns)), shape=shape)
    reads.sort_indices()
    return reads


def train(reads: Matrix, params: Params, seed: int) -> Array:
    """The vector of every book."""
    model = _model(params, seed)
    try:
        model.fit(reads, show_progress=False)
    except ModelFitError as error:
        raise ValueError(f"ALS can't be trained with {params}: {error}") from error
    return model.item_factors


def place(vectors: Array, profiles: Matrix, params: Params) -> Array:
    """The vector of every reader, worked out from their books alone."""
    model = _model(params)
    model.item_factors = vectors
    return model.recalculate_user(np.arange(len(profiles.indptr) - 1), profiles)


def top(
    readers: Array, vectors: Array, profiles: Matrix, depth: int
) -> tuple[Array, Array, Array]:
    """The best books for each reader outside their profile, as rows, columns, ranks.

    Books with equal scores are in the order of their columns.
    """

    def batch(start: int) -> tuple[Array, Array, Array]:
        scores = readers[start : start + BATCH] @ vectors.T
        known = profiles[start : start + BATCH].tocoo()
        scores[known.row, known.col] = -np.inf
        if depth < scores.shape[1]:
            # Everything that ties with the last place stays, and is cut off below.
            last = np.partition(scores, -depth, axis=1)[:, -depth]
            rows, columns = np.nonzero(scores >= last[:, None])
        else:
            rows, columns = np.nonzero(scores > -np.inf)
        values = scores[rows, columns]
        order = np.lexsort((columns, -values, rows))
        order = order[values[order] > -np.inf]
        rows, columns = rows[order], columns[order]
        firsts = np.searchsorted(rows, rows)
        ranks = np.arange(len(rows)) - firsts + 1
        kept = ranks <= depth
        return rows[kept] + start, columns[kept], ranks[kept]

    def batches() -> Iterator[tuple[Array, Array, Array]]:
        with ThreadPoolExecutor() as threads:
            yield from threads.map(batch, range(0, len(readers), BATCH))

    # 32-bit numbers, because there are tens of millions of rows.
    parts = [[part.astype(np.int32) for part in found] for found in batches()]
    rows, columns, ranks = (
        np.concatenate(column) for column in zip(*parts, strict=True)
    )
    return rows, columns, ranks


def _model(params: Params, seed: int | None = None) -> Any:
    return AlternatingLeastSquares(**params.model_dump(), random_state=seed)
