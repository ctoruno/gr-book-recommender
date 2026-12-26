"""How much an average over readers would move with another sample of readers."""

import numpy as np

SEED = 7
RESAMPLES = 1_000
TAILS = (2.5, 97.5)

Array = np.ndarray


def intervals(scores: Array, seed: int = SEED) -> tuple[Array, Array, Array]:
    """The mean of each column, and the low and high ends of its 95% interval.

    Rows are readers. An empty score (NaN) leaves the reader out of that column only.
    The same number of readers and seed always give the same resamples, so models that
    score the same readers can be compared.
    """
    known = ~np.isnan(scores)
    filled = np.where(known, scores, 0.0)
    counted = known.astype(float)
    rng, readers = np.random.default_rng(seed), len(scores)
    means = np.empty((RESAMPLES, scores.shape[1]))
    for number in range(RESAMPLES):
        drawn = rng.integers(0, readers, readers)
        # How many times each reader was drawn.
        times = np.bincount(drawn, minlength=readers).astype(float)
        # A resample can miss a very small slice. It then says nothing about it.
        with np.errstate(invalid="ignore"):
            means[number] = (times @ filled) / (times @ counted)
    low, high = np.nanpercentile(means, TAILS, axis=0)
    return filled.sum(axis=0) / counted.sum(axis=0), low, high


def paired_difference(
    first: Array, second: Array, seed: int = SEED
) -> tuple[float, float, float]:
    """The mean of `first - second` over the same readers, with its 95% interval."""
    value, low, high = intervals((first - second)[:, None], seed)
    return float(value[0]), float(low[0]), float(high[0])
