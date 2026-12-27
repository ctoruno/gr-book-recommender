"""Content kNN: place readers among the books they read, by what the books say.

Books are rows, in the order of their work IDs.
"""

import numpy as np
from scipy.sparse import csr_matrix


def center(vectors: np.ndarray) -> np.ndarray:
    """Take away what all the books have in common, and set the lengths back to 1."""
    moved = vectors - vectors.mean(axis=0, dtype=np.float64)
    moved /= np.linalg.norm(moved, axis=1, keepdims=True)
    return moved.astype(np.float32)


def place(vectors: np.ndarray, profiles: csr_matrix) -> np.ndarray:
    """The average of each reader's books. `profiles` has a 1 for each book read.

    Its length isn't 1, but that changes no reader's order of books.
    """
    return (profiles @ vectors) / np.diff(profiles.indptr)[:, None].astype(np.float32)
