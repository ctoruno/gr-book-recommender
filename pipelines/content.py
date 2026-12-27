"""The content baseline: suggest the books that sound like the ones a reader has read.

Run with `uv run python pipelines/content.py`, after pipelines/embed.py and
pipelines/popularity.py.
"""

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

# The lists are made in several threads. More of them inside each would slow it down.
# This only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
from embed import ENCODING
from evaluation import WINDOWS, score_model
from scipy.sparse import csr_matrix

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.eval.metrics import DEPTH
from grbookrec.models import content
from grbookrec.models.als import top

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "results" / "content.json"


def load_vectors(interim: Path, works: np.ndarray) -> np.ndarray:
    """The saved vectors of these works. Raise if they can't be used."""
    folder = interim / "embeddings"
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if (
        manifest.get("clean_manifest_sha256")
        != sha256(interim / "clean" / "manifest.json")
        or manifest["encoding"] != ENCODING
    ):
        raise ValueError(
            "The embeddings are missing, or were made from other clean tables or with "
            "another model. Run pipelines/embed.py."
        )
    known = np.load(folder / "works.npy")
    if not np.isin(works, known).all():
        raise ValueError("Some books have no embedding. Run pipelines/embed.py.")
    return np.load(folder / "vectors.npy")[np.searchsorted(known, works)]


def recommend(
    db: duckdb.DuckDBPyConnection, window: str, profile: str, interim: Path
) -> None:
    """Create `lists`. A reader without a catalog book in their profile gets none."""
    works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
    works = np.asarray(works["work_id"])
    vectors = content.center(load_vectors(interim, works))
    known = db.sql(f"""
        select reader, work_id from profile_{profile}
        semi join readers using (reader) semi join catalog using (work_id)
    """).fetchnumpy()
    readers, rows = np.unique(known["reader"], return_inverse=True)
    columns = np.searchsorted(works, known["work_id"])
    ones = np.ones(len(rows), dtype=np.float32)
    profiles = csr_matrix((ones, (rows, columns)), shape=(len(readers), len(works)))
    # The same order of books every time, because it changes the last digit of a sum.
    profiles.sort_indices()
    placed = content.place(vectors, profiles)
    rows, columns, ranks = top(placed, vectors, profiles, DEPTH)
    found = {"reader": readers[rows], "work_id": works[columns], "rank": ranks}
    db.register("found", found)
    db.execute("create or replace table lists as from found")
    db.unregister("found")


def main(
    names: Sequence[str] = WINDOWS, interim: Path | None = None, report: Path = REPORT
) -> int:
    interim = interim or Settings().data_dir / "interim"
    settings = {**ENCODING, "centered": True}
    return score_model(
        "content", settings, recommend, names, interim, report, "popularity"
    )


if __name__ == "__main__":
    sys.exit(main())
