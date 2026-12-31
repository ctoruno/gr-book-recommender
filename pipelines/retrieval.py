"""Score the trained two-tower, with and without tags, next to the three baselines.

Run with `uv run python pipelines/retrieval.py`, after the three baselines and
`pipelines/two_tower.py --fetch full`. With `--measure`, it checks the search instead:
whether it finds the same books as brute force, and how fast.
"""

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

# As in content.py: this only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
from evaluation import PROFILES, WINDOWS, connect, refuse_window_c, score_model
from two_tower import load_model, load_profile, open_sample

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.eval.metrics import DEPTH
from grbookrec.eval.results import Count, Record, Share, WindowName
from grbookrec.models.als import top
from grbookrec.models.search import Search
from grbookrec.training import SavedManifest

ROOT = Path(__file__).parents[1]
DATA = ROOT / "site" / "src" / "data"

BASELINES = ("popularity", "als", "content")
# The folder of each version, and what it is compared with. The main one comes last.
VERSIONS = {
    "two-tower-without-tags": ("without-tags", BASELINES),
    "two-tower": ("with-tags", (*BASELINES, "two-tower-without-tags")),
}
TIMED = 1_000


class SearchCheck(Record):
    """The search against brute force. There is a list per reader and profile."""

    window: WindowName
    books: Count
    readers: Count
    lists: Count
    # The share of the lists that hold the same books.
    same_books: Share
    median_milliseconds: float


def model_folder(interim: Path, window: str, version: str) -> Path:
    return interim / "two-tower" / "models" / window / VERSIONS[version][0]


def check_model(interim: Path, window: str, version: str) -> SavedManifest:
    """What the model was made from. Raise if that isn't what we have now."""
    folder = model_folder(interim, window, version)
    path = folder / "manifest.json"
    made = SavedManifest.load(path) if path.exists() else None
    split = interim / "split" / "manifest.json"
    vectors = interim / "embeddings" / "vectors.npy"
    if (
        made is None
        or not (split.exists() and vectors.exists())
        or made.split_manifest_sha256 != sha256(split)
        or made.embeddings_sha256 != sha256(vectors)
    ):
        raise ValueError(
            f"The model in {folder} is missing, or was made from other tables or "
            "embeddings. Run pipelines/two_tower.py --fetch full."
        )
    model = folder / "model.pt"
    if not model.exists() or sha256(model) != made.files["model.pt"]:
        raise ValueError(f"{model} is damaged. Fetch it again.")
    return made


def check_baselines(interim: Path, names: Sequence[str]) -> None:
    for model in BASELINES:
        for window in names:
            for profile in PROFILES:
                path = interim / "results" / model / f"{window}-{profile}.parquet"
                if not path.exists():
                    raise ValueError(f"{path} is missing. Run pipelines/{model}.py.")


def describe(interim: Path, names: Sequence[str], version: str) -> dict[str, Any]:
    """The settings that all windows share, and the checksum of each model."""
    made = {window: check_model(interim, window, version) for window in names}
    plan = made[names[0]].plan
    return {
        **plan.model.model_dump(),
        **plan.model_dump(exclude={"name", "window", "seed", "one_in", "model"}),
        "training_seed": plan.seed,
        "models": {window: found.files["model.pt"] for window, found in made.items()},
    }


def recommend(
    db: duckdb.DuckDBPyConnection,
    window: str,
    profile: str,
    interim: Path,
    version: str,
) -> None:
    """Create `lists`. A reader without a catalog book in their profile gets none."""
    works, model = load_model(
        db, window, interim, model_folder(interim, window, version)
    )
    profiles = load_profile(db, profile, works)
    placed = model.reader_vectors(profiles.history, profiles.weights)
    search = Search(model.book_vectors())
    rows, columns, ranks = search.find(placed, profiles.read, DEPTH)
    found = {
        "reader": profiles.readers[rows],
        "work_id": works[columns],
        "rank": ranks,
    }
    db.register("found", found)
    db.execute("create or replace table lists as from found")
    db.unregister("found")


def main(
    names: Sequence[str] = WINDOWS,
    interim: Path | None = None,
    reports: Path = DATA / "results",
) -> int:
    """Score both versions. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    try:
        # All of it first, because scoring takes a while.
        refuse_window_c(names)
        check_baselines(interim, names)
        settings = {version: describe(interim, names, version) for version in VERSIONS}
    except (ValueError, OSError) as error:
        print(f"FAILED: {error}\nThe earlier results, if any, were not changed.")
        return 1
    for version, (_, others) in VERSIONS.items():
        failed = score_model(
            version,
            settings[version],
            partial(recommend, version=version),
            names,
            interim,
            reports / f"{version}.json",
            others,
        )
        if failed:
            return failed
    return 0


def measure(interim: Path | None = None, report: Path = DATA / "search.json") -> int:
    """Check the search on a tenth of the readers. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    window = "validation"
    try:
        check_model(interim, window, "two-tower")
        with tempfile.TemporaryDirectory() as spill, connect(Path(spill)) as db:
            found = check_search(db, window, interim)
        found.save(report)
    except (ValueError, OSError, duckdb.Error) as error:
        print(f"FAILED: {error}\nThe earlier file, if any, was not changed.")
        return 1
    print(f"{found.model_dump_json(indent=2)}\nWrote {report}")
    return 0


def check_search(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path
) -> SearchCheck:
    open_sample(db, window, interim)
    works, model = load_model(
        db, window, interim, model_folder(interim, window, "two-tower")
    )
    books = model.book_vectors()
    search, same, times = Search(books), [], []
    for name in PROFILES:
        profiles = load_profile(db, name, works)
        placed = model.reader_vectors(profiles.history, profiles.weights)
        shape = (len(placed), len(works))
        lists = []
        for rows, columns, _ in (
            search.find(placed, profiles.read, DEPTH),
            top(placed, books, profiles.read, DEPTH),
        ):
            # A number for each pair of a reader and a book, in order.
            lists.append(np.sort(np.ravel_multi_index((rows, columns), shape)))
        differ = np.setxor1d(*lists) // len(works)
        same.append(np.isin(np.arange(len(placed)), differ, invert=True))
        if name == "demo":
            for row in range(min(TIMED, len(placed))):
                start = time.perf_counter()
                search.find(placed[row : row + 1], profiles.read[row], DEPTH)
                times.append(time.perf_counter() - start)
    [(readers,)] = db.sql("select count(*) from readers").fetchall()
    return SearchCheck.model_validate(
        {
            "window": window,
            "books": len(works),
            "readers": readers,
            "lists": sum(len(found) for found in same),
            "same_books": round(float(np.concatenate(same).mean()), 6),
            "median_milliseconds": round(float(np.median(times)) * 1_000, 2),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="check the search instead, on a tenth of the readers",
    )
    sys.exit(measure() if parser.parse_args().measure else main())
