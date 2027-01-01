"""Score the trained two-tower, with and without tags, next to the three baselines.

Run with `uv run python pipelines/retrieval.py`, after the three baselines and
`pipelines/two_tower.py --fetch full`. With `--measure`, it checks the search instead:
whether it finds the same books as brute force, and how fast.

With `--multi-interest`, it scores the model with several points per reader, after
`pipelines/two_tower.py --fetch points-full`, and settles which of the two goes on.
"""

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

# As in content.py: this only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
from content import load_vectors
from evaluation import (
    PROFILES,
    WINDOWS,
    connect,
    open_window,
    refuse_window_c,
    score_model,
)
from two_tower import FOLDERS, brute_force, load_model, load_profile, open_sample

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.eval.bootstrap import paired_difference
from grbookrec.eval.metrics import DEPTH
from grbookrec.eval.results import (
    Count,
    Difference,
    Record,
    Results,
    Share,
    WindowName,
)
from grbookrec.models.search import Search
from grbookrec.training import SavedManifest

ROOT = Path(__file__).parents[1]
DATA = ROOT / "site" / "src" / "data"

BASELINES = ("popularity", "als", "content")
# The job that made each version, its folder, and what it is compared with. The main one
# comes last.
VERSIONS = {
    "two-tower-without-tags": ("full", "without-tags", BASELINES),
    "two-tower": ("full", "with-tags", (*BASELINES, "two-tower-without-tags")),
}
SEVERAL_POINTS = {
    "multi-interest-without-tags": (
        "points-full",
        "without-tags",
        ("two-tower-without-tags", *BASELINES),
    ),
    "multi-interest": (
        "points-full",
        "with-tags",
        ("two-tower", *BASELINES, "multi-interest-without-tags"),
    ),
}
ALL = VERSIONS | SEVERAL_POINTS
TIMED = 1_000
AT_ONCE = 5_000
# What several points must add to the Recall@200 of everyone to replace a single one.
# Two seeds of the same model can differ by half of this.
LEAST_GAIN = 0.005
THIRDS = ("broad", "middle", "narrow")


class SearchCheck(Record):
    """The search against brute force. There is a list per reader and profile."""

    window: WindowName
    books: Count
    readers: Count
    lists: Count
    # The share of the lists that hold the same books.
    same_books: Share
    median_milliseconds: float


class Third(Record):
    """A third of the readers, by how alike the texts of their last books are."""

    breadth: Literal["broad", "middle", "narrow"]
    readers: Count
    # The average similarity of two of their books.
    alike: float
    # Of the simple tower, and what several points add to it.
    recall_at_200: Share
    gain: Difference


class Tastes(Record):
    """`left_out` are the readers with too few books to compare."""

    window: WindowName
    left_out: Count
    thirds: list[Third]


class MultiInterest(Record):
    """What several points per reader change, and which model goes on."""

    points: Count
    least_gain: float
    chosen: Literal["two-tower", "multi-interest"]
    search: SearchCheck
    tastes: list[Tastes]


def model_folder(interim: Path, window: str, version: str) -> Path:
    job, variant, _ = ALL[version]
    return interim / "two-tower" / FOLDERS[job] / window / variant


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
            f"embeddings. Run pipelines/two_tower.py --fetch {ALL[version][0]}."
        )
    model = folder / "model.pt"
    if not model.exists() or sha256(model) != made.files["model.pt"]:
        raise ValueError(f"{model} is damaged. Fetch it again.")
    return made


def check_scores(interim: Path, names: Sequence[str], models: Sequence[str]) -> None:
    for model in models:
        script = model if model in BASELINES else "retrieval"
        for window in names:
            for profile in PROFILES:
                path = interim / "results" / model / f"{window}-{profile}.parquet"
                if not path.exists():
                    raise ValueError(f"{path} is missing. Run pipelines/{script}.py.")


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
    versions: Mapping[str, tuple[str, str, Sequence[str]]] = VERSIONS,
) -> int:
    """Score both versions. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    try:
        # All of it first, because scoring takes a while.
        refuse_window_c(names)
        others = {other for _, _, compared in versions.values() for other in compared}
        check_scores(interim, names, sorted(others - set(versions)))
        settings = {version: describe(interim, names, version) for version in versions}
    except (ValueError, OSError) as error:
        print(f"FAILED: {error}\nThe earlier results, if any, were not changed.")
        return 1
    for version, (_, _, compared) in versions.items():
        failed = score_model(
            version,
            settings[version],
            partial(recommend, version=version),
            names,
            interim,
            reports / f"{version}.json",
            compared,
        )
        if failed:
            return failed
    return 0


def score_points(
    names: Sequence[str] = WINDOWS, interim: Path | None = None, reports: Path = DATA
) -> int:
    """Score the model with several points, and choose. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    failed = main(names, interim, reports / "results", SEVERAL_POINTS)
    if failed:
        return failed
    try:
        with tempfile.TemporaryDirectory() as spill, connect(Path(spill)) as db:
            tastes = [split_by_taste(db, window, interim) for window in names]
            search = check_search(db, "validation", interim, "multi-interest")
        results = Results.load(reports / "results" / "multi-interest.json")
        won = replaces(*gains(results))
        found = MultiInterest.model_validate(
            {
                "points": results.settings["points"],
                "least_gain": LEAST_GAIN,
                "chosen": "multi-interest" if won else "two-tower",
                "search": search,
                "tastes": tastes,
            }
        )
        found.save(reports / "multi-interest.json")
    except (ValueError, OSError, duckdb.Error) as error:
        print(f"FAILED: {error}\nThe results are new, but multi-interest.json isn't.")
        return 1
    print(f"{found.model_dump_json(indent=2)}\nThe model that goes on: {found.chosen}")
    return 0


def gains(results: Results) -> tuple[Difference, Difference]:
    """What several points add in `validation`, for everyone and for visitors."""
    [simple] = [row for row in results.comparisons or [] if row.model == "two-tower"]
    [window] = [row for row in simple.windows if row.window == "validation"]
    found = {row.slice: row.recall_at_200 for row in window.slices}
    return found["all"], found["demo"]


def replaces(everyone: Difference, visitors: Difference) -> bool:
    """Whether the model with several points takes the place of the simple one."""
    return everyone.value >= LEAST_GAIN and everyone.low > 0 and visitors.high >= 0


def alike(text: np.ndarray, history: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The average similarity of two books in each history, or NaN if there is one."""
    known = weights > 0
    totals = np.empty((len(history), text.shape[1]), dtype=np.float32)
    for start in range(0, len(history), AT_ONCE):
        part = slice(start, start + AT_ONCE)
        totals[part] = np.einsum("nld,nl->nd", text[history[part]], known[part])
    books = known.sum(axis=1)
    # The square of a sum holds every pair twice, and each book with itself, which is 1.
    pairs = (totals.astype(np.float64) ** 2).sum(axis=1) - books
    with np.errstate(invalid="ignore"):
        return np.where(books > 1, pairs / (books * (books - 1)), np.nan)


def thirds(values: np.ndarray) -> dict[str, np.ndarray]:
    """The rows in three parts of the same size, from the least alike to the most."""
    order = np.argsort(values, kind="stable")
    order = order[~np.isnan(values[order])]
    return dict(zip(THIRDS, np.array_split(order, 3), strict=True))


def split_by_taste(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> Tastes:
    """What several points add for readers with a broad or a narrow taste."""
    open_window(db, window, interim)
    works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
    works = np.asarray(works["work_id"])
    profiles = load_profile(db, "full", works)
    values = alike(load_vectors(interim, works), profiles.history, profiles.weights)
    simple, several = (
        (interim / "results" / model / f"{window}-full.parquet").as_posix()
        for model in ("two-tower", "multi-interest")
    )
    scores = db.sql(f"""
        select reader, simple.recall_at_200 as simple, several.recall_at_200 as several
        from '{simple}' as simple join '{several}' as several using (reader)
        order by reader
    """).fetchnumpy()
    places = np.searchsorted(np.asarray(scores["reader"]), profiles.readers)
    one, more = (np.asarray(scores[name])[places] for name in ("simple", "several"))
    parts = thirds(values)
    found = []
    for name, rows in parts.items():
        value, low, high = paired_difference(more[rows], one[rows])
        gain = {"value": value, "low": low, "high": high}
        found.append(
            {
                "breadth": name,
                "readers": len(rows),
                "alike": round(float(values[rows].mean()), 6),
                "recall_at_200": round(float(one[rows].mean()), 6),
                "gain": {end: round(number, 6) for end, number in gain.items()},
            }
        )
    left_out = len(scores["reader"]) - sum(len(rows) for rows in parts.values())
    return Tastes.model_validate(
        {"window": window, "left_out": left_out, "thirds": found}
    )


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
    db: duckdb.DuckDBPyConnection,
    window: str,
    interim: Path,
    version: str = "two-tower",
) -> SearchCheck:
    open_sample(db, window, interim)
    works, model = load_model(
        db, window, interim, model_folder(interim, window, version)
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
            brute_force(model)(placed, books, profiles.read, DEPTH),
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
    parser.add_argument(
        "--multi-interest",
        action="store_true",
        help="score the model with several points per reader instead",
    )
    chosen = parser.parse_args()
    if chosen.measure and chosen.multi_interest:
        parser.error("--multi-interest already measures its search")
    if chosen.multi_interest:
        sys.exit(score_points())
    sys.exit(measure() if chosen.measure else main())
