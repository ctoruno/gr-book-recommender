"""Describe every candidate of the ranker's examples, in data/interim/ranker-features/.

Adds what `grbookrec.features.ranking` says about the reader, the book and how the two
fit. Run with `uv run python pipelines/ranker_features.py`, after
`pipelines/ranker_data.py`.
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

# As in content.py: this only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
from clean import write_table
from evaluation import connect, open_window, swapped
from ingest import git, write_json
from ranker_data import VERSIONS, WINDOW
from retrieval import check_model, model_folder
from two_tower import describe_catalog, open_saved

from grbookrec.config import Settings
from grbookrec.data.raw import FILES, sha256
from grbookrec.eval.results import Count, Record, Share
from grbookrec.features import ranking
from grbookrec.training import SavedManifest

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "ranker-features.json"

# What each question asks of the features of a candidate.
QUESTIONS = {
    "same_series": ("series_books", lambda values: values > 0),
    "next_in_series": ("series_step", lambda values: values == 1),
    "same_author": ("author_books", lambda values: values > 0),
}

Array = np.ndarray


class Question(Record):
    """How often the answer is yes, and how often those books are hits."""

    question: Literal["same_series", "next_in_series", "same_author"]
    yes: Share
    hit_rate: Share
    share_of_hits: Share


class Lists(Record):
    """The candidates to learn from, of one kind of reader."""

    version: Literal["with-tags", "without-tags"]
    profile: Literal["full", "demo"]
    candidates: Count
    hit_rate: Share
    # The share of candidates that have a value, for each feature.
    filled: dict[str, Share]
    questions: list[Question]


class RankerFeatures(Record):
    """What rankers are told."""

    window: Literal["B"]
    git_commit: str
    uncommitted_changes: bool
    lists: list[Lists]


def names(version: str) -> list[str]:
    return ranking.names(tags_and_genres=version == "with-tags")


def check_inputs(interim: Path) -> dict[str, SavedManifest]:
    """What the retrievers were made from. Raise if the inputs don't fit together."""
    models = {
        version: check_model(interim, WINDOW, retriever)
        for version, retriever in VERSIONS.items()
    }
    paths = {
        name: interim / name / "manifest.json"
        for name in ("evaluation", "ingest", "ranking", "split")
    }
    ingested = {}
    if paths["ingest"].exists():
        ingested = json.loads(paths["ingest"].read_text(encoding="utf-8"))
    # The raw file settles the IDs, however often it was ingested.
    [raw] = [file for file in FILES if file.name == "goodreads_book_series.json"]
    source = {"file": raw.name, "sha256": raw.sha256}
    if (
        source not in ingested.get("raw_files", [])
        or not (interim / "ingest" / "series.parquet").exists()
    ):
        raise ValueError(
            "The ingested series are missing, or were made from another raw file. "
            "Run pipelines/ingest.py."
        )
    found = {}
    if paths["ranking"].exists():
        found = json.loads(paths["ranking"].read_text(encoding="utf-8"))
    made_from = {
        "split_manifest_sha256": sha256(paths["split"]),
        "evaluation_manifest_sha256": sha256(paths["evaluation"])
        if paths["evaluation"].exists()
        else None,
        "models": {name: made.files["model.pt"] for name, made in models.items()},
    }
    if any(found.get(name) != value for name, value in made_from.items()):
        raise ValueError(
            "The candidates are missing, or were made from other tables or models. "
            "Run pipelines/ranker_data.py."
        )
    return models


def load_facts(
    db: duckdb.DuckDBPyConnection, version: str, interim: Path
) -> ranking.BookFacts:
    """What was known about the catalog, on the map of one version of the retriever."""
    saved = open_saved(model_folder(interim, WINDOW, VERSIONS[version]) / "model.pt")
    works, inputs = describe_catalog(db, WINDOW, interim, saved.keys)
    vectors = saved.model(works, inputs).book_vectors()
    with_tags = version == "with-tags"
    return ranking.load(db, WINDOW, interim, inputs, vectors, tags_and_genres=with_tags)


def load_candidates(db: duckdb.DuckDBPyConnection, path: Path) -> dict[str, Array]:
    """The lists of 013, each one from the first rank to the last."""
    rows = db.sql(f"""
        select reader, profile = 'demo' as short, work_id, rank, score, grade,
            already_read
        from '{path.as_posix()}' order by reader, profile, rank
    """).fetchnumpy()
    return {name: np.asarray(values) for name, values in rows.items()}


def load_books(db: duckdb.DuckDBPyConnection, short: bool) -> dict[str, Array]:
    """What the retriever was told about the readers in the table `drawn`."""
    rows = db.sql(f"""
        select reader, work_id, rating from profile_{"demo" if short else "full"}
        semi join drawn using (reader) order by reader, work_id
    """).fetchnumpy()
    return {name: np.asarray(values) for name, values in rows.items()}


def describe_lists(
    facts: ranking.BookFacts,
    lists: dict[str, Array],
    books: dict[bool, dict[str, Array]],
) -> Array:
    """A row for each feature and a column for each candidate, list by list."""
    readers, short = lists["reader"], lists["short"]
    new = (np.diff(readers) != 0) | (np.diff(short) != 0)
    starts = np.concatenate([[0], np.flatnonzero(new) + 1])
    ends = np.append(starts[1:], len(readers))
    table = np.empty((len(facts.names), len(readers)), dtype=np.float32)
    for start, end in zip(starts, ends, strict=True):
        own = books[bool(short[start])]
        first, last = np.searchsorted(
            own["reader"], [readers[start], readers[start] + 1]
        )
        table[:, start:end] = ranking.describe(
            facts,
            own["work_id"][first:last],
            own["rating"][first:last],
            lists["work_id"][start:end],
            lists["score"][start:end],
            lists["rank"][start:end],
        ).T
    return table


def summarize(
    version: str, lists: dict[str, Array], features: dict[str, Array]
) -> list[Lists]:
    """The report on the candidates to learn from."""
    described = []
    for profile in ("full", "demo"):
        rows = lists["short"] == (profile == "demo")
        hits = rows & (lists["grade"] > 0)
        questions = []
        for question, (name, ask) in QUESTIONS.items():
            yes = ask(features[name])
            shares = {
                "yes": _share(yes, rows),
                "hit_rate": _share(hits, rows & yes),
                "share_of_hits": _share(yes, hits),
            }
            questions.append({"question": question, **shares})
        filled = {
            name: _share(~np.isnan(values), rows) for name, values in features.items()
        }
        described.append(
            Lists.model_validate(
                {
                    "version": version,
                    "profile": profile,
                    "candidates": int(rows.sum()),
                    "hit_rate": _share(hits, rows),
                    "filled": filled,
                    "questions": questions,
                }
            )
        )
    return described


def _share(part: Array, whole: Array) -> float:
    """The share of the rows in `whole` that are in `part` too."""
    rows = int(whole.sum())
    return round(int((part & whole).sum()) / rows, 6) if rows else 0.0


def write(
    db: duckdb.DuckDBPyConnection,
    folder: Path,
    part: str,
    lists: dict[str, Array],
    features: dict[str, Array],
) -> dict[str, Any]:
    """Write one table, in the order of the lists."""
    columns = {name: lists[name] for name in lists.keys() - {"score", "rank"}}
    db.register("rows", columns | features)
    # DuckDB takes NaN in an array for NULL, which NumPy would read as any number.
    filled = ", ".join(f"coalesce({n}, 'nan'::float) as {n}" for n in features)
    # The rows are in order already, and sorting them again would take a while.
    db.execute("set preserve_insertion_order = true")
    written = write_table(
        db,
        folder,
        part,
        f"""
        select reader, if(short, 'demo', 'full') as profile, work_id, grade,
            already_read, {filled} from rows
        """,
    )
    db.execute("set preserve_insertion_order = false")
    db.unregister("rows")
    return written


def build(
    interim: Path, folder: Path, models: dict[str, SavedManifest]
) -> RankerFeatures:
    """Write every table and the manifest to `folder`. Return the report."""
    described: list[Lists] = []
    tables: list[dict[str, Any]] = []
    with connect(folder) as db:
        open_window(db, WINDOW, interim)
        drawn = (interim / "ranking" / "readers.parquet").as_posix()
        db.execute(f"create table drawn as select distinct reader from '{drawn}'")
        books = {short: load_books(db, short) for short in (False, True)}
        db.execute("drop table profile_full")
        for version in VERSIONS:
            facts = load_facts(db, version, interim)
            (folder / version).mkdir()
            for part in ("training", "tuning"):
                path = interim / "ranking" / version / f"{part}.parquet"
                lists = load_candidates(db, path)
                table = describe_lists(facts, lists, books)
                features = dict(zip(facts.names, table, strict=True))
                if part == "training":
                    described += summarize(version, lists, features)
                written = write(db, folder / version, part, lists, features)
                tables.append({"version": version, **written})
    shutil.rmtree(folder / "spill", ignore_errors=True)
    commit = {
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
    }
    manifest = {
        "ranking_manifest_sha256": sha256(interim / "ranking" / "manifest.json"),
        "split_manifest_sha256": sha256(interim / "split" / "manifest.json"),
        "embeddings_sha256": sha256(interim / "embeddings" / "vectors.npy"),
        "series_sha256": sha256(interim / "ingest" / "series.parquet"),
        "models": {name: made.files["model.pt"] for name, made in models.items()},
        **commit,
        "duckdb_version": duckdb.__version__,
        "settings": {
            "window": WINDOW,
            "recent_months": ranking.RECENT_MONTHS,
            "features": {version: names(version) for version in VERSIONS},
        },
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return RankerFeatures.model_validate(
        {"window": WINDOW, **commit, "lists": described}
    )


def main(interim: Path | None = None, report: Path = REPORT) -> int:
    """Build the tables beside the old ones, then swap them in. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "ranker-features"
    new = folder.with_name("ranker-features.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        models = check_inputs(interim)
        new.mkdir(parents=True)
        content = build(interim, new, models)
        with swapped(folder, new):
            content.save(report)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier files, if any, were not changed.")
        return 1
    print(f"Wrote {folder} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
