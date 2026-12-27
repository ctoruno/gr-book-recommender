"""The ALS baseline: suggest what readers with similar habits have read.

Run with `uv run python pipelines/als.py`, after pipelines/popularity.py. With
`--tune`, it tries the settings in configs/als.toml on `validation` instead.
"""

import argparse
import os
import shutil
import sys
import time
import tomllib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from typing import Annotated, Any

# `implicit` runs its own threads. More of them inside each would slow it down. This
# only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
from evaluation import (
    COMPARED,
    PROFILES,
    SHORT_HISTORY,
    WINDOWS,
    Recommend,
    connect,
    open_window,
    refuse_window_c,
    score_model,
    swapped,
)
from implicit import __version__ as implicit_version
from ingest import git, write_json
from pydantic import BaseModel, ConfigDict, Field

from grbookrec import tracking
from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.data.windows import history
from grbookrec.eval.metrics import DEPTH, coverage, score_readers
from grbookrec.eval.results import Results
from grbookrec.models import als

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "als.toml"
REPORT = ROOT / "site" / "src" / "data" / "results" / "als.json"

# `--tune` trains on one user in 4, and scores one reader in 10.
TUNING_USERS = 4
TUNING_READERS = 10


class Grid(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    factors: list[Annotated[int, Field(gt=0)]] = Field(min_length=1)
    alpha: list[Annotated[float, Field(gt=0)]] = Field(min_length=1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0)
    chosen: als.Params
    grid: Grid


def load_config(path: Path) -> Config:
    try:
        return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def training_reads(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path, one_in: int = 1
) -> tuple[als.Array, als.Matrix]:
    """The catalog, and what the 5-core read of it before the window."""
    users = (interim / "split" / window / "users.parquet").as_posix()
    history(db, window, core_only=True, interim=interim).create_view(
        "core", replace=True
    )
    works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
    # The numbers follow the IDs, so the order of the input rows makes no difference.
    db.execute(f"""
        create or replace temp table places as
        select work_id, row_number() over (order by work_id)::int - 1 as place
        from catalog;
        create or replace temp table numbers as
        select user_id, row_number() over (order by user_id)::int - 1 as number
        from '{users}' where in_core;
    """)
    # DuckDB expects few reads to be in the core, and would hold them all in memory to
    # join them. This makes it join in the order written, and hold the small tables.
    db.execute("set disabled_optimizers = 'join_order,build_side_probe_side'")
    reads = db.sql(f"""
        select number // {one_in} as number, place, rating
        from core join numbers using (user_id) join places using (work_id)
        where number % {one_in} = 0
    """).fetchnumpy()
    db.execute("reset disabled_optimizers")
    shape = (int(reads["number"].max()) + 1, len(works["work_id"]))
    table = als.matrix(reads["number"], reads["place"], reads["rating"], shape)
    return works["work_id"], table


def make_lists(
    db: duckdb.DuckDBPyConnection,
    profile: str,
    works: als.Array,
    vectors: als.Array,
    params: als.Params,
) -> None:
    """Create `lists`. A reader without a catalog book in their profile gets none."""
    known = db.sql(f"""
        select reader, work_id, rating from profile_{profile}
        semi join readers using (reader) semi join catalog using (work_id)
    """).fetchnumpy()
    readers, rows = np.unique(known["reader"], return_inverse=True)
    columns = np.searchsorted(works, known["work_id"])
    shape = (len(readers), len(works))
    profiles = als.matrix(rows, columns, known["rating"], shape)
    placed = als.place(vectors, profiles, params)
    rows, columns, ranks = als.top(placed, vectors, profiles, DEPTH)
    found = {"reader": readers[rows], "work_id": works[columns], "rank": ranks}
    db.register("found", found)
    db.execute("create or replace table lists as from found")
    db.unregister("found")


def recommender(folder: Path) -> Recommend:
    """Makes lists with the models saved in `folder`."""

    def recommend(
        db: duckdb.DuckDBPyConnection, window: str, profile: str, interim: Path
    ) -> None:
        model = folder / window
        works, vectors = np.load(model / "works.npy"), np.load(model / "vectors.npy")
        manifest = Manifest.model_validate_json((model / "manifest.json").read_text())
        make_lists(db, profile, works, vectors, manifest.settings)

    return recommend


class Manifest(BaseModel):
    """What a saved model was made from."""

    split_manifest_sha256: str
    git_commit: str
    uncommitted_changes: bool
    implicit_version: str
    seed: int
    settings: als.Params
    users: int
    works: int
    reads: int


def build(
    db: duckdb.DuckDBPyConnection,
    window: str,
    interim: Path,
    folder: Path,
    config: Config,
) -> float:
    """Train on what was read before the window, and save the model to `folder`.

    Returns the training time in seconds.
    """
    works, reads = training_reads(db, window, interim)
    start = time.perf_counter()
    vectors = als.train(reads, config.chosen, config.seed)
    seconds = time.perf_counter() - start
    print(f"{window}: trained on {reads.nnz:,} reads in {seconds:.0f} s", flush=True)
    folder.mkdir(parents=True)
    np.save(folder / "works.npy", works)
    np.save(folder / "vectors.npy", vectors)
    manifest = Manifest(
        **origin(interim),
        implicit_version=implicit_version,
        seed=config.seed,
        settings=config.chosen,
        users=int((np.diff(reads.indptr) > 0).sum()),
        works=len(works),
        reads=reads.nnz,
    )
    write_json(folder / "manifest.json", manifest.model_dump())
    return seconds


def origin(interim: Path) -> dict[str, Any]:
    return {
        "split_manifest_sha256": sha256(interim / "split" / "manifest.json"),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
    }


def track(
    window: str,
    params: als.Params,
    seed: int,
    metrics: dict[str, float],
    interim: Path,
    database: Path,
    experiment: str = "als",
) -> None:
    tracking.log_run(
        experiment,
        f"{window}, {params.factors} factors, alpha {params.alpha:g}",
        settings={**params.model_dump(), "seed": seed},
        tags={"window": window, **{k: str(v) for k, v in origin(interim).items()}},
        metrics=metrics,
        database=database,
    )


def tune(
    interim: Path | None = None,
    config_file: Path = CONFIG,
    database: Path = tracking.DATABASE,
) -> int:
    """Try the grid on part of `validation`. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    window, folder = "validation", interim / "als.tune"
    shutil.rmtree(folder, ignore_errors=True)
    try:
        config = load_config(config_file)
        tracking.check(database)
        folder.mkdir(parents=True)
        with connect(folder) as db:
            open_window(db, window, interim)
            db.execute(f"""
                delete from readers
                where md5_number_lower('tune:' || user_id) % {TUNING_READERS} > 0
            """)
            works, reads = training_reads(db, window, interim, TUNING_USERS)
            print(f"{reads.nnz:,} reads to train on", flush=True)
            tried: dict[str, float] = {}
            for factors, alpha in product(config.grid.factors, config.grid.alpha):
                changed = {"factors": factors, "alpha": alpha}
                params = als.Params(**{**config.chosen.model_dump(), **changed})
                start = time.perf_counter()
                vectors = als.train(reads, params, config.seed)
                metrics = {"training_seconds": time.perf_counter() - start}
                for profile in PROFILES:
                    make_lists(db, profile, works, vectors, params)
                    metrics |= average_scores(db, profile)
                track(
                    window, params, config.seed, metrics, interim, database, "als-tune"
                )
                name = f"{factors} factors, alpha {alpha:g}"
                tried[name] = metrics["all.recall_at_200"]
                shown = [
                    f"{key} {metrics[key]:.4f}"
                    for key in ("all.recall_at_200", "demo.recall_at_200")
                ]
                print(f"{name}: {', '.join(shown)}", flush=True)
        print(f"Best Recall@200 on everyone: {max(tried, key=lambda k: tried[k])}")
    except (ValueError, OSError, duckdb.Error) as error:
        print(f"FAILED: {error}")
        return 1
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return 0


def average_scores(db: duckdb.DuckDBPyConnection, profile: str) -> dict[str, float]:
    """The averages of `lists`, without intervals."""
    readers = "readers" if profile == "full" else "(from readers where has_demo)"
    scores = score_readers(db, lists="lists", readers=readers, targets="targets")
    scores.to_table("scores")
    slices = {"demo": ""}
    if profile == "full":
        slices = {"all": "", "short_history": f"where reads <= {SHORT_HISTORY}"}
    metrics = {}
    for name, only in slices.items():
        for metric in COMPARED:
            [(value,)] = db.sql(f"""
                select avg({metric}) from scores join readers using (reader) {only}
            """).fetchall()
            if value is not None:
                metrics[f"{name}.{metric}"] = value
    db.execute("drop table scores")
    name = "all" if profile == "full" else profile
    covered = coverage(db, DEPTH, lists="lists", catalog="catalog")
    return {**metrics, f"{name}.coverage_at_{DEPTH}": covered}


def main(
    names: Sequence[str] = WINDOWS,
    interim: Path | None = None,
    report: Path = REPORT,
    config_file: Path = CONFIG,
    database: Path = tracking.DATABASE,
) -> int:
    """Train a model for each window, and score it. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "als"
    new = folder.with_name("als.new")
    shutil.rmtree(new, ignore_errors=True)
    seconds: dict[str, float] = {}
    try:
        refuse_window_c(names)
        config = load_config(config_file)
        tracking.check(database)
        make = recommender(new)

        def recommend(
            db: duckdb.DuckDBPyConnection, window: str, profile: str, interim: Path
        ) -> None:
            if window not in seconds:
                seconds[window] = build(db, window, interim, new / window, config)
            make(db, window, profile, interim)

        @contextmanager
        def around(results: Results) -> Iterator[None]:
            """Record the runs, and change the models together with the results."""
            for window in results.windows:
                metrics = {"training_seconds": seconds[window.window]}
                for row in window.slices:
                    metrics |= {f"{row.slice}.{k}": v.value for k, v in row.metrics}
                    metrics[f"{row.slice}.coverage_at_10"] = row.coverage_at_10
                    metrics[f"{row.slice}.coverage_at_200"] = row.coverage_at_200
                track(
                    window.window,
                    config.chosen,
                    config.seed,
                    metrics,
                    interim,
                    database,
                )
            with swapped(folder, new):
                yield

        settings = {**config.chosen.model_dump(), "training_seed": config.seed}
        return score_model(
            "als", settings, recommend, names, interim, report, "popularity", around
        )
    except (ValueError, OSError) as error:
        print(f"FAILED: {error}\nThe earlier models, if any, were not changed.")
        return 1
    finally:
        shutil.rmtree(new, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="try the grid of settings")
    sys.exit(tune() if parser.parse_args().tune else main())
