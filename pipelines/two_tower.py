"""A rehearsal of the two-tower: train it on a small sample, and watch it learn.

Run with `uv run python pipelines/two_tower.py --sample`, after pipelines/embed.py and
pipelines/evaluation.py. It saves no model. The full training is feature 011.
"""

import argparse
import os
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

# The lists are made in several threads. More of them inside each would slow it down.
# This only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
import torch
from als import average_scores, origin
from content import load_vectors
from evaluation import PROFILES, connect, open_window, refuse_window_c
from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_matrix

from grbookrec import tracking
from grbookrec.config import Settings
from grbookrec.data.examples import Examples, Reads, load_reads
from grbookrec.data.windows import WINDOWS
from grbookrec.eval.metrics import DEPTH
from grbookrec.eval.results import Count, Record, Share, WindowName
from grbookrec.features import books, readers
from grbookrec.models.als import top
from grbookrec.models.two_tower import Params, TwoTower
from grbookrec.models.two_tower import train as train_model

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "two_tower.toml"
REPORT = ROOT / "site" / "src" / "data" / "two-tower-sample.json"

# Train on one user in 4, and score one reader in 10, the same ones as `als.py --tune`.
SAMPLE_USERS = 4
SAMPLE_READERS = 10
POINTS = 5


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    target_months: int = Field(gt=0)
    short_share: float = Field(ge=0, le=1)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    epochs: int = Field(gt=0)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0)
    model: Params
    training: Training

    def flat(self) -> dict[str, Any]:
        """Every setting but the seed."""
        return {**self.model.model_dump(), **self.training.model_dump()}


class Point(Record):
    """What was measured after this many examples."""

    examples: Count
    loss: float
    recall_at_200_all: Share
    recall_at_200_demo: Share


class Sample(Record):
    """How the rehearsal went. `examples` are the ones of the whole training."""

    window: WindowName
    split_manifest_sha256: str
    git_commit: str
    uncommitted_changes: bool
    seed: int
    settings: dict[str, Any]
    readers: Count
    targets: Count
    examples: Count
    scored: Count
    scored_demo: Count
    points: list[Point]


class Profiles(NamedTuple):
    """What the model is told about each scored reader, and all the books they read."""

    readers: np.ndarray
    history: np.ndarray
    weights: np.ndarray
    read: csr_matrix


def load_config(path: Path) -> Config:
    try:
        return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def prepare(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path, training: Training
) -> tuple[np.ndarray, books.BookInputs, Reads, Examples]:
    """The catalog, what describes its books, and what the sample learns from."""
    works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
    works = np.asarray(works["work_id"])
    inputs = books.load(db, window, load_vectors(interim, works), interim)
    reads = load_reads(db, window, interim, SAMPLE_USERS)
    examples = Examples(
        reads,
        len(works),
        WINDOWS[window].start,
        training.target_months,
        training.short_share,
    )
    return works, inputs, reads, examples


def train(
    inputs: books.BookInputs, examples: Examples, config: Config
) -> tuple[TwoTower, Iterator[tuple[int, float]]]:
    """A new model, and its training, which goes on as the points are asked for."""
    torch.manual_seed(config.seed)
    model = TwoTower(inputs, np.isfinite(examples.logq), config.model)
    points = train_model(
        model,
        examples,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate,
        epochs=config.training.epochs,
        points=POINTS,
        rng=np.random.default_rng(config.seed),
    )
    return model, points


def load_profile(
    db: duckdb.DuckDBPyConnection, profile: str, works: np.ndarray
) -> Profiles:
    """The catalog books that each reader in `readers` had read, or picked."""
    source, order = "profile_demo semi join readers using (reader)", "work_id"
    if profile == "full":
        source, order = "known join readers using (user_id)", readers.ORDER
    # As in `load_reads`: hold the readers and the catalog in memory, not the reads.
    db.execute("set disabled_optimizers = 'join_order,build_side_probe_side'")
    rows = db.sql(f"""
        select reader, work_id, rating from {source}
        semi join catalog using (work_id) order by reader, {order}
    """).fetchnumpy()
    db.execute("reset disabled_optimizers")
    found, starts = np.unique(rows["reader"], return_index=True)
    ends = np.append(starts[1:], len(rows["reader"]))
    places = np.searchsorted(works, rows["work_id"])
    history, weights = readers.describe(
        readers.latest(starts, ends), places, np.asarray(rows["rating"])
    )
    ones = np.ones(len(places), dtype=np.float32)
    shape = (len(found), len(works))
    read = csr_matrix((ones, places, np.append(starts, len(places))), shape=shape)
    return Profiles(np.asarray(found), history, weights, read)


def make_lists(
    db: duckdb.DuckDBPyConnection,
    profiles: Profiles,
    works: np.ndarray,
    model: TwoTower,
) -> None:
    """Create `lists`. A reader without a catalog book in their profile gets none."""
    placed = model.reader_vectors(profiles.history, profiles.weights)
    rows, columns, ranks = top(placed, model.book_vectors(), profiles.read, DEPTH)
    found = {
        "reader": profiles.readers[rows],
        "work_id": works[columns],
        "rank": ranks,
    }
    db.register("found", found)
    db.execute("create or replace table lists as from found")
    db.unregister("found")


def sample(
    interim: Path | None = None,
    report: Path = REPORT,
    config_file: Path = CONFIG,
    database: Path = tracking.DATABASE,
    window: str = "validation",
) -> int:
    """Train on the sample, and write what was measured. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    try:
        refuse_window_c([window])
        config = load_config(config_file)
        tracking.check(database)
        with tempfile.TemporaryDirectory() as spill, connect(Path(spill)) as db:
            found = rehearse(db, window, interim, config, database)
        found.save(report)
    except (ValueError, OSError, duckdb.Error) as error:
        print(f"FAILED: {error}\nThe earlier file, if any, was not changed.")
        return 1
    return 0


def rehearse(
    db: duckdb.DuckDBPyConnection,
    window: str,
    interim: Path,
    config: Config,
    database: Path,
) -> Sample:
    start = time.perf_counter()
    open_window(db, window, interim)
    db.execute(f"""
        delete from readers
        where md5_number_lower('tune:' || user_id) % {SAMPLE_READERS} > 0
    """)
    works, inputs, reads, examples = prepare(db, window, interim, config.training)
    profiles = {name: load_profile(db, name, works) for name in PROFILES}
    print(
        f"{examples.per_epoch:,} examples per epoch, ready after "
        f"{time.perf_counter() - start:.0f} s",
        flush=True,
    )

    start, scoring = time.perf_counter(), 0.0
    model, stops = train(inputs, examples, config)
    points, curve = [], []
    for seen, loss in stops:
        paused = time.perf_counter()
        metrics = {"loss": loss, "temperature": model.temperature().item()}
        for name, profile in profiles.items():
            make_lists(db, profile, works, model)
            metrics |= average_scores(db, name)
        metrics = {name: round(value, 6) for name, value in metrics.items()}
        point = Point(
            examples=seen,
            loss=metrics["loss"],
            recall_at_200_all=metrics["all.recall_at_200"],
            recall_at_200_demo=metrics["demo.recall_at_200"],
        )
        points.append(point)
        curve.append((seen, metrics))
        print(
            f"{seen:,} examples: loss {loss:.3f}, Recall@200 "
            f"{point.recall_at_200_all:.3f} (all), {point.recall_at_200_demo:.3f} "
            f"(demo), coverage {metrics['all.coverage_at_200']:.3f}",
            flush=True,
        )
        scoring += time.perf_counter() - paused
    seconds = time.perf_counter() - start - scoring
    print(f"Trained in {seconds:.0f} s, scored in {scoring:.0f} s", flush=True)

    [(scored, scored_demo)] = db.sql(
        "select count(*), count(*) filter (has_demo) from readers"
    ).fetchall()
    made_from = origin(interim)
    tracking.log_run(
        "two-tower-sample",
        f"{window}, sample",
        settings={**config.flat(), "seed": config.seed},
        tags={"window": window, **{k: str(v) for k, v in made_from.items()}},
        metrics={"training_seconds": seconds},
        curve=curve,
        database=database,
    )
    return Sample.model_validate(
        {
            "window": window,
            **made_from,
            "seed": config.seed,
            "settings": config.flat(),
            "readers": len(np.unique(reads.reader[examples.targets])),
            "targets": len(examples.targets),
            "examples": points[-1].examples,
            "scored": scored,
            "scored_demo": scored_demo,
            "points": points,
        }
    )


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        required=True,
        help="train on a small sample, the only choice until feature 011",
    )
    parser.parse_args(arguments)
    return sample()


if __name__ == "__main__":
    sys.exit(main())
