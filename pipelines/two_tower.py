"""Prepare the full training of the two-tower on Modal, and fetch what comes out.

Run with `uv run python pipelines/two_tower.py --prepare`, after pipelines/embed.py and
pipelines/evaluation.py. Then start a job with pipelines/two_tower_modal.py, and get its
results with `--fetch tune` or `--fetch full`. The jobs `points-tune` and `points-full`
train the model that gives each reader several points. With `--sample`, it holds a
rehearsal instead: it trains on a small sample on this computer, and saves no model.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from functools import partial
from hashlib import sha256 as hash_text
from itertools import count, product
from pathlib import Path
from typing import Annotated, Any, NamedTuple, get_args

# The lists are made in several threads. More of them inside each would slow it down.
# This only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
import numpy as np
import torch
from als import average_scores, origin
from content import load_vectors
from evaluation import (
    PROFILES,
    catalog,
    connect,
    open_window,
    refuse_window_c,
    swapped,
)
from ingest import replace, write_json
from pydantic import BaseModel, ConfigDict, Field
from scipy.sparse import csr_matrix

from grbookrec import tracking, training
from grbookrec.config import Settings
from grbookrec.data.examples import Examples, Reads, load_reads
from grbookrec.data.raw import sha256
from grbookrec.data.windows import WINDOWS
from grbookrec.eval.metrics import DEPTH
from grbookrec.eval.results import Count, Record, Share, WindowName
from grbookrec.features import books, readers
from grbookrec.models.als import top
from grbookrec.models.two_tower import (
    Fitting,
    Params,
    TwoTower,
    closeness,
    open_saved,
)
from grbookrec.training import (
    Job,
    Manifest,
    Plan,
    SavedManifest,
    Step,
    TrainingRecord,
    Trainings,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "two_tower.toml"
REPORT = ROOT / "site" / "src" / "data" / "two-tower-sample.json"
# What each job on Modal exports. The short one is only a check.
REPORTS = {
    "tune": "two-tower-tuning.json",
    "full": "two-tower-training.json",
    "points-tune": "multi-interest-tuning.json",
    "points-full": "multi-interest-training.json",
}
# Where the models of a job go.
FOLDERS = {"full": "models", "points-full": "multi-interest"}
# What a job is made from.
ORIGINS = {"split_manifest_sha256", "embeddings_sha256", "code_sha256"}
ORIGINS |= {"git_commit", "uncommitted_changes"}
VOLUME = "grbookrec-two-tower"
START = "uv run modal run --detach pipelines/two_tower_modal.py --job"

# Train on one user in 4, and score one reader in 10, the same ones as `als.py --tune`.
SAMPLE_USERS = 4
SAMPLE_READERS = 10
COMPARED_AT_ONCE = 200
POINTS = 5


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    target_months: int = Field(gt=0)
    short_share: float = Field(ge=0, le=1)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    epochs: int = Field(gt=0)


class Grid(BaseModel):
    """What `tune` tries, in every combination."""

    model_config = ConfigDict(extra="forbid")

    target_months: list[Annotated[int, Field(gt=0)]] = Field(min_length=1)
    epochs: list[Annotated[int, Field(gt=0)]] = Field(min_length=1)


class Chosen(BaseModel):
    """What `full` uses in the place of the settings of the rehearsal."""

    model_config = ConfigDict(extra="forbid")

    target_months: int = Field(gt=0)
    epochs: int = Field(gt=0)


class Points(BaseModel):
    """How many points per reader `points-tune` tries, and `points-full` uses."""

    model_config = ConfigDict(extra="forbid")

    grid: list[Annotated[int, Field(gt=0)]] = Field(min_length=1)
    # Not known before `points-tune` has run.
    chosen: int | None = Field(default=None, gt=0)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0)
    model: Params
    training: Training
    grid: Grid | None = None
    full: Chosen | None = None
    points: Points | None = None

    def flat(self) -> dict[str, Any]:
        """Every setting of the rehearsal but the seed."""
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
    fitting = Fitting(
        model,
        examples,
        batch_size=config.training.batch_size,
        learning_rate=config.training.learning_rate,
        epochs=config.training.epochs,
        rng=np.random.default_rng(config.seed),
    )
    return model, fitting.points(POINTS)


def open_sample(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> None:
    """Create the tables of a window, with a tenth of the scored readers."""
    open_window(db, window, interim)
    db.execute(f"""
        delete from readers
        where md5_number_lower('tune:' || user_id) % {SAMPLE_READERS} > 0
    """)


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
    find = brute_force(model)
    rows, columns, ranks = find(placed, model.book_vectors(), profiles.read, DEPTH)
    found = {
        "reader": profiles.readers[rows],
        "work_id": works[columns],
        "rank": ranks,
    }
    db.register("found", found)
    db.execute("create or replace table lists as from found")
    db.unregister("found")


def brute_force(model: TwoTower) -> Callable[..., tuple[np.ndarray, ...]]:
    """What compares the readers of this model with every single book."""
    return partial(closest, device=model.device) if model.params.points else top


def closest(
    readers: np.ndarray,
    vectors: np.ndarray,
    profiles: csr_matrix,
    depth: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`top` for readers with several points, by comparing all of them with all books.

    It runs on the GPU if the model does, because this is a lot to compare.
    """
    books = torch.from_numpy(vectors).to(device)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for start in range(0, len(readers), COMPARED_AT_ONCE):
        batch = slice(start, start + COMPARED_AT_ONCE)
        scores = closeness(torch.from_numpy(readers[batch]).to(device), books)
        known = torch.from_numpy(profiles[batch].toarray() > 0).to(device)
        scores.masked_fill_(known, -torch.inf)
        found = scores.topk(min(depth, len(books)), dim=1)
        rows, places = np.nonzero((found.values > -torch.inf).cpu().numpy())
        columns = found.indices.cpu().numpy()[rows, places]
        parts.append((rows + start, columns, places + 1))
    rows, columns, ranks = (
        np.concatenate(column).astype(np.int32) for column in zip(*parts, strict=True)
    )
    return rows, columns, ranks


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
    open_sample(db, window, interim)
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


def describe_catalog(
    db: duckdb.DuckDBPyConnection,
    window: str,
    interim: Path,
    keys: books.BookKeys | None = None,
) -> tuple[np.ndarray, books.BookInputs]:
    """Create `catalog`, and describe its books. A trained model needs its `keys`."""
    db.execute(f"create or replace table catalog as from {catalog(window, interim)}")
    works = db.sql("select work_id from catalog order by work_id").fetchnumpy()
    works = np.asarray(works["work_id"])
    return works, books.load(db, window, load_vectors(interim, works), interim, keys)


def load_model(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path, folder: Path
) -> tuple[np.ndarray, TwoTower]:
    """The catalog of a window, and the model in `folder` made ready for it."""
    saved = open_saved(folder / "model.pt")
    works, inputs = describe_catalog(db, window, interim, saved.keys)
    return works, saved.model(works, inputs)


def prepare_inputs(
    interim: Path | None = None, names: Sequence[str] = ("validation", "B")
) -> int:
    """Write what the training needs, window by window. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "two-tower" / "inputs"
    new = folder.with_name("inputs.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        refuse_window_c(names)
        for window in names:
            start = time.perf_counter()
            (new / window).mkdir(parents=True)
            with tempfile.TemporaryDirectory() as spill, connect(Path(spill)) as db:
                counts = write_inputs(db, window, interim, new / window / "inputs.npz")
            manifest = {
                **origin(interim),
                "embeddings_sha256": sha256(interim / "embeddings" / "vectors.npy"),
                "inputs_sha256": sha256(new / window / "inputs.npz"),
                **counts,
            }
            write_json(new / window / "manifest.json", manifest)
            size = (new / window / "inputs.npz").stat().st_size
            print(
                f"{window}: {counts['reads']:,} reads, {size / 1e9:.1f} GB, "
                f"{time.perf_counter() - start:.0f} s",
                flush=True,
            )
        replace(folder, new)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        with_none_left(folder.parent)
        print(f"FAILED: {error}\nThe earlier files, if any, were not changed.")
        return 1
    print(f"Wrote {folder}. Next: {START} short")
    return 0


def with_none_left(folder: Path) -> None:
    """Remove a folder that a failed run created and left empty."""
    if folder.exists() and not any(folder.iterdir()):
        folder.rmdir()


def write_inputs(
    db: duckdb.DuckDBPyConnection, window: str, interim: Path, path: Path
) -> dict[str, int]:
    """Readers and books become numbers, and no user ID or text is written."""
    scoring: dict[str, np.ndarray] = {}
    if window == "validation":
        open_sample(db, window, interim)
    works, inputs = describe_catalog(db, window, interim)
    if window == "validation":
        for name, columns, rows in (
            ("readers", "reader, reads, has_demo", "readers"),
            (
                "targets",
                "reader, work_id, popularity_group, grade",
                "targets semi join readers using (reader)",
            ),
        ):
            table = db.sql(f"select {columns} from {rows} order by all").fetchnumpy()
            for column, values in table.items():
                scoring[f"{name}.{column}"] = np.asarray(values)
        for name in PROFILES:
            profile = load_profile(db, name, works)
            scoring |= {
                f"{name}.readers": profile.readers,
                f"{name}.history": profile.history,
                f"{name}.weights": profile.weights,
                f"{name}.columns": profile.read.indices,
                f"{name}.ends": profile.read.indptr,
            }
    keys = books.find_keys(db, window, interim)
    reads = load_reads(db, window, interim)
    training.save_inputs(path, reads, inputs, keys, scoring)
    demo = scoring.get("readers.has_demo", np.zeros(0))
    return {
        "reads": len(reads.reader),
        "scored": len(demo),
        "scored_demo": int(demo.sum()),
    }


def scorer(db: duckdb.DuckDBPyConnection, inputs: Path) -> training.Score:
    """Measures a model on the readers in the prepared file, as the rehearsal does."""
    found = training.load_part(inputs, "scoring")
    works = training.load_part(inputs, "keys")["works"]
    tables = {"catalog": {"work_id": works}}
    for table in ("readers", "targets"):
        tables[table] = {
            name.removeprefix(f"{table}."): values
            for name, values in found.items()
            if name.startswith(f"{table}.")
        }
    for table, columns in tables.items():
        db.register("found", columns)
        db.execute(f"create or replace table {table} as from found")
        db.unregister("found")
    profiles = {}
    for name in PROFILES:
        columns, ends = found[f"{name}.columns"], found[f"{name}.ends"]
        ones = np.ones(len(columns), dtype=np.float32)
        read = csr_matrix((ones, columns, ends), shape=(len(ends) - 1, len(works)))
        profiles[name] = Profiles(
            found[f"{name}.readers"],
            found[f"{name}.history"],
            found[f"{name}.weights"],
            read,
        )

    def score(model: TwoTower) -> dict[str, float]:
        metrics = {}
        for name, profile in profiles.items():
            make_lists(db, profile, works, model)
            metrics |= average_scores(db, name)
        return metrics

    return score


def plan_job(
    name: str,
    interim: Path | None = None,
    config_file: Path = CONFIG,
    dollars_per_hour: dict[str, float] | None = None,
) -> Job:
    """What a job trains, and from what. Raise if it can't start."""
    interim = interim or Settings().data_dir / "interim"
    if name not in get_args(training.JobName):
        names = ", ".join(get_args(training.JobName))
        raise ValueError(f"There is no job called {name}. Choose one of: {names}.")
    config = load_config(config_file)

    def needed[Setting](setting: Setting | None, label: str) -> Setting:
        if setting is None:
            raise ValueError(f"{config_file.name} has no {label}, which {name} needs")
        return setting

    # The name, the window, one reader in how many, tags, months, epochs and points.
    chosen: list[tuple[str, str, int, bool, int, int, int | None]] = []
    if name == "short":
        months = config.training.target_months
        chosen.append(("short", "validation", SAMPLE_USERS, True, months, 2, None))
    if name == "tune":
        grid = needed(config.grid, "[grid]")
        # The longest first, so that none has to wait for a container at the end.
        for epochs, months in product(
            sorted(grid.epochs)[::-1], sorted(grid.target_months)[::-1]
        ):
            label = f"{months}-months-{epochs}-epochs"
            chosen.append((label, "validation", 1, True, months, epochs, None))
    if name == "points-tune":
        full, tried = needed(config.full, "[full]"), needed(config.points, "[points]")
        months, epochs = full.target_months, full.epochs
        for points in sorted(tried.grid)[::-1]:
            label = f"{points}-points"
            chosen.append((label, "validation", 1, True, months, epochs, points))
    if name in FOLDERS:
        full, points = needed(config.full, "[full]"), None
        if name == "points-full":
            table = needed(config.points, "[points]")
            points = needed(table.chosen, "`chosen` in [points]")
        for window, tags in product(("validation", "B"), (True, False)):
            label = f"{window}-{variant(tags)}"
            months, epochs = full.target_months, full.epochs
            chosen.append((label, window, 1, tags, months, epochs, points))
    plans = [
        Plan.model_validate(
            {
                **config.training.model_dump(),
                "name": label,
                "window": window,
                "seed": config.seed,
                "one_in": one_in,
                "model": {
                    **config.model.model_dump(),
                    "tags_and_genres": tags,
                    "points": points,
                },
                "target_months": months,
                "epochs": epochs,
            }
        )
        for label, window, one_in, tags, months, epochs, points in chosen
    ]
    made_from = origin(interim)
    vectors = interim / "embeddings" / "vectors.npy"
    made_from["embeddings_sha256"] = sha256(vectors) if vectors.exists() else ""
    manifests = {}
    for window in sorted({plan.window for plan in plans}):
        path = interim / "two-tower" / "inputs" / window / "manifest.json"
        found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for checksum in ("split_manifest_sha256", "embeddings_sha256"):
            if found.get(checksum) != made_from[checksum]:
                raise ValueError(
                    f"The inputs for {window} are missing or outdated. "
                    "Run pipelines/two_tower.py --prepare."
                )
        manifests[window] = found
    return Job.model_validate(
        {
            **made_from,
            "name": name,
            "plans": plans,
            "inputs": {w: found["inputs_sha256"] for w, found in manifests.items()},
            "code_sha256": code_checksum(),
            "scored": manifests["validation"]["scored"],
            "scored_demo": manifests["validation"]["scored_demo"],
            "dollars_per_hour": dollars_per_hour or {},
        }
    )


def variant(tags_and_genres: bool) -> str:
    return "with-tags" if tags_and_genres else "without-tags"


def code_checksum() -> str:
    """One checksum of all the code that a container gets."""
    package = ROOT / "src" / "grbookrec"
    files = [*package.rglob("*.py"), *package.rglob("*.toml")]
    files += (ROOT / "pipelines").glob("*.py")
    found = hash_text()
    for path in sorted(files):
        found.update(path.relative_to(ROOT).as_posix().encode())
        found.update(path.read_text(encoding="utf-8").encode())
    return found.hexdigest()


def job_file(name: str, interim: Path | None) -> Path:
    interim = interim or Settings().data_dir / "interim"
    return interim / "two-tower" / "jobs" / f"{name}.json"


def save_job(job: Job, interim: Path | None = None) -> None:
    """Remember the job, so that `--fetch` knows what to look for."""
    job.save(job_file(job.name, interim))


def load_job(name: str, interim: Path | None = None) -> Job:
    path = job_file(name, interim)
    if not path.exists():
        raise ValueError(f"The job {name} wasn't started. Run {START} {name}")
    return Job.load(path)


def parts_of(path: Path, size: int) -> Iterator[tuple[str, bytes]]:
    """A file in pieces, with names that keep them in order."""
    with path.open("rb") as file:
        for number in count():
            content = file.read(size)
            if not content:
                return
            yield f"{number:03}", content


def join_parts(folder: Path, checksum: str, path: Path) -> None:
    """Put the pieces of the file with this checksum together again."""
    with path.open("wb") as whole:
        for part in sorted(folder.iterdir()):
            with part.open("rb") as file:
                shutil.copyfileobj(file, whole)
    if sha256(path) != checksum:
        raise ValueError(f"The inputs in {folder} are damaged")


def train_plan(
    job: Job, number: int, volume: Path, commit: Callable[[], None] = lambda: None
) -> None:
    """Run one training of a job. This is what a container does."""
    plan = job.plans[number]
    folder = volume / "jobs" / job.id / plan.name
    checksum = job.inputs[plan.window]
    with tempfile.TemporaryDirectory() as local, duckdb.connect() as db:
        inputs = Path(local) / "inputs.npz"
        join_parts(volume / "inputs" / checksum, checksum, inputs)
        score = scorer(db, inputs) if plan.window == "validation" else None
        # The short job stops on purpose, and then goes on from its checkpoint.
        for stop_after in (1, None) if job.name == "short" else (None,):
            training.run(
                job,
                plan,
                inputs,
                folder,
                score=score,
                stop_after=stop_after,
                commit=commit,
            )


def download_from_volume(remote: str, local: Path) -> None:
    import modal

    volume = modal.Volume.from_name(VOLUME)
    try:
        with local.open("wb") as file:
            volume.read_file_into_fileobj(remote, file)
    except modal.exception.NotFoundError as error:
        raise FileNotFoundError(f"{remote} isn't on the Volume {VOLUME}") from error
    except modal.exception.Error as error:
        raise OSError(f"Modal couldn't send {remote}: {error}") from error


def fetch(
    name: str,
    interim: Path | None = None,
    reports: Path = REPORT.parent,
    database: Path = tracking.DATABASE,
    download: Callable[[str, Path], None] = download_from_volume,
) -> int:
    """Get the results of a job, and record and export them. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    models = interim / "two-tower" / FOLDERS.get(name, "models")
    new = models.with_name("models.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        job = load_job(name, interim)
        tracking.check(database)
        found = [fetch_training(job, plan, new, download) for plan in job.plans]
        with swapped(models, new) if name in FOLDERS else nullcontext():
            for manifest, steps in found:
                record(job, manifest, steps, database)
            if name in REPORTS:
                export(job, found).save(reports / REPORTS[name])
    except (ValueError, OSError) as error:
        print(f"FAILED: {error}\nThe earlier files, if any, were not changed.")
        return 1
    finally:
        shutil.rmtree(new, ignore_errors=True)
    for manifest, steps in found:
        last = ", ".join(f"{k} {v:.3f}" for k, v in steps[-1].metrics.items())
        print(
            f"{manifest.plan.name}: {manifest.seconds / 60:.0f} min, "
            f"${manifest.dollars:.2f}, {manifest.gpu_memory_bytes / 1e9:.1f} GB of GPU "
            f"memory\n  {last}"
        )
    return 0


def fetch_training(
    job: Job, plan: Plan, folder: Path, download: Callable[[str, Path], None]
) -> tuple[Manifest, list[Step]]:
    """Download the files of one training, and check them."""
    folder = folder / plan.window / variant(plan.model.tags_and_genres)
    if job.name not in FOLDERS:
        folder = folder / plan.name
    folder.mkdir(parents=True)
    remote = f"jobs/{job.id}/{plan.name}"
    try:
        download(f"{remote}/manifest.json", folder / "manifest.json")
    except FileNotFoundError as error:
        raise ValueError(f"The training {plan.name} isn't finished") from error
    manifest = Manifest.load(folder / "manifest.json")
    if manifest.job_id != job.id or manifest.plan != plan:
        raise ValueError(f"The manifest of {plan.name} belongs to another training")
    for file, checksum in manifest.files.items():
        download(f"{remote}/{file}", folder / file)
        if sha256(folder / file) != checksum:
            raise ValueError(f"{remote}/{file} is damaged")
    # The ID above is a hash of the job, so these are the origins of this training.
    origins = job.model_dump(include=ORIGINS)
    manifest = SavedManifest(**manifest.model_dump(), **origins)
    manifest.save(folder / "manifest.json")
    lines = (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return manifest, [Step.model_validate_json(line) for line in lines]


def record(job: Job, manifest: Manifest, steps: list[Step], database: Path) -> None:
    """Import the log of one training into MLflow, unless it is there already."""
    plan, label = manifest.plan, f"{job.id}/{manifest.plan.name}"
    if tracking.has_run("two-tower", "training", label, database):
        return
    settings = plan.model_dump(exclude={"name", "window", "model"})
    tags = {"training": label, "job": job.name, "window": plan.window}
    tags |= {"device": manifest.device, "torch_version": manifest.torch_version}
    for name in ("split_manifest_sha256", "embeddings_sha256", "code_sha256"):
        tags[name] = getattr(job, name)
    tags["git_commit"] = job.git_commit
    tags["uncommitted_changes"] = str(job.uncommitted_changes)
    tracking.log_run(
        "two-tower",
        plan.name,
        settings={**settings, **plan.model.model_dump()},
        tags=tags,
        metrics={"seconds": manifest.seconds, "dollars": manifest.dollars},
        curve=[(step.examples, step.metrics) for step in steps],
        database=database,
    )


def export(job: Job, found: list[tuple[Manifest, list[Step]]]) -> Trainings:
    first = job.plans[0]
    shared = {"short_share", "batch_size", "learning_rate"}
    trainings = []
    for made, steps in found:
        points = [
            {
                "epoch": step.epoch,
                "examples": step.examples,
                "loss": step.metrics["loss"],
                "recall_at_200_all": step.metrics.get("all.recall_at_200"),
                "recall_at_200_demo": step.metrics.get("demo.recall_at_200"),
                "coverage_at_200_all": step.metrics.get("all.coverage_at_200"),
            }
            for step in steps
        ]
        counts = {"readers", "targets", "examples_per_epoch"}
        counts |= {"device", "seconds", "dollars"}
        trainings.append(
            TrainingRecord.model_validate(
                {
                    "window": made.plan.window,
                    "tags_and_genres": made.plan.model.tags_and_genres,
                    "points_per_reader": made.plan.model.points,
                    "target_months": made.plan.target_months,
                    "epochs": made.plan.epochs,
                    **made.model_dump(include=counts),
                    "points": points,
                }
            )
        )
    return Trainings.model_validate(
        {
            "job": job.name,
            **job.model_dump(include=ORIGINS | {"scored", "scored_demo"}),
            "seed": first.seed,
            "settings": {
                **first.model.model_dump(exclude={"tags_and_genres", "points"}),
                **first.model_dump(include=shared),
            },
            "trainings": trainings,
        }
    )


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--sample",
        action="store_true",
        help="rehearse on a small sample, on this computer",
    )
    choice.add_argument(
        "--prepare",
        action="store_true",
        help="write what the full training needs",
    )
    choice.add_argument(
        "--fetch",
        choices=get_args(training.JobName),
        help="get the results of a job that ran on Modal",
    )
    chosen = parser.parse_args(arguments)
    if chosen.sample:
        return sample()
    return prepare_inputs() if chosen.prepare else fetch(chosen.fetch)


if __name__ == "__main__":
    sys.exit(main())
