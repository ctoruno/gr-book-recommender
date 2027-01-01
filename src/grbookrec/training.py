"""The full training of the two-tower, which can be interrupted and continued.

The same code runs in a Modal container with a GPU and in the tests without one. It
needs only the prepared inputs and a folder to write to.
"""

import time
from collections.abc import Callable
from hashlib import sha256 as hash_text
from pathlib import Path
from typing import Literal, Self

import numpy as np
import torch
from pydantic import Field, model_validator

from grbookrec.data.examples import Examples, Reads
from grbookrec.data.raw import sha256
from grbookrec.data.windows import WINDOWS
from grbookrec.eval.results import Count, Record, Share, WindowName
from grbookrec.features.books import BookInputs, BookKeys
from grbookrec.models.two_tower import Fitting, Params, TwoTower, save

JobName = Literal["short", "tune", "full", "points-tune", "points-full"]
# The jobs whose models later steps use. The others only measure.
KEEPING = {"full", "points-full"}
Score = Callable[[TwoTower], dict[str, float]]
DIGITS = 6


class Plan(Record):
    """One training. It uses one reader in `one_in`."""

    name: str
    window: WindowName
    seed: int = Field(ge=0)
    one_in: int = Field(gt=0)
    model: Params
    target_months: int
    short_share: float
    batch_size: int
    learning_rate: float
    epochs: int


class Job(Record):
    """Trainings that start together, and what they are made from."""

    name: JobName
    plans: list[Plan]
    # The checksum of the prepared inputs of each window.
    inputs: dict[WindowName, str]
    split_manifest_sha256: str
    embeddings_sha256: str
    # Of the code itself, because a commit says nothing about later changes.
    code_sha256: str
    git_commit: str
    uncommitted_changes: bool
    scored: Count
    scored_demo: Count
    # Of a container, by the kind of GPU it may get.
    dollars_per_hour: dict[str, float]

    @property
    def id(self) -> str:
        """The same job has the same ID, so that starting it again continues it."""
        return hash_text(self.model_dump_json().encode()).hexdigest()[:16]

    def price(self, device: str) -> float:
        """Dollars per hour on this device, such as "NVIDIA A10G" for an A10."""
        for kind, dollars in self.dollars_per_hour.items():
            if kind in device:
                return dollars
        raise ValueError(f"There is no price for {device}")


class Step(Record):
    """What was measured after an epoch. The seconds are those of the training alone."""

    epoch: Count
    examples: Count
    seconds: float
    metrics: dict[str, float]


class Manifest(Record):
    """What a finished training was made from, and what it took.

    `seconds` and `dollars` leave out attempts that were lost before a checkpoint.
    """

    job_id: str
    plan: Plan
    torch_version: str
    device: str
    books: Count
    readers: Count
    targets: Count
    examples_per_epoch: Count
    seconds: float
    dollars: float
    gpu_memory_bytes: Count
    # The checksums of the files next to this one.
    files: dict[str, str]


class SavedManifest(Manifest):
    """The manifest on the laptop. It can be read without the file of the job."""

    split_manifest_sha256: str
    embeddings_sha256: str
    code_sha256: str
    git_commit: str
    uncommitted_changes: bool


class TrainingPoint(Record):
    epoch: Count
    examples: Count
    loss: float
    # Only for `validation`. Feature 012 measures window B.
    recall_at_200_all: Share | None = None
    recall_at_200_demo: Share | None = None
    coverage_at_200_all: Share | None = None


class TrainingRecord(Record):
    window: WindowName
    tags_and_genres: bool
    # Only for a model that gives each reader several points.
    points_per_reader: Count | None = None
    target_months: Count
    epochs: Count
    readers: Count
    targets: Count
    examples_per_epoch: Count
    device: str
    seconds: float
    dollars: float
    points: list[TrainingPoint]

    @model_validator(mode="after")
    def scored_on_validation_only(self) -> Self:
        for point in self.points:
            if (point.recall_at_200_all is not None) != (self.window == "validation"):
                raise ValueError("Recall belongs to `validation`, and only there")
        return self


class Trainings(Record):
    """The file that the site reads. `settings` are the ones all trainings share."""

    job: Literal["tune", "full", "points-tune", "points-full"]
    split_manifest_sha256: str
    embeddings_sha256: str
    code_sha256: str
    git_commit: str
    uncommitted_changes: bool
    seed: int
    settings: dict[str, float]
    scored: Count
    scored_demo: Count
    trainings: list[TrainingRecord]


def save_inputs(
    path: Path,
    reads: Reads,
    books: BookInputs,
    keys: BookKeys,
    scoring: dict[str, np.ndarray],
) -> None:
    """Write everything a training needs to one file. `scoring` may be empty."""
    parts = {"reads": vars(reads), "books": vars(books), "keys": vars(keys)}
    parts["scoring"] = scoring
    arrays = {
        f"{part}.{name}": values
        for part, content in parts.items()
        for name, values in content.items()
    }
    # Compressed, because it goes over a home connection.
    np.savez_compressed(path, allow_pickle=False, **arrays)


def load_part(path: Path, part: str) -> dict[str, np.ndarray]:
    with np.load(path) as found:
        return {
            name.removeprefix(f"{part}."): found[name]
            for name in found.files
            if name.startswith(f"{part}.")
        }


def load_reads(path: Path, one_in: int) -> Reads:
    """The reads of one reader in `one_in`, the same ones as in the rehearsal."""
    reads = Reads(**load_part(path, "reads"))
    if one_in == 1:
        return reads
    kept = reads.reader % one_in == 0
    some = {name: values[kept] for name, values in vars(reads).items()}
    return Reads(**{**some, "reader": some["reader"] // one_in})


def run(
    job: Job,
    plan: Plan,
    inputs: Path,
    folder: Path,
    *,
    score: Score | None = None,
    stop_after: int | None = None,
    commit: Callable[[], None] = lambda: None,
) -> None:
    """Train, from the last checkpoint in `folder` if there is one.

    `commit` runs whenever files are ready to be kept. `stop_after` stops after that
    epoch, as if the container had disappeared.
    """
    started = time.perf_counter()
    if (folder / "manifest.json").exists():
        print(f"{plan.name}: already finished", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    machine = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    # Checked first, because an unknown price would be a pity at the end.
    print(f"{plan.name}: {machine}, ${job.price(machine):.2f} an hour", flush=True)
    keys = BookKeys(**load_part(inputs, "keys"))
    reads = load_reads(inputs, plan.one_in)
    examples = Examples(
        reads,
        len(keys.works),
        WINDOWS[plan.window].start,
        plan.target_months,
        plan.short_share,
    )
    books = BookInputs(**load_part(inputs, "books"))
    torch.manual_seed(plan.seed)
    model = TwoTower(books, np.isfinite(examples.logq), plan.model).to(device)
    fitting = Fitting(
        model,
        examples,
        batch_size=plan.batch_size,
        learning_rate=plan.learning_rate,
        epochs=plan.epochs,
        rng=np.random.default_rng(plan.seed),
    )

    steps, earlier = [], 0.0
    checkpoint = folder / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        fitting.restore(saved["fitting"])
        steps = [Step.model_validate(step) for step in saved["steps"]]
        earlier = saved["seconds"]
        print(f"{plan.name}: goes on after epoch {len(steps)}", flush=True)

    def spent() -> float:
        return earlier + time.perf_counter() - started

    resumed = time.perf_counter()
    for seen, loss in fitting.points(plan.epochs):
        seconds = time.perf_counter() - resumed
        metrics = {"loss": loss, "temperature": model.temperature().item()}
        metrics |= score(model) if score else {}
        step = Step(
            epoch=len(steps) + 1,
            examples=seen,
            seconds=round(seconds, 1),
            metrics={name: round(value, DIGITS) for name, value in metrics.items()},
        )
        steps.append(step)
        print(f"{plan.name}: {step.model_dump_json()}", flush=True)
        _write_log(folder / "log.jsonl", steps)
        # Written beside the old one first, so that there is always a whole one.
        new = checkpoint.with_suffix(".new")
        content = {"fitting": fitting.state(), "seconds": spent()}
        torch.save({**content, "steps": [s.model_dump() for s in steps]}, new)
        new.replace(checkpoint)
        commit()
        if len(steps) == stop_after:
            print(f"{plan.name}: stopped on purpose", flush=True)
            return
        resumed = time.perf_counter()

    names = ["log.jsonl"]
    _write_log(folder / "log.jsonl", steps)
    if job.name in KEEPING:
        save(model, keys, folder / "model.pt")
        names.append("model.pt")
    seconds = spent()
    manifest = Manifest(
        job_id=job.id,
        plan=plan,
        torch_version=torch.__version__,
        device=machine,
        books=len(keys.works),
        readers=len(np.unique(reads.reader[examples.targets])),
        targets=len(examples.targets),
        examples_per_epoch=examples.per_epoch,
        seconds=round(seconds, DIGITS),
        dollars=round(seconds / 3600 * job.price(machine), DIGITS),
        gpu_memory_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        files={name: sha256(folder / name) for name in names},
    )
    # Last, because it says that the training is finished.
    manifest.save(folder / "manifest.json")
    checkpoint.unlink()
    commit()


def _write_log(path: Path, steps: list[Step]) -> None:
    lines = [f"{step.model_dump_json()}\n" for step in steps]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
