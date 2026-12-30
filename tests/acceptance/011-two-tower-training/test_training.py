"""AC1-AC5 and AC9: what is trained, and that it can stop and go on."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import planted
import pytest
import torch
import two_tower as pipeline
from synthetic import planted_reads

from grbookrec import training
from grbookrec.data.raw import sha256
from grbookrec.models.two_tower import open_saved
from grbookrec.training import Job


def weights(folder: Path) -> dict[str, torch.Tensor]:
    return open_saved(folder / "model.pt").weights


def same(one: dict[str, torch.Tensor], two: dict[str, torch.Tensor]) -> bool:
    return one.keys() == two.keys() and all(
        torch.equal(one[name], two[name]) for name in one
    )


def log(folder: Path) -> list[dict[str, Any]]:
    """The log without the times, which differ between runs."""
    lines = (folder / "log.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows]


def train(job: Job, number: int, space: Any, folder: Path, **options: Any) -> None:
    plan = job.plans[number]
    inputs = space.folder / "inputs" / plan.window / "inputs.npz"
    training.run(job, plan, inputs, folder, **options)


def test_ac1_a_stopped_training_goes_on(copied: Any, tmp_path: Path) -> None:
    job = copied.plan("full")
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    train(job, 0, copied, whole)
    train(job, 0, copied, parts, stop_after=1)
    assert not (parts / "manifest.json").exists()
    assert not (parts / "model.pt").exists()
    assert len(log(parts)) == 1
    # Something else uses up random numbers in between.
    torch.rand(10)
    train(job, 0, copied, parts)
    assert log(parts) == log(whole)
    assert len(log(whole)) == 2
    assert same(weights(parts), weights(whole))


def test_ac1_an_interrupted_epoch_is_repeated(
    copied: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The container disappears in the middle of the second epoch."""
    job = copied.plan("full")
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    train(job, 0, copied, whole)
    step, steps = training.Fitting.step_once, []

    def fail(self: Any, *args: Any) -> float:
        steps.append(1)
        if len(steps) == self.per_epoch + 3:
            raise KeyboardInterrupt
        return step(self, *args)

    monkeypatch.setattr(training.Fitting, "step_once", fail)
    with pytest.raises(KeyboardInterrupt):
        train(job, 0, copied, parts)
    monkeypatch.undo()
    train(job, 0, copied, parts)
    assert log(parts) == log(whole)
    assert same(weights(parts), weights(whole))


def test_ac1_a_finished_training_isnt_repeated(copied: Any, tmp_path: Path) -> None:
    job, folder = copied.plan("full"), tmp_path / "once"
    train(job, 2, copied, folder)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    train(job, 2, copied, folder)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_ac2_what_each_job_trains(prepared: Any) -> None:
    def plans(name: str) -> list[tuple[str, bool, int, int, int]]:
        job = pipeline.plan_job(name, prepared.interim, prepared.config)
        assert len({plan.name for plan in job.plans}) == len(job.plans)
        return [
            (
                p.window,
                p.model.tags_and_genres,
                p.target_months,
                p.epochs,
                p.one_in,
            )
            for p in job.plans
        ]

    assert plans("short") == [("validation", True, 6, 2, 4)]
    assert sorted(plans("tune")) == [
        ("validation", True, 3, 1, 1),
        ("validation", True, 3, 2, 1),
        ("validation", True, 6, 1, 1),
        ("validation", True, 6, 2, 1),
    ]
    assert sorted(plans("full")) == [
        ("B", False, 6, 2, 1),
        ("B", True, 6, 2, 1),
        ("validation", False, 6, 2, 1),
        ("validation", True, 6, 2, 1),
    ]


def test_ac2_one_point_per_epoch(trained: Any) -> None:
    for name in ("short", "tune", "full"):
        job = pipeline.load_job(name, trained.interim)
        for plan in job.plans:
            rows = log(trained.volume / "jobs" / job.id / plan.name)
            assert [row["epoch"] for row in rows] == [*range(1, plan.epochs + 1)]
            scored = {"all.recall_at_200", "demo.recall_at_200", "all.coverage_at_200"}
            for row in rows:
                assert row["metrics"]["loss"] > 0
                if plan.window == "validation":
                    assert scored <= set(row["metrics"])
                else:
                    assert set(row["metrics"]) == {"loss", "temperature"}


def test_ac3_the_seed_decides(copied: Any, tmp_path: Path) -> None:
    job = copied.plan("full")
    train(job, 0, copied, tmp_path / "one")
    train(job, 0, copied, tmp_path / "two")
    assert same(weights(tmp_path / "one"), weights(tmp_path / "two"))
    copied.config.write_text(planted.CONFIG.replace("seed = 42", "seed = 43"))
    other = copied.plan("full")
    assert other.id != job.id
    train(other, 0, copied, tmp_path / "three")
    assert not same(weights(tmp_path / "one"), weights(tmp_path / "three"))


def test_ac5_the_future_changes_nothing(prepared: Any, tmp_path: Path) -> None:
    """Every read of 2016 is replaced, and a crowd arrives on the first of January."""
    past = [row for row in planted_reads() if row[3] < "2016"]
    crowd = [
        (f"new-{number}", work, 1, "2016-01-01")
        for number in range(60)
        for work in range(100, 130)
    ]
    some = [("group-1-000", 129, 5, "2016-03-01")]
    interim = planted.build(tmp_path, [*past, *crowd, *some])
    assert pipeline.prepare_inputs(interim) == 0
    path = Path("two-tower") / "inputs" / "B" / "inputs.npz"
    with np.load(prepared.interim / path) as one, np.load(interim / path) as two:
        assert one.files == two.files
        for name in one.files:
            assert np.array_equal(one[name], two[name]), name


def test_ac9_the_manifest(trained: Any) -> None:
    job = pipeline.load_job("full", trained.interim)
    for plan in job.plans:
        variant = "with-tags" if plan.model.tags_and_genres else "without-tags"
        saved = trained.folder / "models" / plan.window / variant
        made = training.SavedManifest.load(saved / "manifest.json")
        assert made.plan == plan
        assert made.job_id == job.id
        assert plan.seed == 42
        split = trained.interim / "split" / "manifest.json"
        assert made.split_manifest_sha256 == sha256(split)
        vectors = trained.interim / "embeddings" / "vectors.npy"
        assert made.embeddings_sha256 == sha256(vectors)
        assert made.code_sha256 == pipeline.code_checksum()
        assert len(made.git_commit) == 40
        assert made.uncommitted_changes == job.uncommitted_changes
        assert made.device == "cpu"
        assert made.torch_version == torch.__version__
        assert made.books == 120
        assert 0 < made.readers <= 800
        assert made.targets >= made.examples_per_epoch > 1_000
        assert made.seconds > 0
        # 1.8 dollars an hour is 0.0005 a second.
        assert made.dollars == pytest.approx(made.seconds * 0.0005, abs=1e-6)
        folder = trained.volume / "jobs" / job.id / plan.name
        assert not (folder / "checkpoint.pt").exists()
