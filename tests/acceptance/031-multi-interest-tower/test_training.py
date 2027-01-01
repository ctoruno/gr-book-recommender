"""AC6, AC10, AC11, AC13 and AC14: the two jobs, next to the ones of feature 011."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import torch
import two_tower as pipeline
from mlflow.tracking import MlflowClient

from grbookrec import training
from grbookrec.models.two_tower import open_saved
from grbookrec.training import Job, SavedManifest, Trainings


def files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_ac6_a_job_of_011_keeps_its_id(simple: Any) -> None:
    job = pipeline.load_job("full", simple.interim)
    saved = pipeline.job_file("full", simple.interim).read_text(encoding="utf-8")
    assert "points" not in saved
    assert "points" not in job.model_dump_json()
    for path in (simple.folder / "models").rglob("manifest.json"):
        assert "points" not in path.read_text(encoding="utf-8")
        assert SavedManifest.load(path).job_id == job.id


def test_ac10_what_each_job_trains(simple: Any) -> None:
    def plans(name: str) -> Job:
        return pipeline.plan_job(name, simple.interim, simple.config)

    full, tune, chosen = plans("full"), plans("points-tune"), plans("points-full")
    [reference] = [
        plan
        for plan in full.plans
        if plan.window == "validation" and plan.model.tags_and_genres
    ]
    assert sorted(plan.model.points or 0 for plan in tune.plans) == [1, 2]
    assert len({plan.name for plan in tune.plans}) == 2
    # Apart from the points and the name, it is the simple model of the job `full`.
    for plan in tune.plans:
        model = plan.model.model_copy(update={"points": None})
        same = plan.model_copy(update={"name": reference.name, "model": model})
        assert same == reference
    assert tune.inputs == {"validation": full.inputs["validation"]}

    assert [plan.model.points for plan in chosen.plans] == [2] * 4
    for plan, simple_plan in zip(chosen.plans, full.plans, strict=True):
        model = plan.model.model_copy(update={"points": None})
        same = plan.model_copy(update={"name": simple_plan.name, "model": model})
        assert same == simple_plan
    assert chosen.inputs == full.inputs


def test_ac11_a_stopped_training_goes_on(simple: Any, tmp_path: Path) -> None:
    job = pipeline.plan_job("points-full", simple.interim, simple.config, {"cpu": 1.8})
    plan = job.plans[0]
    inputs = simple.folder / "inputs" / plan.window / "inputs.npz"
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    training.run(job, plan, inputs, whole)
    training.run(job, plan, inputs, parts, stop_after=1)
    assert not (parts / "model.pt").exists()
    # Something else uses up random numbers in between.
    torch.rand(10)
    training.run(job, plan, inputs, parts)

    def log(folder: Path) -> list[dict[str, Any]]:
        rows = (folder / "log.jsonl").read_text().splitlines()
        return [{**json.loads(row), "seconds": 0} for row in rows]

    assert len(log(whole)) == 2 and log(whole) == log(parts)
    one, two = (open_saved(folder / "model.pt").weights for folder in (whole, parts))
    assert one.keys() == two.keys()
    assert all(torch.equal(one[name], two[name]) for name in one)


def test_ac13_the_earlier_models_stay(simple: Any, scored: Any) -> None:
    assert files(scored.folder / "models") == files(simple.folder / "models")
    for path in simple.reports.rglob("*.json"):
        same = scored.reports / path.relative_to(simple.reports)
        assert same.read_bytes() == path.read_bytes()
    folder = scored.folder / "multi-interest"
    saved = {
        path.parent.relative_to(folder).as_posix() for path in folder.rglob("*.pt")
    }
    assert saved == {
        "validation/with-tags",
        "validation/without-tags",
        "B/with-tags",
        "B/without-tags",
    }


def test_ac13_the_exports(scored: Any) -> None:
    tuned = Trainings.load(scored.reports / "multi-interest-tuning.json")
    assert sorted(row.points_per_reader or 0 for row in tuned.trainings) == [1, 2]
    assert {row.window for row in tuned.trainings} == {"validation"}
    full = Trainings.load(scored.reports / "multi-interest-training.json")
    assert [row.points_per_reader for row in full.trainings] == [2] * 4
    for row in [*tuned.trainings, *full.trainings]:
        assert len(row.points) == row.epochs == 2
    # The earlier export says nothing about points per reader.
    earlier = (scored.reports / "two-tower-training.json").read_text(encoding="utf-8")
    assert "points_per_reader" not in earlier


def test_ac13_fetching_twice_leaves_one_run(copied: Any) -> None:
    client = MlflowClient(f"sqlite:///{copied.database.as_posix()}")
    assert copied.fetch("points-tune") == 0
    runs = client.search_runs([e.experiment_id for e in client.search_experiments()])
    labels = [run.data.tags["training"] for run in runs]
    # Four of the simple model, two to choose from and four with the chosen number.
    assert len(labels) == len(set(labels)) == 10
    found = {run.data.params.get("points") for run in runs}
    assert found == {None, "1", "2"}


@pytest.mark.parametrize(
    ("job", "old", "new", "named"),
    [
        ("points-tune", "[points]\ngrid = [1, 2]\nchosen = 2\n", "", "[points]"),
        ("points-full", "[points]\ngrid = [1, 2]\nchosen = 2\n", "", "[points]"),
        ("points-full", "chosen = 2\n", "", "chosen"),
        ("points-tune", "grid = [1, 2]", "grid = [0, 2]", "grid"),
        ("points-tune", "grid = [1, 2]", "grid = []", "grid"),
        ("points-full", "chosen = 2", "chosen = 0", "chosen"),
        ("points-full", "[full]\ntarget_months = 6\nepochs = 2\n", "", "[full]"),
    ],
)
def test_ac14_bad_settings_are_named(
    simple: Any, tmp_path: Path, job: str, old: str, new: str, named: str
) -> None:
    text = simple.config.read_text()
    assert old in text
    config = tmp_path / "two_tower.toml"
    config.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=re.escape(named)):
        pipeline.plan_job(job, simple.interim, config)


def test_ac14_an_unfinished_job(
    copied: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    job = pipeline.load_job("points-full", copied.interim)
    folder = copied.volume / "jobs" / job.id / job.plans[2].name
    (folder / "manifest.json").unlink()
    before = copied.kept()
    assert copied.fetch("points-full") == 1
    assert "isn't finished" in capsys.readouterr().out
    assert copied.kept() == before
