"""AC6, AC10-AC13, AC16 and AC17: preparing, fetching, and the limits on Modal."""

import importlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from typing import Any

import modal
import numpy as np
import planted
import pytest
import two_tower as pipeline
from mlflow.entities import Run
from mlflow.tracking import MlflowClient

from grbookrec.data import windows
from grbookrec.training import Trainings


def runs(database: Path) -> list[Run]:
    if not database.exists():
        return []
    client = MlflowClient(f"sqlite:///{database.as_posix()}")
    return list(
        client.search_runs([e.experiment_id for e in client.search_experiments()])
    )


@pytest.mark.parametrize("name", ["tune", "full"])
def test_ac6_the_log_reaches_mlflow_and_the_export(trained: Any, name: str) -> None:
    job = pipeline.load_job(name, trained.interim)
    report = Trainings.load(trained.reports / pipeline.REPORTS[name])
    assert len(report.trainings) == len(job.plans) == 4
    client = MlflowClient(f"sqlite:///{trained.database.as_posix()}")
    found = {run.data.tags["training"]: run for run in runs(trained.database)}
    for plan, exported in zip(job.plans, report.trainings, strict=True):
        folder = trained.volume / "jobs" / job.id / plan.name
        rows = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]
        run = found[f"{job.id}/{plan.name}"]
        assert run.data.params["seed"] == str(plan.seed) == "42"
        for setting in ("target_months", "epochs", "batch_size", "learning_rate"):
            assert run.data.params[setting] == str(getattr(plan, setting))
        assert run.data.params["tags_and_genres"] == str(plan.model.tags_and_genres)
        assert run.data.tags["window"] == plan.window
        for metric in rows[0]["metrics"]:
            curve = client.get_metric_history(run.info.run_id, metric)
            assert [(m.step, m.value) for m in curve] == [
                (row["examples"], row["metrics"][metric]) for row in rows
            ]
        assert (exported.window, exported.target_months, exported.epochs) == (
            plan.window,
            plan.target_months,
            plan.epochs,
        )
        assert exported.tags_and_genres == plan.model.tags_and_genres
        assert exported.device == "cpu"
        for point, row in zip(exported.points, rows, strict=True):
            assert point.epoch == row["epoch"]
            assert point.examples == row["examples"]
            assert point.loss == row["metrics"]["loss"]
            recall = row["metrics"].get("all.recall_at_200")
            assert point.recall_at_200_all == recall
            assert (recall is None) == (plan.window == "B")


def test_ac6_fetching_twice_leaves_one_run(finished: Any) -> None:
    before, count = finished.kept(), len(runs(finished.database))
    assert count == 1 + 4 + 4
    assert finished.fetch("full") == 0
    assert len(runs(finished.database)) == count
    assert finished.kept() == before


def test_ac6_only_full_saves_models(trained: Any) -> None:
    models = trained.folder / "models"
    saved = {
        path.parent.relative_to(models).as_posix() for path in models.rglob("*.pt")
    }
    assert saved == {
        "validation/with-tags",
        "validation/without-tags",
        "B/with-tags",
        "B/without-tags",
    }
    assert {path.name for path in trained.reports.iterdir()} == {
        "two-tower-tuning.json",
        "two-tower-training.json",
    }


@pytest.mark.parametrize(
    "problem", ["never started", "unfinished", "missing", "damaged", "mlflow"]
)
def test_ac10_nothing_changes_when_fetching_fails(
    finished: Any,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    earlier = {run.info.run_id for run in runs(finished.database)}
    if problem == "never started":
        (finished.folder / "jobs" / "full.json").unlink()
    else:
        # Another seed makes another job, which the earlier files know nothing about.
        finished.config.write_text(planted.CONFIG.replace("seed = 42", "seed = 43"))
        job = finished.plan("full")
        numbers = [0, 1, 2] if problem == "unfinished" else range(4)
        for number in numbers:
            pipeline.train_plan(job, number, finished.volume)
        model = finished.volume / "jobs" / job.id / job.plans[3].name / "model.pt"
        if problem == "missing":
            model.unlink()
        if problem == "damaged":
            model.write_bytes(model.read_bytes()[:-1] + b"?")
        if problem == "mlflow":

            def fail(*_: Any, **__: Any) -> None:
                raise RuntimeError("the disk is full")

            monkeypatch.setattr("mlflow.log_metrics", fail)
    before = finished.kept()
    assert finished.fetch("full") == 1
    printed = capsys.readouterr().out
    expected = {
        "never started": "modal run",
        "unfinished": "isn't finished",
        "missing": "model.pt",
        "damaged": "damaged",
        "mlflow": "the disk is full",
    }
    assert expected[problem] in printed
    assert finished.kept() == before
    now = {run.info.run_id for run in runs(finished.database)}
    assert earlier <= now
    if problem != "mlflow":
        assert now == earlier


def test_ac11_no_user_ids_or_texts(prepared: Any) -> None:
    for window in ("validation", "B"):
        folder = prepared.folder / "inputs" / window
        assert {path.name for path in folder.iterdir()} == {
            "inputs.npz",
            "manifest.json",
        }
        with np.load(folder / "inputs.npz") as found:
            for name in found.files:
                if found[name].dtype.kind in "US":
                    assert name in ("keys.tags", "keys.genres")
                assert "user" not in name and "title" not in name
                raw = found[name].tobytes()
                for word in ("group-1-000", "A story.", "Book 1"):
                    assert word.encode() not in raw
                    assert word.encode("utf-32-le") not in raw


def test_ac12_window_c_is_refused(
    copied: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), copied.kept()
    assert pipeline.prepare_inputs(copied.interim, ("validation", "C")) == 1
    assert "Window C" in capsys.readouterr().out
    assert copied.kept() == before
    job = copied.plan("full")
    content = job.model_dump()
    content["plans"][0]["window"] = "C"
    with pytest.raises(ValueError, match="window"):
        type(job).model_validate(content)
    assert windows.LOG.exists() == logged


@pytest.mark.parametrize("name", ["short", "tune"])
def test_ac12_choosing_uses_only_validation(prepared: Any, name: str) -> None:
    job = pipeline.plan_job(name, prepared.interim, prepared.config)
    assert set(job.inputs) == {plan.window for plan in job.plans} == {"validation"}


@pytest.mark.parametrize(
    ("job", "old", "new", "named"),
    [
        ("tune", "[grid]\ntarget_months = [3, 6]\nepochs = [1, 2]\n", "", "[grid]"),
        ("full", "[full]\ntarget_months = 6\nepochs = 2\n", "", "[full]"),
        ("tune", "epochs = [1, 2]", "epochs = [1, 0]", "epochs"),
        ("tune", "target_months = [3, 6]", "target_months = []", "target_months"),
        ("full", "epochs = 2\n", "epochs = 2\nspeed = 3\n", "speed"),
        ("other", "", "", "other"),
    ],
)
def test_ac13_bad_settings_are_named(
    copied: Any, job: str, old: str, new: str, named: str
) -> None:
    assert old in planted.CONFIG
    copied.config.write_text(planted.CONFIG.replace(old, new, 1))
    with pytest.raises(ValueError, match=re.escape(named)):
        copied.plan(job)
    assert not copied.volume.exists()


@pytest.mark.parametrize("problem", ["missing", "other split", "other embeddings"])
def test_ac13_inputs_must_be_current(copied: Any, problem: str) -> None:
    path = copied.folder / "inputs" / "validation" / "manifest.json"
    if problem == "missing":
        path.unlink()
    elif problem == "other split":
        split = copied.interim / "split" / "manifest.json"
        split.write_text(split.read_text() + "\n")
    else:
        vectors = copied.interim / "embeddings" / "vectors.npy"
        np.save(vectors, np.load(vectors) * 2)
    with pytest.raises(ValueError, match="--prepare"):
        copied.plan("tune")


@pytest.mark.parametrize("problem", ["missing", "outdated"])
def test_ac13_embeddings_must_be_current(
    copied: Any, capsys: pytest.CaptureFixture[str], problem: str
) -> None:
    path = copied.interim / "embeddings" / "manifest.json"
    if problem == "missing":
        path.unlink()
    else:
        manifest = json.loads(path.read_text())
        path.write_text(json.dumps({**manifest, "clean_manifest_sha256": "0" * 64}))
    before = copied.kept()
    assert pipeline.prepare_inputs(copied.interim) == 1
    assert "embed.py" in capsys.readouterr().out
    assert copied.kept() == before


def test_ac13_a_choice_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    for arguments in ([], ["--prepare", "--sample"], ["--fetch", "other"]):
        with pytest.raises(SystemExit) as stopped:
            pipeline.main(arguments)
        assert stopped.value.code not in (0, None)
    printed = capsys.readouterr().err
    assert "--prepare" in printed and "--fetch" in printed


def test_ac16_every_modal_function_has_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the Modal file again, and note how each function is set up."""
    wrapper = importlib.import_module("two_tower_modal")
    register, found = modal.App.function, []

    def note(self: modal.App, **options: Any) -> Any:
        found.append(options)
        return register(self, **options)

    monkeypatch.setattr(modal.App, "function", note)
    importlib.reload(wrapper)
    assert found
    for options in found:
        assert options["timeout"] == 60 * 60
        # Two more after the first makes three.
        assert options["retries"].max_retries == 2
        assert options["max_containers"] == 4
        assert options["gpu"] == ["L4", "A10"]
        assert not options.get("secrets")


def test_ac9_the_price_is_that_of_the_gpu(prepared: Any) -> None:
    wrapper = importlib.import_module("two_tower_modal")
    prices = wrapper.dollars_per_hour()
    job = pipeline.plan_job("tune", prepared.interim, prepared.config, prices)
    # A GPU, four cores and 16 GiB, by the second, from Modal's price list.
    others = 4 * 0.0000131 + 16 * 0.00000222
    assert job.price("NVIDIA L4") == pytest.approx((0.000206 + others) * 3600)
    assert job.price("NVIDIA A10G") == pytest.approx((0.000275 + others) * 3600)
    assert job.price("NVIDIA A10") == job.price("NVIDIA A10G")
    with pytest.raises(ValueError, match="T4"):
        job.price("Tesla T4")


def test_ac16_a_detached_run_is_required(
    copied: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --detach, Modal would stop the trainings as soon as they start."""
    wrapper = importlib.import_module("two_tower_modal")
    monkeypatch.setattr("sys.argv", ["modal", "run", "two_tower_modal.py"])
    with pytest.raises(SystemExit, match="--detach"):
        wrapper.start("tune")


def test_the_container_gets_the_locked_versions() -> None:
    wrapper = importlib.import_module("two_tower_modal")
    packages = dict(line.split("==") for line in wrapper.locked_packages())
    lock = (pipeline.ROOT / "uv.lock").read_text(encoding="utf-8")
    for name in ("torch", "numpy", "duckdb", "implicit", "scipy", "pydantic"):
        assert f'name = "{name}"\nversion = "{packages[name]}"' in lock
    # The laptop's build of PyTorch has no GPU support.
    assert "+cpu" not in packages["torch"]
    assert "pywin32" not in packages


class FakeVolume:
    """Keeps files in memory. The connection breaks at the uploads in `broken`."""

    def __init__(self, broken: set[int]) -> None:
        self.files: dict[str, bytes] = {}
        self.sent: list[str] = []
        self.broken = broken

    def listdir(self, path: str, recursive: bool = False) -> list[Any]:
        found = [
            SimpleNamespace(path=name, size=len(content))
            for name, content in self.files.items()
            if name.startswith(f"{path}/")
        ]
        if not found:
            raise modal.exception.NotFoundError(path)
        return found

    @contextmanager
    def batch_upload(self, force: bool = False) -> Iterator["FakeVolume"]:
        assert force
        yield self

    def put_file(self, content: BytesIO, path: str) -> None:
        self.sent.append(path)
        if len(self.sent) in self.broken:
            raise ConnectionResetError("closed by the remote host")
        self.files[path] = content.read()


def test_an_upload_goes_on_where_it_stopped(
    copied: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = importlib.import_module("two_tower_modal")
    monkeypatch.setattr(wrapper, "PART", 5_000)
    monkeypatch.setattr(wrapper, "PAUSE", 0)
    job, inputs = copied.plan("tune"), copied.folder / "inputs"
    # The second part fails once, and the fourth fails until nobody tries again.
    volume = FakeVolume(broken={2, 5, 6, 7})
    monkeypatch.setattr(wrapper, "volume", volume)
    with pytest.raises(SystemExit, match="connection"):
        wrapper.upload(job, inputs)
    assert len(volume.files) == 3
    # The third part arrived only by half.
    broken = sorted(volume.files)[2]
    volume.files[broken] = volume.files[broken][:10]
    earlier = len(volume.sent)
    volume.broken = set()
    wrapper.upload(job, inputs)
    assert broken in volume.sent[earlier:]
    assert sorted(volume.files)[0] not in volume.sent[earlier:]
    whole = b"".join(volume.files[name] for name in sorted(volume.files))
    assert whole == (inputs / "validation" / "inputs.npz").read_bytes()
    earlier = len(volume.sent)
    wrapper.upload(job, inputs)
    assert len(volume.sent) == earlier


def test_damaged_inputs_are_refused(copied: Any) -> None:
    job = copied.plan("tune")
    part = copied.volume / "inputs" / job.inputs["validation"] / "001"
    part.write_bytes(part.read_bytes()[:-1])
    with pytest.raises(ValueError, match="damaged"):
        pipeline.train_plan(job, 0, copied.volume)


def test_a_copy_of_the_volume_is_enough(trained: Any, tmp_path: Path) -> None:
    """The training needs nothing from the laptop but the job and its inputs."""
    job = pipeline.load_job("tune", trained.interim)
    copytree(trained.volume / "inputs", tmp_path / "inputs")
    pipeline.train_plan(job, 0, tmp_path)
    assert (tmp_path / "jobs" / job.id / job.plans[0].name / "manifest.json").exists()
