"""AC1, AC5-AC11 and AC13: the pipeline, on a planted synthetic graph."""

import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from shutil import rmtree
from typing import Any

import als
import duckdb
import evaluation
import numpy as np
import popularity
import pytest
import split
from mlflow.entities import Run
from mlflow.tracking import MlflowClient
from synthetic import planted_reads

from grbookrec.data import windows
from grbookrec.eval.results import Results

Read = tuple[str, int, int, str]
READS = planted_reads()
CONFIG = """
seed = 42
[chosen]
factors = 8
alpha = 10
regularization = 1
iterations = 5
[grid]
factors = [4, 8]
alpha = [5, 10]
"""


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.report = root / "als.json"
        self.config = root / "als.toml"
        self.database = root / "mlflow.db"
        self.config.write_text(CONFIG)

    def prepare(self, reads: Iterable[Read], *names: str) -> None:
        """Everything that comes before `als`."""
        clean = self.interim / "clean"
        clean.mkdir(parents=True, exist_ok=True)
        columns = ("user_id", "work_id", "rating", "event_date")
        source = self.root / "reads.json"
        lines = [json.dumps(dict(zip(columns, row, strict=True))) for row in reads]
        source.write_text("\n".join(lines))
        with duckdb.connect() as db:
            db.execute(f"""
                copy (
                    select user_id, work_id::int as work_id, rating::tinyint as rating,
                        event_date::date as event_date, false as bulk_import,
                        year(event_date::date) as year
                    from '{source.as_posix()}'
                ) to '{(clean / "reads").as_posix()}'
                (format parquet, partition_by (year), overwrite true)
            """)
        manifest = {"tables": [{"table": "reads", "rows": len(lines)}]}
        (clean / "manifest.json").write_text(json.dumps(manifest))
        assert split.main(clean, self.interim / "split", self.root / "split.json") == 0
        names = names or ("B",)
        assert evaluation.main(names, self.interim, self.root / "evaluation.json") == 0
        assert popularity.main(names, self.interim, self.root / "popularity.json") == 0

    def als(self, *names: str) -> int:
        return als.main(
            names or ("B",), self.interim, self.report, self.config, self.database
        )

    def tune(self) -> int:
        return als.tune(self.interim, self.config, self.database)

    def vectors(self, window: str = "B") -> np.ndarray:
        return np.load(self.interim / "als" / window / "vectors.npy")

    def lists(self, recommend: evaluation.Recommend) -> dict[str, list[int]]:
        with duckdb.connect() as db:
            evaluation.open_window(db, "B", self.interim)
            recommend(db, "B", "full", self.interim)
            rows = db.execute("""
                select user_id, list(work_id order by rank)
                from lists join readers using (reader) group by 1
            """).fetchall()
        return dict(rows)

    def runs(self) -> list[Run]:
        client = MlflowClient(f"sqlite:///{self.database.as_posix()}")
        experiments = [found.experiment_id for found in client.search_experiments()]
        return list(client.search_runs(experiments))

    def files(self) -> dict[str, bytes]:
        """Every results file and model."""
        paths = [*self.interim.rglob("*"), *self.root.glob("*.json")]
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(paths)
            if path.is_file() and "clean" not in path.parts
        }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The planted graph after one run of `als` on both windows. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("als"))
    space.prepare(READS, "validation", "B")
    assert space.als("validation", "B") == 0
    return space


@pytest.fixture
def space(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


def own_group(lists: dict[str, list[int]]) -> float:
    """The share of each reader's first ten books that are from their group."""
    return float(
        np.mean(
            [
                np.mean([work // 100 == int(user.split("-")[1]) for work in books[:10]])
                for user, books in lists.items()
            ]
        )
    )


def test_ac1_als_finds_the_planted_groups(prepared: Workspace) -> None:
    lists = prepared.lists(als.recommender(prepared.interim / "als"))
    assert len(lists) == 800
    assert own_group(lists) >= 0.8
    assert own_group(prepared.lists(popularity.recommend)) < 0.5


def test_ac5_a_reader_without_catalog_books_scores_zero(space: Workspace) -> None:
    obscure = [("nobody", work, 5, "2015-02-02") for work in (901, 902, 903)]
    space.prepare([*READS, *obscure, ("nobody", 100, 5, "2016-02-02")])
    assert space.als() == 0
    assert "nobody" not in space.lists(als.recommender(space.interim / "als"))
    folder = space.interim
    with duckdb.connect() as db:
        rows = db.execute(f"""
            select recall_at_200, mrr from '{folder}/results/als/B-full.parquet'
            join '{folder}/evaluation/B/readers.parquet' using (reader)
            where user_id = 'nobody'
        """).fetchall()
    assert rows == [(0, 0)]


def test_ac6_the_future_changes_nothing(prepared: Workspace, space: Workspace) -> None:
    changed = [
        (u, w, 1, "2016-11-30") if d > "2016" else (u, w, r, d) for u, w, r, d in READS
    ]
    changed += [(f"new-{n}", w, 5, "2016-01-01") for n in range(60) for w in (100, 999)]
    space.prepare(changed)
    assert space.als() == 0
    assert np.array_equal(space.vectors(), prepared.vectors())
    lists = [s.lists(als.recommender(s.interim / "als")) for s in (space, prepared)]
    assert lists[0] == lists[1]


def test_ac7_window_c_is_refused(
    prepared: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), prepared.files()
    assert prepared.als("C") == 1
    assert "Window C" in capsys.readouterr().out
    assert prepared.files() == before
    assert windows.LOG.exists() == logged


def test_ac7_ac9_tuning_needs_only_validation(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    space.prepare(READS, "validation")
    for window in ("B", "C"):
        rmtree(space.interim / "split" / window)
    before = space.files()
    assert space.tune() == 0
    assert space.files() == before
    assert not space.report.exists()
    runs = space.runs()
    settings = {(run.data.params["factors"], run.data.params["alpha"]) for run in runs}
    assert len(runs) == 4
    assert settings == {("4", "5.0"), ("4", "10.0"), ("8", "5.0"), ("8", "10.0")}
    assert {run.data.tags["window"] for run in runs} == {"validation"}
    # The printed table and MLflow agree on the best one.
    best = max(run.data.metrics["all.recall_at_200"] for run in runs)
    assert f"{best:.4f}" in capsys.readouterr().out


def test_ac8_the_seed_decides(prepared: Workspace, space: Workspace) -> None:
    space.prepare(READS, "validation", "B")
    assert space.als("validation", "B") == 0
    for window in ("validation", "B"):
        assert np.array_equal(space.vectors(window), prepared.vectors(window))
    assert space.report.read_text() == prepared.report.read_text()
    space.config.write_text(CONFIG.replace("seed = 42", "seed = 43"))
    assert space.als() == 0
    assert not np.array_equal(space.vectors(), prepared.vectors())


def test_ac9_mlflow_holds_each_training_run(prepared: Workspace) -> None:
    logged = prepared.runs()
    runs = {run.data.tags["window"]: run for run in logged}
    results = Results.load(prepared.report)
    assert len(logged) == len(results.windows)
    assert set(runs) == {window.window for window in results.windows}
    for window in results.windows:
        data = runs[window.window].data
        assert data.params == {
            **{"factors": "8", "alpha": "10.0", "regularization": "1.0"},
            **{"iterations": "5", "seed": "42"},
        }
        assert set(data.tags) >= {"git_commit", "uncommitted_changes"}
        assert len(data.tags["split_manifest_sha256"]) == 64
        assert data.metrics["training_seconds"] > 0
        for row in window.slices:
            for name, interval in row.metrics:
                assert data.metrics[f"{row.slice}.{name}"] == interval.value
            assert data.metrics[f"{row.slice}.coverage_at_200"] == row.coverage_at_200
        # No reader, book, vector or file.
        assert (
            MlflowClient(f"sqlite:///{prepared.database.as_posix()}").list_artifacts(
                runs[window.window].info.run_id
            )
            == []
        )


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("factors = 8", "factors = 0", "factors"),
        ("alpha = 10\n", "", "alpha"),
        ("iterations = 5", "iterations = 5\nspeed = 3", "speed"),
        ("[grid]", "[grid", "als.toml"),
        ("alpha = [5, 10]", "alpha = [5, -10]", "grid.alpha"),
        ("factors = [4, 8]", "factors = [4, 0]", "grid.factors"),
        ("alpha = 10", "alpha = inf", "chosen.alpha"),
        ("regularization = 1", "regularization = inf", "chosen.regularization"),
        ("alpha = [5, 10]", "alpha = [5, inf]", "grid.alpha"),
        ("seed = 42", "seed = -1", "seed"),
    ],
)
def test_ac10_bad_settings_are_named(
    prepared: Workspace,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    named: str,
) -> None:
    before, runs = prepared.files(), len(prepared.runs())
    prepared.config.write_text(CONFIG.replace(old, new, 1))
    try:
        assert prepared.als() == 1
        assert named in capsys.readouterr().out
        assert prepared.tune() == 1
        assert named in capsys.readouterr().out
    finally:
        prepared.config.write_text(CONFIG)
    assert prepared.files() == before
    assert len(prepared.runs()) == runs


def test_ac10_nothing_changes_when_mlflow_fails(
    prepared: Workspace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = prepared.files()

    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("the disk is full")

    with monkeypatch.context() as patch:
        patch.setattr("mlflow.log_metrics", fail)
        assert prepared.als() == 1
    assert "the disk is full" in capsys.readouterr().out
    assert prepared.files() == before

    # A database that can't be opened is noticed before any training.
    monkeypatch.setattr(prepared, "database", prepared.root / "missing" / "mlflow.db")
    monkeypatch.setattr("grbookrec.models.als.train", fail)
    for run in (prepared.als, prepared.tune):
        assert run() == 1
        assert "mlflow.db" in capsys.readouterr().out
    assert prepared.files() == before


def test_ac10_a_broken_off_write_keeps_the_report(
    prepared: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    before, results = prepared.files(), Results.load(prepared.report)
    write = Path.write_text

    def half(path: Path, text: str, **options: Any) -> int:
        write(path, text[: len(text) // 2], **options)
        raise OSError("the disk is full")

    monkeypatch.setattr(Path, "write_text", half)
    with pytest.raises(OSError, match="full"):
        results.save(prepared.report)
    assert prepared.files() == before


@pytest.mark.parametrize("step", ["models", "scores", "report"])
def test_ac10_models_and_results_change_together(
    prepared: Workspace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    step: str,
) -> None:
    """Windows refuses to move a folder while another program has a file in it open."""
    before = prepared.files()
    rename, save = evaluation.rename, Results.save
    blocked = {
        "models": prepared.interim / "als",
        "scores": prepared.interim / "results" / "als",
        "report": prepared.report,
    }[step]

    def refuse(path: Path) -> None:
        if path == blocked:
            raise PermissionError(f"{step} are in use")

    def guarded_rename(folder: Path, target: Path) -> None:
        # Moving the new folder in fails, and putting the old one back works.
        if folder.name.endswith(".new"):
            refuse(target)
        rename(folder, target)

    def guarded_save(self: Results, path: Path) -> None:
        refuse(path)
        save(self, path)

    monkeypatch.setattr(evaluation, "rename", guarded_rename)
    monkeypatch.setattr(Results, "save", guarded_save)
    prepared.config.write_text(CONFIG.replace("seed = 42", "seed = 43"))
    try:
        assert prepared.als("validation", "B") == 1
    finally:
        prepared.config.write_text(CONFIG)
    assert f"{step} are in use" in capsys.readouterr().out
    assert prepared.files() == before


def test_ac10_a_failed_run_changes_nothing(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    space.prepare(READS)
    assert space.als() == 0
    manifest = json.loads((space.interim / "als" / "B" / "manifest.json").read_text())
    assert set(manifest) >= {"split_manifest_sha256", "git_commit", "seed", "settings"}
    # Scoring fails after training, because popularity scored other readers.
    path = (space.interim / "results" / "popularity" / "B-full.parquet").as_posix()
    with duckdb.connect() as db:
        db.execute(f"create table kept as from '{path}' where reader > 1")
        db.execute(f"copy kept to '{path}'")
    space.config.write_text(CONFIG.replace("seed = 42", "seed = 43"))
    before = space.files()
    assert space.als() == 1
    assert "same readers" in capsys.readouterr().out
    assert space.files() == before


def test_ac11_differences_by_hand(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two readers. One model finds both books first, the other finds one, second."""
    rows = [(f"fan-{n}", w, 3, "2014-01-01") for n in range(50) for w in range(1, 11)]
    for user in ("ann", "bob"):
        rows += [(user, work, 5, "2015-01-01") for work in range(1, 6)]
        rows.append((user, 8, 5, "2016-02-02"))
    space.prepare(rows)

    def model(lists: str) -> evaluation.Recommend:
        def recommend(db: duckdb.DuckDBPyConnection, *_: Any) -> None:
            db.execute(f"""
                create or replace table lists as
                select * from (values {lists}) as l (reader, work_id, rank)
            """)

        return recommend

    def score(name: str, lists: str, against: str | None = None) -> int:
        report = space.root / f"{name}.json"
        return evaluation.score_model(
            name, {}, model(lists), ("B",), space.interim, report, against
        )

    assert score("weak", "(1, 7, 1), (1, 8, 2)") == 0
    assert Results.load(space.root / "weak.json").compared_with is None
    assert score("strong", "(1, 8, 1), (2, 8, 1)", "weak") == 0
    compared = Results.load(space.root / "strong.json").compared_with
    assert compared is not None and compared.model == "weak"
    [window] = compared.windows
    assert {row.slice for row in window.slices} == {"all", "short_history", "demo"}
    for row in window.slices:
        # Reader 1 goes from 1/2 to 1 in MRR, and reader 2 from 0 to 1.
        assert row.recall_at_10.value == row.recall_at_200.value == 0.5
        assert row.mrr.value == 0.75
        assert row.ndcg_at_10.value == pytest.approx(
            (1 - 1 / np.log2(3) + 1) / 2, abs=1e-6
        )
        assert (row.mrr.low, row.mrr.high) == (0.5, 1)
    [group] = window.popularity_groups
    assert (group.group, group.recall_at_200.value) == ("50–199", 0.5)
    # A worse model gives a difference below zero.
    assert score("weaker", "(1, 7, 1)", "strong") == 0
    compared = Results.load(space.root / "weaker.json").compared_with
    assert compared is not None
    assert compared.windows[0].slices[0].mrr.value == -1

    assert score("lost", "(1, 7, 1)", "nothing") == 1
    assert "nothing" in capsys.readouterr().out


def test_ac13_telemetry_is_off() -> None:
    """In a new process, because MLflow also switches it off inside pytest and CI."""
    code = """
import os
for name in ("DO_NOT_TRACK", "MLFLOW_DISABLE_TELEMETRY"):
    os.environ.pop(name, None)
import grbookrec.tracking
from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY
assert MLFLOW_DISABLE_TELEMETRY.get()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ
    )
    assert result.returncode == 0, result.stderr
