"""AC5 and AC13-AC17: the pipeline, on a planted synthetic graph."""

import hashlib
import json
import tomllib
from collections.abc import Iterable
from pathlib import Path
from shutil import copytree, rmtree
from typing import Any

import duckdb
import embed
import evaluation
import numpy as np
import pytest
import split
import two_tower as pipeline
from mlflow.entities import Run
from mlflow.tracking import MlflowClient
from synthetic import planted_reads

from grbookrec.data import windows
from grbookrec.data.examples import Examples, Reads
from grbookrec.features.books import BookInputs

Read = tuple[str, int, int, str]
READS = planted_reads()
CONFIG = """
seed = 42
[model]
tags_and_genres = true
id_dropout = 0.2
dropout = 0.1
temperature = 0.05
[training]
target_months = 6
short_share = 0.4
batch_size = 128
learning_rate = 0.001
epochs = 1
"""


def encode(texts: list[str]) -> np.ndarray:
    """Made-up vectors that say nothing about the group."""
    rows = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        row = np.random.default_rng(seed).normal(size=12)
        rows.append(row / np.linalg.norm(row))
    return np.array(rows, dtype=np.float32)


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.report = root / "two-tower-sample.json"
        self.config = root / "two_tower.toml"
        self.database = root / "mlflow.db"
        self.config.write_text(CONFIG)

    def prepare(self, reads: Iterable[Read], imported: str = "") -> None:
        """Everything that comes before the two-tower, for `validation` only.

        `imported` is the reader whose reads are flagged as bulk imports.
        """
        clean = self.interim / "clean"
        clean.mkdir(parents=True)
        columns = ("user_id", "work_id", "rating", "event_date")
        source = self.root / "reads.json"
        lines = [json.dumps(dict(zip(columns, row, strict=True))) for row in reads]
        source.write_text("\n".join(lines))
        with duckdb.connect() as db:
            db.execute(f"""
                create table reads as
                select user_id, work_id::int as work_id, rating::tinyint as rating,
                    event_date::date as event_date,
                    user_id = '{imported}' as bulk_import,
                    year(event_date::date) as year
                from '{source.as_posix()}';
                copy reads to '{(clean / "reads").as_posix()}'
                (format parquet, partition_by (year), overwrite true);
                -- Every tenth book has no tags, genres, author, pages or year.
                copy (
                    select work_id, 'Book ' || work_id as title,
                        'A story.' as description, work_id % 10 = 0 as bare,
                        case when bare then [] else
                            [{{'author_id': work_id % 7, 'name': 'Someone'}}] end
                            as authors,
                        case when not bare then 100 + work_id end as num_pages,
                        case when not bare then 1700 + work_id end as publication_year,
                        case when bare then [] else
                            [{{'name': 'fiction', 'share': 0.75::double}},
                             {{'name': 'poetry', 'share': 0.25::double}}] end as genres,
                        case when bare then [] else
                            [{{'name': 'tag-' || work_id % 5, 'share': 1::double}}]
                            end as tags
                    from (from range(100, 1000) as t (work_id))
                    semi join reads using (work_id)
                ) to '{(clean / "works.parquet").as_posix()}';
            """)
        manifest = {"tables": [{"table": "reads", "rows": len(lines)}]}
        (clean / "manifest.json").write_text(json.dumps(manifest))
        assert split.main(clean, self.interim / "split", self.root / "split.json") == 0
        assert (
            evaluation.main(
                ("validation",), self.interim, self.root / "evaluation.json"
            )
            == 0
        )
        assert embed.main(self.interim, lambda: encode) == 0

    def sample(self, **options: Any) -> int:
        return pipeline.sample(
            self.interim, self.report, self.config, self.database, **options
        )

    def inputs(self) -> tuple[np.ndarray, BookInputs, Reads, Examples]:
        with duckdb.connect() as db:
            evaluation.open_window(db, "validation", self.interim)
            settings = pipeline.load_config(self.config).training
            return pipeline.prepare(db, "validation", self.interim, settings)

    def runs(self) -> list[Run]:
        client = MlflowClient(f"sqlite:///{self.database.as_posix()}")
        experiments = [found.experiment_id for found in client.search_experiments()]
        return list(client.search_runs(experiments))

    def files(self) -> dict[str, bytes]:
        paths = [*self.interim.rglob("*"), *self.root.glob("*.json")]
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(paths)
            if path.is_file()
        }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The planted graph after one run. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("two-tower"))
    space.prepare(READS)
    before = space.files()
    assert space.sample() == 0
    # The report is the only new file.
    after = space.files()
    assert set(after) - set(before) == {space.report.name}
    assert {name: after[name] for name in before} == before
    return space


@pytest.fixture
def copied(prepared: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `prepared` that a test may change."""
    copytree(prepared.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


def test_ac5_the_planted_groups_are_found(prepared: Workspace) -> None:
    config = pipeline.load_config(prepared.config)
    training = config.training.model_copy(update={"epochs": 15})
    config = config.model_copy(update={"training": training})
    with duckdb.connect() as db:
        evaluation.open_window(db, "validation", prepared.interim)
        works, inputs, _, examples = pipeline.prepare(
            db, "validation", prepared.interim, training
        )
        model, points = pipeline.train(inputs, examples, config)
        for _ in points:
            pass
        pipeline.make_lists(db, pipeline.load_profile(db, "full", works), works, model)
        rows = db.execute("""
            select user_id, list(work_id order by rank)
            from lists join readers using (reader) where rank <= 10 group by 1
        """).fetchall()
    assert len(rows) == 800
    own = [
        np.mean([work // 100 == int(user.split("-")[1]) for work in books])
        for user, books in rows
    ]
    assert np.mean(own) >= 0.8

    # Someone new, with five books and no dates.
    found = []
    rng = np.random.default_rng(0)
    for group in range(1, 5):
        members = np.flatnonzero(works // 100 == group)
        for _ in range(10):
            five = rng.choice(members, 5, replace=False)
            reader = model.reader_vectors(five[None], np.full((1, 5), 2, np.float32))
            scores = (reader @ model.book_vectors().T)[0]
            scores[five] = -np.inf
            found.append(np.mean(works[np.argsort(-scores)[:10]] // 100 == group))
    assert np.mean(found) >= 0.8


def test_book_inputs(prepared: Workspace) -> None:
    works, inputs, _, _ = prepared.inputs()
    bare = works % 10 == 0
    assert (inputs.tags[bare] == 0).all() and (inputs.genres[bare] == 0).all()
    assert (inputs.author[bare] == 0).all() and (inputs.author[~bare] > 0).all()
    assert inputs.tags[~bare].sum(axis=1) == pytest.approx(1)
    assert np.array_equal(inputs.genres[~bare][0], np.array([0.75, 0.25], np.float32))
    # Pages and year: a missing value is the average, which is 0.
    assert inputs.numbers[bare][:, 2:] == pytest.approx(0, abs=1e-6)
    assert inputs.numbers.mean(axis=0) == pytest.approx(0, abs=1e-5)
    known = inputs.numbers[~bare]
    assert known.std(axis=0) == pytest.approx(1, abs=0.1)
    # Works 101-199 came out before 1900, or so they say. Those from 316 on came out
    # after the cutoff.
    early = works[~bare] < 200
    assert len(set(known[early, 3])) == 1
    assert len(set(known[~early, 3])) > 30


def test_ac13_the_future_changes_nothing(tmp_path: Path) -> None:
    """The importer added 20 books on one day, and finished one after the cutoff."""
    shelf = [*range(100, 130)]
    importer = [("importer", work, 5, "2015-01-01") for work in shelf[:4]]
    importer += [("importer", work, 4, "2015-06-15") for work in shelf[4:23]]
    spaces = []
    for name, future, imported in (
        ("one", [("importer", shelf[23], 4, "2016-03-01")], "importer"),
        (
            "two",
            [(f"new-{n}", w, 1, "2015-11-01") for n in range(60) for w in shelf],
            "",
        ),
    ):
        (tmp_path / name).mkdir()
        space = Workspace(tmp_path / name)
        past = [row for row in READS if name == "one" or row[3] < "2015-11"]
        some = [("group-1-000", 129, 5, "2015-12-01")]
        space.prepare([*past, *importer, *future, *some], imported)
        spaces.append(space.inputs())
    (works, inputs, reads, examples), (works2, inputs2, reads2, examples2) = spaces
    assert np.array_equal(works, works2)
    for name in ("text", "tags", "genres", "numbers", "author"):
        assert np.array_equal(getattr(inputs, name), getattr(inputs2, name)), name
    for name in ("reader", "place", "rating", "day"):
        assert np.array_equal(getattr(reads, name), getattr(reads2, name)), name
    assert np.array_equal(examples.targets, examples2.targets)
    assert np.array_equal(examples.logq, examples2.logq)
    epochs = [e.epoch(np.random.default_rng(0)) for e in (examples, examples2)]
    batches = [
        e.batch(epoch, np.random.default_rng(0))
        for e, epoch in zip((examples, examples2), epochs, strict=True)
    ]
    for one, two in zip(*batches, strict=True):
        assert np.array_equal(one, two)
    # The 19 books are targets, although the stored flag calls them an import.
    importers = reads.reader[examples.targets] == reads.reader.max()
    assert importers.sum() == 19


def test_ac14_the_seed_decides(prepared: Workspace, copied: Workspace) -> None:
    first = json.loads(prepared.report.read_text())
    assert copied.sample() == 0
    assert json.loads(copied.report.read_text()) == first
    copied.config.write_text(CONFIG.replace("seed = 42", "seed = 43"))
    assert copied.sample() == 0
    assert json.loads(copied.report.read_text())["points"] != first["points"]


def test_ac15_window_c_is_refused(
    prepared: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    logged, before = windows.LOG.exists(), prepared.files()
    assert prepared.sample(window="C") == 1
    assert "Window C" in capsys.readouterr().out
    assert prepared.files() == before
    assert windows.LOG.exists() == logged


def test_ac15_only_validation_is_loaded(copied: Workspace) -> None:
    for window in ("B", "C"):
        rmtree(copied.interim / "split" / window)
    assert copied.sample() == 0
    assert pipeline.Sample.load(copied.report).window == "validation"


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("seed = 42", "seed = -1", "seed"),
        ("dropout = 0.1\n", "dropout = 0.1\nspeed = 3\n", "speed"),
        ("id_dropout = 0.2", "id_dropout = 1", "id_dropout"),
        ("temperature = 0.05", "temperature = 0", "temperature"),
        ("tags_and_genres = true\n", "", "tags_and_genres"),
        ("target_months = 6", "target_months = 0", "target_months"),
        ("short_share = 0.4", "short_share = 1.4", "short_share"),
        ("batch_size = 128", "batch_size = 1", "batch_size"),
        ("learning_rate = 0.001", "learning_rate = inf", "learning_rate"),
        ("epochs = 1", "epochs = 0", "epochs"),
        ("[model]", "[model", "two_tower.toml"),
    ],
)
def test_ac16_bad_settings_are_named(
    copied: Workspace,
    capsys: pytest.CaptureFixture[str],
    old: str,
    new: str,
    named: str,
) -> None:
    before, runs = copied.files(), len(copied.runs())
    assert old in CONFIG
    copied.config.write_text(CONFIG.replace(old, new, 1))
    assert copied.sample() == 1
    assert named in capsys.readouterr().out
    assert copied.files() == before
    assert len(copied.runs()) == runs


@pytest.mark.parametrize("problem", ["missing", "outdated"])
def test_ac16_embeddings_must_be_current(
    copied: Workspace, capsys: pytest.CaptureFixture[str], problem: str
) -> None:
    folder = copied.interim / "embeddings"
    if problem == "missing":
        rmtree(folder)
    else:
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest["clean_manifest_sha256"] = "0" * 64
        (folder / "manifest.json").write_text(json.dumps(manifest))
    before = copied.files()
    assert copied.sample() == 1
    assert "embed.py" in capsys.readouterr().out
    assert copied.files() == before


def test_ac16_nothing_changes_when_mlflow_fails(
    copied: Workspace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = copied.files()

    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("the disk is full")

    monkeypatch.setattr("mlflow.log_metrics", fail)
    assert copied.sample() == 1
    assert "the disk is full" in capsys.readouterr().out
    assert copied.files() == before


def test_ac16_sample_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        pipeline.main([])
    assert stopped.value.code not in (0, None)
    assert "--sample" in capsys.readouterr().err


def test_ac17_mlflow_holds_the_run(prepared: Workspace) -> None:
    [run] = prepared.runs()
    report = pipeline.Sample.load(prepared.report)
    config = tomllib.loads(CONFIG)
    expected = {**config["model"], **config["training"], "seed": 42}
    assert run.data.params == {name: str(value) for name, value in expected.items()}
    assert report.settings == {**config["model"], **config["training"]}
    assert run.data.tags["window"] == "validation"
    assert set(run.data.tags) >= {"git_commit", "uncommitted_changes"}
    assert len(run.data.tags["split_manifest_sha256"]) == 64

    client = MlflowClient(f"sqlite:///{prepared.database.as_posix()}")
    assert len(report.points) == 5
    assert report.points[-1].examples == report.examples
    for name, logged in {
        "loss": "loss",
        "recall_at_200_all": "all.recall_at_200",
        "recall_at_200_demo": "demo.recall_at_200",
    }.items():
        curve = client.get_metric_history(run.info.run_id, logged)
        assert [(m.step, m.value) for m in curve] == [
            (point.examples, getattr(point, name)) for point in report.points
        ]
        assert run.data.metrics[logged] == getattr(report.points[-1], name)
    assert client.list_artifacts(run.info.run_id) == []
