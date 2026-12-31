"""The planted graph with finished models, and simple stand-ins for the baselines."""

from pathlib import Path
from shutil import copy, copytree

import duckdb
import evaluation
import planted
import pytest
import retrieval as pipeline
import two_tower
from synthetic import planted_reads

BASELINES = ("popularity", "als", "content")
# Someone who only read books that are too obscure for the catalog, until 2016.
NOBODY = [("nobody", work, 5, "2015-02-02") for work in (901, 902, 903)]
READS = [*planted_reads(), *NOBODY, ("nobody", 100, 5, "2016-02-02")]


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.models = self.interim / "two-tower" / "models"
        self.reports = root / "site"

    def train(self) -> None:
        """The job `full`, with a folder in place of the Volume."""
        config, volume = self.root / "two_tower.toml", self.root / "volume"
        config.write_text(planted.CONFIG)
        assert two_tower.prepare_inputs(self.interim) == 0
        job = two_tower.plan_job("full", self.interim, config, {"cpu": 1.8})
        for window, checksum in job.inputs.items():
            folder = volume / "inputs" / checksum
            folder.mkdir(parents=True)
            source = self.interim / "two-tower" / "inputs" / window / "inputs.npz"
            copy(source, folder / "000")
        two_tower.save_job(job, self.interim)
        for number in range(len(job.plans)):
            two_tower.train_plan(job, number, volume)

        def download(remote: str, local: Path) -> None:
            copy(volume / remote, local)

        database = self.root / "mlflow.db"
        fetched = two_tower.fetch(
            "full", self.interim, self.root / "training", database, download
        )
        assert fetched == 0

    def score_baselines(self) -> None:
        """Everyone gets the same books. Each baseline starts at another one."""
        for number, name in enumerate(BASELINES):

            def recommend(
                db: duckdb.DuckDBPyConnection,
                window: str,
                profile: str,
                interim: Path,
                shift: int = 40 * number,
            ) -> None:
                who = "readers" if profile == "full" else "readers where has_demo"
                db.execute(f"""
                    create or replace table lists as
                    select reader, work_id, row_number() over (
                        partition by reader order by (work_id + {shift}) % 130, work_id
                    )::int as rank
                    from (select reader from {who}) cross join catalog
                    anti join profile_{profile} using (reader, work_id)
                    qualify rank <= 30
                """)

            report = self.root / f"{name}.json"
            names = ("validation", "B")
            scored = evaluation.score_model(
                name, {}, recommend, names, self.interim, report
            )
            assert scored == 0

    def run(self, *names: str) -> int:
        return pipeline.main(names or ("validation", "B"), self.interim, self.reports)

    def lists(self, version: str, profile: str) -> dict[str, list[int]]:
        """What each reader is shown before window B."""
        with duckdb.connect() as db:
            evaluation.open_window(db, "B", self.interim)
            pipeline.recommend(db, "B", profile, self.interim, version)
            rows = db.execute("""
                select user_id, list(work_id order by rank)
                from lists join readers using (reader) group by 1
            """).fetchall()
        return dict(rows)

    def kept(self) -> dict[str, bytes]:
        """Everything that a failed step must not change."""
        paths = [*self.interim.rglob("*"), *self.reports.rglob("*")]
        return {str(path): path.read_bytes() for path in paths if path.is_file()}


@pytest.fixture(scope="session")
def scored(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Both versions of the model, trained and scored. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("retrieval"))
    planted.build(space.root, READS)
    space.train()
    space.score_baselines()
    assert space.run() == 0
    return space


@pytest.fixture
def copied(scored: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `scored` that a test may change."""
    copytree(scored.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


@pytest.fixture
def changed_future(scored: Workspace, tmp_path: Path) -> Workspace:
    """The same models and readers, after another 2016."""
    space = Workspace(tmp_path / "changed")
    space.root.mkdir()
    reads = [
        (user, work, 1, "2016-11-30") if day > "2016" else (user, work, rating, day)
        for user, work, rating, day in READS
    ]
    reads += [(f"new-{n}", w, 5, "2016-01-01") for n in range(60) for w in (100, 999)]
    planted.build(space.root, reads)
    copytree(scored.models, space.models)
    return space
