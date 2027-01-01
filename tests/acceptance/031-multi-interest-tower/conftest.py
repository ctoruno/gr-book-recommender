"""The planted graph with the simple models and the ones with several points, scored."""

from pathlib import Path
from shutil import copy, copytree

import duckdb
import evaluation
import planted
import pytest
import retrieval
import two_tower
from synthetic import planted_reads

from grbookrec.training import Job

BASELINES = ("popularity", "als", "content")
CONFIG = f"{planted.CONFIG}[points]\ngrid = [1, 2]\nchosen = 2\n"
WINDOWS = ("validation", "B")


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.folder = self.interim / "two-tower"
        self.volume = root / "volume"
        self.config = root / "two_tower.toml"
        self.database = root / "mlflow.db"
        self.reports = root / "site"

    def plan(self, name: str) -> Job:
        """What `modal run` does before it starts a container."""
        job = two_tower.plan_job(name, self.interim, self.config, {"cpu": 1.8})
        for window, checksum in job.inputs.items():
            folder = self.volume / "inputs" / checksum
            folder.mkdir(parents=True, exist_ok=True)
            copy(self.folder / "inputs" / window / "inputs.npz", folder / "000")
        two_tower.save_job(job, self.interim)
        return job

    def train(self, name: str) -> Job:
        job = self.plan(name)
        for number in range(len(job.plans)):
            two_tower.train_plan(job, number, self.volume)
        return job

    def fetch(self, name: str) -> int:
        def download(remote: str, local: Path) -> None:
            copy(self.volume / remote, local)

        return two_tower.fetch(
            name, self.interim, self.reports, self.database, download
        )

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
            scored = evaluation.score_model(
                name, {}, recommend, WINDOWS, self.interim, report
            )
            assert scored == 0

    def score(self, *names: str) -> int:
        return retrieval.score_points(names or WINDOWS, self.interim, self.reports)

    def kept(self) -> dict[str, bytes]:
        """Everything on the laptop that a failed step must not change."""
        paths = [*self.interim.rglob("*"), *self.reports.rglob("*")]
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(paths)
            if path.is_file()
        }


@pytest.fixture(scope="session")
def simple(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Only what 007 to 012 made. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("simple"))
    planted.build(space.root, planted_reads())
    space.config.write_text(CONFIG)
    assert two_tower.prepare_inputs(space.interim) == 0
    space.train("full")
    assert space.fetch("full") == 0
    space.score_baselines()
    results = space.reports / "results"
    assert retrieval.main(WINDOWS, space.interim, results) == 0
    return space


@pytest.fixture(scope="session")
def scored(simple: Workspace, tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Both new jobs trained, fetched and scored as well. Don't change it."""
    root = tmp_path_factory.mktemp("scored") / "copy"
    copytree(simple.root, root)
    space = Workspace(root)
    for name in ("points-tune", "points-full"):
        space.train(name)
        assert space.fetch(name) == 0
    assert space.score() == 0
    return space


@pytest.fixture
def copied(scored: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `scored` that a test may change."""
    copytree(scored.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")
