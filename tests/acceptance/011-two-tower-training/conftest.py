"""The planted graph, prepared for training, with a folder in place of the Volume."""

from pathlib import Path
from shutil import copy, copytree

import planted
import pytest
import two_tower as pipeline
from synthetic import planted_reads

from grbookrec.training import Job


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
        job = pipeline.plan_job(name, self.interim, self.config, {"cpu": 1.8})
        for window, checksum in job.inputs.items():
            folder = self.volume / "inputs" / checksum
            folder.mkdir(parents=True, exist_ok=True)
            source = self.folder / "inputs" / window / "inputs.npz"
            for name, content in pipeline.parts_of(source, size=20_000):
                (folder / name).write_bytes(content)
        pipeline.save_job(job, self.interim)
        return job

    def train(self, name: str) -> Job:
        job = self.plan(name)
        for number in range(len(job.plans)):
            pipeline.train_plan(job, number, self.volume)
        return job

    def fetch(self, name: str) -> int:
        def download(remote: str, local: Path) -> None:
            copy(self.volume / remote, local)

        return pipeline.fetch(name, self.interim, self.reports, self.database, download)

    def kept(self) -> dict[str, bytes]:
        """Everything on the laptop that a failed step must not change."""
        paths = [*self.interim.rglob("*"), *self.reports.rglob("*")]
        return {
            str(path.relative_to(self.root)): path.read_bytes()
            for path in sorted(paths)
            if path.is_file()
        }


@pytest.fixture(scope="session")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Prepared, but not trained. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("prepared"))
    planted.build(space.root, planted_reads())
    space.config.write_text(planted.CONFIG)
    assert pipeline.prepare_inputs(space.interim) == 0
    return space


@pytest.fixture(scope="session")
def trained(prepared: Workspace, tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """All three jobs trained and fetched. Don't change it."""
    root = tmp_path_factory.mktemp("trained") / "copy"
    copytree(prepared.root, root)
    space = Workspace(root)
    for name in ("short", "tune", "full"):
        space.train(name)
        assert space.fetch(name) == 0
    return space


@pytest.fixture
def copied(prepared: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `prepared` that a test may change."""
    copytree(prepared.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


@pytest.fixture
def finished(trained: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `trained` that a test may change."""
    copytree(trained.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")
