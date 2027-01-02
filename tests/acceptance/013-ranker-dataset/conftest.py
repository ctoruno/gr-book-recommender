"""The planted graph with trained retrievers, and the ranker's examples made from it."""

from collections.abc import Iterator
from pathlib import Path
from shutil import copy, copytree
from typing import Any

import duckdb
import planted
import pytest
import ranker_data as pipeline
import retrieval
import two_tower
from synthetic import planted_reads

TWO_TOWER = f"{planted.CONFIG}[points]\ngrid = [1, 2]\nchosen = 2\n"
# All 801 scored readers are drawn.
CONFIG = """
seed = {seed}
[data]
training_readers = 401
tuning_readers = 400
short_share = {share}
"""
DEPTH = 20
# Someone who only read books that are too obscure for the catalog, until 2016.
NOBODY = [("nobody", work, 5, "2015-02-02") for work in (901, 902, 903)]


def reads(ratings: tuple[int, ...] = (5, 4, 2, 0)) -> list[planted.Read]:
    """The planted graph, with a second book in 2016, and ratings that take turns."""
    rows = [*planted_reads(), *NOBODY, ("nobody", 100, 5, "2016-02-02")]
    known = {(user, work) for user, work, _, _ in rows}
    for user in sorted({user for user, _, _, _ in rows} - {"nobody"}):
        group = int(user.split("-")[1])
        number = int(user.split("-")[2])
        own = [group * 100 + (number + step) % 30 for step in range(30)]
        unread = [work for work in own if (user, work) not in known]
        rows += [(user, work, 5, "2016-06-01") for work in unread[:2]]
    return [
        (user, work, ratings[(work + len(user)) % len(ratings)], day)
        if day > "2016"
        else (user, work, rating, day)
        for user, work, rating, day in rows
    ]


# The books that were added in bulk in 2016: every seventh of the second books.
IMPORTED = {
    (user, work)
    for user, work, _, day in reads()
    if day == "2016-06-01" and work % 7 == 0
}


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.folder = self.interim / "ranking"
        self.models = self.interim / "two-tower" / "multi-interest"
        self.config = root / "ranker.toml"
        self.report = root / "ranker-data.json"

    def configure(self, seed: int = 42, share: float = 0.4) -> None:
        self.config.write_text(CONFIG.format(seed=seed, share=share))

    def train(self) -> None:
        """The job `points-full`, with a folder in place of the Volume."""
        config, volume = self.root / "two_tower.toml", self.root / "volume"
        config.write_text(TWO_TOWER)
        assert two_tower.prepare_inputs(self.interim) == 0
        job = two_tower.plan_job("points-full", self.interim, config, {"cpu": 1.8})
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
            "points-full", self.interim, self.root / "training", database, download
        )
        assert fetched == 0

    def run(self) -> int:
        return pipeline.main(self.interim, self.config, self.report)

    def rows(self, query: str) -> list[Any]:
        """Ask about the tables. Names in braces become the files."""
        evaluation = self.interim / "evaluation" / "B"
        files = {
            "drawn": self.folder / "readers.parquet",
            "people": evaluation / "readers.parquet",
            "targets": evaluation / "targets.parquet",
            "demo": evaluation / "demo.parquet",
            "reads": self.interim / "clean" / "reads" / "*" / "*.parquet",
            "works": self.interim / "split" / "B" / "works.parquet",
        }
        for version in pipeline.VERSIONS:
            for part in ("training", "tuning"):
                name = f"{part}_{version.replace('-', '_')}"
                files[name] = self.folder / version / f"{part}.parquet"
        named = {name: f"'{path.as_posix()}'" for name, path in files.items()}
        return duckdb.execute(query.format(**named)).fetchall()

    def kept(self) -> dict[str, bytes]:
        """Everything that a failed step must not change."""
        paths = [*self.interim.rglob("*"), self.report]
        return {str(path): path.read_bytes() for path in paths if path.is_file()}


@pytest.fixture(scope="session", autouse=True)
def short_lists() -> Iterator[None]:
    """Shorter than the small catalog, so that some readers have no hit."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "DEPTH", DEPTH)
        patch.setattr(retrieval, "DEPTH", DEPTH)
        yield


@pytest.fixture(scope="session")
def made(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Everything up to the examples. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("ranker"))
    planted.build(space.root, reads(), IMPORTED)
    space.train()
    space.configure()
    assert space.run() == 0
    return space


@pytest.fixture
def copied(made: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `made` that a test may change."""
    copytree(made.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


@pytest.fixture
def other_ratings(made: Workspace, tmp_path: Path) -> Workspace:
    """The same models and readers, who gave other ratings in 2016."""
    space = Workspace(tmp_path / "other")
    space.root.mkdir()
    planted.build(space.root, reads((0, 5, 4, 2)), IMPORTED)
    copytree(made.models, space.models)
    split = pipeline.sha256(space.interim / "split" / "manifest.json")
    for path in space.models.rglob("manifest.json"):
        manifest = pipeline.SavedManifest.load(path)
        manifest.model_copy(update={"split_manifest_sha256": split}).save(path)
    space.configure()
    return space
