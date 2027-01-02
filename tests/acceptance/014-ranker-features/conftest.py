"""The planted graph with series, trained retrievers, candidates, and their features."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from shutil import copy, copytree
from typing import Any

import duckdb
import embed
import evaluation
import planted
import pytest
import ranker_data
import ranker_features as pipeline
import retrieval
import split
import two_tower
from synthetic import planted_reads

from grbookrec.data.raw import FILES
from grbookrec.features import ranking

TWO_TOWER = f"{planted.CONFIG}[points]\ngrid = [1, 2]\nchosen = 2\n"
RANKER = """
seed = 42
[data]
training_readers = 400
tuning_readers = 400
short_share = 0.4
"""
DEPTH = 20
# Too obscure for the catalog, so that some histories have a book that can't count.
OBSCURE = 901


def reads() -> list[planted.Read]:
    """The planted graph, with a second book in 2016, and an obscure one before."""
    rows = [*planted_reads()]
    known = {(user, work) for user, work, _, _ in rows}
    for number, user in enumerate(sorted({user for user, _, _, _ in rows})):
        group = int(user.split("-")[1])
        own = [group * 100 + (number + step) % 30 for step in range(30)]
        unread = [work for work in own if (user, work) not in known]
        rows += [(user, work, work % 6, "2016-06-01") for work in unread[:2]]
        if number % 20 == 0:
            rows.append((user, OBSCURE, 5, "2015-02-02"))
    return rows


def write_series(db: duckdb.DuckDBPyConnection, interim: Path) -> None:
    """Put three books in each series. As in the real files, each has its own ID.

    Every fourth book is in none. The sagas of group 1 and 2 have the same names, and
    only their notes tell them apart.
    """
    works = (interim / "clean" / "works.parquet").as_posix()
    db.execute(f"""
        create or replace table plain as from '{works}';
        create or replace table sagas as
        select work_id, work_id % 100 // 3 as saga, work_id % 3 + 1 as number,
            work_id // 100 as band
        from plain where work_id % 4 <> 3;
        copy (
            select plain.* replace (
                    case when saga is null then title
                        else title || ' (Saga ' || saga || ', #' || number || ')' end
                    as title
                ),
                case when saga is null then [] else [5000 + work_id] end as series
            from plain left join sagas using (work_id) order by work_id
        ) to '{works}';
        copy (
            select 5000 + work_id as series_id, 'Saga ' || saga as title,
                null::varchar as description, 'Band ' || band as note,
                true as numbered, 3 as series_works_count, 3 as primary_work_count
            from sagas order by series_id
        ) to '{(interim / "ingest" / "series.parquet").as_posix()}';
    """)


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.interim = root / "interim"
        self.folder = self.interim / "ranker-features"
        self.report = root / "ranker-features.json"
        self.models = self.interim / "two-tower" / "multi-interest"

    def build(self) -> None:
        """As `planted.build`, with series and the folder they come from."""
        clean, ingest = self.interim / "clean", self.interim / "ingest"
        clean.mkdir(parents=True)
        ingest.mkdir()
        raw = [{"file": file.name, "sha256": file.sha256} for file in FILES]
        (ingest / "manifest.json").write_text(json.dumps({"raw_files": raw}))
        self.write_reads(reads())
        with duckdb.connect() as db:
            source = f"'{clean.as_posix()}/reads/*/*.parquet'"
            planted.write_works(db, clean / "works.parquet", source)
            write_series(db, self.interim)
        manifest = {"tables": [{"table": "reads", "rows": len(reads())}]}
        (clean / "manifest.json").write_text(json.dumps(manifest))
        assert self.split() == 0
        names, report = ("validation", "B"), self.root / "evaluation.json"
        assert evaluation.main(names, self.interim, report) == 0
        assert embed.main(self.interim, lambda: planted.encode) == 0

    def write_reads(self, rows: list[planted.Read]) -> None:
        source = self.root / "reads.json"
        columns = ("user_id", "work_id", "rating", "event_date")
        lines = [json.dumps(dict(zip(columns, row, strict=True))) for row in rows]
        source.write_text("\n".join(lines))
        duckdb.execute(f"""
            copy (
                select user_id, work_id::int as work_id, rating::tinyint as rating,
                    event_date::date as event_date, false as bulk_import,
                    year(event_date::date) as year
                from '{source.as_posix()}'
            ) to '{(self.interim / "clean" / "reads").as_posix()}'
            (format parquet, partition_by (year), overwrite true)
        """)

    def split(self) -> int:
        folder = self.interim / "split"
        return split.main(self.interim / "clean", folder, self.root / "split.json")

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

    def find_candidates(self) -> None:
        config = self.root / "ranker.toml"
        config.write_text(RANKER)
        report = self.root / "ranker-data.json"
        assert ranker_data.main(self.interim, config, report) == 0

    def run(self) -> int:
        return pipeline.main(self.interim, self.report)

    def rows(self, query: str) -> list[Any]:
        """Ask about the tables. Names in braces become the files."""
        folders = {"features": self.folder, "lists": self.interim / "ranking"}
        named = {
            f"{kind}_{version.replace('-', '_')}_{part}": (
                f"'{(folder / version / part).as_posix()}.parquet'"
            )
            for kind, folder in folders.items()
            for version in pipeline.VERSIONS
            for part in ("training", "tuning")
        }
        named["works"] = f"'{(self.interim / 'split/B/works.parquet').as_posix()}'"
        named["demo"] = f"'{(self.interim / 'evaluation/B/demo.parquet').as_posix()}'"
        named["people"] = (
            f"'{(self.interim / 'evaluation/B/readers.parquet').as_posix()}'"
        )
        named["reads"] = f"'{(self.interim / 'clean/reads').as_posix()}/*/*.parquet'"
        named["books"] = f"'{(self.interim / 'clean/works.parquet').as_posix()}'"
        return duckdb.execute(query.format(**named)).fetchall()

    def kept(self) -> dict[str, bytes]:
        """Everything that a failed step must not change."""
        paths = [*self.interim.rglob("*"), self.report]
        return {str(path): path.read_bytes() for path in paths if path.is_file()}


@pytest.fixture(scope="session", autouse=True)
def short_lists() -> Iterator[None]:
    """Shorter than the small catalog, so that some readers have no hit."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranker_data, "DEPTH", DEPTH)
        patch.setattr(retrieval, "DEPTH", DEPTH)
        yield


@pytest.fixture(scope="session")
def made(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Everything up to the features. Don't change it."""
    space = Workspace(tmp_path_factory.mktemp("features"))
    space.build()
    space.train()
    space.find_candidates()
    assert space.run() == 0
    return space


@pytest.fixture
def copied(made: Workspace, tmp_path: Path) -> Workspace:
    """A copy of `made` that a test may change."""
    copytree(made.root, tmp_path / "copy")
    return Workspace(tmp_path / "copy")


@pytest.fixture
def same_tables() -> Callable[..., bool]:
    """Whether two workspaces hold the same features, apart from some columns."""

    def compare(
        one: Workspace,
        other: Workspace,
        version: str,
        where: str = "true",
        without: tuple[str, ...] = (),
    ) -> bool:
        names = [n for n in pipeline.names(version) if n not in without]
        columns = ", ".join(["reader", "profile", "work_id", *names])
        return all(
            # As text, because a missing value isn't equal to itself.
            str(one.rows(query)) == str(other.rows(query))
            for part in ("training", "tuning")
            for query in [
                f"select {columns} from "
                f"{{features_{version.replace('-', '_')}_{part}}} where {where} "
                "order by reader, profile, rank"
            ]
        )

    return compare


@pytest.fixture(scope="session")
def load_facts() -> Callable[..., ranking.BookFacts]:
    """What is known about the books of a workspace."""

    def load(space: Workspace, version: str = "with-tags") -> ranking.BookFacts:
        with duckdb.connect() as db:
            return pipeline.load_facts(db, version, space.interim)

    return load


@pytest.fixture(scope="session")
def facts(made: Workspace, load_facts: Any) -> ranking.BookFacts:
    return load_facts(made)
