"""Make the examples that rankers learn from and are compared on.

Draws readers of window B, asks the chosen retriever for 200 candidates each, and grades
them by what the reader went on to read. Writes to data/interim/ranking/.
Run with `uv run python pipelines/ranker_data.py`, after
`pipelines/two_tower.py --fetch points-full`.
"""

import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any, Literal, Self

# As in content.py: this only works before NumPy is imported.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import duckdb
from clean import write_table
from evaluation import connect, open_window, swapped
from ingest import git, write_json
from pydantic import BaseModel, ConfigDict, Field, model_validator
from retrieval import check_model, model_folder
from two_tower import load_model, load_profile

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.eval.metrics import DEPTH
from grbookrec.eval.results import Count, Record
from grbookrec.models.search import Search, scores
from grbookrec.training import SavedManifest

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "ranker.toml"
REPORT = ROOT / "site" / "src" / "data" / "ranker-data.json"

# Rankers learn from window B, and are chosen on it. There is no option for another.
WINDOW = "B"
# The folder of each version, and the retriever that finds its candidates.
VERSIONS = {
    "with-tags": "multi-interest",
    "without-tags": "multi-interest-without-tags",
}


class Data(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    training_readers: int = Field(gt=0)
    tuning_readers: int = Field(gt=0)
    short_share: float = Field(ge=0, le=1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0)
    data: Data


class Lists(Record):
    """The candidates of one kind of reader.

    The second group of counts is about every list the retriever made. The third is
    about what was kept: in `training`, readers with a hit, and books they hadn't read.
    """

    version: Literal["with-tags", "without-tags"]
    part: Literal["training", "tuning"]
    profile: Literal["full", "demo"]
    readers_drawn: Count

    listed: Count
    already_read: Count
    listed_top_10: Count
    already_read_top_10: Count
    hits_top_10: Count

    readers_kept: Count
    candidates: Count
    grade_0: Count
    grade_1: Count
    grade_2: Count
    grade_3: Count

    @model_validator(mode="after")
    def adds_up(self) -> Self:
        grades = self.grade_0 + self.grade_1 + self.grade_2 + self.grade_3
        if grades != self.candidates:
            raise ValueError("The grades don't add up to the candidates")
        if self.readers_kept > self.readers_drawn or self.candidates > self.listed:
            raise ValueError("More was kept than there was")
        return self


class RankerData(Record):
    """What rankers learn from."""

    window: Literal["B"]
    seed: int
    settings: Data
    git_commit: str
    uncommitted_changes: bool
    lists: list[Lists]


def load_config(path: Path) -> Config:
    try:
        return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error


def draw(db: duckdb.DuckDBPyConnection, config: Config) -> None:
    """Create `drawn`, with a row for each reader and history the retriever will see."""
    data = config.data
    wanted = data.training_readers + data.tuning_readers
    short = round(data.short_share * data.training_readers)
    [(scored,)] = db.sql("select count(*) from readers").fetchall()
    if scored < wanted:
        raise ValueError(f"{wanted:,} readers are needed, and only {scored:,} scored")
    # As in evaluation.py, each place depends only on the seed and the user.
    db.execute(f"""
        create or replace temp table placed as
        select reader, has_demo,
            row_number() over (order by
                md5_number_lower('ranker:{config.seed}:' || user_id), user_id
            ) <= {data.tuning_readers} as tuning,
            md5_number_lower('short:{config.seed}:' || user_id) as turn
        from readers
        qualify row_number() over (order by
            md5_number_lower('ranker:{config.seed}:' || user_id), user_id
        ) <= {wanted};
        create or replace table drawn as
        select reader, 'training' as part,
            case when has_demo and row_number() over (
                order by has_demo desc, turn, reader
            ) <= {short} then 'demo' else 'full' end as profile
        from placed where not tuning
        union all
        select reader, 'tuning', unnest(
            case when has_demo then ['full', 'demo'] else ['full'] end
        ) from placed where tuning;
    """)
    [(found,)] = db.sql("""
        select count(*) from drawn where part = 'training' and profile = 'demo'
    """).fetchall()
    if found < short:
        raise ValueError(
            f"{short:,} short histories are needed, and only {found:,} of the drawn "
            "readers have enough favorites"
        )


def find(
    db: duckdb.DuckDBPyConnection, part: str, profile: str, interim: Path, version: str
) -> None:
    """Create `found`: the retriever's list for each reader, with its scores.

    As in retrieval.py, a reader without a catalog book in their profile gets none.
    """
    # `load_profile` loads the readers in this table.
    db.execute(f"""
        create or replace table readers as
        select scored.* from scored semi join (
            from drawn where part = '{part}' and profile = '{profile}'
        ) using (reader)
    """)
    folder = model_folder(interim, WINDOW, VERSIONS[version])
    works, model = load_model(db, WINDOW, interim, folder)
    profiles = load_profile(db, profile, works)
    points = model.reader_vectors(profiles.history, profiles.weights)
    books = model.book_vectors()
    rows, columns, ranks = Search(books).find(points, profiles.read, DEPTH)
    lists = {
        "reader": profiles.readers[rows],
        "work_id": works[columns],
        "rank": ranks,
        "score": scores(points, books, rows, columns),
    }
    db.register("lists", lists)
    db.execute("create or replace table found as from lists")
    db.unregister("lists")


def grade(db: duckdb.DuckDBPyConnection, profile: str) -> None:
    """Create `graded`: `found`, with what each reader did with each book.

    `already_read` marks books read before the window that the retriever wasn't told
    about. Only readers with a short history can have them.
    """
    db.execute(f"""
        create or replace table graded as
        select reader, '{profile}' as profile, work_id, rank, score,
            coalesce(grade, 0)::tinyint as grade,
            earlier.work_id is not null as already_read
        from found left join targets using (reader, work_id)
        left join profile_full as earlier using (reader, work_id)
    """)


def keep(db: duckdb.DuckDBPyConnection, part: str) -> None:
    """Create `kept`: what rankers get to see of `graded`."""
    kept = "from graded"
    if part == "training":
        # With nothing but zeros there is no order to learn. And a book the reader knew
        # already is neither a hit nor a miss.
        kept = """from graded where not already_read
            and reader in (select reader from graded where grade > 0)"""
    db.execute(f"create or replace table kept as {kept}")


def describe(
    db: duckdb.DuckDBPyConnection, part: str, profile: str, version: str
) -> Lists:
    listed = db.sql("""
        select count(*) as listed, count(*) filter (already_read) as already_read,
            count(*) filter (rank <= 10) as listed_top_10,
            count(*) filter (rank <= 10 and already_read) as already_read_top_10,
            count(*) filter (rank <= 10 and grade > 0) as hits_top_10
        from graded
    """)
    kept = db.sql("""
        select count(distinct reader) as readers_kept, count(*) as candidates,
            count(*) filter (grade = 0) as grade_0,
            count(*) filter (grade = 1) as grade_1,
            count(*) filter (grade = 2) as grade_2,
            count(*) filter (grade = 3) as grade_3
        from kept
    """)
    [(drawn,)] = db.sql("select count(*) from readers").fetchall()
    counts = {
        name: value
        for table in (listed, kept)
        for name, value in zip(table.columns, table.fetchall()[0], strict=True)
    }
    return Lists.model_validate(
        {
            "version": version,
            "part": part,
            "profile": profile,
            "readers_drawn": drawn,
            **counts,
        }
    )


def build(
    config: Config, interim: Path, folder: Path, models: dict[str, SavedManifest]
) -> RankerData:
    """Write every table and the manifest to `folder`. Return the report."""
    described: list[Lists] = []
    tables: list[dict[str, Any]] = []
    with connect(folder) as db:
        open_window(db, WINDOW, interim)
        draw(db, config)
        tables.append(
            write_table(db, folder, "readers", "from drawn order by reader, profile")
        )
        db.execute("""
            create table scored as from readers semi join drawn using (reader);
            create or replace table profile_full as
            from profile_full semi join drawn using (reader)
        """)
        for version in VERSIONS:
            (folder / version).mkdir()
            for part in ("training", "tuning"):
                db.execute("drop table if exists examples")
                profiles = db.sql(f"""
                    select distinct profile from drawn where part = '{part}'
                    order by profile desc
                """).fetchall()
                for (profile,) in profiles:
                    find(db, part, profile, interim, version)
                    grade(db, profile)
                    keep(db, part)
                    described.append(describe(db, part, profile, version))
                    db.execute("""
                        create table if not exists examples as from kept limit 0;
                        insert into examples from kept;
                    """)
                select = "from examples order by reader, profile, rank"
                written = write_table(db, folder / version, part, select)
                tables.append({"version": version, **written})
    shutil.rmtree(folder / "spill", ignore_errors=True)
    commit = {
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
    }
    settings = config.data.model_dump()
    manifest = {
        "split_manifest_sha256": sha256(interim / "split" / "manifest.json"),
        "evaluation_manifest_sha256": sha256(interim / "evaluation" / "manifest.json"),
        "models": {name: made.files["model.pt"] for name, made in models.items()},
        **commit,
        "duckdb_version": duckdb.__version__,
        "seed": config.seed,
        "settings": {"window": WINDOW, "list_length": DEPTH, **settings},
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return RankerData.model_validate(
        {
            "window": WINDOW,
            "seed": config.seed,
            "settings": settings,
            **commit,
            "lists": described,
        }
    )


def main(
    interim: Path | None = None, path: Path = CONFIG, report: Path = REPORT
) -> int:
    """Build the tables beside the old ones, then swap them in. Return the exit code."""
    interim = interim or Settings().data_dir / "interim"
    folder = interim / "ranking"
    new = folder.with_name("ranking.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        config = load_config(path)
        # Both of them first, because making the lists takes a while.
        models = {
            version: check_model(interim, WINDOW, retriever)
            for version, retriever in VERSIONS.items()
        }
        new.mkdir(parents=True)
        content = build(config, interim, new, models)
        with swapped(folder, new):
            content.save(report)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier files, if any, were not changed.")
        return 1
    print(f"Wrote {folder} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
