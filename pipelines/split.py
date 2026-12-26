"""Describe what was known before each time window, in data/interim/split/.

For each cutoff, counts the earlier reads of every work and user, and marks the 5-core
and the catalog. It never looks at window C.
Run with `uv run python pipelines/split.py`.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import duckdb
from clean import count, relation, write_table
from ingest import git, replace, write_json
from probe import MEMORY_LIMIT, query

from grbookrec.config import Settings
from grbookrec.data.raw import sha256
from grbookrec.data.windows import CATALOG_RATINGS, CORE_READS, WINDOWS, Window

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "split.json"

# One round of the 5-core filter.
ROUND = f"""
    create table smaller as select core.* from core
    semi join (
        select number from core group by 1 having count(*) >= {CORE_READS}
    ) using (number)
    semi join (
        select work_id from core group by 1 having count(*) >= {CORE_READS}
    ) using (work_id)
"""

# A rating of 0 means "not rated". The variance comes from sums of whole numbers, so it
# doesn't depend on the order of the rows.
WORKS = f"""
    select work_id, reads, ratings, total / nullif(ratings, 0) as average_rating,
        (ratings * squares - total * total) / nullif(ratings * ratings, 0)
            as rating_variance,
        work_id in (select work_id from core) as in_core,
        ratings >= {CATALOG_RATINGS} as in_catalog
    from (
        select work_id, count(*) as reads, count(*) filter (rating > 0) as ratings,
            sum(rating::int)::bigint as total,
            sum(rating::int * rating::int)::bigint as squares
        from earlier group by 1
    ) order by work_id
"""
USERS = """
    select user_id, reads, number in (select number from core) as in_core
    from (select number, count(*) as reads from earlier group by 1)
    join users using (number) order by user_id
"""


def load_reads(db: duckdb.DuckDBPyConnection, in_dir: Path) -> None:
    """Create `reads`, without window C. Raise if the clean table isn't complete."""
    path = in_dir / "manifest.json"
    if not path.exists():
        raise ValueError(f"{path} is missing. Run pipelines/clean.py first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = {table["table"]: table["rows"] for table in manifest["tables"]}
    source = relation(in_dir, "reads")
    if count(db, source) != rows.get("reads"):
        raise ValueError(f"reads doesn't have the rows that {path} lists")
    before_c = f"event_date < '{WINDOWS['C'].start}'"
    # Users get a number while this runs, because their IDs take too much memory.
    db.execute(f"""
        create table users as
        select user_id, row_number() over ()::int as number
        from (select distinct user_id from {source} where {before_c})
    """)
    db.execute(f"""
        create table reads as
        select number, work_id, rating, event_date, bulk_import
        from {source} join users using (user_id) where {before_c}
    """)


def find_core(db: duckdb.DuckDBPyConnection) -> int:
    """Create `core`. Return how many rounds removed something."""
    db.execute("create or replace table core as select number, work_id from earlier")
    rounds, size = 0, count(db, "core")
    while True:
        db.execute(ROUND)
        db.execute("drop table core")
        db.execute("alter table smaller rename to core")
        left = count(db, "core")
        if left == size:
            return rounds
        rounds, size = rounds + 1, left


def describe_cutoff(db: duckdb.DuckDBPyConnection, works: str) -> dict[str, int]:
    """What was known at the cutoff."""
    [row] = query(
        db,
        f"""
        select (select count(*) from earlier) as reads,
            (select count(distinct number) from earlier) as users,
            count(*) as works,
            (select count(*) from core) as core_reads,
            (select count(distinct number) from core) as core_users,
            count(*) filter (in_core) as core_works,
            count(*) filter (in_catalog) as catalog_works
        from {works}
        """,
    )
    return row


def describe_window(
    db: duckdb.DuckDBPyConnection, window: Window, works: str
) -> dict[str, Any]:
    """What the window asks a model to predict."""
    inside = f"event_date between '{window.start}' and '{window.end}'"
    [row] = query(
        db,
        f"""
        with targets as (from reads where {inside} and not bulk_import),
        known as (
            select number from earlier group by 1 having count(*) >= {CORE_READS}
        )
        select (select count(*) from reads where {inside}) as reads,
            count(*) as targets, count(distinct number) as readers,
            (select count(distinct number) from targets semi join known using (number))
                as readers_with_5_reads,
            round(coalesce(avg(coalesce(in_catalog, false)::int), 0), 6) as in_catalog,
            round(coalesce(avg(coalesce(not in_catalog, false)::int), 0), 6)
                as too_few_ratings,
            round(coalesce(avg((in_catalog is null)::int), 0), 6) as never_read
        from targets left join {works} using (work_id)
        """,
    )
    return row


def build(in_dir: Path, folder: Path) -> dict[str, Any]:
    """Write every table and the manifest to `folder`. Return the report."""
    folder.mkdir(parents=True)
    spill = folder / "spill"
    tables, cutoffs, windows = [], [], []
    with duckdb.connect() as db:
        db.execute(f"set memory_limit = '{MEMORY_LIMIT}'")
        db.execute(f"set temp_directory = '{spill.as_posix()}'")
        db.execute("set preserve_insertion_order = false")
        load_reads(db, in_dir)
        for name, window in WINDOWS.items():
            print(f"Before {window.start} ({name})", flush=True)
            db.execute(f"""
                create or replace view earlier as
                from reads where event_date < '{window.start}'
            """)
            rounds = find_core(db)
            (folder / name).mkdir()
            for table, select in {"works": WORKS, "users": USERS}.items():
                written = write_table(db, folder / name, table, select)
                tables.append({"window": name, **written})
            works = relation(folder / name, "works")
            known = describe_cutoff(db, works)
            cutoffs.append({"window": name, **known, "rounds": rounds})
            if name != "C":
                windows.append({"window": name, **describe_window(db, window, works)})
    shutil.rmtree(spill, ignore_errors=True)
    manifest = {
        "clean_manifest_sha256": sha256(in_dir / "manifest.json"),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "duckdb_version": duckdb.__version__,
        "settings": {
            "windows": {
                name: [window.start.isoformat(), window.end.isoformat()]
                for name, window in WINDOWS.items()
            },
            "core_reads": CORE_READS,
            "catalog_ratings": CATALOG_RATINGS,
            "memory_limit": MEMORY_LIMIT,
        },
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return {"cutoffs": cutoffs, "windows": windows}


def main(
    in_dir: Path | None = None, out_dir: Path | None = None, report: Path = REPORT
) -> int:
    """Build the tables beside `out_dir`, then swap them in. Return the exit code."""
    interim = Settings().data_dir / "interim"
    in_dir, out_dir = in_dir or interim / "clean", out_dir or interim / "split"
    new = out_dir.with_name(f"{out_dir.name}.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        content = build(in_dir, new)
        replace(out_dir, new)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier tables, if any, were not changed.")
        return 1
    write_json(report, content)
    print(f"Wrote {out_dir} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
