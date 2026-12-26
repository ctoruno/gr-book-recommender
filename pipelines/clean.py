"""Turn the ingested tables into works, editions and reads in data/interim/clean/.

Merges editions into works, keeps English and unlabeled ones, turns shelf names into
tags, and gives every read one date. It applies no cutoff.
Run with `uv run python pipelines/clean.py`.
"""

import json
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import duckdb
from ingest import git, replace, write_json
from probe import MEMORY_LIMIT, Rows, query, share

import grbookrec.data
from grbookrec.config import Settings
from grbookrec.data.raw import sha256

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "clean.json"
TAGS = Path(grbookrec.data.__file__).with_name("tags.toml")

BULK_IMPORT_BOOKS = 20
FIRST_EDITION_YEAR, LAST_YEAR = 1000, 2018
REVIEWED_WORKS = 2000  # A shelf name on this many kept works was reviewed.
TOP_TAGS = 30

INPUTS = ["books", "authors", "works", "genres", "interactions"]
FIELDS = {
    "title": "title is not null",
    "title_without_series": "title_without_series is not null",
    "description": "description is not null",
    "authors": "len(authors) > 0",
    "series": "len(series) > 0",
    "num_pages": "num_pages is not null",
    "publication_year": "publication_year is not null",
    "genres": "len(genres) > 0",
    "tags": "len(tags) > 0",
}

# Every edition of a kept work. `priority` puts English first, then unlabeled, then
# other languages. Within each, the best edition comes first, then the lowest ID.
EDITIONS = """
    create table editions as
    with labeled as (
        select book_id, work_id, language_code is null as unlabeled,
            coalesce(language_code = 'eng' or language_code like 'en-%', false)
                as english
        from books where work_id is not null
    )
    select book_id, work_id, english or unlabeled as readable,
        (case when english then 0 when unlabeled then 2 else 4 end
            + (book_id <> best_book_id)::int) * (1::bigint << 32) + book_id as priority
    from labeled join original_works using (work_id)
    where work_id in (
        select work_id from labeled group by 1
        having bool_or(english) or bool_and(unlabeled)
    )
"""

# The first value present, in order of priority.
FIRST = "arg_min({0}, priority) filter ({1})"

# Each name's highest count over the editions of a work, as a share of the total.
SHARES = """
    select work_id, list({{'name': name, 'share': count / total}}
        order by count desc, name) as {0}
    from (
        select *, sum(count) over (partition by work_id) as total
        from (select work_id, name, max(count) as count from {1} group by all)
    ) group by 1
"""

WORKS = f"""
    with details as (
        select work_id,
            {FIRST.format("title", "title is not null")} as title,
            {FIRST.format("title_without_series", "title_without_series is not null")}
                as title_without_series,
            {FIRST.format("description", "description is not null and readable")}
                as description,
            {FIRST.format("authors", "len(authors) > 0")} as credited,
            {FIRST.format("series", "len(series) > 0")} as series,
            {FIRST.format("num_pages", "num_pages > 0")} as num_pages,
            min(publication_year) filter (
                publication_year between {FIRST_EDITION_YEAR} and {LAST_YEAR}
            ) as edition_year
        from editions join books using (book_id, work_id) group by 1
    ),
    writers as (
        select work_id, list_filter(credited, lambda x: x.role is null) as main,
            if(len(main) > 0, main, credited) as people
        from details
    ),
    listed as (
        select work_id, unnest(people) as author,
            generate_subscripts(people, 1) as place
        from writers
    ),
    work_authors as (
        select work_id,
            list({{'author_id': author_id, 'name': name}} order by place) as authors
        from (
            select work_id, author.author_id as author_id, min(place) as place
            from listed group by all
        ) left join authors using (author_id) group by 1
    ),
    work_tags as ({SHARES.format("tags", "tag_counts")}),
    work_genres as ({SHARES.format("genres", "genre_counts")})
    select work_id, title, title_without_series, description,
        coalesce(authors, []) as authors, coalesce(series, []) as series, num_pages,
        coalesce(if(original_publication_year <= {LAST_YEAR},
            original_publication_year, null), edition_year) as publication_year,
        coalesce(genres, []) as genres, coalesce(tags, []) as tags
    from details join original_works using (work_id)
    left join work_authors using (work_id)
    left join work_genres using (work_id) left join work_tags using (work_id)
    order by work_id
"""

# Users get a number while this runs, because 32-letter IDs take too much memory.
READS = [
    """
    create table users as
    select user_id, row_number() over ()::int as number
    from (select distinct user_id from interactions where is_read)
    """,
    """
    create table all_reads as
    select number, book_id, rating::tinyint as rating, date_added::date as added,
        greatest(read_at::date, date_added::date) as event_date  -- Ignores nulls.
    from interactions join users using (user_id) where is_read
    """,
    f"""
    create table bulk_days as
    select number, added from all_reads group by all
    having count(*) >= {BULK_IMPORT_BOOKS}
    """,
    """
    create table kept_reads as
    select number, work_id, book_id, rating, event_date,
        days.number is not null as bulk_import
    from all_reads join editions using (book_id)
    left join bulk_days days using (number, added)
    """,
]
FIRST_READS = """
    select user_id, work_id, rating, event_date, bulk_import, year(event_date) as year
    from (
        select * from kept_reads
        qualify row_number() over (
            partition by number, work_id order by event_date, rating desc, book_id
        ) = 1
    ) join users using (number)
"""


def relation(folder: Path, name: str) -> str:
    """How to read a table: one file, or a folder of partitions."""
    path = folder / name
    if path.is_dir():
        return f"read_parquet('{path.as_posix()}/*/*.parquet', hive_partitioning=true)"
    return f"'{path.as_posix()}.parquet'"


def count(db: duckdb.DuckDBPyConnection, source: str) -> int:
    return query(db, f"select count(*) as rows from {source}")[0]["rows"]


def open_inputs(db: duckdb.DuckDBPyConnection, in_dir: Path) -> None:
    """Create a view for each ingested table. Raise if one is missing or incomplete."""
    path = in_dir / "manifest.json"
    if not path.exists():
        raise ValueError(f"{path} is missing. Run pipelines/ingest.py first.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = {table["table"]: table["rows"] for table in manifest["tables"]}
    for name in INPUTS:
        source = relation(in_dir, name)
        if count(db, source) != rows.get(name):
            raise ValueError(f"{name} doesn't have the rows that {path} lists")
        view = "original_works" if name == "works" else name
        db.execute(f"create view {view} as from {source}")


def load_tags(db: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Create `tag_names`, which gives each shelf name its tag."""
    tags = tomllib.loads(TAGS.read_text(encoding="utf-8"))
    pairs = [(name, tag) for tag, names in tags.items() for name in names]
    db.execute("create table tag_names (name varchar primary key, tag varchar)")
    db.executemany("insert into tag_names values (?, ?)", pairs)
    return {"kept": len(pairs), "tags": len(tags)}


def count_shelves(db: duckdb.DuckDBPyConnection) -> None:
    """Create the counts of tags and genres on each edition of a kept work."""
    db.execute("""
        create view shelves as
        select work_id, book_id, shelf.name as name, shelf.count as count
        from (
            select work_id, book_id, unnest(popular_shelves) as shelf
            from books semi join editions using (book_id)
        ) where shelf.name is not null and shelf.count > 0
    """)
    # Names that mean the same tag are added up within one edition.
    db.execute("""
        create table tag_counts as
        select work_id, book_id, tag as name, sum(count) as count
        from shelves join tag_names using (name) group by all
    """)
    db.execute("""
        create view genre_counts as
        select work_id, genre.name as name, genre.count as count
        from (
            select work_id, unnest(genres) as genre
            from genres join editions using (book_id)
        ) where genre.name is not null and genre.count > 0
    """)


def write_table(
    db: duckdb.DuckDBPyConnection, folder: Path, name: str, select: str
) -> dict[str, Any]:
    """Write one table, and describe it for the manifest."""
    path, options = folder / f"{name}.parquet", "format parquet, compression zstd"
    if name == "reads":
        path, options = folder / name, f"{options}, partition_by (year)"
    db.execute(f"copy ({select}) to '{path.as_posix()}' ({options})")
    source = relation(folder, name)
    files = path.rglob("*.parquet") if path.is_dir() else [path]
    rows = count(db, source)
    print(f"{name}: {rows:,} rows", flush=True)
    return {
        "table": name,
        "rows": rows,
        "bytes": sum(file.stat().st_size for file in files),
        "columns": [
            {"name": row["column_name"], "type": row["column_type"]}
            for row in query(db, f"describe from {source}")
        ],
    }


def steps(db: duckdb.DuckDBPyConnection, one_read_per_work: int) -> Rows:
    """Works, editions and reads left after each step."""
    [found] = query(
        db,
        """
        select (select count(*) from original_works) as all_works,
            (select count(*) from books) as all_editions,
            (select count(*) from all_reads) as all_reads,
            (select count(work_id) from books) as with_a_work,
            (select count(*) from all_reads join books using (book_id)
                where work_id is not null) as reads_with_a_work,
            (select count(distinct work_id) from editions) as works,
            (select count(*) from editions) as editions,
            (select count(*) from kept_reads) as reads
        """,
    )
    rows = [
        ("all", found["all_works"], found["all_editions"], found["all_reads"]),
        (
            "with_a_work",
            found["all_works"],
            found["with_a_work"],
            found["reads_with_a_work"],
        ),
        ("language", found["works"], found["editions"], found["reads"]),
        ("one_read_per_work", found["works"], found["editions"], one_read_per_work),
    ]
    return [
        dict(zip(("step", "works", "editions", "reads"), row, strict=True))
        for row in rows
    ]


def describe(
    db: duckdb.DuckDBPyConnection, works: str, names: dict[str, int]
) -> dict[str, Any]:
    """What the works table holds, and how much of the shelves became tags."""
    columns = ", ".join(f"{share(test)} as {field}" for field, test in FIELDS.items())
    [filled] = query(db, f"select {columns} from {works}")
    [shelves] = query(
        db,
        f"""
        select count(*) filter (works >= {REVIEWED_WORKS}) as reviewed,
            round(coalesce(sum(shelvings) filter (tag is not null)
                / sum(shelvings), 0), 6) as shelvings_covered
        from (
            select name, count(distinct work_id) as works, sum(count) as shelvings
            from shelves group by 1
        ) left join tag_names using (name)
        """,
    )
    top = query(
        db,
        f"""
        select tag.name as tag, count(*) as works
        from (select unnest(tags) as tag from {works})
        group by 1 order by works desc, tag limit {TOP_TAGS}
        """,
    )
    return {
        "filled": [{"field": name, "works": value} for name, value in filled.items()],
        "shelf_names": {"reviewed": shelves["reviewed"], **names}
        | {"shelvings_covered": shelves["shelvings_covered"]},
        "top_tags": top,
    }


def build(in_dir: Path, folder: Path) -> dict[str, Any]:
    """Write every table and the manifest to `folder`. Return the report."""
    folder.mkdir(parents=True)
    spill = folder / "spill"
    with duckdb.connect() as db:
        db.execute(f"set memory_limit = '{MEMORY_LIMIT}'")
        db.execute(f"set temp_directory = '{spill.as_posix()}'")
        db.execute("set preserve_insertion_order = false")
        open_inputs(db, in_dir)
        names = load_tags(db)
        db.execute(EDITIONS)
        count_shelves(db)
        pairs = "select book_id, work_id from editions order by book_id"
        tables = [
            write_table(db, folder, "works", WORKS),
            write_table(db, folder, "editions", pairs),
        ]
        report = describe(db, relation(folder, "works"), names)
        db.execute("drop table tag_counts")
        for sql in READS:
            db.execute(sql)
        tables.append(write_table(db, folder, "reads", FIRST_READS))
        report = {"steps": steps(db, tables[-1]["rows"]), **report}
    shutil.rmtree(spill, ignore_errors=True)
    manifest = {
        "ingest_manifest_sha256": sha256(in_dir / "manifest.json"),
        "tags_sha256": sha256(TAGS),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "duckdb_version": duckdb.__version__,
        "settings": {
            "bulk_import_books": BULK_IMPORT_BOOKS,
            "first_edition_year": FIRST_EDITION_YEAR,
            "last_year": LAST_YEAR,
            "memory_limit": MEMORY_LIMIT,
        },
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return report


def main(
    in_dir: Path | None = None, out_dir: Path | None = None, report: Path = REPORT
) -> int:
    """Build the tables beside `out_dir`, then swap them in. Return the exit code."""
    interim = Settings().data_dir / "interim"
    in_dir, out_dir = in_dir or interim / "ingest", out_dir or interim / "clean"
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
