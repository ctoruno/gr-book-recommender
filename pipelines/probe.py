"""Measure the raw dataset and write site/src/data/data-probe.json.

The report holds schemas and aggregates only, never a row. It recommends nothing.
Run with `uv run python pipelines/probe.py`.
"""

import json
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import Request, build_opener

import duckdb
from doctor import OPEN_LIBRARY_URL, TIMEOUT_SECONDS, HeadRedirectHandler

from grbookrec.config import Settings
from grbookrec.data.raw import FILES, sha256

REPORT = Path(__file__).parents[1] / "site" / "src" / "data" / "data-probe.json"
MEMORY_LIMIT = "12GB"

BOOKS = "goodreads_books.json"
INTERACTIONS = "goodreads_interactions_dedup.json"
DATES = ["date_added", "date_updated", "read_at", "started_at"]

# Each candidate event time, from calendar days that are null when missing.
RULES = {
    "added": "date_added",
    "updated": "date_updated",
    "read_only": "read_at",
    "read_else_added": "coalesce(read_at, date_added)",
    "later": "greatest(read_at, date_added)",  # Ignores nulls.
}
FIRST_YEAR, LAST_YEAR = 2007, 2017  # Goodreads opened in 2007. The data ends in 2017.
WINDOW_YEARS = range(2013, 2018)
BULK_SIZES = [20, 50, 100]
TOP_LANGUAGES = 20

TYPES = {
    "VARCHAR": "text",
    "BOOLEAN": "boolean",
    "BIGINT": "number",
    "UBIGINT": "number",
    "DOUBLE": "number",
    "ARRAY": "list",
    "OBJECT": "object",
}

Rows = list[dict[str, Any]]


def query(db: duckdb.DuckDBPyConnection, sql: str) -> Rows:
    result = db.execute(sql)
    names = [column[0] for column in result.description or []]
    return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def share(condition: str) -> str:
    return f"round(coalesce(avg(({condition})::int), 0), 6)"


def source(path: Path, fields: list[str]) -> str:
    """Read every field as raw JSON, so nothing is guessed or converted."""
    columns = ", ".join(f"{field}: 'JSON'" for field in fields)
    return (
        f"read_json('{path.as_posix()}', format='newline_delimited', "
        f"maximum_object_size=33554432, columns={{{columns}}})"
    )


def field_names(db: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    """Names of the fields, from the first 20,480 rows."""
    sql = f"describe from read_json('{path.as_posix()}', format='newline_delimited')"
    return [row["column_name"] for row in query(db, sql)]


def profile_columns(fields: list[str]) -> str:
    """Two columns per field: its JSON type, and whether it is empty."""
    return ", ".join(
        f"json_type({f}) as {f}_type, "
        f"coalesce({f}::varchar in ('\"\"', '[]', '{{}}', 'null'), true) as {f}_empty"
        for f in fields
    )


def profile(
    db: duckdb.DuckDBPyConnection, name: str, relation: str, fields: list[str]
) -> tuple[int, Rows]:
    """Count the rows and describe each field of a relation of profile columns."""
    columns = ", ".join(
        f"list_sort(list(distinct {f}_type)) as {f}_type, "
        f"{share(f'{f}_empty')} as {f}_empty"
        for f in fields
    )
    [row] = query(db, f"select count(*) as n, {columns} from {relation}")
    schema = [
        {
            "file": name,
            "field": field,
            "type": " or ".join(sorted({TYPES[t] for t in row[f"{field}_type"]})),
            "empty": row[f"{field}_empty"],
        }
        for field in fields
    ]
    return row["n"], schema


def calendar_day(field: str) -> str:
    """The day as written, such as `Thu Aug 17 15:15:28 -0700 2017`."""
    text = f"({field}->>'$')"
    without_offset = f"left({text}, 20) || right({text}, 4)"
    return (
        f"case when length({text}) = 30 then "
        f"try_strptime({without_offset}, '%a %b %d %H:%M:%S %Y')::date end"
    )


def load(
    db: duckdb.DuckDBPyConnection, raw_dir: Path, work_dir: Path
) -> tuple[dict[str, int], Rows, Path]:
    """Create `books` and `reads`. Return row counts, schemas and the Parquet file."""
    rows: dict[str, int] = {}
    schemas: Rows = []
    parquet = work_dir / "interactions.parquet"
    for file in FILES:
        path = raw_dir / file.name
        fields = field_names(db, path)
        relation = f"(select {profile_columns(fields)} from {source(path, fields)})"
        if file.name == INTERACTIONS:
            # One pass over the big file, kept as Parquet for every later question.
            days = ", ".join(f"{calendar_day(f)} as {f}" for f in DATES)
            db.execute(f"""
                copy (
                    select user_id->>'$' as user_id, book_id->>'$' as book_id,
                        (is_read->>'$')::boolean as is_read, {days},
                        {profile_columns(fields)}
                    from {source(path, fields)}
                ) to '{parquet.as_posix()}' (format parquet, compression zstd)
            """)
            relation = f"'{parquet.as_posix()}'"
        rows[file.name], schema = profile(db, file.name, relation, fields)
        schemas += schema

    db.execute(f"create view interactions as from '{parquet.as_posix()}'")
    db.execute("create view reads as from interactions where is_read")
    text = ["book_id", "work_id", "language_code", "title", "description", "series"]
    db.execute(f"""
        create table books as
        select book_id->>'$' as book_id,
            nullif(work_id->>'$', '') as work_id,
            nullif(language_code->>'$', '') as language_code,
            description->>'$' = '' as no_description,
            json_array_length(series) as series_count,
            regexp_matches(title->>'$', '#[0-9]+(\\.[0-9]+)?[^#]*\\)\\s*$')
                as has_position
        from {source(raw_dir / BOOKS, text)}
    """)
    db.execute("""
        create table book_reads as
        select books.*, coalesce(n, 0) as reads
        from books left join
            (select book_id, count(*) as n from reads group by 1) using (book_id)
    """)
    return rows, schemas, parquet


def dates(db: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    [end] = query(db, "select max(date_updated) as day from interactions")
    fields = [
        query(
            db,
            f"""
            select '{field}' as field,
                {share(f"{field}_empty")} as missing,
                {share(f"{field} is null and not {field}_empty")} as unparsed,
                {share(f"coalesce({field} < '{FIRST_YEAR}-01-01', false)")}
                    as before_{FIRST_YEAR},
                {share(f"coalesce({field} > '{end['day']}', false)")}
                    as after_last_update
            from reads
            """,
        )[0]
        for field in DATES
    ]
    wrong_orders = {
        "started_after_read": "started_at > read_at",
        "added_after_updated": "date_added > date_updated",
        "read_after_updated": "read_at > date_updated",
        "read_before_added": "read_at < date_added",
    }
    columns = ", ".join(
        f"{share(f'coalesce({condition}, false)')} as {name}"
        for name, condition in wrong_orders.items()
    )
    [order] = query(db, f"select count(*) as reads, {columns} from reads")
    return {
        "reads": order.pop("reads"),
        "last_update": str(end["day"]),
        "fields": fields,
        "order": order,
    }


def uncertainty(db: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """How far apart the other two dates are when there is no usable read date."""
    same_year = "year(date_added) = year(date_updated)"
    return query(
        db,
        f"""
        select count(*) as reads,
            {share("date_added = date_updated")} as same_day,
            {share(f"date_added <> date_updated and {same_year}")} as same_year,
            {share(f"not {same_year}")} as different_year
        from reads where read_at is null
        """,
    )[0]


def bulk_imports(db: duckdb.DuckDBPyConnection) -> Rows:
    db.execute("""
        create table user_days as
        select user_id, count(*) as n, count(read_at) as dated
        from reads group by user_id, date_added
    """)
    return [
        query(
            db,
            f"""
            select {size} as books_in_a_day,
                round(coalesce(sum(n) filter (n >= {size}), 0) / sum(n), 6) as reads,
                round(count(distinct user_id) filter (n >= {size})
                    / count(distinct user_id), 6) as users,
                round(sum(dated) filter (n >= {size})
                    / sum(n) filter (n >= {size}), 6) as with_read_at
            from user_days
            """,
        )[0]
        for size in BULK_SIZES
    ]


def volume(db: duckdb.DuckDBPyConnection, unit: str) -> Rows:
    """Reads per year or month under each rule, with one group before and after."""
    pattern = {"year": "%Y", "month": "%Y-%m"}[unit]
    counts: dict[str, dict[str, int]] = {}
    for rule, day in RULES.items():
        rows = query(
            db,
            f"""
            select case
                when year(day) < {FIRST_YEAR} then 'before {FIRST_YEAR}'
                when year(day) > {LAST_YEAR} then 'after {LAST_YEAR}'
                else strftime(day, '{pattern}') end as period,
                count(*) as n
            from (select {day} as day from reads) where day is not null group by 1
            """,
        )
        counts[rule] = {row["period"]: row["n"] for row in rows}
    years = [str(year) for year in range(FIRST_YEAR, LAST_YEAR + 1)]
    months = [f"{year}-{month:02}" for year in years for month in range(1, 13)]
    periods = [
        f"before {FIRST_YEAR}",
        *(years if unit == "year" else months),
        f"after {LAST_YEAR}",
    ]
    return [
        {"period": period, **{rule: counts[rule].get(period, 0) for rule in RULES}}
        for period in periods
    ]


def windows(db: duckdb.DuckDBPyConnection) -> Rows:
    """Reads and users per year, and users with at least 5 reads before it."""
    result: Rows = []
    for rule, day in RULES.items():
        db.execute(f"""
            create or replace temp table user_years as
            select user_id, year({day}) as year, count(*) as n
            from reads where {day} is not null group by all
        """)
        for year in WINDOW_YEARS:
            result += query(
                db,
                f"""
                select '{rule}' as rule, {year} as year,
                    coalesce(sum(n), 0)::bigint as reads, count(n) as users,
                    count(*) filter (n > 0 and earlier >= 5) as returning_users
                from (
                    select sum(n) filter (year = {year}) as n,
                        sum(n) filter (year < {year}) as earlier
                    from user_years group by user_id
                )
                """,
            )
    return result


def missing(db: duckdb.DuckDBPyConnection) -> Rows:
    conditions = {
        "language_code": "language_code is null",
        "work_id": "work_id is null",
        "description": "no_description",
        "series": "series_count = 0",
    }
    return [
        query(
            db,
            f"""
            select '{field}' as field, {share(condition)} as books,
                round(sum(reads) filter ({condition}) / sum(reads), 6) as reads
            from book_reads
            """,
        )[0]
        for field, condition in conditions.items()
    ]


def languages(db: duckdb.DuckDBPyConnection) -> Rows:
    rows = query(
        db,
        """
        select language_code as code, count(*) as books, sum(reads)::bigint as reads
        from book_reads where language_code is not null
        group by 1 order by books desc, code
        """,
    )
    rest = rows[TOP_LANGUAGES:]
    other = {key: sum(row[key] for row in rest) for key in ("books", "reads")}
    return [*rows[:TOP_LANGUAGES], {"code": "other", **other}]


def language_options(db: duckdb.DuckDBPyConnection) -> Rows:
    """What each language rule keeps. A book without a work counts as its own."""
    db.execute("""
        create table works as
        select count(*) as books, sum(reads) as reads,
            bool_or(coalesce(language_code = 'eng' or language_code like 'en-%', false))
                as english,
            count(language_code) = 0 as uncoded
        from book_reads group by work_id, case when work_id is null then book_id end
    """)
    options = {
        "english_edition": "english",
        "english_or_uncoded": "english or uncoded",
        "all": "true",
    }
    return [
        query(
            db,
            f"""
            select '{option}' as option, count(*) as works,
                sum(books)::bigint as books, sum(reads)::bigint as reads
            from works where {condition}
            """,
        )[0]
        for option, condition in options.items()
    ]


def series(db: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    return query(
        db,
        f"""
        select {share("series_count > 0")} as in_a_series,
            {share("series_count > 1")} as in_several_series,
            round(avg(has_position::int) filter (series_count > 0), 6)
                as with_position_in_title
        from books
        """,
    )[0]


def open_library_size() -> int:
    request = Request(OPEN_LIBRARY_URL, method="HEAD")
    opener = build_opener(HeadRedirectHandler)
    with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
        return int(response.headers["Content-Length"])


def run(
    raw_dir: Path, work_dir: Path, open_library_bytes: Callable[[], int]
) -> dict[str, Any]:
    """Measure the files in `raw_dir`. Temporary files go to `work_dir`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = [raw_dir / file.name for file in FILES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        checksums = list(pool.map(sha256, paths))
    with duckdb.connect() as db:
        db.execute(f"set memory_limit = '{MEMORY_LIMIT}'")
        db.execute(f"set temp_directory = '{(work_dir / 'spill').as_posix()}'")
        db.execute("set preserve_insertion_order = false")
        rows, schemas, parquet = load(db, raw_dir, work_dir)
        files = [
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "rows": rows[path.name],
                "sha256": checksum,
            }
            for path, checksum in zip(paths, checksums, strict=True)
        ]
        return {
            "files": files,
            "schemas": schemas,
            "dates": dates(db),
            "uncertainty": uncertainty(db),
            "bulk_imports": bulk_imports(db),
            "reads_per_year": volume(db, "year"),
            "reads_per_month": volume(db, "month"),
            "windows": windows(db),
            "missing": missing(db),
            "languages": languages(db),
            "language_options": language_options(db),
            "series": series(db),
            "disk": {
                "raw_bytes": sum(file["bytes"] for file in files),
                # Two digits: parallel writes change the exact size from run to run.
                "probe_parquet_bytes": int(float(f"{parquet.stat().st_size:.2g}")),
                "open_library_bytes": open_library_bytes(),
                "free_bytes": shutil.disk_usage(work_dir).free,
            },
        }


def main() -> None:
    data_dir = Settings().data_dir
    report = run(data_dir / "raw", data_dir / "interim" / "probe", open_library_size)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
