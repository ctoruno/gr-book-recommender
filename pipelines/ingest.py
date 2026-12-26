"""Convert the raw files to typed Parquet tables in data/interim/ingest/.

Changes types, never values: a value that doesn't fit its type stops the run.
Run with `uv run python pipelines/ingest.py`.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
from probe import INTERACTIONS, MEMORY_LIMIT, query, source

from grbookrec.config import Settings
from grbookrec.data.raw import FILES, RawFile

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "site" / "src" / "data" / "ingest.json"
CHUNK_BYTES = 1 << 22
RENAME_SECONDS = 30

# `filled` turns empty text into null. The others refuse what they can't convert
# exactly: "12.5" and "007" aren't whole numbers, and "yes" isn't "true".
MACROS = """
    create macro filled(j) as nullif(j->>'$', '');
    create macro whole(x) as case when x is null then null
        when x::int::varchar = x then x::int
        else error('not a whole number: ' || x) end;
    create macro truth(x) as case x when 'true' then true when 'false' then false
        else if(x is null, null, error('not true or false: ' || x)) end;
    create macro written(x) as case when x is null then null
        when length(x) = 30 and regexp_full_match(x[20:26], ' [+-][0-9]{4} ')
        then strptime(left(x, 20) || right(x, 4), '%a %b %d %H:%M:%S %Y')
        else error('not a date: ' || x) end;
"""
TEXT = "filled({0})"
INTEGER = "whole(filled({0}))"
DECIMAL = "filled({0})::double"
BOOLEAN = "truth(filled({0}))"
DATE = "written(filled({0}))"  # `Thu Aug 17 15:15:28 -0700 2017`, without the offset.
INTEGERS = "list_transform({0}::varchar[], lambda x: whole(x))"
AUTHORS = """list_transform({0}::struct(author_id varchar, role varchar)[],
    lambda x: {{'author_id': whole(x.author_id), 'role': nullif(x.role, '')}})"""
SHELVES = """list_transform({0}::struct(name varchar, count varchar)[],
    lambda x: {{'name': nullif(x.name, ''), 'count': whole(x.count)}})"""
GENRES = """list_transform(map_entries({0}::map(varchar, varchar)),
    lambda x: {{'name': nullif(x.key, ''), 'count': whole(x.value)}})"""


@dataclass(frozen=True)
class Table:
    """Where a table comes from, and how to convert each of its fields."""

    file: str
    columns: dict[str, str]


TABLES = {
    "books": Table(
        "goodreads_books.json",
        {
            "book_id": INTEGER,
            "work_id": INTEGER,
            "title": TEXT,
            "title_without_series": TEXT,
            "description": TEXT,
            "authors": AUTHORS,
            "series": INTEGERS,
            "popular_shelves": SHELVES,
            "similar_books": INTEGERS,
            "language_code": TEXT,
            "country_code": TEXT,
            "isbn": TEXT,
            "isbn13": TEXT,
            "asin": TEXT,
            "kindle_asin": TEXT,
            "is_ebook": BOOLEAN,
            "format": TEXT,
            "edition_information": TEXT,
            "publisher": TEXT,
            "num_pages": INTEGER,
            "publication_year": INTEGER,
            "publication_month": INTEGER,
            "publication_day": INTEGER,
            "average_rating": DECIMAL,
            "ratings_count": INTEGER,
            "text_reviews_count": INTEGER,
            "url": TEXT,
            "link": TEXT,
            "image_url": TEXT,
        },
    ),
    "authors": Table(
        "goodreads_book_authors.json",
        {
            "author_id": INTEGER,
            "name": TEXT,
            "average_rating": DECIMAL,
            "ratings_count": INTEGER,
            "text_reviews_count": INTEGER,
        },
    ),
    "works": Table(
        "goodreads_book_works.json",
        {
            "work_id": INTEGER,
            "best_book_id": INTEGER,
            "books_count": INTEGER,
            "original_title": TEXT,
            "original_publication_year": INTEGER,
            "original_publication_month": INTEGER,
            "original_publication_day": INTEGER,
            "original_language_id": TEXT,
            "default_description_language_code": TEXT,
            "default_chaptering_book_id": INTEGER,
            "media_type": TEXT,
            "ratings_count": INTEGER,
            "ratings_sum": INTEGER,
            "rating_dist": TEXT,
            "reviews_count": INTEGER,
            "text_reviews_count": INTEGER,
        },
    ),
    "series": Table(
        "goodreads_book_series.json",
        {
            "series_id": INTEGER,
            "title": TEXT,
            "description": TEXT,
            "note": TEXT,
            "numbered": BOOLEAN,
            "series_works_count": INTEGER,
            "primary_work_count": INTEGER,
        },
    ),
    "genres": Table(
        "goodreads_book_genres_initial.json", {"book_id": INTEGER, "genres": GENRES}
    ),
    # Leaves out `review_id` and `review_text_incomplete`: no feature uses them.
    "interactions": Table(
        INTERACTIONS,
        {
            "user_id": TEXT,
            "book_id": INTEGER,
            "is_read": BOOLEAN,
            "rating": INTEGER,
            "date_added": DATE,
            "date_updated": DATE,
            "read_at": DATE,
            "started_at": DATE,
        },
    ),
}


def fingerprint(path: Path) -> tuple[str, int]:
    """The SHA-256 of a file and its number of lines, in one read."""
    digest, lines, last = hashlib.sha256(), 0, b"\n"
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    return digest.hexdigest(), lines + (last != b"\n")


def count_lines(files: Sequence[RawFile], raw_dir: Path) -> dict[str, int]:
    """Check every raw file and count its lines. Raise if one is wrong."""

    def check(file: RawFile) -> int | None:
        path = raw_dir / file.name
        if not path.exists() or path.stat().st_size != file.size:
            return None
        sha256, lines = fingerprint(path)
        return lines if sha256 == file.sha256 else None

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = dict(zip([f.name for f in files], pool.map(check, files), strict=True))
    if wrong := [name for name, lines in counts.items() if lines is None]:
        raise ValueError(f"missing or not the expected content: {', '.join(wrong)}")
    return {name: lines for name, lines in counts.items() if lines is not None}


def convert(
    db: duckdb.DuckDBPyConnection, name: str, raw_dir: Path, folder: Path
) -> dict[str, Any]:
    """Write one table to `folder`, and describe it for the manifest."""
    table = TABLES[name]
    columns = ", ".join(
        f"{conversion.format(field)} as {field}"
        for field, conversion in table.columns.items()
    )
    select = f"select {columns} from {source(raw_dir / table.file, [*table.columns])}"
    options = "format parquet, compression zstd"
    path = folder / f"{name}.parquet"
    relation = f"'{path.as_posix()}'"
    if name == "interactions":
        select = f"select *, year(date_added) as year_added from ({select})"
        options += ", partition_by (year_added)"
        path = folder / name
        relation = (
            f"read_parquet('{path.as_posix()}/*/*.parquet', hive_partitioning = true)"
        )
    db.execute(f"copy ({select}) to '{path.as_posix()}' ({options})")
    [count] = query(db, f"select count(*) as rows from {relation}")
    files = path.rglob("*.parquet") if path.is_dir() else [path]
    return {
        "table": name,
        "rows": count["rows"],
        "bytes": sum(file.stat().st_size for file in files),
        "columns": [
            {"name": row["column_name"], "type": row["column_type"]}
            for row in query(db, f"describe from {relation}")
        ],
    }


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def rename(folder: Path, target: Path) -> None:
    """Rename a folder, trying again while Windows refuses.

    Windows can refuse for a moment after files are written, when another program,
    such as a virus scanner, still has one open.
    """
    deadline = time.monotonic() + RENAME_SECONDS
    while True:
        try:
            folder.rename(target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def replace(folder: Path, new: Path) -> None:
    """Put `new` in the place of `folder`, or leave `folder` as it was."""
    old = folder.with_name(f"{folder.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if folder.exists():
        rename(folder, old)
    try:
        rename(new, folder)
    except OSError:
        if old.exists():
            rename(old, folder)
        raise
    shutil.rmtree(old, ignore_errors=True)


def build(files: Sequence[RawFile], raw_dir: Path, folder: Path) -> list[Any]:
    """Write every table and the manifest to `folder`. Return the tables."""
    lines = count_lines(files, raw_dir)
    print("Raw files: ok", flush=True)
    folder.mkdir(parents=True)
    spill = folder / "spill"
    tables = []
    with duckdb.connect() as db:
        db.execute(f"set memory_limit = '{MEMORY_LIMIT}'")
        db.execute(f"set temp_directory = '{spill.as_posix()}'")
        db.execute("set preserve_insertion_order = false")
        db.execute(MACROS)
        for name, table in TABLES.items():
            result = convert(db, name, raw_dir, folder)
            if result["rows"] != lines[table.file]:
                raise ValueError(
                    f"{name} has {result['rows']} rows, "
                    f"but {table.file} has {lines[table.file]}"
                )
            tables.append(result)
            print(f"{name}: {result['rows']:,} rows", flush=True)
    shutil.rmtree(spill, ignore_errors=True)
    manifest = {
        "raw_files": [{"file": file.name, "sha256": file.sha256} for file in files],
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "duckdb_version": duckdb.__version__,
        "memory_limit": MEMORY_LIMIT,
        "tables": tables,
    }
    write_json(folder / "manifest.json", manifest)
    return tables


def write_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def main(
    files: Sequence[RawFile] = FILES,
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    report: Path = REPORT,
) -> int:
    """Build the tables beside `out_dir`, then swap them in. Return the exit code."""
    raw_dir = raw_dir or Settings().data_dir / "raw"
    out_dir = out_dir or Settings().data_dir / "interim" / "ingest"
    new = out_dir.with_name(f"{out_dir.name}.new")
    shutil.rmtree(new, ignore_errors=True)
    try:
        tables = build(files, raw_dir, new)
        replace(out_dir, new)
    except (ValueError, OSError, duckdb.Error) as error:
        shutil.rmtree(new, ignore_errors=True)
        print(f"FAILED: {error}\nThe earlier tables, if any, were not changed.")
        return 1
    sizes = {file.name: file.size for file in files}
    rows = [
        {
            "table": table["table"],
            "file": TABLES[table["table"]].file,
            "rows": table["rows"],
            "raw_bytes": sizes[TABLES[table["table"]].file],
            # Two digits: parallel writes change the exact size from run to run.
            "parquet_bytes": int(float(f"{table['bytes']:.2g}")),
        }
        for table in tables
    ]
    write_json(report, {"tables": rows})
    print(f"Wrote {out_dir} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
