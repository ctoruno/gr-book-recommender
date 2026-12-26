"""AC1-AC9 and AC12: raw files to Parquet, on the synthetic book graph."""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import ingest
import pytest
import synthetic
from synthetic import BOOKS, GENRES, INTERACTIONS, WORKS, Graph, Row

from grbookrec.data.raw import RawFile, sha256

ROOT = Path(__file__).parents[3]
PROBE = ROOT / "site" / "src" / "data" / "data-probe.json"
DROPPED = {"review_id", "review_text_incomplete"}
SOURCES = {
    "books": BOOKS,
    "authors": synthetic.AUTHORS,
    "works": WORKS,
    "series": synthetic.SERIES,
    "genres": GENRES,
    "interactions": INTERACTIONS,
}

# The type each field must have. Any field that isn't listed is text.
INTEGERS = {
    *("book_id", "work_id", "author_id", "series_id", "best_book_id"),
    *("default_chaptering_book_id", "text_reviews_count", "ratings_count"),
    *("reviews_count", "books_count", "ratings_sum", "series_works_count"),
    *("primary_work_count", "num_pages", "rating"),
    *("publication_day", "publication_month", "publication_year"),
    *("original_publication_day", "original_publication_month"),
    "original_publication_year",
}
BOOLEANS = {"is_ebook", "numbered", "is_read"}
DATES = {"date_added", "date_updated", "read_at", "started_at"}


@dataclass
class Workspace:
    """A raw folder, and where ingest writes."""

    raw: Path
    out: Path
    report: Path

    def run(self, graph: Graph) -> int:
        files = synthetic.write_graph(graph, self.raw)
        return ingest.main(files, self.raw, self.out, self.report)

    def rows(self, table: str) -> list[Row]:
        return read(self.out, table)

    def snapshot(self) -> dict[str, tuple[bytes, int]]:
        root = self.out.parent
        return {
            str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }


def workspace(folder: Path) -> Workspace:
    interim = folder / "interim"
    return Workspace(folder / "raw", interim / "ingest", folder / "ingest.json")


def relation(out: Path, table: str) -> str:
    if table == "interactions":
        pattern = (out / table / "*" / "*.parquet").as_posix()
        return f"read_parquet('{pattern}', hive_partitioning=true)"
    return f"'{(out / f'{table}.parquet').as_posix()}'"


def read(out: Path, table: str) -> list[Row]:
    with duckdb.connect() as db:
        result = db.execute(f"from {relation(out, table)}")
        names = [column[0] for column in result.description or []]
        return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def expected_value(field: str, value: Any) -> Any:
    """What the table must hold, worked out in Python rather than SQL."""
    if field in ("series", "similar_books"):
        return [int(item) for item in value]
    if field == "authors":
        return [
            {"author_id": int(a["author_id"]), "role": a["role"] or None} for a in value
        ]
    if field == "popular_shelves":
        return [{"name": s["name"] or None, "count": int(s["count"])} for s in value]
    if field == "genres":
        return [{"name": name or None, "count": n} for name, n in value.items()]
    if value == "":
        return None
    if field in INTEGERS:
        return int(value)
    if field in BOOLEANS:
        return (
            value if isinstance(value, bool) else {"true": True, "false": False}[value]
        )
    if field == "average_rating":
        return float(value)
    if field in DATES:
        # Python can read the offset. Dropping it keeps the time as written.
        moment = datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
        return moment.replace(tzinfo=None)
    return value


def expected_rows(table: str, rows: list[Row]) -> list[Row]:
    result = [
        {f: expected_value(f, v) for f, v in row.items() if f not in DROPPED}
        for row in rows
    ]
    if table == "interactions":
        for row in result:
            row["year_added"] = row["date_added"].year
    return result


def ordered(rows: list[Row]) -> list[str]:
    """Rows as text, to compare them in any order. `1`, `1.0` and `True` differ."""
    return sorted(repr(sorted(row.items())) for row in rows)


@pytest.fixture(scope="module")
def graph() -> Graph:
    return synthetic.make_graph()


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory, graph: Graph) -> Workspace:
    space = workspace(tmp_path_factory.mktemp("ingest"))
    assert space.run(graph) == 0
    return space


@pytest.mark.parametrize("table", SOURCES)
def test_ac1_tables_hold_the_source_rows(
    done: Workspace, graph: Graph, table: str
) -> None:
    expected = expected_rows(table, graph[SOURCES[table]])
    assert ordered(done.rows(table)) == ordered(expected)


def test_ac2_awkward_values(done: Workspace) -> None:
    books = {row["book_id"]: row for row in done.rows("books")}
    assert books[1]["isbn"] == "0012345678"
    assert books[1]["publication_year"] == 65535
    assert books[1]["language_code"] is None
    assert books[2]["description"] is None
    assert (
        books[2]["series"] == books[2]["popular_shelves"] == books[2]["authors"] == []
    )
    assert books[3]["work_id"] is None
    assert books[3]["popular_shelves"] == [{"name": None, "count": 3}]
    assert any(not row["title"].isascii() for row in books.values())
    read = [row for row in done.rows("interactions") if row["is_read"]]
    assert 0 in {row["rating"] for row in read}


def test_ac3_dates_stay_as_written(tmp_path: Path, graph: Graph) -> None:
    row = graph[INTERACTIONS][3] | {"date_added": "Thu Dec 31 23:30:00 -0800 2015"}
    space = workspace(tmp_path)
    assert space.run(graph | {INTERACTIONS: [row]}) == 0
    [found] = space.rows("interactions")
    assert found["date_added"] == datetime(2015, 12, 31, 23, 30)
    folders = [path.name for path in (space.out / "interactions").iterdir()]
    assert folders == ["year_added=2015"]


def test_ac4_columns_and_partitions(done: Workspace, graph: Graph) -> None:
    assert DROPPED.isdisjoint(done.rows("interactions")[0])
    folders = sorted((done.out / "interactions").iterdir())
    assert len(folders) > 5
    with duckdb.connect() as db:
        for folder in folders:
            files = f"{folder.as_posix()}/*.parquet"
            years = db.execute(
                "select distinct year(date_added) "
                f"from read_parquet('{files}', hive_partitioning=false)"
            ).fetchall()
            assert [f"year_added={year}" for (year,) in years] == [folder.name]


@pytest.mark.parametrize("content", [None, "shorter", "same size"])
def test_ac5_wrong_raw_file(
    tmp_path: Path,
    graph: Graph,
    capsys: pytest.CaptureFixture[str],
    content: str | None,
) -> None:
    space = workspace(tmp_path)
    files = synthetic.write_graph(graph, space.raw)
    path = space.raw / WORKS
    original = path.read_bytes()
    if content is None:
        path.unlink()
    elif content == "shorter":
        path.write_bytes(original[:-10])
    else:
        path.write_bytes(original.replace(b"1", b"2", 1))
    assert ingest.main(files, space.raw, space.out, space.report) == 1
    assert WORKS in capsys.readouterr().out
    assert space.snapshot() == {}
    assert not space.report.exists()


BadRow = tuple[str, str, Any]


@pytest.mark.parametrize(
    "bad",
    [
        (BOOKS, "num_pages", "many"),
        (BOOKS, "num_pages", "12.5"),
        (BOOKS, "num_pages", "007"),
        (BOOKS, "is_ebook", "maybe"),
        (BOOKS, "is_ebook", "yes"),
        (BOOKS, "series", ["x"]),
        (BOOKS, "series", ["12.5"]),
        (BOOKS, "authors", [{"author_id": "x", "role": ""}]),
        (GENRES, "genres", {"fiction": "x"}),
        (INTERACTIONS, "date_added", "yesterday"),
        (INTERACTIONS, "read_at", "Thu Dec 31 23:30:00 -0800 12015"),
        (INTERACTIONS, "read_at", "Thu Dec 31 23:30:00 later 2015"),
        (INTERACTIONS, "rating", 4.5),
    ],
    ids=lambda bad: f"{bad[1]}={bad[2]}",
)
def test_ac6_a_bad_value_stops_the_run(
    tmp_path: Path, graph: Graph, bad: BadRow
) -> None:
    space = workspace(tmp_path)
    assert space.run(graph) == 0
    before, report = space.snapshot(), space.report.read_bytes()
    file, field, value = bad
    rows = [*graph[file][:-1], graph[file][-1] | {field: value}]
    assert space.run(graph | {file: rows}) == 1
    assert space.snapshot() == before
    assert space.report.read_bytes() == report


def test_ac6_a_missing_row_stops_the_run(tmp_path: Path, graph: Graph) -> None:
    space = workspace(tmp_path)
    files = synthetic.write_graph(graph, space.raw)
    path = space.raw / WORKS
    path.write_bytes(path.read_bytes() + b"\n")  # A line, but not a row.
    files = [
        RawFile(f.name, path.stat().st_size, sha256(path)) if f.name == WORKS else f
        for f in files
    ]
    assert ingest.main(files, space.raw, space.out, space.report) == 1
    assert space.snapshot() == {}


def test_a_failed_swap_puts_the_earlier_tables_back(
    tmp_path: Path, graph: Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = workspace(tmp_path)
    assert space.run(graph) == 0
    before = space.snapshot()
    rename = Path.rename

    def refuse(self: Path, target: Path) -> Path:
        if self.name == "ingest.new":
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", refuse)
    monkeypatch.setattr(ingest, "RENAME_SECONDS", 0.2)
    assert space.run(graph) == 1
    assert space.snapshot() == before


def test_a_brief_refusal_does_not_lose_the_run(
    tmp_path: Path, graph: Graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows does this for a moment after files are written."""
    space = workspace(tmp_path)
    assert space.run(graph) == 0
    rename = Path.rename
    refused: list[str] = []

    def refuse_twice(self: Path, target: Path) -> Path:
        if refused.count(self.name) < 2:
            refused.append(self.name)
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", refuse_twice)
    assert space.run(graph | {INTERACTIONS: graph[INTERACTIONS][1:]}) == 0
    assert refused == ["ingest", "ingest", "ingest.new", "ingest.new"]
    assert len(space.rows("interactions")) == len(graph[INTERACTIONS]) - 1


def test_ac7_ac8_running_twice(tmp_path: Path, graph: Graph) -> None:
    def raw() -> dict[str, tuple[bytes, int]]:
        return {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in space.raw.iterdir()
        }

    space = workspace(tmp_path)
    files = synthetic.write_graph(graph, space.raw)
    before = raw()

    def tables() -> dict[str, list[str]]:
        assert ingest.main(files, space.raw, space.out, space.report) == 0
        return {table: ordered(space.rows(table)) for table in SOURCES}

    assert tables() == tables()
    assert raw() == before
    assert [path.name for path in space.out.parent.iterdir()] == ["ingest"]

    # The only row added in the year 101 is gone, and so is its partition.
    assert (space.out / "interactions" / "year_added=101").exists()
    assert space.run(graph | {INTERACTIONS: graph[INTERACTIONS][1:]}) == 0
    assert not (space.out / "interactions" / "year_added=101").exists()
    assert len(space.rows("interactions")) == len(graph[INTERACTIONS]) - 1


def test_ac9_manifest(done: Workspace, graph: Graph) -> None:
    manifest = json.loads((done.out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["raw_files"] == [
        {"file": path.name, "sha256": sha256(path)}
        for path in [done.raw / name for name in graph]
    ]
    assert len(manifest["git_commit"]) == 40
    assert isinstance(manifest["uncommitted_changes"], bool)
    assert manifest["duckdb_version"] == duckdb.__version__
    assert manifest["memory_limit"] == "12GB"
    tables = {table["table"]: table for table in manifest["tables"]}
    assert set(tables) == set(SOURCES)
    with duckdb.connect() as db:
        for name, table in tables.items():
            assert table["rows"] == len(graph[SOURCES[name]])
            described = db.execute(f"describe from {relation(done.out, name)}")
            assert table["columns"] == [
                {"name": row[0], "type": row[1]} for row in described.fetchall()
            ]
            paths = [done.out / f"{name}.parquet"]
            if name == "interactions":
                paths = list((done.out / name).rglob("*.parquet"))
            assert table["bytes"] == sum(path.stat().st_size for path in paths)


def test_every_real_field_is_kept_or_left_out_on_purpose() -> None:
    """The generator can't show this, because it could miss a field too."""
    schemas = json.loads(PROBE.read_text(encoding="utf-8"))["schemas"]
    graph = synthetic.make_graph()
    for table, file in SOURCES.items():
        real = {row["field"] for row in schemas if row["file"] == file}
        assert set(ingest.TABLES[table].columns) == real - DROPPED
        assert set(graph[file][0]) == real


def empty(column: str, kind: str) -> str:
    return f"len({column}) = 0" if kind.endswith("[]") else f"{column} is null"


@pytest.mark.live
@pytest.mark.parametrize("table", SOURCES)
def test_ac12_real_tables_match_the_probe(table: str) -> None:
    out = ROOT / "data" / "interim" / "ingest"
    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    file = SOURCES[table]
    [rows] = [row["rows"] for row in probe["files"] if row["file"] == file]
    shares = {
        row["field"]: row["empty"]
        for row in probe["schemas"]
        if row["file"] == file and row["field"] not in DROPPED
    }
    with duckdb.connect() as db:
        db.execute("set memory_limit = '8GB'")
        source = relation(out, table)
        kinds = {r[0]: r[1] for r in db.execute(f"describe from {source}").fetchall()}
        columns = ", ".join(f"avg(({empty(f, kinds[f])})::int)" for f in shares)
        [found] = db.execute(f"select count(*), {columns} from {source}").fetchall()
    assert found[0] == rows
    assert dict(zip(shares, found[1:], strict=True)) == pytest.approx(shares, abs=1e-6)
