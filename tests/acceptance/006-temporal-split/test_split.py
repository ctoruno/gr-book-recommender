"""AC1-AC15: cutoffs, filters, loading and the lock on window C, on made-up reads."""

import json
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any

import clean
import duckdb
import ingest
import pytest
import split
import synthetic
from synthetic import INTERACTIONS, WORKS, Graph, Row

from grbookrec.data import windows
from grbookrec.data.raw import sha256

NAMES = ["validation", "B", "C"]
VIEW = ["user_id", "work_id", "rating", "event_date"]
Read = tuple[str, int, int, str, bool]


def read(
    user: str, work: int, day: str = "2015-01-01", rating: int = 0, bulk: bool = False
) -> Read:
    return user, work, rating, day, bulk


@dataclass
class Workspace:
    """The folders of one run. `clean` can be made by hand or by the real pipeline."""

    root: Path

    @property
    def interim(self) -> Path:
        return self.root / "interim"

    @property
    def clean(self) -> Path:
        return self.interim / "clean"

    @property
    def out(self) -> Path:
        return self.interim / "split"

    @property
    def report(self) -> Path:
        return self.root / "split.json"

    @property
    def log(self) -> Path:
        return self.root / "log.jsonl"

    def write_clean(self, reads: Iterable[Read], note: str = "") -> None:
        """Write the reads table of 005 by hand."""
        self.clean.mkdir(parents=True, exist_ok=True)
        rows = list(reads)
        with duckdb.connect() as db:
            db.execute(
                "create table reads (user_id varchar, work_id int, rating tinyint, "
                "event_date date, bulk_import boolean)"
            )
            db.executemany("insert into reads values (?, ?, ?, ?, ?)", rows)
            db.execute(
                f"copy (select *, year(event_date) as year from reads) "
                f"to '{(self.clean / 'reads').as_posix()}' "
                "(format parquet, partition_by (year), overwrite true)"
            )
        manifest = {"note": note, "tables": [{"table": "reads", "rows": len(rows)}]}
        (self.clean / "manifest.json").write_text(json.dumps(manifest))

    def split(self) -> int:
        return split.main(self.clean, self.out, self.report)

    def run(self, reads: Iterable[Read]) -> None:
        self.write_clean(reads)
        assert self.split() == 0

    def run_from_raw(self, graph: Graph) -> None:
        raw, tables = self.root / "raw", self.interim / "ingest"
        files = synthetic.write_graph(graph, raw)
        assert ingest.main(files, raw, tables, self.root / "ingest.json") == 0
        assert clean.main(tables, self.clean, self.root / "clean.json") == 0
        assert self.split() == 0

    def table(self, window: str, name: str) -> list[Row]:
        path = (self.out / window / f"{name}.parquet").as_posix()
        with duckdb.connect() as db:
            return rows_of(db.sql(f"from '{path}'"))

    def works(self, window: str) -> dict[int, Row]:
        return {row["work_id"]: row for row in self.table(window, "works")}

    def users(self, window: str) -> dict[str, Row]:
        return {row["user_id"]: row for row in self.table(window, "users")}

    def history(self, window: str, core_only: bool = False) -> list[Row]:
        with duckdb.connect() as db:
            return rows_of(
                windows.history(db, window, core_only=core_only, interim=self.interim)
            )

    def targets(self, window: str) -> list[Row]:
        with duckdb.connect() as db:
            return rows_of(windows.targets(db, window, interim=self.interim))

    def known_before(self, window: str) -> dict[str, list[str]]:
        """Everything a model may know, as text, in an order that never changes."""
        return {
            "works": sorted(map(repr, self.table(window, "works"))),
            "users": sorted(map(repr, self.table(window, "users"))),
            "history": sorted(map(repr, self.history(window))),
            "core history": sorted(map(repr, self.history(window, core_only=True))),
        }


def rows_of(relation: duckdb.DuckDBPyRelation) -> list[Row]:
    return [dict(zip(relation.columns, r, strict=True)) for r in relation.fetchall()]


def pairs(rows: Iterable[Row]) -> set[tuple[str, int]]:
    return {(row["user_id"], row["work_id"]) for row in rows}


def files(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(folder)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def space(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


# No future data


def shelved(user: str, book_id: str, added: date, read_at: date | None = None) -> Row:
    def written(day: date) -> str:
        return synthetic.date_text(datetime(day.year, day.month, day.day, 12))

    return {
        "user_id": user,
        "book_id": book_id,
        "review_id": "",
        "is_read": True,
        "rating": 4,
        "review_text_incomplete": "",
        "date_added": written(added),
        "date_updated": written(added),
        "read_at": written(read_at) if read_at else "",
        "started_at": "",
    }


def busy_graph() -> Graph:
    """The synthetic graph, plus works popular enough to enter the catalog over time."""
    graph = synthetic.make_graph()
    popular = [row["best_book_id"] for row in graph[WORKS][5:25]]
    for number in range(150):
        day = date(2014, 6, 1) + timedelta(days=8 * number)
        graph[INTERACTIONS] += [
            shelved(f"fan-{number}", book_id, day)
            for book_id in popular[number % 5 : number % 5 + 8]
        ]
    return graph


def event_date(row: Row) -> date:
    days = [
        datetime.strptime(row[name][:20] + row[name][-4:], "%a %b %d %H:%M:%S %Y")
        for name in ("date_added", "read_at")
        if row[name]
    ]
    return max(days).date()


def change_the_future(graph: Graph, cutoff: date) -> Graph:
    """Remove, re-rate and move later interactions, and add new ones."""
    rng, changed = Random(1), deepcopy(graph)
    kept = []
    for row in changed[INTERACTIONS]:
        if event_date(row) >= cutoff:
            action = rng.choice(["remove", "rate", "move"])
            if action == "remove":
                continue
            if action == "rate":
                row["rating"] = 5 - row["rating"]
            else:
                later = event_date(row) + timedelta(days=rng.randrange(1, 90))
                moved = shelved("", "", later)
                row |= {name: moved[name] for name in ("date_added", "read_at")}
        kept.append(row)
    books = [row["best_book_id"] for row in graph[WORKS]]
    for number in range(80):
        kept += [shelved(f"new-{number}", b, cutoff) for b in books[number:][:12]]
    # Added on one early day but finished later: it turns that day into a bulk import.
    early = next(row for row in kept if event_date(row) < cutoff and row["is_read"])
    mine = {row["book_id"] for row in kept if row["user_id"] == early["user_id"]}
    day = datetime.strptime(early["date_added"][4:10], "%b %d")
    added = date(int(early["date_added"][-4:]), day.month, day.day)
    kept += [
        shelved(early["user_id"], b, added, cutoff) for b in books if b not in mine
    ][:25]
    return changed | {INTERACTIONS: kept}


@pytest.fixture(scope="module")
def busy(tmp_path_factory: pytest.TempPathFactory) -> tuple[Workspace, Graph]:
    """One run from raw files. Tests must not change it."""
    graph = busy_graph()
    done = Workspace(tmp_path_factory.mktemp("busy"))
    done.run_from_raw(graph)
    return done, graph


@pytest.mark.parametrize("window", NAMES)
def test_ac1_the_future_changes_nothing(
    window: str, busy: tuple[Workspace, Graph], space: Workspace
) -> None:
    before, graph = busy
    space.run_from_raw(change_the_future(graph, windows.WINDOWS[window].start))
    known = before.known_before(window)
    assert space.known_before(window) == known
    # The comparison means nothing if the tables are empty or the change did nothing.
    works = before.works(window).values()
    assert any(w["in_catalog"] for w in works) and any(w["in_core"] for w in works)
    assert not all(w["in_core"] for w in works) and known["core history"]
    if window != "C":
        assert space.targets(window) != before.targets(window)


def test_ac2_borders(space: Workspace) -> None:
    days = {
        1: "2015-10-31",
        2: "2015-11-01",
        3: "2015-12-31",
        4: "2016-01-01",
        5: "2016-12-31",
        6: "2017-01-01",
        7: "2017-10-31",
        8: "2017-11-01",
    }
    space.run([read("a", work, day) for work, day in days.items()])
    expected = {
        "validation": ({1}, {2, 3}),
        "B": ({1, 2, 3}, {4, 5}),
        "C": ({1, 2, 3, 4, 5}, {6, 7}),
    }
    for window, (earlier, inside) in expected.items():
        assert {r["work_id"] for r in space.history(window)} == earlier
        assert set(space.works(window)) == earlier
        assert space.users(window)["a"]["reads"] == len(earlier)
        with windows.reporting_run("test", log=space.log):
            assert {r["work_id"] for r in space.targets(window)} == inside


def test_ac3_no_bulk_import_column(space: Workspace) -> None:
    space.run([read("a", 1), read("a", 2, "2016-05-01")])
    for window in NAMES:
        for table in ("works", "users"):
            assert "bulk_import" not in space.table(window, table)[0]
    with duckdb.connect() as db:
        history = windows.history(db, "B", interim=space.interim)
        core = windows.history(db, "B", core_only=True, interim=space.interim)
        targets = windows.targets(db, "B", interim=space.interim)
        assert history.columns == core.columns == targets.columns == VIEW


# Aggregates and filters


def test_ac4_aggregates(space: Workspace) -> None:
    space.run(
        [
            *(read("a", 1, rating=5), read("b", 1, rating=4), read("c", 1, rating=0)),
            read("d", 1, "2016-01-01", rating=1),
            read("a", 2, rating=0),
        ]
    )
    works = space.works("B")
    assert set(works[1]) == {
        *("work_id", "reads", "ratings", "average_rating", "rating_variance"),
        *("in_core", "in_catalog"),
    }
    assert (works[1]["reads"], works[1]["ratings"]) == (3, 2)
    assert (works[1]["average_rating"], works[1]["rating_variance"]) == (4.5, 0.25)
    assert (works[2]["reads"], works[2]["ratings"]) == (1, 0)
    assert works[2]["average_rating"] is None and works[2]["rating_variance"] is None
    # With the later rating of 1, the average is 10 / 3 and the variance 26 / 9.
    later = space.works("C")[1]
    assert later["average_rating"] == pytest.approx(10 / 3)
    assert later["rating_variance"] == pytest.approx(26 / 9)


def test_ac5_core_repeats_until_stable(space: Workspace) -> None:
    core = [read(f"u{user}", work) for user in range(6) for work in range(1, 7)]
    # `few` has 4 reads. Without it, work 9 has 4, and then `edge` has 4 too.
    chain = [read(f"u{user}", 9) for user in range(3)]
    chain += [read("few", work) for work in (1, 2, 3, 9)]
    chain += [read("edge", work) for work in (1, 2, 3, 4, 9)]
    space.run(core + chain)
    assert {w for w, row in space.works("B").items() if row["in_core"]} == set(
        range(1, 7)
    )
    users = {u for u, row in space.users("B").items() if row["in_core"]}
    assert users == {f"u{user}" for user in range(6)}
    # Counts still cover every read, not only the core.
    assert space.works("B")[1]["reads"] == 8 and space.works("B")[9]["reads"] == 5
    [cutoff] = [
        row
        for row in json.loads(space.report.read_text())["cutoffs"]
        if row["window"] == "B"
    ]
    assert cutoff["rounds"] == 3


def test_ac5_core_on_a_busy_graph(busy: tuple[Workspace, Graph]) -> None:
    space, _ = busy
    for window in NAMES:
        core = space.history(window, core_only=True)
        for key, table in (
            ("user_id", space.users(window)),
            ("work_id", space.works(window)),
        ):
            counts: dict[Any, int] = {}
            for row in core:
                counts[row[key]] = counts.get(row[key], 0) + 1
            assert min(counts.values()) >= 5
            assert set(counts) == {k for k, row in table.items() if row["in_core"]}


def test_ac6_catalog_counts_ratings(space: Workspace) -> None:
    rows = [read(f"u{n}", 49, rating=3) for n in range(49)]
    rows += [read(f"u{n}", 50, rating=3) for n in range(50)]
    rows += [read(f"u{n}", 51, rating=3 if n else 0) for n in range(50)]
    rows.append(read("late", 49, "2016-01-01", rating=3))
    space.run(rows)
    assert {w for w, r in space.works("B").items() if r["in_catalog"]} == {50}
    assert {w for w, r in space.works("C").items() if r["in_catalog"]} == {49, 50}


# Loading


def test_ac7_bulk_imports_are_history_only(space: Workspace) -> None:
    space.run(
        [
            *(read("a", 1, bulk=True), read("a", 2)),
            *(read("a", 3, "2015-11-05", bulk=True), read("a", 4, "2015-11-05")),
            *(read("a", 5, "2016-03-01", bulk=True), read("a", 6, "2016-03-01")),
        ]
    )
    assert pairs(space.history("B")) == {("a", n) for n in (1, 2, 3, 4)}
    assert pairs(space.targets("validation")) == {("a", 4)}
    assert pairs(space.targets("B")) == {("a", 6)}


def test_ac8_targets_keep_everybody(space: Workspace) -> None:
    space.run([read("old", 1), read("new", 777, "2016-03-01", rating=2)])
    assert space.targets("B") == [
        {
            "user_id": "new",
            "work_id": 777,
            "rating": 2,
            "event_date": date(2016, 3, 1),
        }
    ]


def test_ac9_core_history(busy: tuple[Workspace, Graph]) -> None:
    space, _ = busy
    for window in NAMES:
        users, works = space.users(window), space.works(window)
        everything = space.history(window)
        expected = [
            row
            for row in everything
            if users[row["user_id"]]["in_core"] and works[row["work_id"]]["in_core"]
        ]
        core = space.history(window, core_only=True)
        assert sorted(map(repr, core)) == sorted(map(repr, expected))
        assert 0 < len(core) < len(everything)


def test_ac10_refuses_other_clean_tables(space: Workspace) -> None:
    space.write_clean([read("a", 1), read("a", 2, "2016-01-01")])
    with pytest.raises(ValueError, match="split.py"):
        space.history("B")
    assert space.split() == 0
    assert space.history("B") and space.targets("B")
    space.write_clean([read("a", 1), read("a", 3, "2016-01-01")], note="rebuilt")
    for load in (space.history, space.targets):
        with pytest.raises(ValueError, match="split.py"):
            load("B")


# Window C


def test_ac11_window_c_is_locked(space: Workspace) -> None:
    space.run([read("a", 1), read("a", 2, "2017-03-01")])
    with pytest.raises(PermissionError, match="reporting_run"):
        space.targets("C")
    assert not space.log.exists()
    with windows.reporting_run("test", log=space.log):
        assert pairs(space.targets("C")) == {("a", 2)}
    with pytest.raises(PermissionError, match="reporting_run"):
        space.targets("C")
    # An error inside the run locks it again too.
    with pytest.raises(RuntimeError), windows.reporting_run("test", log=space.log):
        raise RuntimeError
    with pytest.raises(PermissionError, match="reporting_run"):
        space.targets("C")
    assert pairs(space.history("C")) == {("a", 1)}


def test_ac12_reporting_runs_are_logged(space: Workspace) -> None:
    space.run([read("a", 1), read("a", 2, "2017-03-01")])
    with windows.reporting_run("First look", log=space.log):
        assert pairs(space.targets("C")) == {("a", 2)}
    first = space.log.read_text(encoding="utf-8")
    with windows.reporting_run("Café ranking", log=space.log):
        pass
    text = space.log.read_text(encoding="utf-8")
    assert text.startswith(first)
    lines = [json.loads(line) for line in text.splitlines()]
    assert [line["purpose"] for line in lines] == ["First look", "Café ranking"]
    for line in lines:
        assert set(line) == {"date", "purpose", "git_commit", "uncommitted_changes"}
        assert date.fromisoformat(line["date"])
        assert len(line["git_commit"]) == 40
        assert isinstance(line["uncommitted_changes"], bool)
    for purpose in ("", "  "):
        with (
            pytest.raises(ValueError, match="purpose"),
            windows.reporting_run(purpose, log=space.log),
        ):
            pass
    assert space.log.read_text(encoding="utf-8") == text


# Records


def test_ac13_bad_input_changes_nothing(
    space: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    assert space.split() == 1
    assert "manifest.json is missing" in capsys.readouterr().out
    assert not space.out.exists()

    space.write_clean([read("a", 1), read("a", 2, "2016-01-01")])
    source = files(space.clean)
    assert space.split() == 0
    assert files(space.clean) == source

    done, report = files(space.out), space.report.read_bytes()
    next((space.clean / "reads").rglob("*2016*/*.parquet")).unlink()
    assert space.split() == 1
    assert "reads" in capsys.readouterr().out
    assert files(space.out) == done and space.report.read_bytes() == report
    names = sorted(path.name for path in space.interim.iterdir())
    assert names == ["clean", "split"]


def test_ac14_same_input_same_rows(busy: tuple[Workspace, Graph]) -> None:
    space, _ = busy
    before = {window: space.known_before(window) for window in NAMES}
    report = space.report.read_bytes()
    assert space.split() == 0
    assert {window: space.known_before(window) for window in NAMES} == before
    assert space.report.read_bytes() == report


def test_ac15_manifest(space: Workspace) -> None:
    space.run([read("a", 1, rating=3), read("b", 2), read("a", 2, "2016-01-01")])
    manifest = json.loads((space.out / "manifest.json").read_text())
    assert set(manifest) == {
        *("clean_manifest_sha256", "git_commit", "uncommitted_changes"),
        *("duckdb_version", "settings", "tables"),
    }
    assert manifest["clean_manifest_sha256"] == sha256(space.clean / "manifest.json")
    assert len(manifest["git_commit"]) == 40
    assert manifest["duckdb_version"] == duckdb.__version__
    assert manifest["settings"] == {
        "windows": {
            "validation": ["2015-11-01", "2015-12-31"],
            "B": ["2016-01-01", "2016-12-31"],
            "C": ["2017-01-01", "2017-10-31"],
        },
        "core_reads": 5,
        "catalog_ratings": 50,
        "memory_limit": split.MEMORY_LIMIT,
    }
    listed = [(table["window"], table["table"]) for table in manifest["tables"]]
    assert listed == [(w, table) for w in NAMES for table in ("works", "users")]
    for table in manifest["tables"]:
        path = space.out / table["window"] / f"{table['table']}.parquet"
        assert table["bytes"] == path.stat().st_size
        rows = space.table(table["window"], table["table"])
        assert table["rows"] == len(rows)
        with duckdb.connect() as db:
            found = db.sql(f"from '{path.as_posix()}'")
            assert table["columns"] == [
                {"name": name, "type": str(kind)}
                for name, kind in zip(found.columns, found.types, strict=True)
            ]
    assert not list(space.out.rglob("spill"))


def test_report_counts(space: Workspace) -> None:
    """The figures for the site, on reads small enough to count by hand."""
    rows = [read(f"u{n}", 1, rating=4) for n in range(50)]
    rows += [read("u0", work) for work in range(2, 6)]
    rows += [
        *(read("u0", 6, "2016-02-01"), read("u1", 2, "2016-02-01")),
        *(read("new", 1, "2016-02-01"), read("new", 7, "2016-02-01", bulk=True)),
        read("u0", 7, "2017-02-01"),
    ]
    space.run(rows)
    report = json.loads(space.report.read_text())
    assert [row["window"] for row in report["cutoffs"]] == NAMES
    assert [row["window"] for row in report["windows"]] == ["validation", "B"]
    assert report["cutoffs"][1] == {
        **{"window": "B", "reads": 54, "users": 50, "works": 5},
        **{"core_reads": 0, "core_users": 0, "core_works": 0},
        **{"rounds": 2, "catalog_works": 1},
    }
    assert report["windows"][1] == {
        **{"window": "B", "reads": 4, "targets": 3, "readers": 3},
        "readers_with_5_reads": 1,
        **{"in_catalog": 0.333333, "too_few_ratings": 0.333333},
        "never_read": 0.333333,
    }
