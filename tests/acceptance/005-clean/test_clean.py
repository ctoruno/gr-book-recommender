"""AC1-AC15: works, tags and reads, on small made-up graphs."""

import json
import re
import tomllib
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import clean
import duckdb
import ingest
import pytest
import synthetic
from synthetic import AUTHORS, BOOKS, GENRES, INTERACTIONS, WORKS, Graph, Row

from grbookrec.data.raw import sha256

TABLES = ["works", "editions", "reads"]
SNAPSHOTS = {
    *("average_rating", "ratings_count", "ratings_sum", "rating_dist"),
    *("reviews_count", "text_reviews_count", "books_count", "similar_books"),
}


@dataclass
class Workspace:
    """The folders of one run, from raw files to clean tables."""

    root: Path

    @property
    def tables(self) -> Path:
        return self.root / "interim" / "ingest"

    @property
    def out(self) -> Path:
        return self.root / "interim" / "clean"

    @property
    def report(self) -> Path:
        return self.root / "clean.json"

    def ingest(self, graph: Graph) -> None:
        files = synthetic.write_graph(graph, self.root / "raw")
        report = self.root / "ingest.json"
        assert ingest.main(files, self.root / "raw", self.tables, report) == 0

    def clean(self) -> int:
        return clean.main(self.tables, self.out, self.report)

    def run(self, graph: Graph) -> None:
        self.ingest(graph)
        assert self.clean() == 0

    def rows(self, table: str) -> list[Row]:
        with duckdb.connect() as db:
            result = db.execute(f"from {relation(self.out, table)}")
            names = [column[0] for column in result.description or []]
            return [dict(zip(names, row, strict=True)) for row in result.fetchall()]

    def works(self) -> dict[int, Row]:
        return {row["work_id"]: row for row in self.rows("works")}

    def everything(self) -> dict[str, list[str]]:
        """Every row as text, in an order that doesn't depend on the run."""
        return {table: sorted(map(repr, self.rows(table))) for table in TABLES}


def relation(out: Path, table: str) -> str:
    if table == "reads":
        pattern = (out / table / "*" / "*.parquet").as_posix()
        return f"read_parquet('{pattern}', hive_partitioning = true)"
    return f"'{(out / f'{table}.parquet').as_posix()}'"


def files(folder: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(folder)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


# Builders for graphs where every value matters. They fill in a neutral English book.


def book(book_id: int, work_id: int | str, **fields: Any) -> Row:
    lists: Row = {name: [] for name in ("series", "popular_shelves", "similar_books")}
    blank = {name: "" for name in synthetic.make_graph()[BOOKS][0]}
    base = {
        "book_id": str(book_id),
        "work_id": str(work_id),
        "title": f"Title {book_id}",
        "title_without_series": f"Title {book_id}",
        "language_code": "eng",
        "authors": [{"author_id": "1", "role": ""}],
    }
    return blank | lists | base | fields


def work(work_id: int, best_book_id: int, **fields: Any) -> Row:
    blank = {name: "" for name in synthetic.make_graph()[WORKS][0]}
    ids = {"work_id": str(work_id), "best_book_id": str(best_book_id)}
    return blank | ids | fields


def shelving(user: str, book_id: int, added: str, **fields: Any) -> Row:
    """A book somebody read. Dates are given as `2015-12-31` or `2015-12-31 23:30`."""
    for name in ("read_at", "date_updated"):
        if name in fields:
            fields[name] = written(fields[name])
    return {
        "user_id": user,
        "book_id": str(book_id),
        "review_id": "",
        "is_read": True,
        "rating": 0,
        "review_text_incomplete": "",
        "date_added": written(added),
        "date_updated": written(added),
        "read_at": "",
        "started_at": "",
    } | fields


def written(day: str) -> str:
    return synthetic.date_text(datetime.fromisoformat(day))


def shelves(**counts: int) -> list[Row]:
    """`shelves(sci_fi=3)` is the shelf `sci-fi`, used three times."""
    return [
        {"name": name.replace("_", "-"), "count": str(count)}
        for name, count in counts.items()
    ]


def graph_of(
    books: list[Row],
    works: list[Row],
    reads: Iterable[Row] = (),
    genres: dict[int, dict[str, int]] | None = None,
) -> Graph:
    base = synthetic.make_graph()
    reads = list(reads) or [shelving("someone", int(books[0]["book_id"]), "2015-01-01")]
    return base | {
        BOOKS: books,
        WORKS: works,
        GENRES: [
            {
                "book_id": b["book_id"],
                "genres": (genres or {}).get(int(b["book_id"]), {}),
            }
            for b in books
        ],
        INTERACTIONS: reads,
    }


@pytest.fixture
def space(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path)


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> tuple[Workspace, Graph]:
    """One run on the whole synthetic graph. Tests must not change it."""
    graph = synthetic.make_graph()
    done = Workspace(tmp_path_factory.mktemp("clean"))
    done.run(graph)
    return done, graph


# Works


def test_ac1_editions_become_one_work(space: Workspace) -> None:
    space.run(
        graph_of(
            [book(1, 10), book(2, 10), book(3, 30)],
            [work(10, 1), work(30, 3)],
            [shelving("a", 1, "2014-01-01"), shelving("b", 2, "2014-01-02")],
        )
    )
    assert sorted(space.works()) == [10, 30]
    pairs = {(row["book_id"], row["work_id"]) for row in space.rows("editions")}
    assert pairs == {(1, 10), (2, 10), (3, 30)}
    assert {(r["user_id"], r["work_id"]) for r in space.rows("reads")} == {
        ("a", 10),
        ("b", 10),
    }


def test_ac2_languages(space: Workspace) -> None:
    languages = {
        10: ["spa", "en-GB"],
        20: ["", ""],
        30: ["spa", "fre"],
        40: ["", "spa"],
        50: ["enm"],  # Middle English isn't English.
        60: ["eng"],
    }
    books = [
        book(work_id + n, work_id, language_code=code)
        for work_id, codes in languages.items()
        for n, code in enumerate(codes)
    ]
    books.append(book(99, "", language_code="eng"))
    space.run(
        graph_of(
            books,
            [work(work_id, work_id) for work_id in languages],
            [shelving("a", int(b["book_id"]), "2014-01-01") for b in books],
        )
    )
    assert sorted(space.works()) == [10, 20, 60]
    assert {row["book_id"] for row in space.rows("editions")} == {10, 11, 20, 21, 60}
    assert sorted(row["work_id"] for row in space.rows("reads")) == [10, 20, 60]


def test_ac3_each_field_comes_from_the_right_edition(space: Workspace) -> None:
    space.run(
        graph_of(
            [
                # The best edition is Spanish, so English ones come first.
                book(1, 10, language_code="spa", description="Hola", num_pages="100"),
                book(2, 10, language_code="", description="Unlabeled", num_pages="200"),
                book(4, 10, language_code="eng", description="", num_pages=""),
                book(3, 10, language_code="en-US", description="", title="First"),
                # The best edition comes first, unless it lacks the field.
                book(5, 20, description="Lower ID", num_pages="300"),
                book(6, 20, description="Best", num_pages="", title="Best title"),
                # The only description is in another language.
                book(7, 30, description=""),
                book(8, 30, language_code="fre", description="Bonjour"),
            ],
            [work(10, 1), work(20, 6), work(30, 7)],
        )
    )
    works = space.works()
    assert works[10]["title"] == "First"
    assert works[10]["description"] == "Unlabeled"
    assert works[10]["num_pages"] == 200
    assert works[20]["title"] == "Best title"
    assert works[20]["description"] == "Best"
    assert works[20]["num_pages"] == 300
    assert works[30]["description"] is None


def test_ac4_authors_pages_and_years(space: Workspace) -> None:
    def author(number: int, role: str = "") -> Row:
        return {"author_id": str(number), "role": role}

    editors = [author(5, "Editor"), author(4, "Editor"), author(5, "Introduction")]
    books = [
        book(1, 10, authors=[author(3, "Translator"), author(2), author(1)]),
        book(2, 20, authors=editors, num_pages="0"),
        book(3, 20, num_pages="250"),
        book(4, 30, publication_year="65535", authors=[]),
        book(5, 40, publication_year="1999"),
        book(6, 40, publication_year="1950"),
        book(7, 40, publication_year="201"),
        book(8, 50, publication_year="2001"),
        book(9, 60, publication_year="2003"),
    ]
    works = [
        work(10, 1, original_publication_year="-400"),
        work(20, 2, original_publication_year="2018"),
        work(30, 4),
        work(40, 5),
        work(50, 8, original_publication_year="1980"),
        work(60, 9, original_publication_year="2019"),
    ]
    graph = graph_of(books, works)
    space.run(graph)
    names = {int(row["author_id"]): row["name"] for row in graph[AUTHORS]}
    found = space.works()

    def named(*numbers: int) -> list[Row]:
        return [{"author_id": number, "name": names[number]} for number in numbers]

    assert found[10]["authors"] == named(2, 1)
    assert found[20]["authors"] == named(5, 4)
    assert found[30]["authors"] == []
    assert found[10]["num_pages"] is None
    assert found[20]["num_pages"] == 250
    years = {work_id: row["publication_year"] for work_id, row in found.items()}
    assert years == {10: -400, 20: 2018, 30: None, 40: 1950, 50: 1980, 60: 2003}


# Tags


def test_ac5_only_reviewed_names_become_tags(space: Workspace) -> None:
    dropped = shelves(to_read=900, owned=80, read_in_2016=70, favorites=60, zzz_mine=50)
    space.run(
        graph_of(
            [
                book(1, 10, popular_shelves=[*dropped, *shelves(mystery=1)]),
                book(2, 20, popular_shelves=[*dropped, {"name": "", "count": "3"}]),
            ],
            [work(10, 1), work(20, 2)],
        )
    )
    works = space.works()
    assert works[10]["tags"] == [{"name": "mystery", "share": 1.0}]
    assert works[20]["tags"] == []


def test_ac5_the_tag_list() -> None:
    tags = tomllib.loads(clean.TAGS.read_text(encoding="utf-8"))
    names = [name for group in tags.values() for name in group]
    assert len(names) == len(set(names))
    for name in [*tags, *names]:
        assert re.fullmatch(r"[a-z0-9_-]+", name)
    # Words for plans, copies, dates and opinions, as whole parts of a name.
    bookkeeping = {
        *("read", "reads", "tbr", "own", "owned", "buy", "wish", "wishlist"),
        *("kindle", "ebook", "ebooks", "audiobook", "audiobooks", "library", "arc"),
        *("favorite", "favorites", "favourites", "star", "stars", "shelf", "dnf"),
        *("netgalley", "borrowed", "bought", "challenge", "currently", "finished"),
    }
    allowed = {"read-aloud", "read-alouds", "rock-star", "rock-stars"}
    for name in {*tags, *names} - allowed:
        assert bookkeeping.isdisjoint(name.split("-")), name
        assert not re.search(r"\b20[0-9]{2}\b", name), name


def test_ac6_shares(space: Workspace) -> None:
    same = shelves(to_read=500, sci_fi=30, scifi=10, mystery=40)
    genres = {"fiction": 90, "romance": 10}
    space.run(
        graph_of(
            [
                book(1, 10, popular_shelves=same),
                book(2, 10, popular_shelves=same),
                # The highest count of each tag, whichever edition has it.
                book(3, 20, popular_shelves=shelves(sci_fi=30, scifi=30, mystery=1)),
                book(4, 20, popular_shelves=shelves(sci_fi=50, mystery=20)),
            ],
            [work(10, 1), work(20, 3)],
            genres={1: genres, 2: genres, 3: {"fiction": 1}, 4: {"romance": 3}},
        )
    )
    works = space.works()
    assert works[10]["tags"] == [
        {"name": "mystery", "share": 0.5},
        {"name": "science-fiction", "share": 0.5},
    ]
    assert works[20]["tags"] == [
        {"name": "science-fiction", "share": 0.75},
        {"name": "mystery", "share": 0.25},
    ]
    assert works[10]["genres"] == [
        {"name": "fiction", "share": 0.9},
        {"name": "romance", "share": 0.1},
    ]
    assert works[20]["genres"] == [
        {"name": "romance", "share": 0.75},
        {"name": "fiction", "share": 0.25},
    ]


def test_ac7_the_size_of_a_count_is_not_visible(
    space: Workspace, full: tuple[Workspace, Graph]
) -> None:
    done, graph = full
    graph = deepcopy(graph)
    for row in graph[BOOKS]:
        for shelf in row["popular_shelves"]:
            shelf["count"] = str(int(shelf["count"]) * 10)
    for row in graph[GENRES]:
        row["genres"] = {name: n * 10 for name, n in row["genres"].items()}
    space.run(graph)
    assert any(row["tags"] for row in done.rows("works"))
    assert any(row["genres"] for row in done.rows("works"))
    assert space.everything() == done.everything()


# Reads


def test_ac8_a_shelved_book_is_not_a_read(space: Workspace) -> None:
    space.run(
        graph_of(
            [book(1, 10, popular_shelves=shelves(to_read=9)), book(2, 20)],
            [work(10, 1), work(20, 2)],
            [
                shelving("a", 1, "2014-01-01", is_read=False),
                shelving("b", 1, "2014-01-01", is_read=False, read_at="2014-02-01"),
                shelving("a", 2, "2014-01-01"),
            ],
        )
    )
    assert [(r["user_id"], r["work_id"]) for r in space.rows("reads")] == [("a", 20)]


def test_ac9_event_dates(space: Workspace) -> None:
    space.run(
        graph_of(
            [book(1, 10)],
            [work(10, 1)],
            [
                shelving("later", 1, "2014-12-30", read_at="2015-01-02"),
                shelving("earlier", 1, "2014-12-30", read_at="2013-01-02"),
                shelving("missing", 1, "2014-12-31 23:30", date_updated="2016-05-05"),
            ],
        )
    )
    rows = space.rows("reads")
    assert {row["user_id"]: row["event_date"] for row in rows} == {
        "later": date(2015, 1, 2),
        "earlier": date(2014, 12, 30),
        "missing": date(2014, 12, 31),
    }
    assert all(row["year"] == row["event_date"].year for row in rows)
    folders = {path.name for path in (space.out / "reads").iterdir()}
    assert folders == {"year=2014", "year=2015"}


def test_ac10_bulk_imports(space: Workspace) -> None:
    books = [book(n, n) for n in range(1, 23)]
    books[0]["language_code"] = "spa"
    day = "2014-03-01"
    reads = [
        # Twenty, counting one in Spanish. The time of day doesn't matter.
        *(shelving("twenty", n, f"{day} {n:02}:15") for n in range(1, 21)),
        shelving("twenty", 21, "2014-03-02"),
        # Nineteen, and one that was only shelved.
        *(shelving("nineteen", n, day) for n in range(2, 21)),
        shelving("nineteen", 21, day, is_read=False),
        # The day it was added counts, not the day it was finished.
        *(shelving("slow", n, day, read_at=f"2015-01-{n:02}") for n in range(2, 22)),
    ]
    space.run(graph_of(books, [work(n, n) for n in range(1, 23)], reads))
    marked = defaultdict(set)
    for row in space.rows("reads"):
        marked[row["user_id"]].add((row["work_id"], row["bulk_import"]))
    assert marked["twenty"] == {(n, True) for n in range(2, 21)} | {(21, False)}
    assert marked["nineteen"] == {(n, False) for n in range(2, 21)}
    assert marked["slow"] == {(n, True) for n in range(2, 22)}


def test_ac11_the_earliest_read_is_kept(space: Workspace) -> None:
    books = [book(1, 10), book(2, 10), book(3, 10)]
    first = shelving("a", 2, "2014-01-01", rating=3)
    later = shelving("a", 1, "2016-01-01", rating=5)
    ties = [
        shelving("tie", 1, "2014-01-01", rating=0),
        shelving("tie", 2, "2014-01-01", rating=4),
        shelving("tie", 3, "2014-01-01", rating=2),
    ]

    def kept(*reads: Row) -> dict[str, tuple[int, date]]:
        space.run(graph_of(books, [work(10, 1)], [*reads, *ties]))
        rows = space.rows("reads")
        assert len(rows) == 2
        return {row["user_id"]: (row["rating"], row["event_date"]) for row in rows}

    expected = {"a": (3, date(2014, 1, 1)), "tie": (4, date(2014, 1, 1))}
    assert kept(later, first) == expected
    assert kept(first) == expected
    assert kept(first, later | {"rating": 1}) == expected


def test_reads_match_the_same_rules_in_python(full: tuple[Workspace, Graph]) -> None:
    """AC2 and AC8-AC11 together, over the whole synthetic graph."""
    done, graph = full

    def day(text: str) -> date:
        return datetime.strptime(text, "%a %b %d %H:%M:%S %z %Y").date()

    languages = defaultdict(list)
    for row in graph[BOOKS]:
        languages[row["work_id"]].append(row["language_code"])
    kept = {
        work_id
        for work_id, codes in languages.items()
        if work_id
        and (not any(codes) or any(c == "eng" or c.startswith("en-") for c in codes))
    }
    work_of = {row["book_id"]: row["work_id"] for row in graph[BOOKS]}
    best: dict[tuple[str, str], tuple[date, int, int]] = {}
    reads = [row for row in graph[INTERACTIONS] if row["is_read"]]
    for row in reads:
        key = (row["user_id"], work_of[row["book_id"]])
        if key[1] not in kept:
            continue
        when = day(row["date_added"])
        if row["read_at"]:
            when = max(when, day(row["read_at"]))
        candidate = (when, -row["rating"], int(row["book_id"]))
        best[key] = min(best.get(key, candidate), candidate)
    assert len(best) < sum(work_of[r["book_id"]] in kept for r in reads) < len(reads)
    assert {
        (row["user_id"], row["work_id"], row["event_date"], row["rating"])
        for row in done.rows("reads")
    } == {(u, int(w), when, -minus) for (u, w), (when, minus, _) in best.items()}
    assert len(done.rows("reads")) == len(best)
    assert set(done.works()) == {int(work_id) for work_id in kept}


# Safety and records


def test_ac12_snapshots_never_reach_the_output(
    space: Workspace, full: tuple[Workspace, Graph]
) -> None:
    done, graph = full
    graph = deepcopy(graph)
    values = {"average_rating": "1.23", "rating_dist": "x", "similar_books": ["7"]}
    for file in (BOOKS, WORKS, AUTHORS):
        for row in graph[file]:
            row |= {k: values.get(k, "777") for k in SNAPSHOTS & set(row)}
    space.run(graph)
    assert space.everything() == done.everything()
    manifest = json.loads((done.out / "manifest.json").read_text(encoding="utf-8"))
    for table in manifest["tables"]:
        for column in table["columns"]:
            assert column["name"] not in SNAPSHOTS
            assert "count" not in column["type"]


def test_ac13_unusable_input(
    space: Workspace, full: tuple[Workspace, Graph], capsys: pytest.CaptureFixture[str]
) -> None:
    assert space.clean() == 1
    assert "ingest" in capsys.readouterr().out
    assert not space.out.exists() and not space.report.exists()

    space.run(full[1])
    before, report = files(space.out), space.report.read_bytes()
    parts = sorted((space.tables / "interactions").rglob("*.parquet"))
    for path, name in [
        (parts[-1], "interactions"),
        (space.tables / "works.parquet", "works"),
        (space.tables / "manifest.json", "manifest"),
    ]:
        content = path.read_bytes()
        path.unlink()
        capsys.readouterr()
        assert space.clean() == 1
        assert name in capsys.readouterr().out
        assert files(space.out) == before
        assert space.report.read_bytes() == report
        path.write_bytes(content)

    # A manifest that doesn't list one of the tables.
    manifest = space.tables / "manifest.json"
    listed = json.loads(manifest.read_text(encoding="utf-8"))
    listed["tables"] = [t for t in listed["tables"] if t["table"] != "genres"]
    manifest.write_text(json.dumps(listed), encoding="utf-8")
    assert space.clean() == 1
    assert "genres" in capsys.readouterr().out
    assert files(space.out) == before
    names = sorted(path.name for path in space.out.parent.iterdir())
    assert names == ["clean", "ingest"]


def test_ac13_ac14_running_twice(
    space: Workspace, full: tuple[Workspace, Graph]
) -> None:
    done, graph = full
    space.ingest(graph)
    before = files(space.tables)
    assert space.clean() == 0
    first = space.everything()
    assert space.clean() == 0
    assert space.everything() == first == done.everything()
    assert files(space.tables) == before
    assert space.report.read_bytes() == done.report.read_bytes()

    # Only one read is from the year 101 in this graph. Its partition goes with it.
    old = [shelving("old", 5, "0101-03-04")]
    space.run(graph | {INTERACTIONS: [*graph[INTERACTIONS][1:], *old]})
    had = (space.out / "reads" / "year=101").exists()
    space.run(graph | {INTERACTIONS: graph[INTERACTIONS][1:]})
    assert had and not (space.out / "reads" / "year=101").exists()


def test_ac15_manifest(full: tuple[Workspace, Graph]) -> None:
    done, _ = full
    manifest = json.loads((done.out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ingest_manifest_sha256"] == sha256(done.tables / "manifest.json")
    assert manifest["tags_sha256"] == sha256(clean.TAGS)
    assert len(manifest["git_commit"]) == 40
    assert isinstance(manifest["uncommitted_changes"], bool)
    assert manifest["duckdb_version"] == duckdb.__version__
    assert manifest["settings"] == {
        "bulk_import_books": 20,
        "first_edition_year": 1000,
        "last_year": 2018,
        "memory_limit": "12GB",
    }
    assert [table["table"] for table in manifest["tables"]] == TABLES
    with duckdb.connect() as db:
        for table in manifest["tables"]:
            source = relation(done.out, table["table"])
            assert table["rows"] == len(done.rows(table["table"])) > 0
            described = db.execute(f"describe from {source}").fetchall()
            assert table["columns"] == [
                {"name": row[0], "type": row[1]} for row in described
            ]
            paths = [done.out / f"{table['table']}.parquet"]
            if table["table"] == "reads":
                paths = list((done.out / "reads").rglob("*.parquet"))
            assert table["bytes"] == sum(path.stat().st_size for path in paths)


def test_ac16_the_report_matches_the_tables(full: tuple[Workspace, Graph]) -> None:
    done, graph = full
    report = json.loads(done.report.read_text(encoding="utf-8"))
    steps = report["steps"]
    works = done.rows("works")
    assert steps[0] == {
        "step": "all",
        "works": len(graph[WORKS]),
        "editions": len(graph[BOOKS]),
        "reads": sum(row["is_read"] for row in graph[INTERACTIONS]),
    }
    for before, after in pairwise(steps):
        assert all(before[key] >= after[key] for key in ("works", "editions", "reads"))
    assert steps[-1] == {
        "step": "one_read_per_work",
        "works": len(works),
        "editions": len(done.rows("editions")),
        "reads": len(done.rows("reads")),
    }
    for row in report["filled"]:
        filled = sum(work[row["field"]] not in (None, []) for work in works)
        assert row["works"] == pytest.approx(filled / len(works), abs=1e-6)
    counts = defaultdict(int)
    for row in works:
        for tag in row["tags"]:
            counts[tag["name"]] += 1
    assert {r["tag"]: r["works"] for r in report["top_tags"]} == dict(counts)
