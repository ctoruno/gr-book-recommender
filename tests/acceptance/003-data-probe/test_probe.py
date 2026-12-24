"""AC6-AC9 and AC11-AC13: the figures in the report, on made-up rows."""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import probe
import pytest

ROOT = Path(__file__).parents[3]
MARK = "zebra"
RULES = ["added", "updated", "read_only", "read_else_added", "later"]


def date(day: str) -> str:
    """Write 2016-12-31 the way the dataset does. Leave anything else as it is."""
    if len(day) != 10:
        return day
    return datetime.fromisoformat(day).strftime("%a %b %d 23:30:00 -0800 %Y")


def book(
    number: int, work: str, language: str, title: str, series: int, description: str
) -> dict[str, Any]:
    return {
        "book_id": f"{MARK}-b{number}",
        "work_id": f"{MARK}-{work}" if work else "",
        "language_code": language,
        "title": f"{MARK} {title}",
        "series": [f"{MARK}-s{n}" for n in range(series)],
        "description": description and f"{MARK} {description}",
    }


BOOKS = [
    book(1, "w1", "eng", "First (Saga, #1)", 1, "text"),
    book(2, "w1", "", "First", 1, ""),
    book(3, "w2", "", "Alone", 0, "text"),
    book(4, "w3", "spa", "Segundo (Saga, #2.5)", 2, "text"),
    book(5, "", "en-US", "No work", 0, "text"),
]


def row(
    user: int,
    number: int,
    added: str,
    updated: str,
    read: str = "",
    started: str = "",
    is_read: bool = True,
) -> dict[str, Any]:
    return {
        "user_id": f"{MARK}-u{user}",
        "book_id": f"{MARK}-b{number}",
        "review_id": f"{MARK}-r",
        "is_read": is_read,
        "rating": 4,
        "review_text_incomplete": "",
        "date_added": date(added),
        "date_updated": date(updated),
        "read_at": date(read),
        "started_at": date(started),
    }


# 27 reads by 3 users, and one book that was only shelved.
ROWS = [
    row(1, 1, "2010-01-01", "2012-01-01", "2009-01-01", "2008-01-01"),
    row(1, 2, "2013-02-01", "2013-02-01"),
    row(1, 3, "2013-02-01", "2013-03-01"),
    row(1, 4, "2013-05-01", "2015-05-01"),
    row(1, 5, "2014-02-01", "2014-02-20", "2014-03-01", "2014-03-02"),
    row(1, 1, "2015-07-01", "2015-07-01"),
    row(2, 1, "2016-01-02", "2016-01-01", "sometime"),
    *[row(3, 1, "2017-01-01", "2017-01-01", "2005-06-01")] * 4,
    row(3, 1, "2017-01-01", "2017-01-01", "2019-01-01"),
    *[row(3, 1, "2017-01-01", "2017-01-01")] * 15,
    row(4, 1, "2001-01-01", "2017-12-31", is_read=False),
]


def write_raw(raw: Path, rows: list[dict[str, Any]]) -> None:
    raw.mkdir(parents=True)
    content = {
        "goodreads_books": BOOKS,
        "goodreads_book_authors": [{"author_id": f"{MARK}-a", "name": MARK}],
        "goodreads_book_works": [{"work_id": f"{MARK}-w1", "original_title": MARK}],
        "goodreads_book_series": [{"series_id": f"{MARK}-s0", "title": MARK}],
        "goodreads_book_genres_initial": [
            {"book_id": f"{MARK}-b1", "genres": {"fiction": 3}},
            {"book_id": f"{MARK}-b2", "genres": {}},
        ],
        "goodreads_interactions_dedup": rows,
    }
    for name, lines in content.items():
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (raw / f"{name}.json").write_text(text, encoding="utf-8")


def run(folder: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_raw(folder / "raw", rows)
    return probe.run(folder / "raw", folder / "work", lambda: 123)


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run(tmp_path_factory.mktemp("probe"), ROWS)


def by(rows: list[dict[str, Any]], first: str, *more: str) -> dict[Any, Any]:
    """Index rows by one or more of their fields."""
    keys = [first, *more]
    return {
        tuple(row[k] for k in keys) if more else row[first]: {
            k: v for k, v in row.items() if k not in keys
        }
        for row in rows
    }


def share(count: int, total: int) -> Any:
    return pytest.approx(count / total, abs=1e-6)


def test_ac6_files_and_schemas(report: dict[str, Any]) -> None:
    files = by(report["files"], "file")
    assert files["goodreads_books.json"]["rows"] == 5
    assert files["goodreads_interactions_dedup.json"]["rows"] == 28
    assert len(files) == 6

    schemas = by(report["schemas"], "file", "field")
    books = "goodreads_books.json"
    assert schemas[books, "language_code"] == {"type": "text", "empty": share(2, 5)}
    assert schemas[books, "series"] == {"type": "list", "empty": share(2, 5)}
    genres = schemas["goodreads_book_genres_initial.json", "genres"]
    assert genres == {"type": "object", "empty": share(1, 2)}
    interactions = "goodreads_interactions_dedup.json"
    assert schemas[interactions, "is_read"] == {"type": "boolean", "empty": 0}
    assert schemas[interactions, "rating"] == {"type": "number", "empty": 0}
    # Reads and unread shelves both count here: 19 + 1 rows have no read date.
    assert schemas[interactions, "read_at"] == {"type": "text", "empty": share(20, 28)}


def test_ac6_v1_dates(report: dict[str, Any]) -> None:
    dates = report["dates"]
    assert dates["reads"] == 27
    assert dates["last_update"] == "2017-12-31"
    fields = by(dates["fields"], "field")
    assert fields["read_at"] == {
        "missing": share(19, 27),
        "unparsed": share(1, 27),
        "before_2007": share(4, 27),
        "after_last_update": share(1, 27),
    }
    assert fields["started_at"]["missing"] == share(25, 27)
    assert set(fields["date_added"].values()) == {0}
    assert set(fields["date_updated"].values()) == {0}
    assert dates["order"] == {
        "started_after_read": share(1, 27),
        "added_after_updated": share(1, 27),
        "read_after_updated": share(2, 27),
        "read_before_added": share(5, 27),
    }


def test_ac6_v1_uncertainty(report: dict[str, Any]) -> None:
    # 19 reads without a read date, and one whose read date can't be parsed.
    assert report["uncertainty"] == {
        "reads": 20,
        "same_day": share(17, 20),
        "same_year": share(2, 20),
        "different_year": share(1, 20),
    }


def test_ac6_v2_bulk_imports(report: dict[str, Any]) -> None:
    assert by(report["bulk_imports"], "books_in_a_day") == {
        20: {"reads": share(20, 27), "users": share(1, 3), "with_read_at": 0.25},
        50: {"reads": 0, "users": 0, "with_read_at": None},
        100: {"reads": 0, "users": 0, "with_read_at": None},
    }


def test_ac6_v3_volume(report: dict[str, Any]) -> None:
    years = by(report["reads_per_year"], "period")
    assert list(years) == [
        "before 2007",
        *[str(year) for year in range(2007, 2018)],
        "after 2017",
    ]
    counts = {
        rule: {period: row[rule] for period, row in years.items() if row[rule]}
        for rule in RULES
    }
    assert counts == {
        "added": {"2010": 1, "2013": 3, "2014": 1, "2015": 1, "2016": 1, "2017": 20},
        "updated": {"2012": 1, "2013": 2, "2014": 1, "2015": 2, "2016": 1, "2017": 20},
        "read_only": {"before 2007": 4, "2009": 1, "2014": 1, "after 2017": 1},
        "read_else_added": {
            "before 2007": 4,
            "2009": 1,
            "2013": 3,
            "2014": 1,
            "2015": 1,
            "2016": 1,
            "2017": 15,
            "after 2017": 1,
        },
        "later": {
            "2010": 1,
            "2013": 3,
            "2014": 1,
            "2015": 1,
            "2016": 1,
            "2017": 19,
            "after 2017": 1,
        },
    }
    months = by(report["reads_per_month"], "period")
    assert len(months) == 11 * 12 + 2
    assert months["2013-02"]["added"] == 2 and months["2013-05"]["added"] == 1


def test_ac6_v3_windows(report: dict[str, Any]) -> None:
    windows = by(report["windows"], "rule", "year")
    assert list(windows) == [(r, year) for r in RULES for year in range(2013, 2018)]
    assert windows["added", 2013] == {"reads": 3, "users": 1, "returning_users": 0}
    # User 1 has exactly 5 reads added before 2015, but only 4 updated before it.
    assert windows["added", 2015] == {"reads": 1, "users": 1, "returning_users": 1}
    assert windows["updated", 2015] == {"reads": 2, "users": 1, "returning_users": 0}
    # User 3's books read in 2005 were all added in 2017, so none came earlier.
    assert windows["later", 2017] == {"reads": 19, "users": 1, "returning_users": 0}
    assert windows["added", 2017] == {"reads": 20, "users": 1, "returning_users": 0}
    assert windows["read_only", 2016] == {"reads": 0, "users": 0, "returning_users": 0}


def test_ac6_v4_missing_and_language(report: dict[str, Any]) -> None:
    assert by(report["missing"], "field") == {
        "language_code": {"books": share(2, 5), "reads": share(2, 27)},
        "work_id": {"books": share(1, 5), "reads": share(1, 27)},
        "description": {"books": share(1, 5), "reads": share(1, 27)},
        "series": {"books": share(2, 5), "reads": share(2, 27)},
    }
    assert by(report["languages"], "code") == {
        "eng": {"books": 1, "reads": 23},
        "en-US": {"books": 1, "reads": 1},
        "spa": {"books": 1, "reads": 1},
        "other": {"books": 0, "reads": 0},
    }
    assert by(report["language_options"], "option") == {
        "english_edition": {"works": 2, "books": 3, "reads": 25},
        "english_or_uncoded": {"works": 3, "books": 4, "reads": 26},
        "all": {"works": 4, "books": 5, "reads": 27},
    }


def test_ac6_v5_series(report: dict[str, Any]) -> None:
    assert report["series"] == {
        "in_a_series": share(3, 5),
        "in_several_series": share(1, 5),
        "with_position_in_title": share(2, 3),
    }


def test_v6_disk(report: dict[str, Any]) -> None:
    disk = report["disk"]
    assert disk["raw_bytes"] == sum(file["bytes"] for file in report["files"])
    assert disk["open_library_bytes"] == 123
    assert disk["probe_parquet_bytes"] > 0 and disk["free_bytes"] > 0


def test_ac7_each_rule_uses_its_own_date(tmp_path: Path) -> None:
    rows = [
        row(1, 1, "2010-06-01", "2012-06-01", "2009-06-01", "2008-06-01"),
        row(2, 1, "2011-06-01", "2013-06-01"),
    ]
    years = by(run(tmp_path, rows)["reads_per_year"], "period")
    found = {r: [year for year in years if years[year][r]] for r in RULES}
    assert found == {
        "added": ["2010", "2011"],
        "updated": ["2012", "2013"],
        "read_only": ["2009"],
        "read_else_added": ["2009", "2011"],
        "later": ["2010", "2011"],
    }


def test_ac8_dates_keep_the_day_as_written(tmp_path: Path) -> None:
    day = "2015-12-31"  # Written as 23:30 -0800, which is already 2016 in UTC.
    report = run(tmp_path, [row(1, 1, day, day, day, day)])
    months = by(report["reads_per_month"], "period")
    assert months["2015-12"] == dict.fromkeys(RULES, 1)


def test_ac9_no_row_content_reaches_the_report(report: dict[str, Any]) -> None:
    assert MARK not in json.dumps(report).lower()


def test_ac11_ac12_same_figures_and_raw_files_untouched(tmp_path: Path) -> None:
    def snapshot() -> dict[str, tuple[bytes, int]]:
        files = (tmp_path / "raw").iterdir()
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}

    first = run(tmp_path, ROWS)
    before = snapshot()
    second = probe.run(tmp_path / "raw", tmp_path / "work", lambda: 456)
    assert snapshot() == before
    for result in (first, second):
        del result["disk"]["free_bytes"], result["disk"]["open_library_bytes"]
    assert first == second


@pytest.mark.live
def test_ac13_real_files(tmp_path: Path) -> None:
    committed = json.loads(probe.REPORT.read_text(encoding="utf-8"))
    start = time.perf_counter()
    report = probe.run(ROOT / "data" / "raw", tmp_path / "work", lambda: 0)
    print(f"probe took {time.perf_counter() - start:.0f}s")
    shutil.rmtree(tmp_path / "work")  # 1.6 GB, which pytest would keep.
    assert by(report["files"], "file")["goodreads_interactions_dedup.json"]["rows"] > 0
    for result in (committed, report):
        del result["disk"]["free_bytes"], result["disk"]["open_library_bytes"]
    assert report == committed
