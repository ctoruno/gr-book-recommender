"""AC16, AC17 and AC20: the committed report, the real tables, and the page."""

import json
import tomllib
from itertools import pairwise
from pathlib import Path
from typing import Any

import clean
import duckdb
import pytest

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
PAGE = ROOT / "site" / "dist" / "docs" / "data" / "index.html"
TABLES = ROOT / "data" / "interim" / "clean"
STEPS = ["all", "with_a_work", "language", "one_read_per_work"]
FIELDS = [
    *("title", "title_without_series", "description", "authors", "series"),
    *("num_pages", "publication_year", "genres", "tags"),
]


def load(name: str) -> dict[str, Any]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_ac16_report_adds_up_and_holds_only_aggregates() -> None:
    report = load("clean.json")
    assert set(report) == {"steps", "filled", "shelf_names", "top_tags"}
    steps = report["steps"]
    assert [row["step"] for row in steps] == STEPS
    for row in steps:
        assert set(row) == {"step", "works", "editions", "reads"}
        assert all(isinstance(row[k], int) for k in ("works", "editions", "reads"))
    for before, after in pairwise(steps):
        assert all(before[k] >= after[k] for k in ("works", "editions", "reads"))
    ingested = {row["table"]: row["rows"] for row in load("ingest.json")["tables"]}
    assert steps[0]["works"] == ingested["works"]
    assert steps[0]["editions"] == ingested["books"]
    assert steps[0]["reads"] == load("data-probe.json")["dates"]["reads"]

    assert [row["field"] for row in report["filled"]] == FIELDS
    for row in report["filled"]:
        assert set(row) == {"field", "works"} and 0 < row["works"] <= 1

    tags = tomllib.loads(clean.TAGS.read_text(encoding="utf-8"))
    names = report["shelf_names"]
    assert set(names) == {"reviewed", "kept", "tags", "shelvings_covered"}
    assert names["tags"] == len(tags)
    assert names["kept"] == sum(len(group) for group in tags.values())
    assert names["reviewed"] > names["kept"]
    assert 0 < names["shelvings_covered"] < 1

    assert len(report["top_tags"]) == 30
    for row in report["top_tags"]:
        assert set(row) == {"tag", "works"} and row["tag"] in tags


@pytest.mark.live
def test_ac17_real_tables() -> None:
    steps = {row["step"]: row for row in load("clean.json")["steps"]}
    assert steps["all"]["reads"] == 112_131_203
    reads = f"read_parquet('{TABLES.as_posix()}/reads/*/*.parquet')"
    with duckdb.connect() as db:
        db.execute("set memory_limit = '8GB'")
        db.execute(f"create view works as from '{TABLES.as_posix()}/works.parquet'")
        db.execute(f"create view reads as from {reads}")
        [works] = db.execute(
            "select count(*), count(distinct work_id) from works"
        ).fetchall()
        assert works == (1_285_209, 1_285_209)
        [(rows,)] = db.execute("select count(*) from reads").fetchall()
        assert rows == steps["one_read_per_work"]["reads"]
        # Compare hashes instead of text, so 100 million pairs fit in memory. Two
        # different pairs could only look the same by a 1 in 3,000 accident.
        [(pairs,)] = db.execute(
            "select count(distinct hash(user_id, work_id)) from reads"
        ).fetchall()
        assert pairs == rows
        [(orphans,)] = db.execute(
            "select count(*) from reads anti join works using (work_id)"
        ).fetchall()
        assert orphans == 0


@pytest.mark.site
def test_ac20_page_shows_the_report() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html
    report = load("clean.json")

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    steps = table("What is left after each step")
    for row in report["steps"]:
        for key in ("works", "editions", "reads"):
            assert f"{row[key]:,}" in steps
    filled = table("How many works have each field")
    for row in report["filled"]:
        assert f"{row['works'] * 100:.1f}%" in filled
    tags = table("The most common tags")
    for row in report["top_tags"]:
        assert row["tag"] in tags and f"{row['works']:,}" in tags
    assert f"{report['shelf_names']['reviewed']:,}" in html
