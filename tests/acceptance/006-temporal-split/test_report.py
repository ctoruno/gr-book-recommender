"""AC16, AC17 and AC19: the committed report, the real tables, and the page."""

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest

from grbookrec.data import windows

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
PAGE = ROOT / "site" / "dist" / "docs" / "data" / "index.html"
INTERIM = ROOT / "data" / "interim"
CUTOFF = [
    *("reads", "users", "works", "core_reads", "core_users", "core_works"),
    *("rounds", "catalog_works"),
]
COUNTS = ["reads", "targets", "readers", "readers_with_5_reads"]
SHARES = ["in_catalog", "too_few_ratings", "never_read"]


def load(name: str) -> dict[str, Any]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_ac16_report_adds_up_and_holds_only_aggregates() -> None:
    report = load("split.json")
    assert set(report) == {"cutoffs", "windows"}
    cutoffs = report["cutoffs"]
    assert [row["window"] for row in cutoffs] == ["validation", "B", "C"]
    for row in cutoffs:
        assert set(row) == {"window", *CUTOFF}
        assert all(isinstance(row[key], int) for key in CUTOFF)
        for key in ("reads", "users", "works"):
            assert 0 < row[f"core_{key}"] < row[key]
        assert 0 < row["catalog_works"] < row["works"]
    validation, b, c = cutoffs
    for key in ("reads", "users", "works", "core_reads", "catalog_works"):
        assert validation[key] < b[key] < c[key]
    assert c["reads"] < load("clean.json")["steps"][-1]["reads"]

    # Window C has no row here: nothing about its reads is reported yet.
    assert [row["window"] for row in report["windows"]] == ["validation", "B"]
    for row, start, end in zip(report["windows"], cutoffs, cutoffs[1:], strict=False):
        assert set(row) == {"window", *COUNTS, *SHARES}
        assert all(isinstance(row[key], int) for key in COUNTS)
        assert row["reads"] == end["reads"] - start["reads"]
        assert row["reads"] > row["targets"] > row["readers"]
        assert row["readers"] > row["readers_with_5_reads"] > 0
        assert sum(row[key] for key in SHARES) == pytest.approx(1, abs=2e-6)


@pytest.mark.live
@pytest.mark.parametrize("window", ["validation", "B", "C"])
def test_ac17_real_tables(window: str) -> None:
    report = load("split.json")
    [cutoff] = [row for row in report["cutoffs"] if row["window"] == window]
    folder = (INTERIM / "split" / window).as_posix()
    with duckdb.connect() as db:
        db.execute("set memory_limit = '8GB'")
        db.execute("set preserve_insertion_order = false")

        def one(sql: str) -> tuple[Any, ...]:
            [row] = db.execute(sql).fetchall()
            return row

        works = f"""
            select sum(reads), count(*), count(distinct work_id),
                count(*) filter (in_core), count(*) filter (in_catalog)
            from '{folder}/works.parquet'
        """
        users = f"""
            select sum(reads), count(*), count(distinct user_id),
                count(*) filter (in_core)
            from '{folder}/users.parquet'
        """
        assert one(works) == (
            *(cutoff["reads"], cutoff["works"], cutoff["works"]),
            *(cutoff["core_works"], cutoff["catalog_works"]),
        )
        assert one(users) == (
            *(cutoff["reads"], cutoff["users"], cutoff["users"]),
            cutoff["core_users"],
        )
        core = windows.history(db, window, core_only=True, interim=INTERIM)
        core.create_view("loaded")
        # Hashes take less memory than text. Two different users could only look the
        # same by a 1 in 10 million accident.
        db.execute("""
            create temp table core as
            select hash(user_id) as user_id, work_id from loaded
        """)
        for key in ("user", "work"):
            assert one(f"""
                select sum(reads), count(*), min(reads) >= 5
                from (select count(*) as reads from core group by {key}_id)
            """) == (cutoff["core_reads"], cutoff[f"core_{key}s"], True)
        if window == "C":
            return
        [row] = [row for row in report["windows"] if row["window"] == window]
        windows.history(db, window, interim=INTERIM).create_view("history")
        windows.targets(db, window, interim=INTERIM).create_view("targets")
        found = one("select count(*), count(distinct user_id) from targets")
        assert found == (row["targets"], row["readers"])
        # Compare hashes instead of text, to save memory. Two different pairs could
        # only look the same by a 1 in 10,000 accident.
        assert one("""
            select count(*) from (select hash(user_id, work_id) as pair from history)
            semi join (select hash(user_id, work_id) as pair from targets) using (pair)
        """) == (0,)


@pytest.mark.site
def test_ac19_page_shows_the_report() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="Done"' in html
    report = load("split.json")

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    known = table("What was known at each cutoff")
    for row in report["cutoffs"]:
        for key in CUTOFF:
            if key != "rounds":
                assert f"{row[key]:,}" in known
    asked = table("What each window asks a model to predict")
    for row in report["windows"]:
        for key in COUNTS:
            assert f"{row[key]:,}" in asked
    reachable = table("Where the books to predict stood at the cutoff")
    for row in report["windows"]:
        for key in SHARES:
            assert f"{row[key] * 100:.1f}%" in reachable
