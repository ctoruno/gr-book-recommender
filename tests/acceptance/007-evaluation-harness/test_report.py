"""AC16, AC18 and AC20: the committed files, the real tables, and the page."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from grbookrec.data import windows
from grbookrec.eval.results import Evaluation, Interval, Results

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
EVALUATION, POPULARITY = DATA / "evaluation.json", DATA / "results" / "popularity.json"
PAGE = ROOT / "site" / "dist" / "docs" / "retrieval" / "index.html"
INTERIM = ROOT / "data" / "interim"


def test_ac16_committed_files_agree() -> None:
    evaluation, popularity = Evaluation.load(EVALUATION), Results.load(POPULARITY)
    names = ["validation", "B"]
    assert [row.window for row in evaluation.windows] == names
    assert [row.window for row in popularity.windows] == names
    for counts, results in zip(evaluation.windows, popularity.windows, strict=True):
        assert {row.slice: row.readers for row in results.slices} == {
            "all": counts.scored,
            "short_history": counts.short_history,
            "demo": counts.demo,
        }
        groups = counts.popularity_groups
        assert sum(row.books_to_predict for row in groups) == counts.books_to_predict
        assert [row.group for row in results.popularity_groups] == [
            row.group for row in groups
        ]
    for path in (EVALUATION, POPULARITY):
        text = path.read_text(encoding="utf-8")
        assert "user_id" not in text and "work_id" not in text


def broken(content: dict[str, Any], *path: str | int, value: Any) -> dict[str, Any]:
    """A copy with one value changed, or removed when the value is `...`."""
    copy = deepcopy(content)
    place: Any = copy
    for key in path[:-1]:
        place = place[key]
    if value is ...:
        del place[path[-1]]
    else:
        place[path[-1]] = value
    return copy


def test_ac16_schema_rejects_bad_values() -> None:
    results = json.loads(POPULARITY.read_text(encoding="utf-8"))
    recall = ("windows", 0, "slices", 0, "metrics", "recall_at_10")
    for path, value in [
        (("seed",), ...),
        (("user_id",), "someone"),
        ((*recall, "value"), 1.2),
        ((*recall, "low"), -0.1),
        ((*recall, "low"), 0.9),
        (("windows", 0, "window"), "C"),
    ]:
        with pytest.raises(ValidationError):
            Results.model_validate(broken(results, *path, value=value))
    counts = json.loads(EVALUATION.read_text(encoding="utf-8"))
    for path, value in [
        (("windows", 0, "scored"), ...),
        (("windows", 0, "scored"), 1),
        (("windows", 0, "share_in_catalog"), 1.5),
        (("windows", 0, "extra"), 1),
    ]:
        with pytest.raises(ValidationError):
            Evaluation.model_validate(broken(counts, *path, value=value))


@pytest.mark.live
def test_ac18_recall_worked_out_a_second_way() -> None:
    """A book's place is its overall rank, minus the excluded books above it."""
    name = "validation"
    tables = (INTERIM / "evaluation" / name).as_posix()
    works = (INTERIM / "split" / name / "works.parquet").as_posix()
    [reported] = [w for w in Results.load(POPULARITY).windows if w.window == name]
    slices = {row.slice: row for row in reported.slices}
    with duckdb.connect() as db:
        db.execute("set memory_limit = '8GB'")
        db.execute("set preserve_insertion_order = false")
        windows.history(db, name, interim=INTERIM).create_view("history")
        db.execute(f"""
            create view readers as from '{tables}/readers.parquet';
            create view targets as from '{tables}/targets.parquet';
            create view demo as from '{tables}/demo.parquet';
            create table popular as
            select work_id,
                row_number() over (order by coalesce(reads, 0) desc, work_id) as place
            from (select work_id from '{works}' where in_catalog)
            left join (
                select work_id, count(*) as reads from history
                where event_date >= '2015-08-01' group by 1
            ) using (work_id)
            order by place
        """)
        db.execute("""
            create table everything as select reader, work_id
            from history join readers using (user_id)
        """)
        for profile, source, slice_names in [
            ("full", "everything", ["all", "short_history"]),
            ("demo", "demo", ["demo"]),
        ]:
            db.execute(f"""
                create or replace table recalls as
                with excluded as (
                    select reader, place,
                        row_number() over (partition by reader order by place) as above
                    from {source} join popular using (work_id)
                ),
                asked as (
                    select targets.reader, place
                    from targets join popular using (work_id)
                    join readers using (reader) where has_demo or '{profile}' = 'full'
                )
                select asked.reader,
                    avg((asked.place - coalesce(above, 0) <= 10)::int) as r10,
                    avg((asked.place - coalesce(above, 0) <= 200)::int) as r200
                from asked asof left join excluded
                on asked.reader = excluded.reader and asked.place > excluded.place
                group by asked.reader
            """)
            for slice_name in slice_names:
                only = "where reads <= 7" if slice_name == "short_history" else ""
                [(count, r10, r200)] = db.sql(f"""
                    select count(*), avg(r10), avg(r200)
                    from recalls join readers using (reader) {only}
                """).fetchall()
                found = slices[slice_name]
                assert found.readers == count
                assert found.metrics.recall_at_10.value == pytest.approx(r10, abs=1e-6)
                assert found.metrics.recall_at_200.value == pytest.approx(
                    r200, abs=1e-6
                )


@pytest.mark.site
def test_ac20_page_shows_the_results() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html

    def table(caption: str) -> str:
        start = html.index(caption)
        return html[start : html.index("</table>", start)]

    def assert_shown(interval: Interval, place: str) -> None:
        assert f"{interval.value:.3f}" in place
        assert f"{interval.low:.3f}–{interval.high:.3f}" in place

    scored = table("Who we score")
    for row in Evaluation.load(EVALUATION).windows:
        for count in (row.readers, row.scored, row.books_to_predict):
            assert f"{count:,}" in scored
        assert f"{row.share_in_catalog * 100:.1f}%" in scored
    captions = {"validation": "at the end of 2015", "B": "in 2016"}
    for window in Results.load(POPULARITY).windows:
        recall = table(f"Recall {captions[window.window]}")
        for row in window.slices:
            assert f"{row.readers:,}" in recall
            for k in (10, 50, 100, 200):
                assert_shown(getattr(row.metrics, f"recall_at_{k}"), recall)
        if window.window == "B":
            order = table("The top of the list in 2016")
            for row in window.slices:
                assert_shown(row.metrics.ndcg_at_10, order)
                assert_shown(row.metrics.mrr, order)
                for share in (row.coverage_at_10, row.coverage_at_200):
                    assert f"{share * 100:.2f}%" in order
            groups = table("Recall@200 in 2016")
            for row in window.popularity_groups:
                assert_shown(row.recall_at_200, groups)
