"""AC2, AC15, AC17 and AC19: the committed file, the real tables, and the page."""

from pathlib import Path
from typing import Any

import duckdb
import pytest
import ranker_data as pipeline
import retrieval

ROOT = Path(__file__).parents[3]
DATA = ROOT / "site" / "src" / "data"
REPORT = DATA / "ranker-data.json"
PAGE = ROOT / "site" / "dist" / "docs" / "ranking" / "index.html"
INTERIM = ROOT / "data" / "interim"


def test_ac15_the_report_counts_the_tables(made: Any) -> None:
    report = pipeline.RankerData.load(made.report)
    assert len(report.lists) == 2 * 4
    for row in report.lists:
        table = f"{{{row.part}_{row.version.replace('-', '_')}}}"
        [found] = made.rows(f"""
            select count(distinct reader), count(*), count(*) filter (grade = 0),
                count(*) filter (grade = 1), count(*) filter (grade = 2),
                count(*) filter (grade = 3)
            from {table} where profile = '{row.profile}'
        """)
        grades = (row.grade_0, row.grade_1, row.grade_2, row.grade_3)
        assert found == (row.readers_kept, row.candidates, *grades)
        [(drawn,)] = made.rows(f"""
            select count(*) from {{drawn}}
            where part = '{row.part}' and profile = '{row.profile}'
        """)
        assert drawn == row.readers_drawn
        if row.part == "tuning":
            [found] = made.rows(f"""
                select count(*), count(*) filter (already_read),
                    count(*) filter (rank <= 10),
                    count(*) filter (rank <= 10 and already_read),
                    count(*) filter (rank <= 10 and grade > 0)
                from {table} where profile = '{row.profile}'
            """)
            assert found == (
                row.listed,
                row.already_read,
                row.listed_top_10,
                row.already_read_top_10,
                row.hits_top_10,
            )


def test_ac15_the_committed_report() -> None:
    report = pipeline.RankerData.load(REPORT)
    config = pipeline.load_config(pipeline.CONFIG)
    assert report.seed == config.seed
    assert report.settings == config.data
    drawn = {
        (row.part, row.profile): row.readers_drawn
        for row in report.lists
        if row.version == "with-tags"
    }
    assert drawn["training", "full"] + drawn["training", "demo"] == 120_000
    # AC2, on the real readers.
    assert abs(drawn["training", "demo"] - 0.4 * 120_000) <= 1
    assert drawn["tuning", "full"] == 20_000
    text = REPORT.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", "description", '"C"'):
        assert word not in text


def test_ac15_the_chosen_retriever_is_used() -> None:
    chosen = retrieval.MultiInterest.load(DATA / "multi-interest.json").chosen
    assert pipeline.VERSIONS["with-tags"] == chosen


@pytest.mark.live
@pytest.mark.parametrize("profile", ["full", "demo"])
@pytest.mark.parametrize("version", ["with-tags", "without-tags"])
def test_ac17_recall_is_that_of_the_evaluation(version: str, profile: str) -> None:
    folder = INTERIM / "ranking"
    scores = INTERIM / "results" / pipeline.VERSIONS[version] / f"B-{profile}.parquet"
    [(ours, theirs, readers)] = duckdb.execute(f"""
        with drawn as (
            select reader from '{(folder / "readers.parquet").as_posix()}'
            where part = 'tuning' and profile = '{profile}'
        ), hits as (
            select reader, count(*) filter (grade > 0) as hits
            from '{(folder / version / "tuning.parquet").as_posix()}'
            where profile = '{profile}' group by 1
        ), asked as (
            select reader, count(*) as asked from
            '{(INTERIM / "evaluation" / "B" / "targets.parquet").as_posix()}' group by 1
        )
        select avg(coalesce(hits, 0) / asked), avg(recall_at_200), count(*)
        from drawn join asked using (reader) left join hits using (reader)
        join '{scores.as_posix()}' using (reader)
    """).fetchall()
    assert readers > 19_000
    assert ours == pytest.approx(theirs, abs=0.0001)


@pytest.mark.site
def test_ac19_page_shows_the_figures() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html
    start = html.index('id="grading-the-past"')
    section = html[start : html.index("<h2", start)]
    for row in pipeline.RankerData.load(REPORT).lists:
        if row.version == "with-tags":
            numbers = [row.readers_drawn, row.readers_kept, row.candidates]
            for number in [*numbers, row.grade_1, row.grade_2, row.grade_3]:
                assert f"{number:,}" in section
        if row.part == "tuning":
            share = row.already_read_top_10 / row.listed_top_10
            assert f"{share * 100:.1f}%" in section
    assert "tags, genres, titles and descriptions" in section
    assert "late 2017" in section
