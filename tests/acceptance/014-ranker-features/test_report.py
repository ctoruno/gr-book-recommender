"""AC15, AC17 and AC19: the committed file, the real tables, and the page."""

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest
import ranker_features as pipeline

from grbookrec.features import ranking

ROOT = Path(__file__).parents[3]
REPORT = ROOT / "site" / "src" / "data" / "ranker-features.json"
PAGE = ROOT / "site" / "dist" / "docs" / "ranking" / "index.html"
INTERIM = ROOT / "data" / "interim"
QUESTIONS = {
    "same_series": "series_books > 0",
    "next_in_series": "series_step = 1",
    "same_author": "author_books > 0",
}


def test_ac15_the_report_describes_the_tables(made: Any) -> None:
    report = pipeline.RankerFeatures.load(made.report)
    assert len(report.lists) == 2 * 2
    for row in report.lists:
        table = f"{{features_{row.version.replace('-', '_')}_training}}"
        names = pipeline.names(row.version)
        assert list(row.filled) == names
        shares = ", ".join(f"avg((not isnan({name}))::int)" for name in names)
        asked = ", ".join(
            f"avg(({answer})::int), avg((grade > 0)::int) filter ({answer}), "
            f"(count(*) filter (grade > 0 and {answer}))/(count(*) filter (grade > 0))"
            for answer in QUESTIONS.values()
        )
        [found] = made.rows(f"""
            select count(*), avg((grade > 0)::int), {shares}, {asked}
            from {table} where profile = '{row.profile}'
        """)
        assert [q.question for q in row.questions] == list(QUESTIONS)
        ours = [row.candidates, row.hit_rate, *row.filled.values()]
        for question in row.questions:
            ours += [question.yes, question.hit_rate, question.share_of_hits]
        assert ours == pytest.approx(list(found), abs=1e-6)


def test_ac15_the_committed_report() -> None:
    report = pipeline.RankerFeatures.load(REPORT)
    kinds = {(row.version, row.profile) for row in report.lists}
    assert len(kinds) == len(report.lists) == 4
    for row in report.lists:
        assert list(row.filled) == pipeline.names(row.version)
        gaps = {name for name, share in row.filled.items() if share < 1}
        explained = {name for name, reason in ranking.FEATURES.items() if reason}
        if row.profile == "full":
            # Some readers give no ratings. A visitor always does.
            explained |= {"closest_rating", "mean_rating"}
        assert gaps <= explained
    text = REPORT.read_text(encoding="utf-8")
    for word in ("user_id", "work_id", '"reader"', "description", '"C"'):
        assert word not in text


@pytest.mark.live
@pytest.mark.parametrize("part", ["training", "tuning"])
@pytest.mark.parametrize("version", ["with-tags", "without-tags"])
def test_ac17_the_real_rows_are_those_of_the_candidates(
    version: str, part: str
) -> None:
    ours, theirs = (
        f"'{(INTERIM / folder / version / part).as_posix()}.parquet'"
        for folder in ("ranker-features", "ranking")
    )
    columns = "reader, profile, work_id, rank, score, grade, already_read"
    # A sum of hashes doesn't depend on the order, and needs no memory.
    query = f"""
        select count(*), sum(hash(reader, profile, work_id, rank::int, score, grade,
            already_read)) from (select {columns} from {{}})
    """
    [one] = duckdb.execute(query.format(ours)).fetchall()
    [other] = duckdb.execute(query.format(theirs)).fetchall()
    assert one[0] > 7_000_000
    assert one == other


@pytest.mark.live
@pytest.mark.parametrize("version", ["with-tags", "without-tags"])
def test_ac17_the_real_values_come_out_again(version: str) -> None:
    table = (INTERIM / "ranker-features" / version / "tuning.parquet").as_posix()
    demo = (INTERIM / "evaluation" / "B" / "demo.parquet").as_posix()
    with duckdb.connect() as db:
        facts = pipeline.load_facts(db, version, INTERIM)
        db.execute(f"""
            create table picked as select distinct reader from '{table}'
            where profile = 'demo' order by md5_number_lower('ac17:' || reader)
            limit 200
        """)
        rows = db.sql(f"""
            select reader, work_id, {", ".join(facts.names)} from '{table}'
            semi join picked using (reader) where profile = 'demo' order by reader, rank
        """).fetchnumpy()
        books = db.sql(f"""
            select reader, work_id, rating from '{demo}' semi join picked using (reader)
        """).fetchnumpy()
        # Two books that everybody knows are in one series.
        famous = db.sql(f"""
            select min(work_id) from
            '{(INTERIM / "clean" / "works.parquet").as_posix()}'
            semi join catalog using (work_id)
            where title in ('The Hunger Games (The Hunger Games, #1)',
                'Catching Fire (The Hunger Games, #2)') group by title
        """).fetchall()
    assert len(famous) == 2
    one, other = facts.series[np.searchsorted(facts.works, [w for (w,) in famous])]
    assert set(one) & set(other) - {-1}
    readers = np.unique(rows["reader"])
    assert len(readers) == 200
    for reader in readers:
        own, listed = books["reader"] == reader, rows["reader"] == reader
        found = ranking.describe(
            facts,
            books["work_id"][own],
            books["rating"][own],
            rows["work_id"][listed],
            rows["score"][listed],
            rows["rank"][listed],
        )
        table_rows = np.column_stack([rows[name][listed] for name in facts.names])
        np.testing.assert_array_equal(found, table_rows)


@pytest.mark.site
def test_ac19_page_shows_the_figures() -> None:
    assert PAGE.exists(), "No built site. Run `npm run build --prefix site` first."
    html = PAGE.read_text(encoding="utf-8")
    assert 'data-page-status="In progress"' in html
    start = html.index('id="questions-about-a-pair"')
    section = html[start : html.index("<h2", start)]
    for row in pipeline.RankerFeatures.load(REPORT).lists:
        if row.version == "with-tags":
            assert f"{row.hit_rate * 100:.1f}%" in section
            for question in row.questions:
                for share in (question.yes, question.hit_rate, question.share_of_hits):
                    assert f"{share * 100:.1f}%" in section
    assert "tags, genres, titles, descriptions and series" in section
    assert "late 2017" in section
