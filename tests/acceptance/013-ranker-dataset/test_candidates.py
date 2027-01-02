"""AC5-AC10: the candidates, their grades and scores, and the books already read."""

from pathlib import Path
from typing import Any

import duckdb
import evaluation
import numpy as np
import pytest
import ranker_data as pipeline
import retrieval
import two_tower

from grbookrec.models.search import scores

VERSIONS = {
    "with_tags": "multi-interest",
    "without_tags": "multi-interest-without-tags",
}
BEFORE = "(from {reads} where event_date < '2016-01-01')"


def test_ac5_grades_of_a_small_example() -> None:
    with duckdb.connect() as db:
        db.execute("""
            create table found as from (values
                (1, 10, 1, 0.9), (1, 11, 2, 0.8), (1, 12, 3, 0.7), (1, 13, 4, 0.6),
                (1, 14, 5, 0.5), (2, 10, 1, 0.4)
            ) as t(reader, work_id, rank, score);
            create table targets as from (values
                (1, 10, 3), (1, 11, 2), (1, 12, 1), (2, 99, 3)
            ) as t(reader, work_id, grade);
            create table profile_full as from (values
                (1, 14, 5), (2, 11, 4)
            ) as t(reader, work_id, rating);
        """)
        pipeline.grade(db, "demo")
        rows = db.execute("""
            select reader, profile, work_id, rank, grade, already_read
            from graded order by reader, rank
        """).fetchall()
    assert rows == [
        (1, "demo", 10, 1, 3, False),
        (1, "demo", 11, 2, 2, False),
        (1, "demo", 12, 3, 1, False),
        (1, "demo", 13, 4, 0, False),
        (1, "demo", 14, 5, 0, True),
        (2, "demo", 10, 1, 0, False),
    ]


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("part", ["training", "tuning"])
def test_ac5_grades_follow_the_ratings(made: Any, part: str, version: str) -> None:
    rows = made.rows(f"""
        select distinct grade, coalesce(rating, -1), coalesce(bulk_import, false)
        from {{{part}_{version}}} join {{people}} using (reader)
        left join (from {{reads}} where event_date >= '2016-01-01')
        using (user_id, work_id) order by all
    """)
    expected = [(0, -1, False), (1, 0, False), (1, 2, False), (2, 4, False)]
    expected += [(3, 5, False), *((0, rating, True) for rating in (0, 2, 4, 5))]
    assert rows == sorted(expected)


@pytest.mark.parametrize("version", VERSIONS)
def test_ac6_no_candidate_was_in_the_history(made: Any, version: str) -> None:
    own = made.rows(f"""
        select count(*) from {{training_{version}}} join {{people}} using (reader)
        semi join {BEFORE} using (user_id, work_id)
    """)
    assert own == [(0,)]
    own = made.rows(f"""
        select count(*) from {{tuning_{version}}} join {{people}} using (reader)
        semi join {BEFORE} using (user_id, work_id) where profile = 'full'
    """)
    assert own == [(0,)]
    picked = made.rows(f"""
        select count(*) from {{tuning_{version}}} semi join {{demo}}
        using (reader, work_id) where profile = 'demo'
    """)
    assert picked == [(0,)]


@pytest.mark.parametrize("version", VERSIONS)
def test_ac7_already_read_is_marked(made: Any, version: str) -> None:
    wrong = made.rows(f"""
        select count(*) from {{tuning_{version}}} join {{people}} using (reader)
        left join {BEFORE} as before using (user_id, work_id)
        where already_read <> (before.work_id is not null)
            or already_read and (profile = 'full' or grade > 0)
    """)
    assert wrong == [(0,)]
    marked = made.rows(
        f"select count(*) from {{training_{version}}} where already_read"
    )
    assert marked == [(0,)]


@pytest.mark.parametrize("profile", ["full", "demo"])
@pytest.mark.parametrize("version", VERSIONS)
def test_ac8_the_lists_are_those_of_retrieval(
    made: Any, tmp_path: Path, version: str, profile: str
) -> None:
    with evaluation.connect(tmp_path) as db:
        evaluation.open_window(db, "B", made.interim)
        retrieval.recommend(db, "B", profile, made.interim, VERSIONS[version])
        expected = {
            (reader, rank): work
            for reader, rank, work in db.execute(
                "select reader, rank, work_id from lists"
            ).fetchall()
        }
    for part in ("training", "tuning"):
        rows = made.rows(f"""
            select reader, rank, work_id from {{{part}_{version}}}
            where profile = '{profile}'
        """)
        assert rows
        assert all(expected[reader, rank] == work for reader, rank, work in rows)
        if part == "tuning":
            readers = {reader for reader, _, _ in rows}
            full = [key for key in expected if key[0] in readers]
            assert len(rows) == len(full)


@pytest.mark.parametrize("profile", ["full", "demo"])
@pytest.mark.parametrize("version", VERSIONS)
def test_ac8_only_what_should_is_left_out(
    made: Any, tmp_path: Path, version: str, profile: str
) -> None:
    with evaluation.connect(tmp_path) as db:
        evaluation.open_window(db, "B", made.interim)
        retrieval.recommend(db, "B", profile, made.interim, VERSIONS[version])
        lists = db.execute("select reader, work_id from lists").fetchall()
    drawn = made.rows(f"""
        select reader from {{drawn}} where part = 'training' and profile = '{profile}'
    """)
    hits = set(made.rows("select reader, work_id from {targets}"))
    earlier = set(
        made.rows(f"""
            select reader, work_id from {{people}} join {BEFORE} using (user_id)
        """)
    )
    listed = {row for row in lists if row[:1] in set(drawn)}
    useful = {reader for reader, _ in listed & hits}
    expected = {row for row in listed - earlier if row[0] in useful}
    rows = made.rows(f"""
        select reader, work_id from {{training_{version}}} where profile = '{profile}'
    """)
    assert len(rows) == len(expected) and set(rows) == expected
    # Both reasons to leave something out do occur.
    assert len(useful) < len(drawn)
    assert bool(listed & earlier) == (profile == "demo")


def test_ac9_scores_of_a_small_example() -> None:
    readers = np.array([[[1, 0], [0, 1]], [[0.6, 0.8], [-1, 0]]], dtype=np.float32)
    books = np.array([[1, 0], [0.6, 0.8], [-1, 0]], dtype=np.float32)
    rows, columns = np.array([0, 0, 1, 1, 0]), np.array([0, 1, 1, 2, 2])
    found = scores(readers, books, rows, columns)
    assert found == pytest.approx([1, 0.8, 1, 1, 0])
    # A reader with a single point.
    assert scores(readers[:, 0], books, rows, columns) == pytest.approx(
        [1, 0.6, 1, -0.6, -1]
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_ac9_scores_are_those_of_the_model(
    made: Any, tmp_path: Path, version: str
) -> None:
    with evaluation.connect(tmp_path) as db:
        evaluation.open_window(db, "B", made.interim)
        folder = retrieval.model_folder(made.interim, "B", VERSIONS[version])
        works, model = two_tower.load_model(db, "B", made.interim, folder)
        profiles = two_tower.load_profile(db, "demo", works)
    points = model.reader_vectors(profiles.history, profiles.weights)
    books = model.book_vectors()
    rows = made.rows(f"""
        select reader, work_id, score from {{tuning_{version}}}
        where profile = 'demo' order by reader, rank
    """)
    assert points.shape[1] == 2
    for reader, work, score in rows[:: len(rows) // 200]:
        [row] = np.flatnonzero(profiles.readers == reader)
        [column] = np.flatnonzero(works == work)
        assert score == pytest.approx(max(points[row] @ books[column]), abs=1e-6)
    for part in ("training", "tuning"):
        [(rise,)] = made.rows(f"""
            select max(score - before) from (
                select score, lag(score) over (
                    partition by reader, profile order by rank
                ) as before from {{{part}_{version}}}
            )
        """)
        assert rise <= 1e-6


def test_ac10_both_versions_have_the_same_readers(made: Any) -> None:
    with_tags, without = (
        made.rows(
            f"select distinct reader, profile from {{tuning_{version}}} order by all"
        )
        for version in VERSIONS
    )
    assert with_tags == without
    for version in VERSIONS:
        for part in ("training", "tuning"):
            strangers = made.rows(f"""
                select count(*) from {{{part}_{version}}} anti join
                (from {{drawn}} where part = '{part}') using (reader, profile)
            """)
            assert strangers == [(0,)]
    books = "select work_id from {{tuning_{}}} order by reader, profile, rank"
    assert made.rows(books.format("with_tags")) != made.rows(
        books.format("without_tags")
    )
