"""AC1-AC4: the values of the features, worked out by hand."""

from dataclasses import replace
from math import log, nan, sqrt
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest

from grbookrec.features import ranking

# Six books. 10-12 are numbers 1-3 of a series, by author 1. 13 and 14 are by author 2,
# and 14 has no pages, year or genres. 15 is by author 3, in a series of its own.
FACTS = ranking.BookFacts(
    works=np.array([10, 11, 12, 13, 14, 15]),
    popularity=np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5]),
    recent_popularity=np.array([2.0, 1.5, 1.0, 0.5, 0.0, 0.0]),
    average_rating=np.array([4.1, 4.2, 4.3, 3.1, 3.2, 3.3]),
    rating_variance=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
    age=np.array([10.0, 8.0, 6.0, 100.0, nan, 1.0]),
    pages=np.array([5.0, 6.0, 7.0, 4.0, nan, 5.5]),
    series_position=np.array([1.0, 2.0, 3.0, nan, nan, 7.0]),
    author=np.array([1, 1, 1, 2, 2, 3]),
    series=np.array([[0, -1], [0, 1], [0, 1], [-1, -1], [-1, -1], [2, -1]]),
    vectors=np.array(
        [[1, 0], [0.8, 0.6], [0.6, 0.8], [0, 1], [-1, 0], [0, -1]], dtype=np.float32
    ),
    text=np.array(
        [[0, 1], [0, 1], [1, 0], [0.6, 0.8], [1, 0], [-1, 0]], dtype=np.float32
    ),
    genres=np.array(
        [[1, 0], [0.75, 0.25], [1, 0], [0, 1], [0, 0], [0.5, 0.5]], dtype=np.float32
    ),
    tags=np.array(
        [[1, 0], [0.6, 0.8], [1, 0], [0, 1], [0, 0], [0, 1]], dtype=np.float32
    ),
)


def describe(
    books: dict[int, int], candidates: list[int], facts: ranking.BookFacts = FACTS
) -> list[dict[str, float]]:
    """The features of each candidate by name, for a reader's books and ratings."""
    found = ranking.describe(
        facts,
        np.array(list(books)),
        np.array(list(books.values())),
        np.array(candidates),
        np.linspace(0.9, 0.5, len(candidates)),
        np.arange(1, len(candidates) + 1),
    )
    assert found.dtype == np.float32
    assert found.shape == (len(candidates), len(facts.names))
    return [dict(zip(facts.names, row.tolist(), strict=True)) for row in found]


def test_ac1_a_reader_with_a_rating_and_an_unrated_book() -> None:
    # 999 isn't in the catalog, so it doesn't count.
    [third, other] = describe({13: 0, 10: 4, 11: 2, 999: 1}, [12, 15])
    genres = [1.75 / 3, 1.25 / 3]
    assert third == pytest.approx(
        {
            "score": 0.9,
            "rank": 1,
            "series_books": 2,
            "series_rating": 3,
            "series_step": 1,
            "author_books": 2,
            "author_rating": 3,
            "genre_share": genres[0],
            # Book 11 is three quarters in the first genre.
            "genre_rating": (4 + 0.75 * 2) / 1.75,
            "tag_match": 1.6 / sqrt(1.6**2 + 1.8**2),
            "page_difference": 7 - 5,
            # Published 33.3 years later than their average book.
            "year_difference": 118 / 3 - 6,
            "closest": 0.96,
            "average_closeness": (0.6 + 0.96 + 0.8) / 3,
            "closest_rating": 2,
            "closest_text": 0.6,
            "history_books": 3,
            "mean_rating": 3,
            "genre_spread": -sum(share * log(share) for share in genres),
            "popularity": 3,
            "average_rating": 4.3,
            "rating_variance": 0.3,
            "recent_popularity": 1,
            "age": 6,
            "pages": 7,
            "series_position": 3,
        },
        rel=1e-5,
        abs=1e-6,
    )
    assert other["series_books"] == other["author_books"] == 0
    for name in ("series_rating", "series_step", "author_rating"):
        assert np.isnan(other[name])


def test_ac1_missing_values() -> None:
    [known, bare] = describe({13: 0, 14: 5}, [13 - 2, 14])
    # The only book by author 2 with a rating is 14.
    assert bare["author_rating"] == 5
    for name in ("pages", "age", "page_difference", "year_difference"):
        assert np.isnan(bare[name])
    for name in ("genre_share", "genre_rating", "series_position"):
        assert np.isnan(bare[name])
    assert bare["tag_match"] == 0
    # Their closest book, 13, has no rating, and only that one has pages.
    assert known["closest"] == pytest.approx(0.6)
    assert np.isnan(known["closest_rating"])
    assert known["page_difference"] == 6 - 4
    assert np.isnan(known["genre_rating"])


def test_ac1_an_unknown_author_is_nobody_in_particular() -> None:
    facts = replace(FACTS, author=np.array([1, 1, 1, -1, -1, 3]))
    [candidate] = describe({13: 5}, [14], facts)
    assert candidate["author_books"] == 0
    assert np.isnan(candidate["author_rating"])


def test_ac1_a_short_history() -> None:
    [candidate] = describe({10: 5}, [11])
    assert candidate["history_books"] == 1
    assert candidate["mean_rating"] == candidate["author_rating"] == 5
    assert candidate["series_step"] == 1
    assert candidate["genre_spread"] == 0


def test_ac1_an_earlier_book_of_a_series() -> None:
    [first] = describe({12: 5}, [10])
    assert first["series_step"] == -2


def test_ac1_without_tags_and_genres() -> None:
    facts = replace(FACTS, genres=None, tags=None)
    [candidate] = describe({10: 5}, [11], facts)
    assert set(FACTS.names) - set(candidate) == {
        "genre_share",
        "genre_rating",
        "genre_spread",
        "tag_match",
    }
    assert len(FACTS.names) == 26
    [with_tags] = describe({10: 5}, [11])
    assert candidate == {name: with_tags[name] for name in candidate}


def test_ac1_the_facts_come_from_earlier_reads(made: Any, facts: Any) -> None:
    rows = made.rows("""
        select work_id, count(*) filter (rating > 0), count(*) filter (
                event_date >= '2015-10-01'
            ), avg(rating) filter (rating > 0), var_pop(rating) filter (rating > 0)
        from {reads} where event_date < '2016-01-01'
        and work_id in (select work_id from {works} where in_catalog)
        group by 1 order by 1
    """)
    works, ratings, recent, average, variance = map(np.array, zip(*rows, strict=True))
    assert facts.works.tolist() == works.tolist()
    np.testing.assert_allclose(facts.popularity, np.log(1 + ratings))
    np.testing.assert_allclose(facts.recent_popularity, np.log(1 + recent))
    np.testing.assert_allclose(facts.average_rating, average)
    np.testing.assert_allclose(facts.rating_variance, variance, atol=1e-9)
    bare = works % 10 == 0
    np.testing.assert_allclose(facts.pages[~bare], np.log(100 + works[~bare]))
    assert np.isnan(facts.pages[bare]).all() and np.isnan(facts.age[bare]).all()


def test_ac2_series_are_linked_by_their_records(facts: Any) -> None:
    def shared(one: int, other: int) -> bool:
        rows = facts.series[np.searchsorted(facts.works, [one, other])]
        return bool(set(rows[0]) & set(rows[1]) - {-1})

    # The IDs of 100, 101 and 102 are 5100, 5101 and 5102.
    assert shared(100, 101) and shared(101, 102)
    assert not shared(102, 104)
    # Saga 0 of group 2 has the same name, and another note.
    assert not shared(100, 200)
    # Book 103 is in no series.
    assert (facts.series[np.searchsorted(facts.works, 103)] == -1).all()


@pytest.mark.parametrize(
    ("title", "number"),
    [
        ("Catching Fire (The Hunger Games, #2)", 2),
        ("Dune (Dune Chronicles #1)", 1),
        ("A Short One (The Saga, #2.5)", 2.5),
        ("Night Play (Dark-Hunter #5, Were-Hunter #1)", 5),
        ("The Trilogy (The Saga, #1-3)", None),
        ("Four (Divergent, #0.1 - 0.4)", None),
        ("The Trilogy (The Saga, #1–3)", None),
        ("The Trilogy (The Saga, #1-3; Another, #2)", None),
        ("To Kill a Mockingbird", None),
        ("#GIRLBOSS", None),
        ("We Are #1", None),
    ],
)
def test_ac3_numbers_in_titles(title: str, number: float | None) -> None:
    query = f"select {ranking.POSITION.format('?')}"
    assert duckdb.execute(query, [title]).fetchall() == [(number,)]


def test_ac4_a_later_year_gives_an_age_of_0(copied: Any, load_facts: Any) -> None:
    path: Path = copied.interim / "clean" / "works.parquet"
    duckdb.execute(f"""
        create or replace table changed as select * replace (
            case work_id when 101 then 2018 when 102 then 2006 else publication_year end
            as publication_year
        ) from '{path.as_posix()}';
        copy changed to '{path.as_posix()}';
    """)
    facts = load_facts(copied)
    found = facts.age[np.searchsorted(facts.works, [101, 102])]
    assert found.tolist() == [0, 10]
