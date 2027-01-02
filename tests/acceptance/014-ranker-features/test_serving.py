"""AC5-AC8: a visitor gets the features that the rankers were trained on."""

from itertools import groupby
from operator import itemgetter
from typing import Any

import duckdb
import numpy as np
import pytest
import ranker_features as pipeline

from grbookrec.features import ranking

VERSIONS = ["with-tags", "without-tags"]


def visitors(made: Any, version: str) -> list[tuple[dict[int, int], list[Any]]]:
    """The books and ratings of each simulated visitor, and the rows of the table."""
    names = ", ".join(pipeline.names(version))
    rows = made.rows(f"""
        select reader, work_id, {names}
        from {{features_{version.replace("-", "_")}_tuning}}
        where profile = 'demo' order by reader, rank
    """)
    picked: dict[int, dict[int, int]] = {}
    for reader, work, rating in made.rows("select reader, work_id, rating from {demo}"):
        picked.setdefault(reader, {})[work] = rating
    return [
        (picked[reader], [row[1:] for row in own])
        for reader, own in groupby(rows, key=itemgetter(0))
    ]


def serve(
    facts: ranking.BookFacts, books: dict[int, int], rows: list[Any]
) -> np.ndarray:
    """What the app will do, with nothing but the facts and what a visitor says."""
    works, scores, ranks = zip(*[row[:3] for row in rows], strict=True)
    return ranking.describe(
        facts,
        np.array(list(books)),
        np.array(list(books.values())),
        np.array(works),
        np.array(scores),
        np.array(ranks),
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_ac5_serving_gives_the_same_values(
    made: Any, load_facts: Any, version: str
) -> None:
    facts = load_facts(made, version)
    rng = np.random.default_rng(0)
    found = visitors(made, version)
    assert len(found) > 300
    for books, rows in found:
        works = rng.permutation(list(books)).tolist()
        shuffled = {work: books[work] for work in works}
        table = np.array([row[1:] for row in rows], dtype=np.float32)
        np.testing.assert_array_equal(serve(facts, shuffled, rows), table)


def test_ac6_other_candidates_dont_matter(made: Any, facts: Any) -> None:
    for books, rows in visitors(made, "with-tags")[:50]:
        whole, half = serve(facts, books, rows), serve(facts, books, rows[::2])
        np.testing.assert_allclose(half, whole[::2], rtol=0, atol=1e-5)
        alone = serve(facts, books, rows[3:4])
        np.testing.assert_allclose(alone, whole[3:4], rtol=0, atol=1e-5)


def test_ac7_every_feature_works_for_five_books(made: Any, facts: Any) -> None:
    never_missing = {
        "score",
        "rank",
        "series_books",
        "author_books",
        "tag_match",
        "closest",
        "average_closeness",
        "closest_rating",
        "closest_text",
        "history_books",
        "mean_rating",
        "genre_spread",
    }
    assert ranking.FEATURES.keys() == set(facts.names)
    explained = {name for name, reason in ranking.FEATURES.items() if reason}
    assert not explained & never_missing
    tried, filled = 0, np.zeros(len(facts.names), dtype=bool)
    for books, rows in visitors(made, "with-tags"):
        if len(books) != 5:
            continue
        assert set(books.values()) <= {4, 5}
        tried += 1
        missing = np.isnan(serve(facts, books, rows))
        filled |= ~missing.all(axis=0)
        named = {n for n, m in zip(facts.names, missing.any(axis=0), strict=True) if m}
        assert named <= explained
    assert tried > 50
    # Each one has a value for some visitor.
    assert filled.all()


def test_ac8_a_short_history_hides_the_rest(
    made: Any, copied: Any, same_tables: Any
) -> None:
    """Every earlier read that a visitor didn't mention gets another rating."""
    folder = (copied.interim / "clean" / "reads").as_posix()
    people = (copied.interim / "evaluation" / "B" / "readers.parquet").as_posix()
    demo = (copied.interim / "evaluation" / "B" / "demo.parquet").as_posix()
    with duckdb.connect() as db:
        db.execute(f"""
            create table changed as
            select reads.* replace (case when demo.work_id is null
                and event_date < '2016-01-01' then 1 else reads.rating end::tinyint
                as rating)
            from read_parquet('{folder}/*/*.parquet', hive_partitioning = true) as reads
            left join '{people}' using (user_id)
            left join '{demo}' as demo using (reader, work_id);
            copy changed to '{folder}'
            (format parquet, partition_by (year), overwrite true);
        """)
    # The manifests are as before, so the lists and the facts about books are too.
    assert copied.run() == 0
    for version in VERSIONS:
        assert same_tables(made, copied, version, "profile = 'demo'")
        assert not same_tables(made, copied, version, "profile = 'full'")
