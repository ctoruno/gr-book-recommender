"""What rankers are told about a reader, a book, and how the two fit.

`describe` is the only place where a feature is worked out, in training and in the app.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from grbookrec.data.windows import WINDOWS, history
from grbookrec.features.books import BookInputs
from grbookrec.models.content import center

# Each feature, and why it can be missing. `None` means that a visitor always has it. In
# a full history, a rating can also be missing because the reader gave none.
FEATURES: dict[str, str | None] = {
    "score": None,
    "rank": None,
    "series_books": None,
    "series_rating": "The reader has rated no book of the series.",
    "series_step": "This book or the reader's books of the series have no number.",
    "author_books": None,
    "author_rating": "The reader has rated no book by the author.",
    "genre_share": "The book has no genres.",
    "genre_rating": "The book has no genres, or the reader rated none in its main one.",
    "tag_match": None,
    "page_difference": "The book or all of the reader's books have no page count.",
    "year_difference": "The book or all of the reader's books have no year.",
    "closest": None,
    "average_closeness": None,
    "closest_rating": None,
    "closest_text": None,
    "history_books": None,
    "mean_rating": None,
    "genre_spread": None,
    "popularity": None,
    "average_rating": None,
    "rating_variance": None,
    "recent_popularity": None,
    "age": "The book has no year.",
    "pages": "The book has no page count.",
    "series_position": "The title has no number.",
}
TAG_FEATURES = {"genre_share", "genre_rating", "genre_spread", "tag_match"}

# As in the popularity baseline.
RECENT_MONTHS = 3
# The number in a title such as "Catching Fire (The Hunger Games, #2)", in SQL. A range
# such as "#1-3" has none. Of two series, the first counts.
POSITION = (
    r"try_cast(regexp_extract({}, '\([^()#]*#\s*(\d+(?:\.\d+)?)\s*[;,)]', 1)"
    " as double)"
)

Array = np.ndarray


@dataclass(frozen=True)
class BookFacts:
    """What was known about each catalog book, in the order of their work IDs.

    A missing number is NaN. Without tags and genres, those two are None.
    """

    works: Array
    popularity: Array
    recent_popularity: Array
    average_rating: Array
    rating_variance: Array
    age: Array
    pages: Array
    series_position: Array
    # The first one, or -1.
    author: Array
    # The numbers of the book's series, filled up with -1.
    series: Array
    # On the retriever's map, and by title and description. All have length 1.
    vectors: Array
    text: Array
    genres: Array | None
    # Of length 1, or 0 for a book without tags.
    tags: Array | None

    @property
    def names(self) -> list[str]:
        """The features, in the order of the columns of `describe`."""
        return names(tags_and_genres=self.tags is not None)


def names(*, tags_and_genres: bool) -> list[str]:
    return [name for name in FEATURES if tags_and_genres or name not in TAG_FEATURES]


def load(
    db: duckdb.DuckDBPyConnection,
    window: str,
    interim: Path,
    inputs: BookInputs,
    vectors: Array,
    *,
    tags_and_genres: bool,
) -> BookFacts:
    """Describe the books in the table `catalog` as of the start of the window.

    `inputs` and `vectors` are what the retriever knows and makes of the same books.
    """
    works = (interim / "clean" / "works.parquet").as_posix()
    split = (interim / "split" / window / "works.parquet").as_posix()
    start = WINDOWS[window].start
    history(db, window, interim=interim).create_view("earlier", replace=True)
    rows = db.sql(f"""
        select work_id, ln(1 + ratings) as popularity,
            ln(1 + coalesce(recent, 0)) as recent_popularity,
            average_rating, rating_variance,
            -- `greatest` alone would turn a missing year into 0.
            case when publication_year is not null
                then greatest(0, {start.year} - publication_year) end as age,
            ln(num_pages) as pages, {POSITION.format("title")} as series_position,
            authors[1].author_id as author
        from (select work_id from catalog)
        left join '{works}' using (work_id) left join '{split}' using (work_id)
        left join (
            select work_id, count(*) as recent from earlier
            where event_date >= date '{start}' - interval {RECENT_MONTHS} month
            group by 1
        ) using (work_id) order by work_id
    """).fetchnumpy()
    author = np.ma.filled(np.ma.asarray(rows.pop("author")).astype(np.int64), -1)
    numbers = {
        name: np.ma.filled(np.ma.asarray(rows[name], dtype=np.float64), np.nan)
        for name in rows.keys() - {"work_id"}
    }
    lengths = np.linalg.norm(inputs.tags, axis=1, keepdims=True)
    return BookFacts(
        works=np.asarray(rows["work_id"]),
        **numbers,
        author=author,
        series=_series(db, works, interim / "ingest" / "series.parquet"),
        vectors=vectors,
        text=center(inputs.text),
        genres=inputs.genres if tags_and_genres else None,
        tags=inputs.tags / np.where(lengths > 0, lengths, 1)
        if tags_and_genres
        else None,
    )


def _series(db: duckdb.DuckDBPyConnection, works: str, series: Path) -> Array:
    """The series of each book, numbered from 0.

    Every book has IDs of its own, so two books are in one series if the records of
    their IDs are the same. The counts in there are from late 2017. They only help to
    tell series apart.
    """
    rows = db.sql(f"""
        select distinct place, dense_rank() over (
            order by title, description, note, series_works_count, primary_work_count
        ) - 1 as number
        from (
            select place, unnest(series) as series_id from (
                select work_id, row_number() over (order by work_id) - 1 as place
                from catalog
            ) join '{works}' using (work_id)
        ) join '{series.as_posix()}' using (series_id) order by place, number
    """).fetchnumpy()
    places, found = np.asarray(rows["place"]), np.asarray(rows["number"])
    [(books,)] = db.sql("select count(*) from catalog").fetchall()
    turns = np.arange(len(places)) - np.searchsorted(places, places)
    table = np.full((books, int(turns.max(initial=0)) + 1), -1)
    table[places, turns] = found
    return table


def describe(
    facts: BookFacts,
    books: Array,
    ratings: Array,
    candidates: Array,
    scores: Array,
    ranks: Array,
) -> Array:
    """A row for each candidate, with the features in the order of `facts.names`.

    `books` are the work IDs of what the reader has read, in any order, with a rating of
    0 for none. Books outside the catalog don't count, and at least one has to be in it.
    """
    own = _places(facts.works, books)
    # Sums depend a little on the order, so there is only one.
    order = np.argsort(own)[np.count_nonzero(own < 0) :]
    own, rating = own[order], ratings[order].astype(np.float64)
    rated = rating > 0
    found = _places(facts.works, candidates)

    # Which of the reader's books share a series or the author with each candidate.
    series = facts.series[found][:, None, :, None]
    same_series = np.zeros((len(found), len(own)), dtype=bool)
    in_series = facts.series[own, 0] >= 0
    same_series[:, in_series] = (
        (series == facts.series[own[in_series]][None, :, None, :]) & (series >= 0)
    ).any(axis=(2, 3))
    numbers = np.nan_to_num(facts.series_position[own], nan=-np.inf)
    highest = np.where(same_series, numbers, -np.inf).max(axis=1)
    author = facts.author[found][:, None]
    same_author = (author == facts.author[own]) & (author >= 0)

    near = facts.vectors[found] @ facts.vectors[own].T
    nearest = rating[near.argmax(axis=1)]
    columns = {
        "score": scores,
        "rank": ranks,
        "series_books": same_series.sum(axis=1),
        "series_rating": _average(same_series[:, rated], rating[rated]),
        "series_step": facts.series_position[found]
        - np.where(np.isfinite(highest), highest, np.nan),
        "author_books": same_author.sum(axis=1),
        "author_rating": _average(same_author[:, rated], rating[rated]),
        "page_difference": facts.pages[found] - _mean(facts.pages[own]),
        "year_difference": _mean(facts.age[own]) - facts.age[found],
        "closest": near.max(axis=1),
        "average_closeness": near.mean(axis=1),
        "closest_rating": np.where(nearest > 0, nearest, np.nan),
        "closest_text": (facts.text[found] @ facts.text[own].T).max(axis=1),
        "history_books": len(own),
        "mean_rating": _mean(rating[rated]),
        "popularity": facts.popularity[found],
        "average_rating": facts.average_rating[found],
        "rating_variance": facts.rating_variance[found],
        "recent_popularity": facts.recent_popularity[found],
        "age": facts.age[found],
        "pages": facts.pages[found],
        "series_position": facts.series_position[found],
    }
    if facts.genres is not None and facts.tags is not None:
        shares, theirs = facts.genres[own].astype(np.float64), facts.genres[found]
        main, has_genre = theirs.argmax(axis=1), theirs.any(axis=1)
        by_genre = _average(shares[rated].T, rating[rated])
        taste = shares.mean(axis=0)
        tags = facts.tags[own].sum(axis=0)
        columns |= {
            "genre_share": np.where(has_genre, taste[main], np.nan),
            "genre_rating": np.where(has_genre, by_genre[main], np.nan),
            "genre_spread": _spread(taste),
            "tag_match": facts.tags[found] @ tags / (np.linalg.norm(tags) or 1),
        }
    table = np.empty((len(found), len(facts.names)), dtype=np.float32)
    for place, name in enumerate(facts.names):
        table[:, place] = columns[name]
    return table


def _places(works: Array, wanted: Array) -> Array:
    """As `books.places_in`, without sorting the whole catalog for every reader."""
    places = np.minimum(np.searchsorted(works, wanted), len(works) - 1)
    return np.where(works[places] == wanted, places, -1)


def _mean(values: Array) -> float:
    """The mean of the values that aren't missing, or NaN."""
    known = values[~np.isnan(values)]
    return float(known.mean()) if len(known) else np.nan


def _average(weights: Array, ratings: Array) -> Array:
    """The mean rating in each row of weights, or NaN where they are all 0."""
    total = weights.sum(axis=1, dtype=np.float64)
    return np.divide(
        weights @ ratings, total, out=np.full(len(total), np.nan), where=total > 0
    )


def _spread(shares: Array) -> float:
    """The entropy of the genres: 0 for a single one, and more for a wider taste."""
    shares = shares[shares > 0]
    shares = shares / shares.sum()
    return float(-(shares * np.log(shares)).sum()) + 0.0
