"""What describes a book: its text, tags, genres, author and a few numbers."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from grbookrec.data.windows import WINDOWS

# Authors with fewer catalog books share one vector, because there is little to learn.
AUTHOR_BOOKS = 3
FIRST_YEAR = 1900


@dataclass(frozen=True)
class BookInputs:
    """One row per catalog book, in the order of their work IDs."""

    text: np.ndarray
    tags: np.ndarray
    genres: np.ndarray
    numbers: np.ndarray
    # 0 stands for no author, or one with too few books.
    author: np.ndarray


@dataclass(frozen=True)
class BookKeys:
    """What the numbers in `BookInputs` stand for. A trained model depends on them.

    Tags and genres are the columns. Author `n` of the list has the number `n + 1`.
    """

    works: np.ndarray
    authors: np.ndarray
    tags: np.ndarray
    genres: np.ndarray
    # Of the four numbers, to standardize them.
    means: np.ndarray
    spreads: np.ndarray


def places_in(known: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Where each value is in the sorted list `known`, or -1."""
    return np.where(np.isin(values, known), np.searchsorted(known, values), -1)


def find_keys(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> BookKeys:
    """The keys of the books in the table `catalog`, for a model that trains on them."""
    _describe(db, window, interim)
    return _find_keys(db)


def load(
    db: duckdb.DuckDBPyConnection,
    window: str,
    text: np.ndarray,
    interim: Path,
    keys: BookKeys | None = None,
) -> BookInputs:
    """Describe the books in the table `catalog`, whose text vectors are `text`.

    Ratings are as of the start of the window. Tags and genres aren't dated. A model
    that was trained on another catalog needs the `keys` it was trained with.
    """
    _describe(db, window, interim)
    keys = keys or _find_keys(db)
    moved = (_numbers(db) - keys.means) / keys.spreads
    return BookInputs(
        text=text,
        tags=_shares(db, "tags", keys.tags, len(text)),
        genres=_shares(db, "genres", keys.genres, len(text)),
        # A missing value becomes the mean.
        numbers=np.nan_to_num(moved).astype(np.float32),
        author=places_in(keys.authors, _authors(db)) + 1,
    )


def _describe(db: duckdb.DuckDBPyConnection, window: str, interim: Path) -> None:
    works = (interim / "clean" / "works.parquet").as_posix()
    split = (interim / "split" / window / "works.parquet").as_posix()
    last_year = WINDOWS[window].start.year
    db.execute(f"""
        create or replace temp table described as
        select work_id, row_number() over (order by work_id) - 1 as place,
            ln(1 + split.ratings) as ratings, average_rating,
            ln(1 + num_pages) as pages,
            -- `least` alone would turn a missing year into the last one.
            case when publication_year is not null
                then greatest({FIRST_YEAR}, least({last_year}, publication_year))
                end as year,
            authors[1].author_id as author, tags, genres
        from (select work_id from catalog)
        left join '{works}' using (work_id)
        left join '{split}' as split using (work_id)
    """)


def _find_keys(db: duckdb.DuckDBPyConnection) -> BookKeys:
    works = db.sql("select work_id from described order by place").fetchnumpy()
    authors, counts = np.unique(_authors(db), return_counts=True)
    numbers = _numbers(db)
    spreads = np.array([np.nanstd(column) for column in numbers.T])
    return BookKeys(
        works=np.asarray(works["work_id"]),
        authors=authors[(counts >= AUTHOR_BOOKS) & (authors >= 0)],
        tags=np.unique(_named(db, "tags")["name"]),
        genres=np.unique(_named(db, "genres")["name"]),
        means=np.array([np.nanmean(column) for column in numbers.T]),
        spreads=np.where(spreads == 0, 1, spreads),
    )


def _numbers(db: duckdb.DuckDBPyConnection) -> np.ndarray:
    """The four numbers of each book. A missing one is NaN."""
    table = db.sql("""
        select ratings, average_rating, pages, year from described order by place
    """).fetchnumpy()
    columns = [np.ma.asarray(v, dtype=np.float64) for v in table.values()]
    return np.column_stack([np.ma.filled(column, np.nan) for column in columns])


def _authors(db: duckdb.DuckDBPyConnection) -> np.ndarray:
    """The ID of each book's first author, or -1."""
    rows = db.sql("select author from described order by place").fetchnumpy()
    return np.ma.filled(np.ma.asarray(rows["author"]).astype(np.int64), -1)


def _named(db: duckdb.DuckDBPyConnection, column: str) -> dict[str, np.ndarray]:
    """The tags or genres of all books, one per row."""
    rows = db.sql(f"""
        select place, found.name as name, found.share as share
        from (select place, unnest({column}) as found from described)
    """).fetchnumpy()
    return {**rows, "name": rows["name"].astype(str)}


def _shares(
    db: duckdb.DuckDBPyConnection, column: str, names: np.ndarray, books: int
) -> np.ndarray:
    """A column per name, with its share in each book. Other names are ignored."""
    rows = _named(db, column)
    columns = places_in(names, rows["name"])
    kept = columns >= 0
    table = np.zeros((books, len(names)), dtype=np.float32)
    table[rows["place"][kept], columns[kept]] = rows["share"][kept]
    return table
