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


def load(
    db: duckdb.DuckDBPyConnection, window: str, text: np.ndarray, interim: Path
) -> BookInputs:
    """Describe the books in the table `catalog`, whose text vectors are `text`.

    Ratings are as of the start of the window. Tags and genres aren't dated.
    """
    works = (interim / "clean" / "works.parquet").as_posix()
    split = (interim / "split" / window / "works.parquet").as_posix()
    last_year = WINDOWS[window].start.year
    db.execute(f"""
        create or replace temp table described as
        select row_number() over (order by work_id) - 1 as place,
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
    table = db.sql("""
        select ratings, average_rating, pages, year, author from described
        order by place
    """).fetchnumpy()
    author = np.ma.filled(np.ma.asarray(table.pop("author")).astype(np.int64), -1)
    return BookInputs(
        text=text,
        tags=_shares(db, "tags", len(text)),
        genres=_shares(db, "genres", len(text)),
        numbers=np.column_stack([_standardized(v) for v in table.values()]),
        author=_common(author),
    )


def _shares(db: duckdb.DuckDBPyConnection, column: str, books: int) -> np.ndarray:
    """A column per name, in alphabetical order, with its share in each book."""
    rows = db.sql(f"""
        select place, found.name as name, found.share as share
        from (select place, unnest({column}) as found from described)
    """).fetchnumpy()
    names, columns = np.unique(rows["name"].astype(str), return_inverse=True)
    table = np.zeros((books, len(names)), dtype=np.float32)
    table[rows["place"], columns] = rows["share"]
    return table


def _standardized(values: np.ndarray) -> np.ndarray:
    """Mean 0 and spread 1. A missing value becomes the mean."""
    known = np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan)
    moved = (known - np.nanmean(known)) / (np.nanstd(known) or 1)
    return np.nan_to_num(moved).astype(np.float32)


def _common(author: np.ndarray) -> np.ndarray:
    """Number the authors with enough books from 1. The others, and -1, become 0."""
    ids, inverse, counts = np.unique(author, return_inverse=True, return_counts=True)
    enough = (counts >= AUTHOR_BOOKS) & (ids >= 0)
    return np.where(enough, np.cumsum(enough), 0)[inverse]
