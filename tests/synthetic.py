"""A small, seeded, made-up book graph, in the format of the real raw files."""

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from random import Random
from typing import Any

from grbookrec.data.raw import RawFile, sha256

BOOKS = "goodreads_books.json"
AUTHORS = "goodreads_book_authors.json"
WORKS = "goodreads_book_works.json"
SERIES = "goodreads_book_series.json"
GENRES = "goodreads_book_genres_initial.json"
INTERACTIONS = "goodreads_interactions_dedup.json"

USERS, WORK_COUNT, AUTHOR_COUNT, SERIES_COUNT = 300, 200, 60, 25
DAYS = "Mon Tue Wed Thu Fri Sat Sun".split()
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
SHELVES = ["to-read", "favorites", "fantasy", "cozy-mystery", "Sci-Fi", "own"]
GENRE_NAMES = ["fiction", "romance", "history, historical fiction, biography"]
WORDS = ["Café", "Ночь", "River", "静かな", "Winter", "Garden", "Señor", "Glass"]

Row = dict[str, Any]
Graph = dict[str, list[Row]]


def date_text(moment: datetime) -> str:
    """Write a date the way the dataset does: `Thu Aug 17 15:15:28 -0700 2017`."""
    offset = "-0700" if 4 <= moment.month <= 10 else "-0800"
    return (
        f"{DAYS[moment.weekday()]} {MONTHS[moment.month - 1]} {moment.day:02} "
        f"{moment:%H:%M:%S} {offset} {moment.year:04}"
    )


def maybe(rng: Random, chance: float, value: object) -> str:
    """The value as text, or empty text."""
    return str(value) if rng.random() < chance else ""


def edition(rng: Random, book_id: int, work_id: int, title: str, series: Row) -> Row:
    in_series = bool(series)
    full_title = f"{title} ({series['title']}, #1)" if in_series else title
    authors = rng.sample(range(1, AUTHOR_COUNT + 1), rng.choice([1, 1, 2]))
    return {
        "isbn": maybe(rng, 0.6, f"{rng.randrange(10**9):010}"),
        "text_reviews_count": str(rng.randrange(50)),
        "series": [series["series_id"]] if in_series else [],
        "country_code": "US",
        "language_code": rng.choice(["eng", "eng", "en-US", "spa", "", ""]),
        "popular_shelves": [
            {"count": str(rng.randrange(1, 900)), "name": name}
            for name in rng.sample(SHELVES, rng.randrange(len(SHELVES)))
        ],
        "asin": maybe(rng, 0.2, f"B{rng.randrange(10**9):09}"),
        "is_ebook": rng.choice(["true", "false"]),
        "average_rating": f"{rng.uniform(2, 5):.2f}",
        "kindle_asin": maybe(rng, 0.4, f"B{rng.randrange(10**9):09}"),
        "similar_books": [str(rng.randrange(1, 500)) for _ in range(rng.randrange(4))],
        "description": maybe(rng, 0.8, f'About "{title}".\nA second line.'),
        "format": rng.choice(["Paperback", "Hardcover", ""]),
        "link": f"https://example.com/book/{book_id}",
        "authors": [
            {"author_id": str(author), "role": maybe(rng, 0.2, "Translator")}
            for author in authors
        ],
        "publisher": maybe(rng, 0.7, "Example Press"),
        "num_pages": maybe(rng, 0.7, rng.randrange(20, 1200)),
        "publication_day": maybe(rng, 0.6, rng.randrange(1, 29)),
        "isbn13": maybe(rng, 0.6, f"978{rng.randrange(10**10):010}"),
        "publication_month": maybe(rng, 0.6, rng.randrange(1, 13)),
        "edition_information": maybe(rng, 0.1, "First edition"),
        "publication_year": maybe(rng, 0.7, rng.randrange(1900, 2018)),
        "url": f"https://example.com/book/{book_id}",
        "image_url": f"https://example.com/book/{book_id}.jpg",
        "book_id": str(book_id),
        "ratings_count": str(rng.randrange(5000)),
        "work_id": str(work_id),
        "title": full_title,
        "title_without_series": title,
    }


def interaction(rng: Random, user_id: str, book_id: str) -> Row:
    added = datetime(2007, 1, 1) + timedelta(seconds=rng.randrange(341_000_000))
    is_read = rng.random() < 0.5
    read = added + timedelta(days=rng.randrange(-400, 60))
    started = read - timedelta(days=rng.randrange(30))
    has_read_date = is_read and rng.random() < 0.4
    return {
        "user_id": user_id,
        "book_id": book_id,
        "review_id": f"{rng.getrandbits(128):032x}",
        "is_read": is_read,
        "rating": rng.randrange(6) if is_read else 0,
        "review_text_incomplete": maybe(rng, 0.1, "A made-up review."),
        "date_added": date_text(added),
        "date_updated": date_text(added + timedelta(days=rng.randrange(40))),
        "read_at": date_text(read.replace(hour=0, minute=0, second=0))
        if has_read_date
        else "",
        "started_at": date_text(started)
        if has_read_date and rng.random() < 0.7
        else "",
    }


def make_graph(seed: int = 0) -> Graph:
    """Make every row of the six files. The same seed gives the same rows."""
    rng = Random(seed)
    authors = [
        {
            "average_rating": f"{rng.uniform(2, 5):.2f}",
            "author_id": str(number),
            "text_reviews_count": str(rng.randrange(900)),
            "name": f"{rng.choice(WORDS)} Author {number}",
            "ratings_count": str(rng.randrange(9000)),
        }
        for number in range(1, AUTHOR_COUNT + 1)
    ]
    series = [
        {
            "numbered": rng.choice(["true", "false"]),
            "note": "",
            "description": maybe(rng, 0.4, "Several books."),
            "title": f"{rng.choice(WORDS)} Saga {number}",
            "series_works_count": str(rng.randrange(1, 12)),
            "series_id": str(number),
            "primary_work_count": str(rng.randrange(1, 12)),
        }
        for number in range(1, SERIES_COUNT + 1)
    ]

    books: list[Row] = []
    works: list[Row] = []
    for number in range(1, WORK_COUNT + 1):
        work_id = 1000 + number
        title = f"{rng.choice(WORDS)} {rng.choice(WORDS)} {number}"
        own_series = rng.choice(series) if rng.random() < 0.3 else {}
        first = len(books) + 1
        count = rng.choice([1, 1, 2, 3, 4])
        books += [
            edition(rng, first + n, work_id, title, own_series) for n in range(count)
        ]
        ratings = rng.randrange(9000)
        works.append(
            {
                "books_count": str(count),
                "reviews_count": str(ratings * 2),
                "original_publication_month": maybe(rng, 0.7, rng.randrange(1, 13)),
                "default_description_language_code": "",
                "text_reviews_count": str(rng.randrange(300)),
                "best_book_id": str(first),
                "original_publication_year": maybe(rng, 0.8, rng.randrange(-700, 2018)),
                "original_title": maybe(rng, 0.4, title),
                "rating_dist": f"5:{ratings}|4:0|3:0|2:0|1:0|total:{ratings}",
                "default_chaptering_book_id": "",
                "original_publication_day": maybe(rng, 0.6, rng.randrange(1, 29)),
                "original_language_id": "",
                "ratings_count": str(ratings),
                "media_type": rng.choice(["book", "book", ""]),
                "ratings_sum": str(ratings * 4),
                "work_id": str(work_id),
            }
        )
    genres = [
        {
            "book_id": book["book_id"],
            "genres": {
                name: rng.randrange(1, 500)
                for name in rng.sample(GENRE_NAMES, rng.randrange(4))
            },
        }
        for book in books
    ]
    interactions = [
        interaction(rng, user_id, book["book_id"])
        for user_id in [f"{rng.getrandbits(128):032x}" for _ in range(USERS)]
        for book in rng.sample(books, rng.randrange(1, 40))
    ]

    # Awkward values, which the real files have too.
    books[0] |= {"isbn": "0012345678", "publication_year": "65535", "language_code": ""}
    books[1] |= {"description": "", "series": [], "popular_shelves": [], "authors": []}
    books[2] |= {"work_id": "", "popular_shelves": [{"count": "3", "name": ""}]}
    interactions[0]["date_added"] = date_text(datetime(101, 3, 4, 5, 6, 7))
    interactions[1]["date_added"] = date_text(datetime(2015, 12, 31, 23, 30))
    interactions[2] |= {"is_read": True, "rating": 0, "read_at": "", "started_at": ""}
    return {
        BOOKS: books,
        AUTHORS: authors,
        WORKS: works,
        SERIES: series,
        GENRES: genres,
        INTERACTIONS: interactions,
    }


def write_graph(graph: Graph, raw_dir: Path) -> list[RawFile]:
    """Write the raw files, and return their names, sizes and checksums."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, rows in graph.items():
        path = raw_dir / name
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path.write_bytes(text.encode())
        files.append(RawFile(name, path.stat().st_size, sha256(path)))
    return files


def planted_reads(
    seed: int = 0, groups: int = 4, readers: int = 200, works: int = 30
) -> list[tuple[str, int, int, str]]:
    """Reads by groups of readers who like their own group's books.

    Rows are user, work, rating and day. Work `w` belongs to group `w // 100`. Everyone
    reads 5-18 books of their own group and one of another before November 2015. Then
    they read two more of their own: one that November, and one in 2016.
    """
    rng, rows = Random(seed), []
    for group in range(1, groups + 1):
        own = range(group * 100, group * 100 + works)
        for number in range(readers):
            user = f"group-{group}-{number:03}"
            *known, november, later = rng.sample(own, rng.randrange(7, 21))
            for work in known:
                day = date(2015, 1, 1) + timedelta(days=rng.randrange(300))
                rows.append((user, work, rng.choice([4, 5]), day.isoformat()))
            other = rng.choice([g for g in range(1, groups + 1) if g != group])
            stray = other * 100 + rng.randrange(works)
            rows += [
                (user, stray, rng.randrange(4), "2015-05-05"),
                (user, november, 5, "2015-11-15"),
                (user, later, 5, "2016-05-01"),
            ]
    return rows
