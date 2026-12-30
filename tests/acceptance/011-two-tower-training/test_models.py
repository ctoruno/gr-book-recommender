"""AC4, AC7 and AC8: a saved model, also for the catalog of another window."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest
import torch
import two_tower as pipeline

from grbookrec.features import books
from grbookrec.features.books import BookInputs, BookKeys
from grbookrec.models.two_tower import Params, TwoTower, open_saved, save

PARAMS = Params(tags_and_genres=True, id_dropout=0.2, dropout=0.1, temperature=0.05)
TEXT = 16
# Work, author, tag, pages, year, ratings and average rating.
OLD = [
    (10 * n, 100 + n % 3, f"tag-{n % 4}", 100 + n, 1950 + n, 60 + n, 3 + n / 20)
    for n in range(1, 16)
]
# In the later catalog, work 30 is gone. Work 45 is new, with a known author and tag.
# Work 200 is new, and so are its three-book author and its tag. Only the ratings of
# work 150 changed.
LATER = [row for row in OLD if row[0] not in (30, 150)]
LATER += [(150, *OLD[14][1:5], 9_000, 4.9), (45, 101, "tag-1", 300, 1990, 80, 4.0)]
LATER += [(n, 999, "new-tag", 900, 2015, 5_000, 5.0) for n in (200, 210, 220)]


def text_of(works: np.ndarray) -> np.ndarray:
    rows = [np.random.default_rng(int(work)).normal(size=TEXT) for work in works]
    text = np.array(rows, dtype=np.float32)
    return text / np.linalg.norm(text, axis=1, keepdims=True)


def describe(
    root: Path, rows: list[tuple[Any, ...]], keys: BookKeys | None = None
) -> tuple[np.ndarray, BookInputs, BookKeys]:
    """The inputs of a catalog as of window B, written to `root` first."""
    (root / "clean").mkdir(parents=True)
    (root / "split" / "B").mkdir(parents=True)
    columns = ("work_id", "author", "tag", "pages", "year", "ratings", "average")
    source = root / "works.json"
    lines = [json.dumps(dict(zip(columns, row, strict=True))) for row in rows]
    source.write_text("\n".join(lines))
    with duckdb.connect() as db:
        db.execute(f"""
            create table catalog as select work_id::int as work_id
            from '{source.as_posix()}';
            copy (
                select work_id::int as work_id, pages as num_pages,
                    year as publication_year, [{{'author_id': author}}] as authors,
                    [{{'name': tag, 'share': 1::double}}] as tags,
                    [{{'name': 'fiction', 'share': 1::double}}] as genres
                from '{source.as_posix()}'
            ) to '{(root / "clean" / "works.parquet").as_posix()}';
            copy (
                select work_id::int as work_id, ratings, average as average_rating
                from '{source.as_posix()}'
            ) to '{(root / "split" / "B" / "works.parquet").as_posix()}';
        """)
        works = np.array(sorted(row[0] for row in rows))
        keys = keys or books.find_keys(db, "B", root)
        inputs = books.load(db, "B", text_of(works), root, keys)
    return works, inputs, keys


@pytest.fixture
def made(tmp_path: Path) -> tuple[TwoTower, np.ndarray, BookInputs, BookKeys]:
    works, inputs, keys = describe(tmp_path / "old", OLD)
    torch.manual_seed(0)
    # Work 20 was never a target.
    model = TwoTower(inputs, works != 20, PARAMS)
    save(model, keys, tmp_path / "model.pt")
    return model, works, inputs, keys


def test_ac7_a_saved_model_gives_the_same_vectors(
    made: tuple[TwoTower, np.ndarray, BookInputs, BookKeys], tmp_path: Path
) -> None:
    model, works, inputs, _ = made
    loaded = open_saved(tmp_path / "model.pt").model(works, inputs)
    assert np.array_equal(loaded.book_vectors(), model.book_vectors())
    history = np.random.default_rng(0).integers(0, len(works), (20, 50))
    weights = np.ones((20, 50), dtype=np.float32)
    assert np.array_equal(
        loaded.reader_vectors(history, weights), model.reader_vectors(history, weights)
    )


def test_ac7_the_keys_are_saved(
    made: tuple[TwoTower, np.ndarray, BookInputs, BookKeys], tmp_path: Path
) -> None:
    _, works, _, keys = made
    saved = open_saved(tmp_path / "model.pt").keys
    for name in ("works", "authors", "tags", "genres", "means", "spreads"):
        assert np.array_equal(getattr(saved, name), getattr(keys, name)), name
    assert np.array_equal(saved.works, works)
    assert saved.authors.tolist() == [100, 101, 102]
    assert saved.tags.tolist() == ["tag-0", "tag-1", "tag-2", "tag-3"]


def test_ac8_a_later_catalog(
    made: tuple[TwoTower, np.ndarray, BookInputs, BookKeys], tmp_path: Path
) -> None:
    model, works, inputs, keys = made
    saved = open_saved(tmp_path / "model.pt")
    later, later_inputs, _ = describe(tmp_path / "later", LATER, saved.keys)
    loaded = saved.model(later, later_inputs)
    before = dict(zip(works.tolist(), model.book_vectors(), strict=True))
    after = dict(zip(later.tolist(), loaded.book_vectors(), strict=True))

    # Books whose own inputs didn't change stay where they were.
    for work in set(before) & set(after) - {150}:
        assert after[work] == pytest.approx(before[work], abs=1e-6), work
    assert np.abs(after[150] - before[150]).max() > 1e-3
    history = np.searchsorted(later, [[10, 40, 90]])
    old = np.searchsorted(works, [[10, 40, 90]])
    weights = np.ones((1, 3), dtype=np.float32)
    assert loaded.reader_vectors(history, weights) == pytest.approx(
        model.reader_vectors(old, weights), abs=1e-6
    )

    # The new ones get what stands for "unknown".
    row = {work: place for place, work in enumerate(later.tolist())}
    unknown = saved.weights["identity.weight"][-1]
    unread = saved.weights["read.weight"][-1]
    for work in (45, 200):
        assert not loaded.known[row[work]]
        assert torch.equal(loaded.identity.weight[row[work]], unknown)
        assert torch.equal(loaded.read.weight[row[work]], unread)
    assert not loaded.known[row[20]]
    assert loaded.known[row[10]]
    assert later_inputs.author[row[45]] == inputs.author[works.tolist().index(10)]
    assert later_inputs.author[row[200]] == 0
    assert later_inputs.tags.shape[1] == len(keys.tags)
    assert (later_inputs.tags[row[200]] == 0).all()


@pytest.mark.parametrize("name", ["tags", "genres"])
def test_ac4_without_tags(trained: Any, name: str) -> None:
    for variant, same in (("without-tags", True), ("with-tags", False)):
        folder = trained.folder / "models" / "validation" / variant
        with duckdb.connect() as db:
            saved = open_saved(folder / "model.pt")
            works, inputs = pipeline.describe_catalog(
                db, "validation", trained.interim, saved.keys
            )
        values = getattr(inputs, name)
        changed = replace(inputs, **{name: np.roll(values, 1, axis=0)})
        one = saved.model(works, inputs).book_vectors()
        two = saved.model(works, changed).book_vectors()
        assert np.array_equal(one, two) == same
