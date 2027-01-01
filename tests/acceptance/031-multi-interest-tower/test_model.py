"""AC1-AC6 and AC12: a reader with several points, on small hand-made books."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from grbookrec.data.examples import Examples, Reads
from grbookrec.features.books import BookInputs, BookKeys
from grbookrec.features.readers import describe, latest
from grbookrec.models.two_tower import (
    Fitting,
    Params,
    TwoTower,
    batch_loss,
    open_saved,
    save,
)

BOOKS, TAGS = 120, 6
SIMPLE = Params(tags_and_genres=True, id_dropout=0.2, dropout=0.1, temperature=0.05)
SEVERAL = SIMPLE.model_copy(update={"points": 3})


def make_inputs() -> BookInputs:
    rng = np.random.default_rng(0)
    text = rng.normal(size=(BOOKS, 16)).astype(np.float32)
    return BookInputs(
        text=text / np.linalg.norm(text, axis=1, keepdims=True),
        tags=rng.dirichlet(np.ones(TAGS), BOOKS).astype(np.float32),
        genres=rng.dirichlet(np.ones(10), BOOKS).astype(np.float32),
        numbers=rng.normal(size=(BOOKS, 4)).astype(np.float32),
        author=rng.integers(0, 5, BOOKS),
    )


def make_model(params: Params = SEVERAL) -> TwoTower:
    torch.manual_seed(0)
    return TwoTower(make_inputs(), np.ones(BOOKS, dtype=bool), params)


def history(*books: int, places: int = 50) -> np.ndarray:
    row = np.zeros((1, places), dtype=np.int64)
    row[0, : len(books)] = books
    return row


def weights(*values: float, places: int = 50) -> np.ndarray:
    row = np.zeros((1, places), dtype=np.float32)
    row[0, : len(values)] = values
    return row


def test_ac1_every_point_has_length_one() -> None:
    model = make_model()
    for books in ((7,), (7, 8, 9)):
        points = model.reader_vectors(history(*books), weights(*[1.0] * len(books)))
        assert points.shape == (1, 3, 128)
        assert np.linalg.norm(points, axis=2) == pytest.approx(1, abs=1e-5)


def test_ac1_empty_places_dont_count() -> None:
    model = make_model()
    points = model.reader_vectors(history(3, 4, 5), weights(2, 1, 1))
    fewer = model.reader_vectors(history(3, 4, 5, places=3), weights(2, 1, 1, places=3))
    filled = model.reader_vectors(history(3, 4, 5, 9, 9), weights(2, 1, 1))
    assert fewer == pytest.approx(points, abs=1e-6)
    assert filled == pytest.approx(points, abs=1e-6)
    # The points of one reader aren't the same one three times.
    assert np.abs(points[0, 0] - points[0, 1]).max() > 1e-3


def test_ac2_without_a_preference_it_is_the_simple_tower() -> None:
    several, simple = make_model(), make_model(SIMPLE)
    # The same seed gives both the same start, apart from what only one of them has.
    extra = set(several.state_dict()) - set(simple.state_dict())
    assert extra and not set(simple.state_dict()) - set(several.state_dict())
    with torch.no_grad():
        for name, values in several.named_parameters():
            if name in extra:
                values.zero_()
    reader = (history(3, 4, 5), weights(2, 1, 0.5))
    [expected] = simple.reader_vectors(*reader)
    for point in several.reader_vectors(*reader)[0]:
        assert point == pytest.approx(expected, abs=1e-6)
    assert np.array_equal(several.book_vectors(), simple.book_vectors())


def test_ac3_the_loss_by_hand() -> None:
    """Two readers with two points. The first has read the second one's target."""
    readers = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.6, 0.8], [0.8, 0.6]]])
    books = torch.tensor([[0.8, 0.6], [0.0, 1.0], [1.0, 0.0]])
    share = np.array([0.5, 0.3, 0.2])
    known = torch.tensor([[False, True, False], [False, False, False]])

    def loss(readers: torch.Tensor, known: torch.Tensor) -> float:
        logq = torch.tensor(np.log(share), dtype=torch.float32)
        return batch_loss(readers, books, logq, known, torch.tensor(0.5)).item()

    # The first reader's closest point gives 0.8 and 1. The book in between is known.
    first = [np.exp(1.6) / 0.5, np.exp(2) / 0.2]
    # The second one's give 1 from the second point, 0.8 from the first, then 0.8 again.
    second = [np.exp(2) / 0.5, np.exp(1.6) / 0.3, np.exp(1.6) / 0.2]
    expected = -np.mean(
        [np.log(first[0] / sum(first)), np.log(second[1] / sum(second))]
    )
    assert loss(readers, known) == pytest.approx(expected, abs=1e-5)


def test_ac4_ratings_count() -> None:
    model = make_model()
    one = model.reader_vectors(history(3, 4, 5), weights(2, 1, 1))
    two = model.reader_vectors(history(3, 4, 5), weights(1, 1, 2))
    assert (np.abs(one - two).max(axis=2) > 1e-3).all()


def test_ac5_two_tastes_are_both_found() -> None:
    """Four groups of 30 books. Everyone reads from two of them."""
    rng = np.random.default_rng(0)
    rows, pairs = [], []
    for reader in range(800):
        pair = rng.choice(4, 2, replace=False)
        pairs.append(pair)
        books = [rng.choice(30, 9, replace=False) + 30 * group for group in pair]
        order = rng.permutation(np.concatenate(books))
        rows += [(reader, book, 5, day) for day, book in enumerate(order)]
    reader, place, rating, day = np.array(rows).T
    cutoff = date(2016, 1, 1)
    days = day + (cutoff - date(1970, 1, 1)).days - 30
    examples = Examples(Reads(reader, place, rating, days), BOOKS, cutoff, 6, 0.4)
    model = make_model(SEVERAL)
    fitting = Fitting(
        model,
        examples,
        batch_size=256,
        learning_rate=1e-3,
        epochs=10,
        rng=np.random.default_rng(0),
    )
    for _ in fitting.points(1):
        pass
    ends = np.arange(1, 801) * 18
    points = model.reader_vectors(*describe(latest(ends - 18, ends), place, rating))
    scores = (points @ model.book_vectors().T).max(axis=1)
    scores[reader, place] = -np.inf
    groups = np.argsort(-scores, axis=1)[:, :10] // 30
    own = np.array(
        [np.isin(row, pair) for row, pair in zip(groups, pairs, strict=True)]
    )
    assert own.mean() >= 0.8
    both = [set(pair) <= set(row) for row, pair in zip(groups, pairs, strict=True)]
    assert np.mean(both) >= 0.8


def test_ac6_the_simple_tower_is_saved_as_before() -> None:
    assert SIMPLE.points is None
    assert "points" not in SIMPLE.model_dump()
    assert "points" not in SIMPLE.model_dump_json()
    assert SEVERAL.model_dump()["points"] == 3
    assert Params.model_validate(SIMPLE.model_dump()) == SIMPLE
    reader = make_model(SIMPLE).reader_vectors(history(3), weights(1))
    assert reader.shape == (1, 128)
    with pytest.raises(ValueError, match="points"):
        Params.model_validate({**SIMPLE.model_dump(), "points": 0})


def test_ac12_a_saved_model_gives_the_same_vectors(tmp_path: Path) -> None:
    model, works = make_model(), np.arange(BOOKS) * 10
    keys = BookKeys(
        works=works,
        authors=np.arange(1, 5),
        tags=np.array([f"tag-{n}" for n in range(TAGS)]),
        genres=np.array([f"genre-{n}" for n in range(10)]),
        means=np.zeros(4),
        spreads=np.ones(4),
    )
    save(model, keys, tmp_path / "model.pt")
    loaded = open_saved(tmp_path / "model.pt").model(works, make_inputs())
    assert np.array_equal(loaded.book_vectors(), model.book_vectors())
    rng = np.random.default_rng(0)
    readers = rng.integers(0, BOOKS, (20, 50)), np.ones((20, 50), dtype=np.float32)
    found = loaded.reader_vectors(*readers)
    assert found.shape == (20, 3, 128)
    assert np.array_equal(found, model.reader_vectors(*readers))
