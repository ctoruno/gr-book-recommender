"""AC1-AC4 and AC6-AC8: the two towers and their loss, on small hand-made books."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from grbookrec.data.examples import Batch
from grbookrec.features.books import BookInputs
from grbookrec.models.two_tower import Params, TwoTower, batch_loss, train_step

BOOKS, TAGS = 40, 6
PARAMS = Params(tags_and_genres=True, id_dropout=0.2, dropout=0.1, temperature=0.05)
# Book 0 has nothing but its text, and book 1 was never a target.
BARE, NEVER_TARGET = 0, 1


def make_inputs() -> BookInputs:
    rng = np.random.default_rng(0)
    text = rng.normal(size=(BOOKS, 16)).astype(np.float32)
    inputs = BookInputs(
        text=text / np.linalg.norm(text, axis=1, keepdims=True),
        tags=rng.dirichlet(np.ones(TAGS), BOOKS).astype(np.float32),
        genres=rng.dirichlet(np.ones(10), BOOKS).astype(np.float32),
        numbers=rng.normal(size=(BOOKS, 4)).astype(np.float32),
        author=rng.integers(1, 5, BOOKS),
    )
    for values in (inputs.tags, inputs.genres, inputs.numbers, inputs.author):
        values[BARE] = 0
    return inputs


def make_model(inputs: BookInputs | None = None, params: Params = PARAMS) -> TwoTower:
    is_target = np.arange(BOOKS) != NEVER_TARGET
    torch.manual_seed(0)
    return TwoTower(inputs or make_inputs(), is_target, params)


def history(*books: int, places: int = 50) -> np.ndarray:
    row = np.zeros((1, places), dtype=np.int64)
    row[0, : len(books)] = books
    return row


def weights(*values: float, places: int = 50) -> np.ndarray:
    row = np.zeros((1, places), dtype=np.float32)
    row[0, : len(values)] = values
    return row


def test_ac1_every_vector_has_length_one() -> None:
    model = make_model()
    books = model.book_vectors()
    assert books.shape == (BOOKS, 128)
    assert np.linalg.norm(books, axis=1) == pytest.approx(1, abs=1e-5)
    for book in (BARE, NEVER_TARGET, 7):
        reader = model.reader_vectors(history(book), weights(1))
        assert reader.shape == (1, 128)
        assert np.linalg.norm(reader) == pytest.approx(1, abs=1e-5)


def test_ac2_the_loss_by_hand() -> None:
    """Three readers and targets. The second reader has read the third target."""
    readers = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    books = torch.tensor([[0.8, 0.6], [0.0, 1.0], [1.0, 0.0]])
    share = np.array([0.5, 0.3, 0.2])
    known = torch.zeros(3, 3, dtype=torch.bool)
    known[1, 2] = True
    found = batch_loss(
        readers,
        books,
        torch.tensor(np.log(share), dtype=torch.float32),
        known,
        torch.tensor(0.5),
    )
    # Cosine, divided by the temperature. Dividing by the share undoes the sampling.
    first = [np.exp(1.6) / 0.5, np.exp(0) / 0.3, np.exp(2) / 0.2]
    second = [np.exp(1.92) / 0.5, np.exp(1.6) / 0.3]
    third = [np.exp(1.2) / 0.5, np.exp(2) / 0.3, np.exp(0) / 0.2]
    expected = -np.mean(
        [
            np.log(first[0] / sum(first)),
            np.log(second[1] / sum(second)),
            np.log(third[2] / sum(third)),
        ]
    )
    assert found.item() == pytest.approx(expected, abs=1e-5)


def test_ac3_a_book_already_read_is_no_wrong_answer() -> None:
    torch.manual_seed(0)
    readers, books = torch.randn(2, 3), torch.randn(2, 3)
    moved = books.clone()
    moved[1] = torch.randn(3)
    known = torch.tensor([[False, True], [False, False]])
    settings = (torch.zeros(2), known, torch.tensor(1.0))

    def first_reader(books: torch.Tensor) -> float:
        """Twice the mean, minus what the second reader adds."""
        both = 2 * batch_loss(readers, books, *settings).item()
        second = torch.log_softmax(readers[1] @ books.T, dim=0)[1].item()
        return both + second

    assert first_reader(moved) == pytest.approx(first_reader(books), abs=1e-5)


def tiny_batch() -> Batch:
    rng = np.random.default_rng(0)
    return Batch(
        history=rng.integers(0, BOOKS, (8, 50)),
        weights=np.ones((8, 50), dtype=np.float32),
        targets=np.arange(10, 18),
        known=np.zeros((8, 8), dtype=bool),
    )


def test_ac4_a_tiny_batch_is_learned_by_heart() -> None:
    model = make_model()
    optimizer = model.optimizer(learning_rate=1e-3)
    logq = np.full(BOOKS, -np.log(BOOKS), dtype=np.float32)
    losses = [
        train_step(model, optimizer, tiny_batch(), torch.from_numpy(logq))
        for _ in range(150)
    ]
    assert np.mean(losses[-10:]) < losses[0] / 10


def test_ac6_a_book_that_was_never_a_target_relies_on_its_content() -> None:
    model = make_model()
    before = model.book_vectors()
    with torch.no_grad():
        model.identity.weight[:BOOKS] += 1
    after = model.book_vectors()
    assert np.array_equal(after[NEVER_TARGET], before[NEVER_TARGET])
    others = np.arange(BOOKS) != NEVER_TARGET
    assert (np.abs(after - before).max(axis=1)[others] > 1e-3).all()

    inputs = make_inputs()
    inputs.text[NEVER_TARGET] = inputs.text[5]
    changed = make_model(inputs).book_vectors()
    assert np.abs(changed[NEVER_TARGET] - before[NEVER_TARGET]).max() > 1e-3
    assert changed[others] == pytest.approx(before[others], abs=1e-6)


@pytest.mark.parametrize("name", ["tags", "genres"])
def test_ac7_the_switch_leaves_out_tags_and_genres(name: str) -> None:
    inputs = make_inputs()
    changed = replace(inputs, **{name: np.roll(getattr(inputs, name), 1, axis=0)})
    for switch in (True, False):
        params = PARAMS.model_copy(update={"tags_and_genres": switch})
        one, two = make_model(inputs, params), make_model(changed, params)
        same = np.array_equal(one.book_vectors(), two.book_vectors())
        assert same == (not switch)
        reader = (history(3, 4), weights(1, 1))
        assert np.array_equal(one.reader_vectors(*reader), two.reader_vectors(*reader))


def test_ac8_empty_places_dont_count_and_ratings_do() -> None:
    model = make_model()
    reader = model.reader_vectors(history(3, 4, 5), weights(2, 1, 1))
    fewer = model.reader_vectors(history(3, 4, 5, places=3), weights(2, 1, 1, places=3))
    # Which book fills an empty place makes no difference.
    filled = model.reader_vectors(history(3, 4, 5, 9, 9), weights(2, 1, 1))
    assert fewer == pytest.approx(reader, abs=1e-6)
    assert filled == pytest.approx(reader, abs=1e-6)
    rated = model.reader_vectors(history(3, 4, 5), weights(1, 1, 2))
    assert np.abs(rated - reader).max() > 1e-3
