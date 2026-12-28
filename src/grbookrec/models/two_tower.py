"""The two-tower: a network that places books, and another that places readers.

Books are rows, in the order of their work IDs. A reader is a list of those rows.
"""

from collections.abc import Iterator
from itertools import pairwise

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn
from torch.nn import functional as F

from grbookrec.data.examples import Batch, Examples
from grbookrec.features.books import BookInputs

SIZE = 128
# Learned vectors start with values around 1, and need bigger steps than the layers.
VECTOR_STEPS = 20
WEIGHT_DECAY = 1e-4
AT_ONCE = 8192


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tags_and_genres: bool
    id_dropout: float = Field(ge=0, lt=1)
    dropout: float = Field(ge=0, lt=1)
    temperature: float = Field(gt=0)


class TwoTower(nn.Module):
    def __init__(
        self, inputs: BookInputs, is_target: np.ndarray, params: Params
    ) -> None:
        super().__init__()
        self.params = params
        self.count, text_size = inputs.text.shape
        self.text: Tensor
        self.tags: Tensor
        self.given: Tensor
        self.author: Tensor
        self.known: Tensor
        # Text vectors have length 1. This gives their values a spread of about 1 too.
        text = inputs.text * np.float32(np.sqrt(text_size))
        given = [inputs.genres] if params.tags_and_genres else []
        for name, values in {
            "text": text,
            "tags": inputs.tags,
            "given": np.column_stack([*given, inputs.numbers]),
            "author": inputs.author,
            "known": is_target,
        }.items():
            self.register_buffer(name, torch.from_numpy(values), persistent=False)

        # The last row of both is the "unknown" book.
        self.identity = nn.Embedding(self.count + 1, 64)
        self.read = nn.Embedding(self.count + 1, 64)
        self.authors = nn.Embedding(int(inputs.author.max()) + 1, 32)
        self.tag_vectors = nn.Parameter(torch.randn(inputs.tags.shape[1], 64))
        width = text_size + 32 + 64 + self.given.shape[1]
        width += 64 if params.tags_and_genres else 0
        self.book_layers = _layers(params.dropout, width, 512, 256, SIZE)
        self.read_text = nn.Linear(text_size, 64)
        self.reader_layers = _layers(params.dropout, 128, 256, SIZE)
        self.log_temperature = nn.Parameter(torch.tensor(params.temperature).log())

    def books(self, rows: Tensor) -> Tensor:
        parts = [self.text[rows], self.authors(self.author[rows]), self.given[rows]]
        parts.append(self.identity(self._hide(rows, ~self.known[rows])))
        if self.params.tags_and_genres:
            parts.append(self.tags[rows] @ self.tag_vectors)
        return F.normalize(self.book_layers(torch.cat(parts, dim=1)), dim=1)

    def readers(self, history: Tensor, weights: Tensor) -> Tensor:
        # Each different book is worked out once, however many readers read it.
        rows, places = history.unique(return_inverse=True)
        hidden = self._hide(rows, torch.zeros_like(rows, dtype=torch.bool))
        vectors = torch.cat([self.read(hidden), self.read_text(self.text[rows])], dim=1)
        total = F.embedding_bag(places, vectors, per_sample_weights=weights, mode="sum")
        average = total / weights.sum(dim=1, keepdim=True)
        return F.normalize(self.reader_layers(average), dim=1)

    def temperature(self) -> Tensor:
        return self.log_temperature.exp()

    def _hide(self, rows: Tensor, unknown: Tensor) -> Tensor:
        """Swap `unknown` books for the "unknown" one, and others by chance."""
        if self.training:
            unknown = unknown | (torch.rand(rows.shape) < self.params.id_dropout)
        return torch.where(unknown, self.count, rows)

    def optimizer(self, learning_rate: float) -> torch.optim.Optimizer:
        vectors = [
            self.identity.weight,
            self.read.weight,
            self.authors.weight,
            self.tag_vectors,
        ]
        known = {id(values) for values in vectors}
        others = [values for values in self.parameters() if id(values) not in known]
        return torch.optim.AdamW(
            [
                {
                    "params": vectors,
                    "lr": learning_rate * VECTOR_STEPS,
                    "weight_decay": 0,
                },
                {"params": others},
            ],
            lr=learning_rate,
            weight_decay=WEIGHT_DECAY,
        )

    def book_vectors(self) -> np.ndarray:
        """The vector of every book, without anything left to chance."""
        self.eval()
        with torch.no_grad():
            parts = [self.books(r) for r in torch.arange(self.count).split(AT_ONCE)]
        return torch.cat(parts).numpy()

    def reader_vectors(self, history: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The vector of each reader, from `grbookrec.features.readers.describe`."""
        self.eval()
        rows = zip(
            torch.from_numpy(history).split(AT_ONCE),
            torch.from_numpy(weights).split(AT_ONCE),
            strict=True,
        )
        with torch.no_grad():
            return torch.cat([self.readers(*part) for part in rows]).numpy()


def batch_loss(
    readers: Tensor, books: Tensor, logq: Tensor, known: Tensor, temperature: Tensor
) -> Tensor:
    """How badly each reader's own book is told from the others in the batch.

    `logq` corrects for popular books being drawn more often as wrong answers.
    """
    scores = readers @ books.T / temperature - logq
    own = torch.arange(len(scores))
    return F.cross_entropy(scores.masked_fill(known, -torch.inf), own)


def train_step(
    model: TwoTower, optimizer: torch.optim.Optimizer, batch: Batch, logq: Tensor
) -> float:
    model.train()
    history, weights, targets, known = (torch.from_numpy(part) for part in batch)
    targets = targets.long()
    loss = batch_loss(
        model.readers(history, weights),
        model.books(targets),
        logq[targets],
        known,
        model.temperature(),
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def train(
    model: TwoTower,
    examples: Examples,
    *,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    points: int,
    rng: np.random.Generator,
) -> Iterator[tuple[int, float]]:
    """Train, and stop `points` times along the way, the last time at the end.

    Gives the examples seen so far, and the average loss since the stop before.
    """
    # Batches of nearly the same size, at most `batch_size`.
    per_epoch = -(-examples.per_epoch // batch_size)
    steps = per_epoch * epochs
    optimizer = model.optimizer(learning_rate)
    warmup = max(1, min(1_000, steps // 10))

    def speed(step: int) -> float:
        """Speed up at first, then slow down along a cosine until it stops."""
        return min((step + 1) / warmup, 0.5 * (1 + np.cos(np.pi * step / steps)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, speed)
    logq = torch.from_numpy(examples.logq)
    stops = {round(steps * point / points) for point in range(1, points + 1)}
    step, seen, losses = 0, 0, []
    for _ in range(epochs):
        for targets in np.array_split(examples.epoch(rng), per_epoch):
            batch = examples.batch(targets, rng)
            losses.append(train_step(model, optimizer, batch, logq))
            schedule.step()
            step, seen = step + 1, seen + len(targets)
            if step in stops:
                yield seen, float(np.mean(losses))
                losses = []


def _layers(dropout: float, *sizes: int) -> nn.Sequential:
    """Layers of these sizes. All but the last end with GELU and dropout."""
    *inner, last = pairwise(sizes)
    layers: list[nn.Module] = []
    for before, after in inner:
        layers += [nn.Linear(before, after), nn.LayerNorm(after)]
        layers += [nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers, nn.Linear(*last))
