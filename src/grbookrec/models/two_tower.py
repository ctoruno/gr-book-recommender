"""The two-tower: a network that places books, and another that places readers.

Books are rows, in the order of their work IDs. A reader is a list of those rows, and
gets one place on the map, or several points when `Params.points` says so.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from torch import Tensor, nn
from torch.nn import functional as F

from grbookrec.data.examples import Batch, Examples
from grbookrec.features.books import BookInputs, BookKeys, places_in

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
    # How many points a reader gets. Without it, the history is simply averaged.
    points: int | None = Field(default=None, ge=1)

    @model_serializer(mode="wrap")
    def _leave_out_no_points(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Jobs and models from before this setting keep their files and IDs."""
        content = handler(self)
        if content.get("points", 0) is None:
            del content["points"]
        return content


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
        if params.points:
            # Last, so that everything else starts as it does in the simple tower.
            self.attention = nn.Sequential(
                nn.Linear(128, 128),
                nn.Tanh(),
                nn.Linear(128, params.points, bias=False),
            )

    def books(self, rows: Tensor) -> Tensor:
        parts = [self.text[rows], self.authors(self.author[rows]), self.given[rows]]
        parts.append(self.identity(self._hide(rows, ~self.known[rows])))
        if self.params.tags_and_genres:
            parts.append(self.tags[rows] @ self.tag_vectors)
        return F.normalize(self.book_layers(torch.cat(parts, dim=1)), dim=1)

    def readers(self, history: Tensor, weights: Tensor) -> Tensor:
        """A row per reader, or a table of points per reader if they get several."""
        # Each different book is worked out once, however many readers read it.
        rows, places = history.unique(return_inverse=True)
        hidden = self._hide(rows, torch.zeros_like(rows, dtype=torch.bool))
        vectors = torch.cat([self.read(hidden), self.read_text(self.text[rows])], dim=1)
        if self.params.points:
            # The share of each book in each point. It starts from the rating weights,
            # and an empty place, with weight 0, gets nothing.
            # `embedding` adds up its gradients in a fixed order, unlike plain indexing.
            preference = F.embedding(places, self.attention(vectors))
            shares = (preference + weights.log()[:, :, None]).softmax(dim=1)
            averages = [
                F.embedding_bag(places, vectors, per_sample_weights=share, mode="sum")
                for share in shares.unbind(dim=2)
            ]
            return F.normalize(self.reader_layers(torch.stack(averages, 1)), dim=2)
        total = F.embedding_bag(places, vectors, per_sample_weights=weights, mode="sum")
        average = total / weights.sum(dim=1, keepdim=True)
        return F.normalize(self.reader_layers(average), dim=1)

    def temperature(self) -> Tensor:
        return self.log_temperature.exp()

    @property
    def device(self) -> torch.device:
        return self.log_temperature.device

    def _hide(self, rows: Tensor, unknown: Tensor) -> Tensor:
        """Swap `unknown` books for the "unknown" one, and others by chance."""
        if self.training:
            drawn = torch.rand(rows.shape, device=rows.device)
            unknown = unknown | (drawn < self.params.id_dropout)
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
        rows = torch.arange(self.count, device=self.device)
        with torch.no_grad():
            return torch.cat([self.books(r) for r in rows.split(AT_ONCE)]).cpu().numpy()

    def reader_vectors(self, history: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The vector of each reader, from `grbookrec.features.readers.describe`."""
        self.eval()
        rows = zip(
            torch.from_numpy(history).to(self.device).split(AT_ONCE),
            torch.from_numpy(weights).to(self.device).split(AT_ONCE),
            strict=True,
        )
        with torch.no_grad():
            return torch.cat([self.readers(*part) for part in rows]).cpu().numpy()


def closeness(readers: Tensor, books: Tensor) -> Tensor:
    """The score of every book for every reader, from the reader's closest point."""
    if readers.ndim == 2:
        return readers @ books.T
    scores = readers.flatten(0, 1) @ books.T
    return scores.view(*readers.shape[:2], len(books)).amax(dim=1)


def batch_loss(
    readers: Tensor, books: Tensor, logq: Tensor, known: Tensor, temperature: Tensor
) -> Tensor:
    """How badly each reader's own book is told from the others in the batch.

    `logq` corrects for popular books being drawn more often as wrong answers.
    """
    scores = closeness(readers, books) / temperature - logq
    own = torch.arange(len(scores), device=scores.device)
    return F.cross_entropy(scores.masked_fill(known, -torch.inf), own)


def train_step(
    model: TwoTower, optimizer: torch.optim.Optimizer, batch: Batch, logq: Tensor
) -> float:
    model.train()
    history, weights, targets, known = (
        torch.from_numpy(part).to(model.device) for part in batch
    )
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


class Fitting:
    """The training of a model. It can be saved after an epoch, and continued."""

    def __init__(
        self,
        model: TwoTower,
        examples: Examples,
        *,
        batch_size: int,
        learning_rate: float,
        epochs: int,
        rng: np.random.Generator,
    ) -> None:
        self.model, self.examples, self.rng = model, examples, rng
        # Batches of nearly the same size, at most `batch_size`.
        self.per_epoch = -(-examples.per_epoch // batch_size)
        self.steps = steps = self.per_epoch * epochs
        self.optimizer = model.optimizer(learning_rate)
        warmup = max(1, min(1_000, steps // 10))

        def speed(step: int) -> float:
            """Speed up at first, then slow down along a cosine until it stops."""
            slowed = 0.5 * (1 + np.cos(np.pi * step / steps))
            return float(min((step + 1) / warmup, slowed))

        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, speed)
        self.logq = torch.from_numpy(examples.logq).to(model.device)
        self.step, self.seen = 0, 0

    def step_once(self, targets: np.ndarray) -> float:
        batch = self.examples.batch(targets, self.rng)
        loss = train_step(self.model, self.optimizer, batch, self.logq)
        self.schedule.step()
        self.step, self.seen = self.step + 1, self.seen + len(targets)
        return loss

    def points(self, count: int) -> Iterator[tuple[int, float]]:
        """Train, and stop `count` times along the way, the last time at the end.

        Gives the examples seen so far, and the average loss since the stop before.
        """
        stops = {round(self.steps * point / count) for point in range(1, count + 1)}
        losses = []
        while self.step < self.steps:
            epoch = self.examples.epoch(self.rng)
            for targets in np.array_split(epoch, self.per_epoch):
                losses.append(self.step_once(targets))
                if self.step in stops:
                    yield self.seen, float(np.mean(losses))
                    losses = []

    def state(self) -> dict[str, Any]:
        """Everything that is needed to go on as if nothing had happened."""
        if self.step % self.per_epoch:
            raise ValueError("A training can only be saved at the end of an epoch")
        gpu = self.model.device.type == "cuda"
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "schedule": self.schedule.state_dict(),
            "step": self.step,
            "seen": self.seen,
            "draws": self.rng.bit_generator.state,
            "torch_draws": torch.get_rng_state(),
            "gpu_draws": torch.cuda.get_rng_state() if gpu else None,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.step, self.seen = state["step"], state["seen"]
        self.rng.bit_generator.state = state["draws"]
        torch.set_rng_state(state["torch_draws"].cpu())
        if state["gpu_draws"] is not None:
            torch.cuda.set_rng_state(state["gpu_draws"].cpu())


@dataclass(frozen=True)
class Saved:
    """A trained model that isn't tied to a catalog yet."""

    params: Params
    keys: BookKeys
    is_target: np.ndarray
    weights: dict[str, Tensor]

    def model(self, works: np.ndarray, inputs: BookInputs) -> TwoTower:
        """The model for the books `works`, whose `inputs` were made with `keys`.

        A book that wasn't there in training gets the "unknown" vectors.
        """
        rows = places_in(self.keys.works, works)
        # Row -1 is the last one, which stands for "unknown".
        is_target = np.append(self.is_target, False)[rows]
        model = TwoTower(inputs, is_target, self.params)
        weights, kept = dict(self.weights), torch.from_numpy(np.append(rows, -1))
        for name in ("identity.weight", "read.weight"):
            weights[name] = weights[name][kept]
        # The catalog may lack the last authors, and the model would be too small.
        authors, size = weights["authors.weight"].shape
        model.authors = nn.Embedding(authors, size)
        model.load_state_dict(weights)
        return model


def save(model: TwoTower, keys: BookKeys, path: Path) -> None:
    content = {
        "params": model.params.model_dump(),
        "weights": {name: value.cpu() for name, value in model.state_dict().items()},
        "is_target": model.known.cpu(),
        "tags": keys.tags.tolist(),
        "genres": keys.genres.tolist(),
    }
    for name in ("works", "authors", "means", "spreads"):
        content[name] = torch.from_numpy(getattr(keys, name))
    torch.save(content, path)


def open_saved(path: Path) -> Saved:
    content = torch.load(path, map_location="cpu", weights_only=True)
    arrays = {n: content[n].numpy() for n in ("works", "authors", "means", "spreads")}
    names = {n: np.array(content[n], dtype=str) for n in ("tags", "genres")}
    return Saved(
        params=Params.model_validate(content["params"]),
        keys=BookKeys(**arrays, **names),
        is_target=content["is_target"].numpy(),
        weights=content["weights"],
    )


def _layers(dropout: float, *sizes: int) -> nn.Sequential:
    """Layers of these sizes. All but the last end with GELU and dropout."""
    *inner, last = pairwise(sizes)
    layers: list[nn.Module] = []
    for before, after in inner:
        layers += [nn.Linear(before, after), nn.LayerNorm(after)]
        layers += [nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers, nn.Linear(*last))
