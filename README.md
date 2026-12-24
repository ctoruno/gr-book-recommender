# gr-book-recommender

A two-stage book recommender built on the UCSD Goodreads Book Graph: a two-tower network retrieves candidates, and a learning-to-rank model re-orders them. It is a personal, non-commercial academic project, and it is still being built. See the [roadmap](docs/roadmap.md).

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```text
uv sync
```

## Checks

```text
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

The default tests make no network calls.

## Outside systems

To check that Modal, the dataset host and Open Library are reachable:

```text
uv run modal setup
uv run python pipelines/doctor.py
```

`modal setup` is needed once, and stores a Modal token on your computer.

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset, which has its own terms: academic use only, no redistribution and no commercial use.
