# gr-book-recommender

A two-stage book recommender built on the UCSD Goodreads Book Graph: a two-tower network retrieves candidates, and a learning-to-rank model re-orders them. It is a personal, non-commercial academic project, and it is still being built. The site in this repository explains how it works and why, and the [roadmap](docs/roadmap.md) shows what comes next.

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

## Site

The site is in `site/`. It isn't online yet, so you run it on your computer. It needs Node 22.23.4 or later:

```text
npm ci --prefix site
npm run check --prefix site
npm run build --prefix site
uv run pytest -m site
npm run preview --prefix site
```

`preview` serves the finished build. While writing, `npm run dev --prefix site` shows changes as you save.

## Outside systems

To check that Modal, the dataset host and Open Library are reachable:

```text
uv run modal setup
uv run python pipelines/doctor.py
```

`modal setup` is needed once, and stores a Modal token on your computer.

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset, which has its own terms: academic use only, no redistribution and no commercial use.
