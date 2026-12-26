# gr-book-recommender

A two-stage book recommender built on the UCSD Goodreads Book Graph: a two-tower network retrieves candidates, and a learning-to-rank model re-orders them. It is a personal, non-commercial academic project, and it is still being built. The site in this repository explains how it works and why, and the [roadmap](docs/roadmap.md) shows what comes next.

## Setup

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/), then:

```text
git clone https://github.com/ctoruno/gr-book-recommender.git
cd gr-book-recommender
uv sync
```

`uv sync` installs the exact package versions the project was built with, and Python 3.12 if you don't have it.

**You don't need a `.env` file to start.** Create one only to change a setting: copy `.env.example` to `.env` and fill in the lines you need. The useful one for now is `GRBOOKREC_DATA_DIR`, which keeps the dataset somewhere other than `data/`, such as on a larger disk. `.env` can hold secrets, so Git ignores it. Never commit it.

If you plan to commit changes, also run `uvx pre-commit install` once. Before each commit, it looks for secrets and large files, and stops commits made directly to `main`.

## Project structure

```text
gr-book-recommender/
├── src/grbookrec/        Shared Python package, for training and for the app
│   ├── data/             What the raw files are, and how to check them
│   └── eval/             Metrics, intervals and the format of the results
├── pipelines/            One script per step, listed under Pipelines
├── tests/                Shared test setup, and a generator of made-up book data
│   └── acceptance/       Tests for each feature, one folder per feature
├── site/                 The documentation site, built with Astro and Starlight
│   ├── public/           Files served as they are
│   └── src/
│       ├── content/      The pages
│       ├── components/   Parts the pages share, such as tables
│       └── data/         Results written by the pipelines and shown on the pages
├── docs/                 Plan, roadmap, decision log and open questions
│   ├── specs/            What each feature must do, agreed before it is built
│   └── reference/        Original design documents, kept unchanged
├── data/                 The dataset. Stays on your computer, never committed
│   ├── raw/              Original files, never changed
│   └── interim/          Tables made from them, which can be rebuilt
├── .github/              Automatic checks and branch protection rules
└── .claude/              Settings, guards and reviewers for the coding agent
```

`data/` appears when you run the pipelines. Folders for later features, such as the API, are added when those features are built.

## Checks

| Command | What it checks |
|---|---|
| `uv run pytest` | The code does what each feature promises. Uses small, made-up data, so it needs neither the dataset nor a network connection. |
| `uv run ruff check .` | Common mistakes, unused code and import order. |
| `uv run ruff format --check .` | Formatting. To fix it, run `uv run ruff format .` |
| `uv run pyright` | Types: that values are used in ways that fit what they are. |

GitHub runs all four on every push, and also checks, builds and tests the site.

Two groups of tests are left out of `uv run pytest`:

- `uv run pytest -m site` reads the finished site, so build it first. See [Site](#site).
- `uv run pytest -m live` uses the real dataset, Modal and the other outside systems. It needs a Modal token and the results of every step under [Pipelines](#pipelines), and it reads the raw files again, so it is slow.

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

## Pipelines

Each step is a script in `pipelines/`. Run them from the root of the repository, in this order:

| Command | What it does |
|---|---|
| `uv run python pipelines/doctor.py` | Checks that Modal, the dataset host and Open Library are reachable. |
| `uv run python pipelines/download.py` | Downloads the six raw files that are missing, and checks all of them against known checksums. It never changes a file that is already there. |
| `uv run python pipelines/probe.py` | Measures the raw files: dates, missing values, languages and series. Writes the report behind the site's data page. |
| `uv run python pipelines/ingest.py` | Converts the raw files to typed Parquet tables in `data/interim/ingest/`. Earlier tables are replaced only if the whole run succeeds. |
| `uv run python pipelines/clean.py` | Merges editions into works, keeps the ones in English or with no language, turns shelf names into tags, and gives each read one date. Writes 1.6 GB of tables to `data/interim/clean/`, replaced in the same way. |
| `uv run python pipelines/split.py` | Counts what was known before each time window: reads and ratings of every work, which users and works pass the 5-core filter, and which works are in the catalog. Writes 71 MB of tables to `data/interim/split/`, replaced in the same way. |
| `uv run python pipelines/evaluation.py` | Settles which readers and books every model is scored on, and draws the favorites of the simulated visitors. Writes 56 MB of tables to `data/interim/evaluation/`, replaced in the same way. |
| `uv run python pipelines/popularity.py` | Scores the simplest baseline, which suggests what everyone has been reading lately. Writes its results to the site, and the score of each reader to `data/interim/results/`. |

- `doctor` needs a Modal token. Run `uv run modal setup` once to store one on your computer. The other steps don't use Modal.
- The raw files take 88 GB in `data/raw/`, and the tables about 5 GB more.
- `ingest` doesn't need the results of `probe`, so you can skip `probe` if you only want the tables.

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset, which has its own terms: academic use only, no redistribution and no commercial use.
