# gr-book-recommender

A two-stage book recommender built on the UCSD Goodreads Book Graph: a two-tower network retrieves candidates, and a learning-to-rank model re-orders them. It is a personal, non-commercial academic project, and it is still being built. The site in this repository explains how it works and why, and the [roadmap](docs/roadmap.md) shows what comes next.

## Contents

- [Setup](#setup)
- [Project structure](#project-structure)
- [Checks](#checks)
- [Site](#site)
- [Pipelines](#pipelines)
- [Experiment tracking](#experiment-tracking)
- [License](#license)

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
│   ├── eval/             Metrics, intervals and the format of the results
│   ├── features/         What the models are told about books and readers
│   └── models/           The models that make recommendations
├── configs/              Settings of the trained models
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
| `uv run python pipelines/als.py` | Trains and scores the second baseline, which suggests what readers with similar habits have read. Compares it with popularity. Takes about 15 minutes and writes 244 MB of models to `data/interim/als/`. With `--tune`, it tries the settings listed in `configs/als.toml` instead, in about 5 minutes. |
| `uv run python pipelines/embed.py` | Turns the title and description of each catalog book into a vector, with a small language model that runs on your computer. Takes about an hour and writes 260 MB to `data/interim/embeddings/`. Running it again encodes only what changed, and a run that was stopped continues where it was. With `--measure`, it reports how much of the texts the model leaves unread instead, in under a minute. |
| `uv run python pipelines/content.py` | Scores the third baseline, which suggests books that sound like the ones a reader has read. Compares it with popularity. Takes about 11 minutes. |
| `uv run python pipelines/two_tower.py --sample` | Rehearses the main retrieval model, a neural network with two towers: trains it once on a small sample, with the settings in `configs/two_tower.toml`, and measures how it learns. Takes about 2.5 minutes and saves no model. |
| `uv run python pipelines/two_tower.py --prepare` | Writes what the full training needs to `data/interim/two-tower/inputs/`. Takes about 3 minutes and writes 0.9 GB. |
| `uv run modal run --detach pipelines/two_tower_modal.py --job tune` | **Costs money.** Trains the model on a rented GPU. See [Training on Modal](#training-on-modal). |
| `uv run python pipelines/two_tower.py --fetch tune` | Gets the results of a job, records them in MLflow and writes them to the site. After the job `full`, it also saves the models in `data/interim/two-tower/models/`, and after `points-full` in `data/interim/two-tower/multi-interest/`. |
| `uv run python pipelines/retrieval.py` | Scores the trained two-tower, with and without tags, and compares it with the three baselines. Takes about 26 minutes. With `--measure`, it checks instead, in about a minute, that the search finds the same books as brute force, and how fast it is. |
| `uv run python pipelines/retrieval.py --multi-interest` | Scores the variant that gives each reader several points instead of one, compares it with the two-tower and the baselines, and settles which of the two goes on. Takes just under two hours. |
| `uv run python pipelines/ranker_data.py` | Makes the examples that the ranking models will learn from: 200 candidates for each of 140,000 readers, graded by what they went on to read. Uses the settings in `configs/ranker.toml`. Takes about 20 minutes and writes 325 MB to `data/interim/ranking/`, replaced only if the whole run succeeds. |
| `uv run python pipelines/ranker_features.py` | Describes each of those candidates with up to 26 numbers, about the reader, the book and how the two fit. Takes about 9 minutes and writes 1.8 GB to `data/interim/ranker-features/`, replaced in the same way. |

- `doctor` and the full training need a Modal token. Run `uv run modal setup` once to store one on your computer. The other steps don't use Modal.
- The raw files take 88 GB in `data/raw/`, and the tables about 5 GB more.
- Every training run is recorded with MLflow. See [Experiment tracking](#experiment-tracking).
- `embed` downloads a language model the first time. See [The embedding model](#the-embedding-model).
- `ingest` doesn't need the results of `probe`, so you can skip `probe` if you only want the tables.

### The embedding model

`embed` reads the books with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), a small, openly licensed (Apache 2.0) language model published on [Hugging Face](https://huggingface.co/), a site for sharing models.

**You don't have to download it yourself.** The first run of `embed` does it, and later runs use the copy on your computer. It takes about 90 MB, and needs no account and no key.

- **Where it goes:** `.cache/huggingface/hub/` in your home folder, not in this repository. To keep it somewhere else, set the environment variable `HF_HOME` to another folder before you run `embed`. To free the space, delete the folder `models--sentence-transformers--all-MiniLM-L6-v2` there. The next run downloads it again.
- **Which version:** always the same one. `pipelines/embed.py` names the exact revision, so a later change to the model on Hugging Face doesn't change our results.
- **Without a connection:** once the model is on your computer, set the environment variable `HF_HUB_OFFLINE` to `1`, and nothing contacts Hugging Face.
- **What is sent:** only the request for the model's files. The model runs on your own processor, so the titles and descriptions never leave your computer. Hugging Face's usage reports are switched off.

Two warnings are harmless. One says that the requests are "unauthenticated", which only means you have no account. On Windows, another says that symlinks aren't supported, which means the files may take a little more space.

### Training on Modal

The full training runs on [Modal](https://modal.com/), which rents computers with a GPU by the second. The laptop could do it too, but would need several hours. There are five jobs, and each is started with `modal run` and collected with `--fetch`:

| Job | What it does | Machine time | Cost in December 2026 |
|---|---|---|---|
| `short` | Trains on a sample, stops on purpose and goes on. It shows that everything works. | 1 minute | $0.02 |
| `tune` | Trains four models on `validation`, to compare the settings in `[grid]` of `configs/two_tower.toml`. Copy the winner to `[full]` by hand. | 38 minutes | $0.84 |
| `full` | Trains the four models that later steps use: for each window, with and without tags. | 57 minutes | $1.25 |
| `points-tune` | Trains four models on `validation` that give each reader 1, 2, 4 or 8 points, as listed in `[points]` of the same file. Copy the winner to `chosen` by hand. | 68 minutes | $1.48 |
| `points-full` | Like `full`, with the chosen number of points per reader. | 80 minutes | $1.74 |

- **Up to four trainings run at the same time,** so you wait only for the longest. They go on when you close the terminal.
- **Limits:** a training stops after an hour and gets at most three attempts. To be safe, also set a budget in Modal's dashboard.
- **An interrupted job continues.** Start it again with the same command. Finished trainings aren't repeated, and the others go on from their last epoch. If you change the code, the settings or the data, it counts as a new job.
- **What is sent:** reading histories with numbers in the place of user IDs, and what describes the books, but no titles or descriptions. They go to a Volume, which is storage that only your Modal account can see.
- **To clean up,** once everything is fetched, run `uv run modal volume delete grbookrec-two-tower`. The models stay on your computer.

## Experiment tracking

Training a model means trying several settings and keeping one. [MLflow](https://mlflow.org/) is our notebook for that: each time a model is trained, it records which settings were used and how well they did. Without it, the choice would rest on numbers that scrolled past in a terminal.

We run it on our own computer, so it needs no account. The records go to one file, `mlflow.db`, which Git ignores, and MLflow's own usage reports are switched off.

To look at the runs, start the viewer from the root of the repository and open <http://127.0.0.1:5000>:

```text
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The runs are grouped into experiments:

| Experiment | Filled by | What it is for |
|---|---|---|
| `als-tune` | `pipelines/als.py --tune` | Choosing settings, with one run for each combination in `configs/als.toml`. Sort by `all.recall_at_200`: the best one goes into `[chosen]` in that file, by hand. |
| `als` | `pipelines/als.py` | The model with the chosen settings, with one run for each time window. |
| `two-tower-sample` | `pipelines/two_tower.py --sample` | Rehearsals of the two-tower. Each run also holds curves, which show the loss and the scores after a growing number of examples. |
| `two-tower` | `pipelines/two_tower.py --fetch` | The trainings on Modal, with one run for each and a point in the curves for every epoch. The tag `job` tells the jobs apart. |

Don't compare scores between `als` and the others: the others are scored on only a sample of the readers, to be quick.

Each run holds:

- **Settings:** those of the model, and the random seed.
- **Scores:** recall, NDCG, MRR and coverage, for each group of readers, and the training time.
- **Origin:** the time window, the code version, whether there were uncommitted changes, and a checksum that identifies the data.

It never holds readers, books or the models themselves.

MLflow is for our own use while we work. The official results are the files in `site/src/data/results/`, which are committed and feed the site. If you delete `mlflow.db`, you lose the history of what was tried, but no published result.

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset, which has its own terms: academic use only, no redistribution and no commercial use.
