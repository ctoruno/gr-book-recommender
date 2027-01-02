# Technical plan

Context for every feature, not a task list. The order of work is in `docs/roadmap.md`, and the reasons for each choice are in `docs/decisions.md`. The full design document is in `docs/reference/book-recommender-design-brief.md`. Where the two disagree, this plan and the decision log win.

## 1. Goal and top tasks

Build a two-stage book recommender on the UCSD Goodreads Book Graph (2.36M books, 229M user–book interactions), evaluate it honestly on future data, and show it on a public site.

What people do with it:

1. **A visitor** picks 5–7 books they love or like and gets 10 recommendations, each with a reason ("because you loved X").
2. **A reviewer** reads how it was built, what worked, what didn't, and how it compares with simple baselines.
3. **Anyone technical** can rerun it from the README, after downloading the dataset themselves.

It is a one-shot project. There is no retraining schedule, no user accounts and no monitoring.

## 2. Stages

| Stage | What happens | Where |
|---|---|---|
| Data | Download, convert, clean, split by time | Laptop |
| Baselines | Popularity, ALS, content kNN, and the description embeddings | Laptop |
| Retrieval | Two-tower picks 200 candidates from the catalog | Samples on the laptop, full training on a Modal GPU |
| Ranking | LightGBM re-orders the candidates | Laptop |
| Re-ranking | Exclusions, diversity, caps, explanations | Shared code |
| App | API and recommender page | Modal and Netlify |
| Benchmark | Eight rankers under one protocol | Laptop for classical models, Modal GPU for neural ones |

## 3. Architecture

```mermaid
flowchart LR
    subgraph Laptop
        RAW[data/raw] --> PQ[Parquet tables] --> WIN[Windows A / B / C]
        WIN --> BASE[Baselines]
        WIN --> RANK[Ranker training]
        BUNDLE[Versioned bundle]
        MET[Metrics JSON]
    end
    subgraph Modal
        GPU[GPU runs]
        VOL[(Volume)]
        API[FastAPI + Pipeline]
    end
    WIN -- training inputs --> GPU
    GPU -- checkpoint --> RANK
    RANK --> BUNDLE --> VOL --> API
    BASE --> MET
    RANK --> MET
    MET -- pull request --> SITE[Astro site on Netlify]
    SITE -- /app calls --> API
```

A recommendation request runs in this order:

1. Turn the visitor's books into a history. Loved counts as 5 stars and liked as 4.
2. The user tower turns the history into a vector.
3. Restrict the catalog to the chosen genres, if any, and remove the input and excluded works.
4. Search the FAISS index for the top 200.
5. Compute ranker features and score the candidates.
6. Apply MMR and the caps, then return 10 books with a reason for each.

## 4. Proposed layout

```text
gr-book-recommender/
├── AGENTS.md, CLAUDE.md
├── .claude/                 # subagents, permission rules, guard hook
├── .github/                 # rulesets, CI workflow (001)
├── configs/                 # experiment settings, in TOML
├── docs/                    # plan, roadmap, decisions, specs, reference
├── src/grbookrec/
│   ├── config.py            # pydantic-settings
│   ├── data/                # loaders, schemas, windows
│   ├── features/            # book, user and cross features
│   ├── models/              # two-tower, rankers
│   ├── eval/                # metrics, bootstrap, slices, export
│   └── serving/             # Pipeline, bundle loading
├── pipelines/               # command-line steps; Modal wrappers for GPU steps
├── api/                     # FastAPI app for Modal
├── site/
│   ├── src/content/docs/    # documentation pages
│   ├── src/components/      # recommender UI, results tables
│   ├── src/pages/app.astro  # recommender page
│   └── src/data/            # exported metrics JSON, committed
├── notebooks/               # exploration only
├── tests/acceptance/        # one folder per feature
└── data/                    # gitignored: raw, interim, artifacts
```

GPU steps are thin Modal wrappers around functions in `src/grbookrec/`. The same function runs locally on a small sample, so logic is never written twice.

## 5. Configuration and authentication

- **Settings** live in `src/grbookrec/config.py`. Names are in `.env.example`. Blank values count as unset (`env_ignore_empty=True`), because a copied `.env.example` is all blanks.
- **Modal:** run `uv run modal setup` once on the laptop. CI uses `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` as GitHub secrets. The Modal library reads environment variables, not `.env`.
- **Experiment settings** live in `configs/`, one TOML file per model, checked by Pydantic (008).
- **MLflow:** no account or key. Its usage telemetry is switched off in `grbookrec.tracking`. All model training is tracked in `mlflow.db`, a local SQLite database on the laptop. GPU runs on Modal don't contact MLflow: they print metrics as they train and write them to a log file, and a script imports that file on the laptop afterwards. The committed metrics JSON stays the official record.
- **Netlify:** connected to GitHub in its dashboard, in feature 024. Until then the site is local. `PUBLIC_API_URL` is set there. It is public by design and never holds a secret.
- **Dataset and Open Library:** no authentication.

## 6. Components

### Data

- **Raw files** come from the UCSD Book Graph and are kept as decompressed JSON in `data/raw/`: `goodreads_books.json` (9 GB), `goodreads_interactions_dedup.json` (78 GB), `goodreads_book_authors.json`, `goodreads_book_works.json`, `goodreads_book_series.json` and `goodreads_book_genres_initial.json`. The dataset host has them as `.json.gz`. `pipelines/download.py` checks them against pinned checksums and fetches missing ones. Review files are not used.
- **Known fields.** The maintainers' sample interaction has `user_id`, `book_id`, `review_id`, `is_read`, `rating`, `review_text_incomplete`, `date_added`, `date_updated`, `read_at` and `started_at`. Dates are text with a UTC offset, such as `Thu Aug 17 15:15:28 -0700 2017`, and may be empty. Sample books show `ratings_count` and `average_rating` stored as text, and an empty `language_code`.
- **Memory.** DuckDB and Polars read in a streaming way. Set a DuckDB memory limit and a temporary folder on disk.
- **Manifest.** Every derived table records the raw file checksums, code version, settings and seed that made it.

### Time windows

| Window | Period (D-065) | Used for |
|---|---|---|
| A | Through 2015 | Train the two-tower and baselines |
| `validation` | November and December 2015, the end of A | Early stopping and settings of the retrieval models |
| B | 2016 | Train and choose rankers |
| C | January to October 2017 | Reporting only |

Each cutoff has its own catalog, k-core and book aggregates, all built only from earlier interactions. The served catalog is works with at least 50 ratings as of the cutoff.

### Retrieval

- **Book tower:** frozen embedding of title and description (384), tags (64), first author (32), work ID with dropout (64), genres (10) and four numbers as of the cutoff, through an MLP to 128 dimensions. A setting leaves out tags and genres.
- **User tower:** the last 50 catalog books, each a learned vector (64, with the same dropout) and its text reduced to 64, averaged with the rating weights of ALS, through an MLP to 128 dimensions. Recent books get no extra weight.
- **Several points per reader:** a small attention network gives each history book a share in each of 8 points, starting from the same rating weights. Each point goes through the same MLP. A book's score is that of the closest point, in training and in search. The `points` setting of the model turns this on (031).
- **Targets:** reads of the last 12 months before the cutoff with at least 3 earlier ones, without bulk imports, and at most 20 per reader in each epoch. On `validation`, 12 months did slightly better than 6 for everyone and worse for simulated visitors, so the full training uses 12 months and 10 epochs (011). Histories go back to the start.
- **Training:** in-batch softmax with logQ from the real sampling distribution. About 40% of histories are cut to 3–10 books. Mask other known positives of the same user, not only repeated target books.
- **Books that were never a target** use the "unknown" ID vector and rely on their content.
- **Search:** an exact FAISS index (`IndexFlatIP`), built in memory from the model. `grbookrec.models.search` asks for more than 200 books, drops the reader's own, and cuts to 200. With several points it searches from each one, merges the lists and keeps each book's best score, which is still exact.
- **Comparison:** popularity, ALS and content kNN, on the same users and catalog. The two-tower beat all three on `validation`, so it went on (012). With 8 points per reader it finds more for everyone on `validation` and doesn't lose for simulated visitors, so by the rule of 031 that version goes on to ranking. In window B the gain is about half as large, and for simulated visitors it is negligible in Recall@200 and slightly negative in NDCG@10 and MRR (031).

### Ranking

- **Rows:** 120,000 scored readers of window B are drawn to learn from, and about 100,000 stay after those without a hit leave, with up to 200 candidates each. For 40% of them, the retriever sees only 5–7 favorites, as for a simulated visitor. Another 20,000 readers, each with both kinds of history, serve to stop training, tune and compare (013).
- **Already-read books:** with a short history, the retriever finds books the reader had read but we didn't tell it about. They are left out of the lists to learn from, and marked in the others, where they count as misses (013).
- **Features:** 26 numbers for each candidate, or 22 without tags and genres. They are the groups in §2.3 of the design document, plus reads in the last 3 months and closeness to the nearest of the reader's books, on the retriever's map and by text. Activity rate and time since the last book by an author are left out, because a visitor's books have no dates. A full history means all catalog books read, not the last 50 (014).
- **One function:** `grbookrec.features.ranking.describe` takes one reader's books and candidates, without a database. Training calls it reader by reader, and the app calls it for a visitor. A missing value is NaN.
- **Series:** the series IDs in the book file are different for every book, so two books are in one series when the records of their IDs are the same (014).
- **LightGBM:** the settings in §2.4 of the design document, plus `subsample_freq=1`.
- **Benchmark:** the same candidates, 20 trials per configuration and three seeds. Models are chosen on window B, and window C is reported.

### Evaluation

- **Who is scored:** readers with at least 3 reads before the cutoff, on the books of the window that are in the catalog. Books outside it are left out, and their share is reported. `pipelines/evaluation.py` settles this once for every model (007).
- **Refitting:** none. All models train on window A. Histories and popularity counts run up to the start of the evaluated window.
- **Retrieval:** Recall@10, 50, 100 and 200, NDCG@10 and MRR, against the full served catalog. Never against sampled negatives.
- **NDCG gains:** 2^grade − 1, with the 0–3 grades, as in LightGBM's default.
- **End to end:** NDCG@10, Recall@10 and MRR, with paired bootstrap intervals over users.
- **Slices:** short histories (3–7 books), simulated demo users (5–7 books rated 4 or higher, and only those are excluded from the list), rare books, popularity groups and catalog coverage.
- **Tags:** every headline result appears with and without tags.
- **Titles and descriptions** are a late-2017 snapshot, with no earlier version. So is the list of which books share a series. This is disclosed wherever results that use them appear.

### Serving

- **Bundle:** `v1`, `v2` and so on, each with weights, index, ranker, vocabularies, title search index, book metadata and a manifest. The deployed version number is part of the API's configuration. Aggregates are frozen as evaluated.
- **API:** `GET /health`, `GET /search?q=&limit=` and `POST /recommend`. It loads the bundle once per container and scales to zero.
- **Page:** the site calls `/health` early to wake the API, and shows a "warming up" message meanwhile. The visitor's profile stays in the browser.
- **Target:** under 150 ms per request on a warm container. This is a target to measure, not a promise.

### Site

- Pages come from the design document's §0.2 structure, each with a Planned, In progress or Done badge.
- The pages teach: a narrative on why each step is done the way it is, written for someone who knows basic machine learning. The decision log stays internal.
- The site renders nothing from outside `site/`, so Netlify's built-in rule is enough to skip builds that change nothing.

## 7. Safety design

| Risk | Control |
|---|---|
| Dataset content is published | An explicit list of allowed response fields in the API; a bundle check for descriptions and user rows; gitignore patterns |
| Catalog is copied through `/search` | Low result limit, minimum query length, rate limiting |
| Unexpected Modal bill | $30 workspace budget, `max_containers=2`, request size limit, approval before each GPU run |
| Future data leaks in | Tests that change later data and expect no difference in earlier tables or features |
| Window C is used to choose | The loader refuses window C outside a reporting run, and each use is logged |
| Training and serving disagree | One feature module and a parity test |
| A published artifact changes | Version folders are write-once and checked by checksum |
| Secrets leak | `.env` ignored, gitleaks before each commit, agent can't read `.env` |
| The agent breaks a git rule | Rulesets on GitHub, plus the local hook |

**Limits to know about:** the local hook and permission rules catch the usual form of a command, not every possible form. A script or shell redirect can still write to a protected folder. `slowapi` counts requests per container by default, so with two containers the real limit can be twice the setting. The Modal budget is the firm cost limit, and the user sets it in the Modal dashboard.

## 8. Checked and unchecked assumptions

Checked on 2026-12-23:

- The planned Python packages resolve together from prebuilt files for Python 3.12 on Windows and Linux.
- `implicit` 0.7.3 trains a small ALS model with NumPy 2.5.5 on Linux.
- Astro 7.5.3 needs Node 22.23.4 or later. `@astrojs/check` 0.9.12 accepts TypeScript 5 or 6, while npm's latest is 7, so pin version 6.
- Starlight 0.43.4 needs Astro 7.2.10 or later.
- `torch` 2.16.0 (CPU), `faiss-cpu` 1.16.1 and `implicit` 0.7.3 with NumPy 2.5.5 import and run on the Windows laptop. `implicit` warns that OpenBLAS should use one thread (`OPENBLAS_NUM_THREADS=1`), which matters for 008.
- MLflow 3.19.0 runs on the Windows laptop with a SQLite database, and accepts metrics after the fact with their original steps and timestamps.
- Modal accepts the credentials on the laptop, and the workspace budget is set to $30 a month (confirmed by the user).
- Pages at `/docs/...`, a home page and `/app` work side by side in one Starlight site. Docs files go in `site/src/content/docs/docs/`.
- The six raw files match the official archives by CRC-32 and size. Field types, missing values and file sizes are in `site/src/data/data-probe.json`, written by `pipelines/probe.py` (003).
- DuckDB scans all 228,648,342 interactions on the laptop with a 12 GB memory limit. The fields the probe needs take 1.6 GB as Parquet. The raw files take 88 GB, and the Open Library dump is 12.7 GB, so everything fits in the free disk space (003).
- `pipelines/ingest.py` converts the six raw files to Parquet on the laptop in about 7 minutes, with peak memory of 6.6 GB. The tables take 5.4 GB, of which interactions are 3.6 GB. No value failed its type, and row counts and empty shares match the probe (004).
- `pipelines/clean.py` turns those tables into works, editions and reads on the laptop in about 3 minutes, with peak memory of 12.4 GB. They take 1.6 GB: 1,285,209 works and 106,932,913 reads. 84% of works have a tag, and only 8 of the 208,881 without one have 50 or more reads (005).
- `pipelines/split.py` builds the 5-core, catalog and book aggregates for all three cutoffs on the laptop in under 2 minutes, with peak memory of 11.4 GB. The tables take 71 MB. The catalog has 125,851 works before window B and 147,422 before window C. About 30% of the books to predict in window B aren't in it (006).
- `pipelines/evaluation.py` settles who is scored in `validation` and window B in about 3 minutes, with peak memory of 12.4 GB. The tables take 56 MB. `pipelines/popularity.py` then builds and scores lists of 200 for both profiles in under 2 minutes, with peak memory of 10.0 GB. It scores 343,194 readers in window B, and 68% of what they read was in the catalog (007).
- ALS on all of window A, 72 million reads of 125,851 catalog books, fits easily. `pipelines/als.py` trains 256 factors in about 90 seconds per window on the laptop, and scores both windows and profiles in 14 minutes, with peak memory of 9.4 GB. The models take 244 MB. Reruns give identical vectors with 1, 4 or 8 threads (008).
- The CPU-only PyTorch build is locked for Windows and Linux from PyTorch's own package index, and brings no CUDA packages (009).
- `pipelines/embed.py` encodes the titles and descriptions of the 147,422 books in any window's catalog with `all-MiniLM-L6-v2` on the laptop in 55 minutes, with peak memory of 1.2 GB. The files take 260 MB. No GPU was needed. `pipelines/content.py` scores both windows and profiles in 11 minutes, with peak memory of 9.4 GB (009).
- `pipelines/two_tower.py --sample` trains the two-tower on a quarter of the `validation` readers in about 2.5 minutes on the laptop, with peak memory under 9 GB. A full epoch would take about 5 minutes without a GPU. Reruns on several threads give identical numbers (010).
- The GPU build of PyTorch from PyPI works in a Modal container, at the version locked for the laptop. Batches of 4,096 use 1.1 GB of GPU memory, and take 0.07 seconds on an A10 (011).
- Modal had no L4 free for 17 minutes, so jobs accept an A10 too. An upload of 1.3 GB in one piece broke on the home connection. In parts of 64 MB it works (011).
- `tune` trained four models on Modal in 15 minutes, for $0.84 at list prices. `full` trained the four models that later features use in 16 minutes, for $1.25. Each takes about 67 MB. Two trainings with the same settings and seed gave identical numbers on the GPU (011).
- `pipelines/retrieval.py` scores both versions of the two-tower in both windows and profiles in 26 minutes on the laptop, with peak memory of 10.6 GB. FAISS and PyTorch work in one process on Windows. The search finds the same books as brute force, apart from ties within rounding, in about 3 ms for one visitor (012).
- On Modal, `points-tune` and `points-full` trained eight models with several points per reader for $3.22 at list prices, each training in 15 to 21 minutes. With 8 points, a batch uses 2.9 GB of GPU memory. `pipelines/retrieval.py --multi-interest` scores both versions in 109 minutes on the laptop, with peak memory of 11.3 GB. The search finds the same books as brute force, apart from ties within rounding, in about 4 ms for one visitor (031).
- `pipelines/ranker_data.py` draws 140,000 readers of window B and makes their candidates with both versions of the chosen retriever in 20 minutes on the laptop, with peak memory of 9.2 GB. The tables take 325 MB. For each version, about 98,000 readers and 18.3 million rows stay to learn from, and 7.8 million rows to tune on. In the lists made from 5–7 favorites, 42% of the top 10 are books the reader had already read, and 4% are hits (013).
- `pipelines/ranker_features.py` describes the 52 million candidates of both versions in 9 minutes on the laptop, with peak memory of 9.2 GB. The tables take 1.8 GB. One list takes about 1.7 ms. The app and training get identical numbers for the same list, and numbers within 0.00001 for a part of it (014).
- About half of the catalog books share a series with another one. For a visitor, a book is the next in a series for 0.4% of the candidates and 1.3% of the hits, against 2.3% and 8.3% with a full history (014).
- The series file has no position for each book. It can only be read from titles, for 56% of the books in a series (003).

Still to verify:

| Assumption | Feature |
|---|---|
| **Verify:** the hook setting `onFailure` blocks a call when the guard itself fails. The guard and gitleaks run on Windows, and the installed Claude Code (2.1.357) is newer than the 2.1.295 it needs. | 001 |
| **Verify:** Netlify's built-in skip rule builds the first deploy of a new branch. If it doesn't, always build when `CACHED_COMMIT_REF` equals `COMMIT_REF`. | 024 |
| **Verify:** 20M ranker rows as `float32` fit in memory for LightGBM and XGBoost | 015 |
| **Verify:** the Open Library editions dump (12.7 GB) contains cover IDs for most of the catalog | 020 |
| **Verify:** Modal memory snapshots work with PyTorch, FAISS and LightGBM loaded, and shorten cold starts | 022 |
| **Verify:** `torch-rechub` models work with a custom softmax loss | 025 |

FastAPI, FAISS, sentence-transformers, Optuna and `slowapi` were checked for installability only. Read their current docs when writing the spec that first uses them.

## 9. Testing

- **Synthetic book graph.** A seeded generator makes a few hundred users and books with planted taste groups, series, editions, missing values and awkward dates. It is built up from feature 004 and shared by later tests.
- **Default run:** offline and fast. A fixture blocks network access.
- **`live` tests:** real Modal, Netlify, Open Library and dataset files. Run by hand.
- **Leakage tests:** change data after a cutoff and check that nothing before it changes.
- **Parity test:** one example through the training and serving paths gives identical features.
- **Model quality is reported, never asserted.** A test may check that a model learns the planted groups in synthetic data.
- **CI:** Python checks and the default tests on every push. From 002, the site check and build too.

## 10. Later features

Not planned. Don't build toward them.

- EASE baseline
- DCN-v2 in the ranker benchmark
- SASRec-style user tower
- Mixed or hard negatives
- Review text features
- Multilingual books
- Use of negative feedback in the models
- Own subdomain (Q8)
