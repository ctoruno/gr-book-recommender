# Hybrid Book Recommender on the UCSD Goodreads Book Graph

**Design document: two-stage retrieval + ranking, web app, and deployment**

> **Who this is for.** This document assumes you're comfortable with classical ML (GBDTs, regularization, cross-validation, leakage, evaluation design) and new to deep learning. Deep-learning concepts get a short explanation where they first appear and a fuller entry in [Appendix A](#appendix-a-glossary). Classical ML concepts are used without explanation.
>
> **Conventions.** ★ marks the recommended option in each alternatives table. Citations like *[Kang & McAuley 2018]* point to [Appendix C](#appendix-c-references). Prices and free-tier details are as of December 2026 and change often, so check them before you rely on them.

---

## Contents

0. [Roadmap](#0-roadmap)
1. [System overview](#1-system-overview)
2. [Phase 0: Project site and living documentation](#2-phase-0-project-site-and-living-documentation)
3. [Phase 1: Data and retrieval (two-tower)](#3-phase-1-data-and-retrieval)
4. [Phase 2: Ranking](#4-phase-2-ranking)
5. [Phase 3: Web app](#5-phase-3-web-app)
6. [Phase 4: Deployment](#6-phase-4-deployment)
- [Appendix A: Glossary of models and techniques](#appendix-a-glossary)
- [Appendix B: Library cheat sheet](#appendix-b-library-cheat-sheet)
- [Appendix C: References](#appendix-c-references)

---

## 0. Roadmap

```mermaid
flowchart LR
    subgraph P0["Phase 0 · Site & docs"]
        Z1[0.1 Scaffold site] --> Z2[0.2 Seed docs] --> Z3[0.3 Docs workflow] --> Z4[0.4 Deploy]
    end
    subgraph P1["Phase 1 · Data & retrieval"]
        A1[1.1 Ingest] --> A2[1.2 Clean] --> A3[1.3 Time split] --> A4[1.4 Baselines]
        A4 --> A5[1.5 Book encoders] --> A6[1.6 Two-tower] --> A7[1.7 Train] --> A8[1.8 Index] --> A9[1.9 Evaluate]
    end
    subgraph P2["Phase 2 · Ranking"]
        B1[2.1 Candidates] --> B2[2.2 Labels] --> B3[2.3 Features] --> B4[2.4 Ranker benchmark] --> B5[2.5 Re-rank] --> B6[2.6 Evaluate]
    end
    subgraph P3["Phase 3 · Web app"]
        C1[3.1 Serving pipeline] --> C2[3.2 FastAPI] --> C3[3.3 Recommender page]
    end
    subgraph P4["Phase 4 · Deploy"]
        D1[4.1 Artifacts] --> D2[4.2 Modal API] --> D3[4.3 Connect site] --> D4[4.4 CI/CD] --> D5[4.5 Portfolio]
    end
    P0 --> P1 --> P2 --> P3 --> P4
```

The documentation site is built first and grows with every later step: each step's docs page is part of finishing that step (see [Step 0.3](#step-03-documentation-workflow)).

| Phase | Step | Main output | Runs on |
|---|---|---|---|
| **0. Site & docs** | 0.1 Scaffold Astro + Starlight site | `site/` with docs layout | Laptop |
| | 0.2 Seed docs from this design document | Overview, plan and glossary pages ("Planned" status) | Laptop |
| | 0.3 Set up the docs workflow | Definition of done, decision log, metrics-JSON convention | — |
| | 0.4 Deploy the site | Live `books.<yourdomain>` with PR previews | Netlify |
| **1. Data & retrieval** | 1.1 Ingest raw files → Parquet | Parquet tables on a Modal Volume | Laptop (DuckDB/Polars) → Modal Volume |
| | 1.2 Clean: editions → works, shelves → tags, filtering | `works`, `interactions`, `tags` tables | Modal CPU |
| | 1.3 Global temporal split into windows A / B / C | Split boundaries + per-window tables | Modal CPU |
| | 1.4 Baselines: popularity, implicit ALS, content kNN | Baseline Recall@k / NDCG@k | Modal CPU |
| | 1.5 Book feature encoders | Cached text embeddings, tag vocabulary | Modal GPU (embedding pass) |
| | 1.6 Two-tower architecture | `bookrec/models/two_tower.py` | — |
| | 1.7 Train two-tower on window A | Model checkpoint + W&B runs | Modal GPU (L4 / A10) |
| | 1.8 Build book-vector index | FAISS index of the served catalog | Modal CPU |
| | 1.9 Retrieval evaluation | Recall@{50,100,200}, slice analysis | Modal CPU |
| **2. Ranking** | 2.1 Generate candidates for window-B users | Candidate table (user × ~200 books) | Modal CPU |
| | 2.2 Graded labels from window-B outcomes | Labels column | Modal CPU |
| | 2.3 Point-in-time feature engineering | Ranker feature matrix | Modal CPU |
| | 2.4 Ranker benchmark (8+ models) | Comparison table, chosen ranker | Modal CPU + GPU |
| | 2.5 Re-ranking and business rules | De-dup, exclusions, MMR, explanations | — (serving code) |
| | 2.6 End-to-end evaluation on window C | Final metrics, SHAP, ablations | Modal CPU |
| **3. Web app** | 3.1 Serving pipeline in the shared package | `bookrec.serving.Pipeline` | — |
| | 3.2 FastAPI app | `/health`, `/search`, `/recommend` | Modal |
| | 3.3 Recommender page (React island in the site) | Onboarding → recommendations UI at `/app` | Netlify |
| **4. Deploy** | 4.1 Artifact bundle + promotion script | Versioned artifacts on the Volume | Modal |
| | 4.2 Deploy API | Public HTTPS endpoint | Modal |
| | 4.3 Connect the site to the API | `/app` live, API URL configured | Netlify |
| | 4.4 CI/CD | Tests, site build check, auto-deploy on push | GitHub Actions + Netlify |
| | 4.5 Portfolio packaging | Final docs pass, model card, demo GIF, short README | Site + GitHub |

---

## 1. System overview

### 1.1 How a request flows at serving time

```mermaid
flowchart LR
    U[Visitor picks 5–7 books<br/>loved / liked] --> UT[User tower<br/>history → vector u]
    UT --> IDX[FAISS index<br/>top-200 by u·v]
    IDX --> R[Ranker<br/>cross features → scores]
    R --> RR[Re-rank<br/>de-dup · exclude · MMR · genre filter]
    RR --> OUT[Top 10 + 'because you loved X']
```

- **Retrieval (Phase 1)** searches the whole catalog fast but with limited expressiveness: user and book only meet in a dot product.
- **Ranking (Phase 2)** scores a few hundred candidates with a richer model that sees user × book features together.
- **Re-ranking** applies rules the models shouldn't have to learn (no duplicates, diversity, filters).

### 1.2 Design principles

Four rules apply to every phase. Each one prevents a specific way a recommender project can look good on paper and still be wrong.

#### 1. Every model trains on the past and is evaluated on the future

**What it means.** Pick cutoff dates. Everything before a cutoff can be used for training. Only what happened *after* it can be used to evaluate. No example in the test set may come from earlier than the data the model learned from.

**Why it matters.** It's the recommender version of look-ahead bias in time-series forecasting. With a random 80/20 split of interactions, a user's 2017 reads can land in training while their 2016 reads land in test. The model then "predicts" 2016 behavior while already knowing:

- which books became popular later (a 2017 bestseller looks like a great guess for everyone),
- books that didn't exist yet at the time being predicted,
- how each user's taste evolved afterwards.

None of that is available when the deployed model makes a real recommendation, because it only ever sees the past. A random split therefore produces metrics that overstate real performance, sometimes by a lot. Even the common academic "hold out each user's last item" split leaks, because one user's last item can be dated after another user's training data *[Meng et al. 2020]*.

**How this document applies it.** Steps 1.3 and 2.1 use three consecutive windows: A (train the two-tower), B (train the ranker) and C (final test). Features for any example are computed only from data before that example's cutoff (step 2.3).

#### 2. One shared package (`bookrec`) for feature code

**What it means.** All logic that turns raw data into model inputs lives in a single installable Python package, `src/bookrec/`. Both the training pipelines and the serving API import from it. Nothing is reimplemented on the serving side.

**Why it matters: train/serve skew.** The ranker learns from features like "share of the user's history in this book's genre". Suppose training computes it over the user's last 50 rated books, and the API (written weeks later) computes it over all of the user's books. Nothing crashes. The model just receives inputs from a slightly different distribution than it was trained on, and recommendation quality drops with no error message. This silent failure is one of the most common production bugs in ML systems.

**How it works in practice.** A feature is defined exactly once:

```python
# src/bookrec/features/cross.py
def genre_share(history_genres: list[str], book_genre: str) -> float:
    """Share of the user's history in this book's primary genre."""
    if not history_genres:
        return 0.0
    return sum(g == book_genre for g in history_genres) / len(history_genres)
```

The ranker-data pipeline (`pipelines/build_ranker_data.py`) and the API (`bookrec.serving.Pipeline`) both call `genre_share`. A parity test in CI (step 4.4) feeds the same example through both paths and asserts the outputs are identical.

#### 3. Baselines before models

**What it means.** Before building the two-tower model, build simple methods and measure them on exactly the same split and metrics: popularity, implicit ALS and content kNN (step 1.4).

**Why it matters.**

- **Metrics have no meaning on their own.** Is Recall@100 = 0.25 good? You can only tell relative to what a trivial method gets on the same data. If popularity already reaches 0.22, your deep model adds very little.
- **Simple methods are often hard to beat.** A well-known replication study found that many published neural recommenders lost to properly tuned kNN or matrix-factorization baselines *[Dacrema et al. 2019]*, and a well-tuned dot product beats learned neural similarity functions *[Rendle et al. 2020]*.
- **They're a pipeline sanity check.** Baselines take hours, not days. If their numbers look strange (popularity beating ALS by a wide margin, metrics near zero), the bug is in the data, the split or the metric code. It's much better to find that before spending GPU time.

The project's headline claim is relative: "the hybrid beats ALS by X and content kNN by Y on future data". Baselines make that claim possible.

#### 4. Every step is a script, not a notebook

**What it means.** Each pipeline step (ingest, clean, split, train, build index, train rankers) is a Python script with explicit inputs, outputs and a config, run from the command line, e.g. `modal run pipelines/train_two_tower.py --config configs/two_tower.yaml`. Notebooks are for exploration and for analyzing results the scripts produce. They never create the artifacts the app uses.

**Why it matters.**

- **Hidden state.** Notebook cells can be run out of order, edited after running, or depend on a variable from a deleted cell. The model you trained may not match any order in which the notebook can actually be re-run.
- **Reproducibility.** You'll train once, but the README should let anyone (a recruiter, a reviewer, or you in six months) re-run the full pipeline with a handful of commands and get the same results. Scripts with fixed seeds and saved configs make that possible.
- **Remote execution.** Modal runs functions and scripts as unattended jobs on GPUs. A script maps directly onto that; a notebook doesn't.
- **Version control and testing.** Scripts produce clean git diffs and can import the shared package and be unit-tested. Notebooks are JSON files with embedded outputs, so diffs are hard to read.

In practice: explore in `notebooks/`, then move the code that works into `src/bookrec/` (logic) and `pipelines/` (entrypoints).

### 1.3 Repository layout (single repo)

```
book-recommender/
├── src/bookrec/              # shared package (pip install -e .)
│   ├── data/                 # loaders, schemas, splits
│   ├── features/             # book, user, cross features (used by training AND serving)
│   ├── models/               # two_tower.py, rankers/
│   ├── eval/                 # metrics, bootstrap tests
│   └── serving/              # Pipeline: user tower → FAISS → ranker → re-rank
├── pipelines/                # Modal entrypoints: ingest, clean, train_two_tower, build_index, train_rankers
├── api/                      # FastAPI app deployed on Modal
├── site/                     # Astro + Starlight site on Netlify: docs + recommender page
│   ├── src/content/docs/     # documentation pages (MD/MDX), grows step by step
│   ├── src/components/       # React components: recommender UI, results charts
│   ├── src/pages/app.astro   # the recommender page (React island), added in Phase 3
│   └── src/data/             # metrics JSON written by the pipelines, rendered in docs
├── notebooks/                # EDA and benchmark analysis only (no pipeline logic)
├── tests/
└── README.md
```

---

## 2. Phase 0: Project site and living documentation

The project site is the project's public face. It hosts the documentation from day one and, from Phase 3, the interactive recommender. Build it first and treat documentation as part of finishing each step, so the write-up grows with the work. Reconstructing decisions and results at the end is slower, and the details are already half-forgotten by then.

### Step 0.1: Scaffold the site

**Recommended:** **Astro + Starlight** (Astro's official documentation theme) in `site/`. Starlight gives you sidebar navigation, full-text search, MDX (Markdown with embedded components), code highlighting and dark mode out of the box. Later, the recommender becomes a React component on its own page of the same site (Step 3.3). You already use Astro + Netlify for your portfolio, so there's nothing new to learn on the hosting side.

| Docs framework | Trade-off |
|---|---|
| ★ **Astro + Starlight** | Docs and interactive React pages in one static site; ships little JavaScript; matches your existing stack |
| Docusaurus | React-native docs framework, so custom React pages are easy; heavier pages; a new tool compared with Astro |
| MkDocs Material | Python-native, excellent docs, can generate API reference from docstrings; embedding a React app is awkward, so the demo would need a separate site |
| Quarto | Great for executed notebooks (Python/R); same problem embedding an interactive app |
| VitePress | Lightweight, Vue-based; React components need workarounds |
| README + GitHub wiki | Zero setup; no demo, weak presentation |

### Step 0.2: Site structure and seed content

```
/                       Home: pitch, architecture diagram, project status
                        ("Try the demo" appears in Phase 3)
/app                    The recommender (Phase 3)
/docs/overview          Goals, architecture, design principles (§1)
/docs/data              Dataset, cleaning decisions, EDA findings (Steps 1.1–1.3)
/docs/retrieval         Baselines and two-tower: design, training, results (Steps 1.4–1.9)
/docs/ranking           Benchmark protocol, results, SHAP, ablations (Phase 2)
/docs/app               Serving pipeline and API reference (Phase 3)
/docs/deployment        Infrastructure, costs, CI/CD (Phase 4)
/docs/decisions         Decision log: one short entry per significant choice
/docs/journal           Dated development notes
/docs/glossary          Appendix A
/docs/references        Appendix C
```

**Seed it from this design document.** Split the document into these pages so the very first deploy already has real content. Mark each page **Planned / In progress / Done** with a sidebar badge, and update the badge as steps finish. Visitors see a project that's visibly moving, and the plan turns into the record of what was built.

### Step 0.3: Documentation workflow

**Recommended rules:**

1. **Definition of done.** A step isn't finished until its docs page says what was done, which decisions were made, the results, and what didn't work. Negative results ("hard negatives destabilized training, reverted") are some of the most convincing content in a portfolio.
2. **Decision log.** One short entry per significant choice: context → options considered → decision → consequences. The alternatives tables in this document are decision entries in embryo, so move them over as each decision becomes final.
3. **Results come from data, never hand-copied.** Pipelines write their metrics to JSON files in `site/src/data/` (e.g. `retrieval_metrics.json`, `ranker_benchmark.json`). Docs pages render tables and charts from those files with small React components in MDX. Numbers on the site then always match the latest run, and re-running a pipeline updates the docs automatically.
4. **Figures** produced by notebooks or scripts are saved to `site/src/assets/figures/` and committed alongside the code that made them.
5. **API reference** is generated, not written: export FastAPI's OpenAPI schema at build time and render it (e.g. with the community `starlight-openapi` plugin), or link to the live `/docs` page of the API.
6. **Journal.** A few dated lines per working session. It costs minutes, and it makes the final write-up and any interview walkthrough much easier.
7. **Keep the README short:** a pitch, links to the site and the demo, and the commands to reproduce. The site is the full write-up.

| Results documentation | Trade-off |
|---|---|
| Hand-written tables | Simple; drift out of date with every re-run |
| Links to W&B reports | Rich and interactive; lives on an external service you don't control |
| ★ **Pipeline-exported JSON rendered in the site** | Always current, versioned in git; small up-front effort for the components |

### Step 0.4: Deploy the site

Connect the repo to Netlify with base directory `site/`, build command `npm run build`, publish directory `dist`. Turn on **deploy previews** so every pull request gets its own preview URL, which is useful for checking a docs page before merging. Point a subdomain (`books.<yourdomain>`) at it and link it from the project card on your portfolio site. From here on, every merge to `main` updates the live docs.

---

## 3. Phase 1: Data and retrieval

### Step 1.1: Ingest the raw data

**Recommended:** download the UCSD Book Graph files *[Wan & McAuley 2018; Wan et al. 2019]*, convert JSON → Parquet locally with DuckDB or Polars, and upload the Parquet files to a Modal Volume (`modal volume put`).

Files you need:

| File | Why |
|---|---|
| `goodreads_books.json.gz` | Title, description, `popular_shelves`, `authors`, `series`, `work_id`, ISBNs, page count, year, language |
| `goodreads_book_authors.json.gz` | Author names |
| `goodreads_book_works.json.gz` | Work-level metadata (original title and year) |
| `goodreads_book_series.json.gz` | Series membership and ordering → the "series continuation" feature |
| `goodreads_book_genres_initial.json.gz` | Coarse genre vector per book |
| `goodreads_interactions_dedup.json.gz` | **Has timestamps** (`date_added`, `read_at`), which the time split needs. The CSV version has no dates, so you can't use it here. |
| `goodreads_reviews_dedup.json.gz` | Optional for v1; useful later for review-text features |

| Storage format | Trade-off |
|---|---|
| Raw `.json.gz` on the Volume | Zero effort; every read re-parses JSON, which is very slow at 229M rows |
| ★ **Parquet (partitioned by year for interactions)** | Columnar, compressed, fast with DuckDB/Polars/PyArrow; the standard choice |
| Delta Lake / Iceberg | ACID + time travel; unnecessary for a dataset you write once |
| Postgres / DuckDB database file | Good for ad-hoc SQL; a single DuckDB file is a fine *addition* for EDA, not a replacement |

### Step 1.2: Clean and prepare

**Recommended decisions:**

1. **Collapse editions into works.** Goodreads stores many editions of the same book, so map `book_id → work_id` and aggregate interactions per work. For display, use the edition with the most ratings (its title, ISBN and cover). Do this *before* anything else, or the model will learn that the hardcover and paperback of the same book are "similar books" and recommend them to each other.
2. **Turn shelves into tags.** `popular_shelves` is user-generated and noisy. Lower-case and normalize the names, then drop non-semantic shelves (`to-read`, `currently-reading`, `owned`, `books-i-own`, `kindle`, `library`, `favorites`, `default`, `wish-list`, …). Keep shelves that appear on at least ~50 works, and keep the top ~20 per work, weighted by `log(1 + count)`.
3. **Define positives.** A positive is an interaction with `is_read == True`. Store the rating so you can weight it later. Exclude "to-read" shelving from positives in v1: it signals intent, not consumption, and it's very noisy.
4. **k-core filter.** Keep users with ≥ 5 positives and works with ≥ 5 positives, repeating until stable. Extremely sparse users and books add noise and memory cost without adding learnable signal.
5. **Define the served catalog.** Works with ≥ 50 ratings (roughly 100–200K works). Train on the wider filtered set, but only *serve* the catalog. That keeps the index small and the cold start fast.
6. **Language.** Either keep only English-language works (`language_code`), or use a multilingual text encoder in step 1.5. For an English-language demo, filtering is simpler.

| Decision | Options | Trade-off |
|---|---|---|
| Unit of recommendation | Edition / ★ **Work** | Editions fragment the signal and cause near-duplicate recommendations |
| Positive signal | Shelved (any) / ★ **Read** / Read & rated ≥ 4 | "Shelved" is densest but noisiest; "rated ≥ 4" is cleanest but sparsest. Read + rating weights is the middle ground |
| Sparsity filter | None / ★ **5-core** / 10-core | Stronger filters raise metrics but bias toward heavy users and popular books |

### Step 1.3: Temporal split

**Recommended:** a **global** time split into three consecutive windows. First check the distribution of `date_added` and adjust the boundaries so each window has enough interactions. A reasonable starting point:

| Window | Period (adjust after EDA) | Used for |
|---|---|---|
| **A** | everything through 2015 | Train the two-tower (hold out the last ~2 months of A for early stopping) |
| **B** | 2016 | Generate ranker training data from a *frozen* two-tower |
| **C** | 2017 | Final end-to-end test of the whole pipeline |

**Why three windows?** If the ranker were trained on candidates from a two-tower model that had seen the same interactions, the two-tower score would be overconfident on that data. The ranker would learn to trust it too much, and the result would fall apart on the test set.

| Split strategy | Trade-off |
|---|---|
| Random split | Leaks the future into training; inflates every metric. Don't use it. |
| Leave-last-out per user | Common in papers, but different users' "last" items fall at different times, so global time still leaks *[Meng et al. 2020]* |
| ★ **Global temporal (A / B / C)** | Matches deployment: train on the past, predict the future |
| Rolling-origin windows | Most robust (several A/B/C splits), but multiplies compute; unnecessary for a one-time training |

### Step 1.4: Baselines

**Recommended:** build all three before touching deep learning.

| Baseline | What it captures | Library |
|---|---|---|
| Popularity (most-read in the last 6 months of A) | The "non-personalized" floor | pandas / Polars |
| Implicit ALS *[Hu et al. 2008]* | Pure collaborative filtering | `implicit` |
| Content kNN: mean of the user's history description embeddings → nearest books | Pure content | `sentence-transformers` + `faiss` |
| *(optional)* EASE *[Steck 2019]* on the top ~50K works | A very strong linear CF baseline | NumPy (about 10 lines) |

The two-tower model has to beat **both** ALS and content kNN. If it only beats one, the hybrid isn't adding value yet.

### Step 1.5: Book features and encoders

**Recommended book-tower inputs:**

| Feature | Encoding | Dim |
|---|---|---|
| Description | **Frozen** sentence-transformer (`all-MiniLM-L6-v2` or `bge-small-en-v1.5`), computed once and cached *[Reimers & Gurevych 2019]* | 384 |
| Tags (cleaned shelves) | Learned embedding per tag, weighted mean per book (`nn.EmbeddingBag`) | 64 |
| Author | Learned embedding; authors with < 3 works → shared `UNK` | 32 |
| Work ID | Learned embedding **with ID dropout** (step 1.7) | 64 |
| Coarse genres | 10-dimensional normalized vector from the genres file | 10 |
| Numerics | `log1p(ratings_count)`, average rating, `log1p(num_pages)`, publication year, all standardized | ~4 |

> **Deep-learning note: embeddings.** An embedding is a lookup table that maps a categorical value (a tag, an author, a book ID) to a dense vector of learnable numbers. Think of it as one-hot encoding followed by a linear layer, without materializing the one-hot vector. The values start random and are adjusted by gradient descent like any other weights, so items that behave similarly end up with similar vectors.

| Text encoder | Trade-off |
|---|---|
| TF-IDF + truncated SVD | Cheap and transparent; misses semantics ("gripping" ≈ "page-turner") |
| ★ **Frozen sentence-transformer** | Strong semantics, computed once, cacheable; not tuned to your task |
| Fine-tuned transformer (end to end) | Best fit to the task, but every weight update changes all embeddings, so you can't cache them and GPU cost rises sharply |
| Hosted embedding API (OpenAI, Voyage, …) | High quality, no GPU needed; costs per call, ties the project to a vendor, and the model must be called again at serving time for new books |

### Step 1.6: Two-tower architecture

**Recommended v1:**

- **Book tower:** concatenate the step 1.5 features → MLP `[512 → 256 → 128]` with GELU activations, LayerNorm and dropout 0.1 → **L2-normalize** → book vector **v**.
- **User tower:**
  1. Take the user's last ≤ 50 positives before the target time.
  2. Represent each history book as `[history-ID embedding (64) ‖ projected frozen text embedding (64)]`. This is a cheap lookup and avoids running the full book tower on every history item.
  3. Pool with weights `w = rating_weight × recency_weight` (loved = 1.0, liked = 0.7; exponential decay over position).
  4. Pass through an MLP `[256 → 128]` → **L2-normalize** → user vector **u**.
- **Score:** `s(u, v) = (u · v) / τ`, with τ a learned temperature initialized at 0.05.

> **Deep-learning note: MLP.** A multi-layer perceptron is a stack of linear layers with a non-linear function between them (ReLU/GELU). One linear layer can only make a weighted sum of its inputs. Stacking layers with non-linearities lets the network learn interactions, e.g. "this description + these tags = cozy mystery". Think of it as a learned, differentiable feature-interaction machine.
>
> **Deep-learning note: L2 normalization and temperature.** Dividing a vector by its length makes ‖u‖ = ‖v‖ = 1, so u · v becomes cosine similarity in [−1, 1]. That stops popular books from "winning" just by growing long vectors. Because cosine values are bounded, the scores are divided by a small temperature τ before the softmax so the differences are sharp enough to learn from.

| User-tower option | Trade-off |
|---|---|
| User-ID embedding | Classic matrix factorization; can't handle new users (your demo users are all new) |
| ★ **Weighted pooling of history** | Simple, robust, handles new users; ignores order |
| SASRec-style transformer over history *[Kang & McAuley 2018]* | Models order and recency; more compute and tuning. The best v2 upgrade |
| BERT4Rec *[Sun et al. 2019]* | Bidirectional masked training doesn't match next-item prediction; a properly trained SASRec matches or beats it *[Petrov & Macdonald 2022]* |
| Multi-interest (K vectors, score = max) *[Li et al. 2019; Cen et al. 2020]* | Handles readers with distinct tastes (fantasy *and* history); retrieval cost × K |

| Book-tower / scoring option | Trade-off |
|---|---|
| Linear projection | Can't combine features non-linearly |
| ★ **MLP + L2 + learned τ** | The standard, robust default |
| Residual MLP / DCN-v2 cross layers inside the tower | Deeper or explicit crosses; small gains at this scale |
| Raw (unnormalized) dot product | Vector norm can encode popularity; risk of popular books dominating every list |
| MLP over [u, v] (NCF-style) | Breaks nearest-neighbor retrieval; a well-tuned dot product beats it *[Rendle et al. 2020]* |

### Step 1.7: Training

**Recommended setup:**

1. **Training examples.** For each positive `(user, book, t)` in window A, the input is the user's history before `t` and the target is `book`. Sample at most ~20 targets per user per epoch so heavy readers don't dominate.
2. **Loss: in-batch sampled softmax with logQ correction** *[Yi et al. 2019]*. In a batch of B pairs, each user's own target is the positive and the other B − 1 targets are negatives.

   ```python
   import torch
   import torch.nn.functional as F

   def in_batch_softmax_loss(u, v, log_q, target_ids, tau):
       """u, v: (B, d) L2-normalized; log_q: (B,) log sampling prob of each target book."""
       logits = (u @ v.T) / tau                       # (B, B) scores
       logits = logits - log_q[None, :]               # logQ correction (training only)
       same = target_ids[:, None] == target_ids[None, :]
       eye = torch.eye(len(u), dtype=torch.bool, device=u.device)
       logits = logits.masked_fill(same & ~eye, float("-inf"))  # mask duplicate positives
       labels = torch.arange(len(u), device=u.device)
       return F.cross_entropy(logits, labels)
   ```

   `log_q[i] = log(reads(i) / total_reads)`, computed on window A.
3. **History truncation (critical for the demo).** Demo users provide 5–7 books, while training users have dozens or hundreds. For ~40% of examples, randomly truncate the history to 3–10 books, so the user tower learns to produce good vectors from short profiles.
4. **ID dropout** *[Volkovs et al. 2017]*. With probability 0.2 (higher for rare books), replace the work-ID embedding with a learned `UNK` vector. This forces the content features to carry signal on their own, so books with few interactions still get good vectors.
5. **Optimization defaults:**

   | Hyperparameter | Start with | Notes |
   |---|---|---|
   | Optimizer | AdamW *[Loshchilov & Hutter 2019]* | Adam with correctly decoupled weight decay |
   | Learning rate | 1e-3, linear warmup 1,000 steps, then cosine decay | Warmup avoids unstable early steps |
   | Weight decay | 1e-5 on embeddings, 1e-4 on MLP | |
   | Batch size | 4,096 (as large as fits in GPU memory) | More in-batch negatives → better retrieval |
   | Precision | bf16 mixed precision | Supported on L4/A10; roughly halves memory |
   | Epochs | 3–10, early stopping on validation Recall@100 | Validation = last ~2 months of window A |
   | Embedding dim d | 128 | 64 is fine for development |

6. **Development loop.** Iterate on a 10–20% user sample (or one genre) on a cheap GPU, then do one full run. Log every run to Weights & Biases. Save checkpoints to the Volume.

> **Deep-learning note: what one training step does.** (1) Load a batch of B examples. (2) Forward pass: compute u and v for all of them and the B × B score matrix. (3) Compute the loss. (4) Backward pass: autograd computes the gradient of the loss with respect to every weight. (5) The optimizer updates the weights. One *epoch* is one pass over the training examples. Training is just this loop repeated tens of thousands of times.

| Loss / negatives | Trade-off |
|---|---|
| Full softmax over the catalog | Exact, but needs the whole catalog through the book tower every step; not feasible |
| BPR (pairwise, one sampled negative) *[Rendle et al. 2009]* | Simple; slower convergence and generally weaker than softmax losses |
| ★ **In-batch softmax + logQ** *[Yi et al. 2019]* | Free negatives, principled popularity correction |
| + mixed uniform negatives *[Yang et al. 2020]* | Adds long-tail books as negatives; costs extra forward passes |
| + hard negatives (ANN near-misses) | Sharper distinctions; risk of false negatives. A later refinement |
| + cross-batch memory / queue *[He et al. 2020]* | Many more negatives cheaply; still needs logQ |

### Step 1.8: Index and candidate generation

**Recommended:** compute **v** for every work in the served catalog and store the vectors in a **FAISS `IndexFlatIP`** (exact inner-product search) *[Johnson et al. 2019]*. At ~200K × 128 dimensions, exact search takes milliseconds on a CPU, so you don't need an approximate index.

| Option | Trade-off |
|---|---|
| NumPy matrix multiply + `argpartition` | Fine at this size; no extra dependency |
| ★ **FAISS Flat (exact)** | Exact, fast, and the standard tool; easy to switch to ANN later |
| FAISS IVF / IVF-PQ | Needed at tens of millions of items; adds recall loss and tuning |
| HNSW (`hnswlib`, FAISS HNSW) *[Malkov & Yashunin 2020]* | Excellent recall/speed for ANN; more memory; unnecessary here |
| Vector database (Qdrant, pgvector, …) | Adds a service to run; only worth it with filtering, updates and many users |

### Step 1.9: Retrieval evaluation

**Recommended protocol:**

- **Metrics:** Recall@{50, 100, 200} (the ranker can only re-order what retrieval returns) and NDCG@10, computed against the **full served catalog**. Don't use "rank the positive among 100 sampled negatives": sampled metrics can reverse model rankings *[Krichene & Rendle 2020]*.
- **Users:** those with history in A and positives in the evaluation window.
- **Slices:** (a) **short histories (3–7 books), which is exactly your demo users**; (b) cold or rare books; (c) popularity buckets; (d) catalog coverage (share of books ever recommended).
- **Report** two-tower vs. popularity, ALS and content kNN, with bootstrap confidence intervals.

---

## 4. Phase 2: Ranking

### Step 2.1: Candidate generation for ranker training

**Recommended:** freeze the two-tower model trained on A. Sample ~100K users active in window B. For each one, build the history from interactions **before B starts**, retrieve the top-**200** candidates, and store the two-tower score and rank. Use the **same K at serving**, so the ranker sees the same candidate distribution it was trained on.

| Option | Trade-off |
|---|---|
| Use all users | Most data; ~20M+ rows is already plenty for GBDTs |
| ★ **Sample ~100K users × 200 candidates** | ~20M rows; fast iteration |
| Inject positives that retrieval missed | Teaches features for items the ranker will never see at serving; skip |

### Step 2.2: Labels

**Recommended:** graded relevance from what happened in window B.

| Outcome in B | Label |
|---|---|
| Rated 5 | 3 |
| Rated 4 | 2 |
| Read (lower rating or unrated) | 1 |
| No interaction | 0 |

Drop users with no positive among their candidates: LambdaRank gets no gradient from an all-zero group.

> **Caveat.** Goodreads has no impression logs. "No interaction" means *not observed*, not *disliked*. The labels are still useful because retrieval already judged these candidates plausible, which makes them good **hard negatives**, but don't treat the scores as calibrated probabilities.

| Label scheme | Trade-off |
|---|---|
| Binary (read / not) | Simplest; throws away the rating signal |
| ★ **Graded 0–3** | LambdaRank and NDCG use the grades natively |
| Time-decayed (earlier in B = higher) | Rewards anticipating near-term reads; adds a tuning parameter |

### Step 2.3: Features (point-in-time)

**Rule:** every feature for a window-B example is computed only from data **before B starts**: popularity counts, the user's genre shares, author affinity, everything. This is the ranker's version of the leakage problem.

| Group | Features |
|---|---|
| **Cross (most important)** | **Series continuation** (has the user read the previous book in this series? their rating of it); author affinity (# books read by this author, mean rating given, time since last one); user's share of history in this book's main genre and mean rating there; tag-profile cosine (user's aggregated tags vs. book tags); page-count deviation from the user's mean; publication-year deviation |
| **Retrieval** | Two-tower score, rank within candidates |
| **User** | History length, rating strictness (user mean − global mean), genre entropy (diversity), activity rate |
| **Book** | `log` popularity, average rating, rating variance, age, series position |

All feature code lives in `bookrec.features` and is reused unchanged by the serving pipeline.

### Step 2.4: Ranker benchmark

**Recommended production ranker: LightGBM with LambdaRank** *[Ke et al. 2017; Burges 2010]*. It's the expected winner on ~50 engineered tabular features *[Grinsztajn et al. 2022]*: fast, explainable with SHAP, and hard to beat. The benchmark below tests whether the neural models justify their extra complexity.

**Protocol (to keep the comparison fair):**

1. **Same candidates:** the K = 200 lists from step 2.1, saved once.
2. **Same splits:** train on B (with a validation slice of B for tuning), test on C.
3. **Same tuning budget:** e.g. 50 Optuna trials per model *[Akiba et al. 2019]*, tuned on a 10% user sample.
4. **Two input tiers:** *Tier 1*, engineered features only (all models); *Tier 2*, plus raw work-ID sequences (neural models). This separates "better model" from "more input".
5. **Two loss settings:** pointwise BCE for every model as a common baseline, plus each model's best ranking objective (LambdaRank, `rank:ndcg`, or a softmax over each user's candidates).
6. **Three seeds, with paired bootstrap confidence intervals over users** *[Efron & Tibshirani 1993]*.

| Model | Inputs | Ranking objective | Library | Trade-off |
|---|---|---|---|---|
| Sort by two-tower score | — | — | — | The floor; the ranker has to beat it |
| Logistic regression | Tier 1 + hand-built crosses | Pointwise | `scikit-learn` | Transparent; linear, so crosses must be hand-built |
| XGBoost *[Chen & Guestrin 2016]* | Tier 1 | `rank:ndcg` | `xgboost` | Strong GBDT; slightly slower than LightGBM |
| ★ **LightGBM** *[Ke et al. 2017]* | Tier 1 | `lambdarank` | `lightgbm` | Fast, strong, native group API |
| Wide & Deep *[Cheng et al. 2016]* | Tier 1 / 2 | BCE / softmax | `torch-rechub` | Memorization + generalization; needs a GPU and tuning |
| DeepFM *[Guo et al. 2017]* | Tier 1 / 2 | BCE / softmax | `torch-rechub` | Learned 2nd-order crosses; strongest with many sparse IDs |
| DCN-v2 *[Wang et al. 2021]* (optional) | Tier 1 / 2 | BCE / softmax | `fuxictr` or plain PyTorch | Modern explicit-cross baseline |
| DIN *[Zhou et al. 2018]* | Tier 2 | BCE / softmax | `torch-rechub` | Attention over history *conditioned on the candidate*; needs sequences |
| BST *[Chen et al. 2019]* | Tier 2 | BCE / softmax | `torch-rechub` | Transformer over history + candidate; heaviest |

```python
import lightgbm as lgb

ranker = lgb.LGBMRanker(
    objective="lambdarank",
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
)
# Rows sorted by user_id; group_* = number of candidates per user
ranker.fit(
    X_train, y_train, group=group_train,
    eval_set=[(X_val, y_val)], eval_group=[group_val],
    eval_at=[10],
    callbacks=[lgb.early_stopping(100)],
)
```

**Decision rule:** ship the best model only if its NDCG@10 confidence interval clears LightGBM's. On a tie, ship the simpler model.

### Step 2.5: Re-ranking and business rules

**Recommended order of operations:**

1. **Exclude** the input books and any other edition of the same work.
2. **Optional genre filter** (user-selected chips) as a hard filter. It's a filter, not a model input: the model never saw stated genre preferences during training.
3. **Diversify with MMR** *[Carbonell & Goldstein 1998]*: greedily pick the item maximizing `λ · score − (1 − λ) · max_sim(item, already_selected)`, with λ ≈ 0.7. Also cap results at 2 books per series and 2 per author.
4. **Explain:** for each recommendation, return the input book with the highest cosine similarity in two-tower space: *"Because you loved X."*

| Diversity method | Trade-off |
|---|---|
| None | Highest raw NDCG; lists clump (one series, one author) |
| Hard caps (≤ 2 per series / author) | Simple, predictable; doesn't handle thematic clumping |
| ★ **MMR + caps** | Good balance; one parameter (λ) |
| DPP (determinantal point process) | Principled set diversity; more complex for little gain here |

### Step 2.6: End-to-end evaluation and analysis

On **window C**, report:

- **Retrieval Recall@200**, the ceiling for everything downstream.
- **End-to-end NDCG@10, Recall@10 and MRR** for: popularity, ALS, two-tower only, two-tower + each ranker.
- **Ablations** of the chosen ranker: without series features, without content features, without the two-tower score.
- **SHAP** *[Lundberg & Lee 2017]*: global importance plus 3–4 individual explanations to use in the README.
- **The short-history slice** (3–7 books) as its own row. It's the number that predicts how good the demo will feel.

---

## 5. Phase 3: Web app

### Step 3.1: Serving pipeline (shared package)

`bookrec.serving.Pipeline.recommend(books, exclude, genres)` runs, in order:

1. Map input works → history representation (loved = 5★, liked = 4★; all treated as recent).
2. User tower → **u**.
3. FAISS top-200.
4. Ranker features (the same `bookrec.features` code as training) → ranker scores.
5. Re-rank (step 2.5) → top 10 with explanations.

Target latency: < 150 ms once the container is warm. Load all artifacts once at container start, never per request.

### Step 3.2: API

**Recommended:** FastAPI mounted on Modal with `@modal.asgi_app`, inside a Modal class so models load once per container.

| Route | Purpose |
|---|---|
| `GET /health` | Warm-up ping the frontend sends on page load |
| `GET /search?q=&limit=` | Title autocomplete (SQLite FTS5 or `rapidfuzz` over the served catalog) |
| `POST /recommend` | `{books: [{work_id, loved}], exclude: [], genres: []}` → 10 books + reasons |

| Framework | Trade-off |
|---|---|
| ★ **FastAPI** | Pydantic validation, auto OpenAPI docs at `/docs`, first-class on Modal |
| Flask | Familiar; no built-in validation or async |
| Litestar | Comparable to FastAPI; smaller ecosystem |
| BentoML / Ray Serve | Model-serving platforms; overkill for one small pipeline |

### Step 3.3: Recommender page

**Recommended:** build the recommender as a **React + TypeScript component** and mount it as a client-side island (`client:only="react"`) on the `/app` page of the Phase 0 site. It shares the site's navigation and styling, and its JavaScript loads only on that page. The docs pages stay lightweight.

> **Why not a standalone Vite + React app?** That was the right choice when the site was a single interactive screen. With documentation added, the site is mostly content plus one interactive page, which is exactly the model Astro is built for. Astro uses Vite under the hood, so you still write ordinary React; it just lives inside the docs site instead of in a second one.

**UX flow:**

1. **Home page (shared with the docs):** a one-line pitch, the architecture diagram, a "Try the demo" button, and **3–4 preset personas** ("Epic fantasy reader", "Literary fiction", "Thriller binger") that open `/app` pre-filled for one-click demos. Fire `GET /health` in the background so the API is warming up by the time the visitor reaches `/app`.
2. **Onboarding (`/app`):** search and pick 5–7 books; toggle each between **loved** and **liked**.
3. **Results:** 10 cards (cover, title, author, "Because you loved X"), optional genre filter chips, and **"Already read" / "Not for me"** buttons that update the profile and re-query. A "How does this work?" link goes to `/docs/overview`.
4. **States:** "warming up the model…" during a cold start, loading skeletons, and error messages.
5. **Footer (site-wide):** dataset citation, "Not affiliated with Goodreads", link to the repo.

Covers come from the Open Library Covers API by ISBN (`https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg`). Don't hotlink the Goodreads image URLs in the dataset. No accounts: keep the profile in browser state.

| Frontend option | Trade-off |
|---|---|
| ★ **React island in the Astro site** | One site and one deploy; docs and demo link to each other; JS only where needed |
| Separate Vite + React app (own subdomain) | Clean separation; two sites to style and maintain, and the demo is disconnected from the docs |
| Next.js | Its server features (SSR, API routes) duplicate FastAPI; no SEO benefit for a tool page |
| Streamlit / Gradio on Modal | Fastest to build; the page itself would hit cold starts; can't be integrated with the docs site |

---

## 6. Phase 4: Deployment

### Step 4.1: Artifact bundle

A versioned folder on the Modal Volume (e.g. `/artifacts/v1/`) containing: user-tower weights (`state_dict`), the FAISS index, the LightGBM model (`.txt` format), the tag vocabulary, the work metadata table (Parquet), a title-search index (SQLite), and `manifest.json` (git SHA, metrics, library versions). A `pipelines/promote.py` script copies a validated bundle to `/artifacts/current/`.

Pin `torch`, `faiss-cpu`, `lightgbm` and `sentence-transformers` to exact versions in both training and serving images. Avoid pickles for model files.

### Step 4.2: API on Modal

- `@app.cls(..., enable_memory_snapshot=True)` with `@modal.enter(snap=True)` to load the artifacts. Memory snapshots shorten cold starts.
- Cap scaling (`max_containers=2`) so a traffic spike can't run up the bill.
- Restrict CORS to your Netlify domain. Add simple per-IP rate limiting (`slowapi`). Limit request size (≤ 20 input books).
- Deploy: `modal deploy api/main.py`.

### Step 4.3: Connect the site to the API

The site has been live on Netlify since Phase 0 (Step 0.4), so this step only wires it to the API: set the environment variable `PUBLIC_API_URL` in Netlify to the Modal endpoint (Astro exposes only `PUBLIC_`-prefixed variables to browser code), make sure the API's CORS setting allows `books.<yourdomain>`, and switch on the "Try the demo" button on the home page.

| Hosting split | Trade-off |
|---|---|
| ★ **Netlify (static site: docs + UI) + Modal (API)** | Site loads instantly and never sleeps; API scales to zero |
| Everything on Modal | One platform; the page itself cold-starts |
| Hugging Face Spaces (Gradio) | Free and simple; sleeps when idle, less control over the UI |
| AWS / GCP (S3 + CloudFront, Cloud Run) | Hyperscaler skills on the CV; more setup and IAM |

### Step 4.4: CI/CD

GitHub Actions: on every push, lint (`ruff`) and run tests (`pytest`), including a **parity test** that computes features for a fixed example through both the training path and the serving path and asserts they're identical. Also build the site (`npm run build` in `site/`) so a broken MDX page or a malformed metrics JSON fails the check instead of breaking the live docs, and add a link-validator plugin so dead internal links are caught. On push to `main`, run `modal deploy` (using `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` as repo secrets). Netlify deploys the site automatically and builds a preview for every pull request.

### Step 4.5: Portfolio packaging

Because the docs have grown with the project, this step is a final editorial pass rather than a write-up from scratch:

- **Home page:** demo GIF, headline result ("the hybrid beats ALS by X on future data"), "Try the demo" button.
- **Results pages:** the benchmark table (Phase 2 results with confidence intervals, rendered from the pipeline's JSON), key design decisions (time split, logQ, ID dropout, history truncation), and limitations (2017 data snapshot, no impression logs, popularity bias).
- **Model card page:** data, intended use, known biases.
- **Dataset citation** *[Wan & McAuley 2018; Wan et al. 2019]* in the footer and on the data page.
- **README:** short. A pitch, links to the site and demo, and the commands to reproduce.
- **Badges:** every docs page marked "Done", or explicitly "Future work".

---

## Appendix A: Glossary

Each entry: **what it is** · *what problem it solves* · *trade-offs* · *libraries* · *references*.

### A.1 Recommender fundamentals

**Collaborative filtering (CF).** Learns from the user × item interaction matrix alone ("people who read X also read Y").
*Solves:* captures taste signals that are invisible in metadata (quality, tone, cross-genre affinities).
*Trade-offs:* can't handle new items or users (cold start); drifts toward popular items; struggles with sparsity (~0.01% density here).
*Libraries:* `implicit`, `RecBole`. *Refs:* [Hu et al. 2008].

**Content-based filtering.** Represents items by their features and recommends items similar to a user's history.
*Solves:* cold start for new items; explainability.
*Trade-offs:* over-specialization (filter bubbles); no sense of quality, since two similar blurbs can get very different reader reactions.
*Libraries:* `sentence-transformers`, `scikit-learn`.

**Hybrid recommender.** Combines CF and content signals: by blending scores, switching between them, or (as here) in one model whose vectors are built from both.
*Solves:* each family covers the other's weaknesses.
*Trade-offs:* more moving parts; you need ablations to show both signals actually contribute.

**Implicit feedback.** Signals of consumption (read, shelved, clicked) rather than explicit ratings.
*Solves:* far denser than ratings.
*Trade-offs:* missing ≠ negative; positives are noisy.

**Cold start.** The problem of recommending for users or items with little or no history.
*Addressed here by:* content features in the book tower, ID dropout, and a history-based (not ID-based) user tower.

**Popularity bias.** The tendency of models trained on interaction data to over-recommend popular items.
*Addressed here by:* logQ correction (training), MMR and caps (re-ranking), and an optional inference-time popularity penalty `score − β · log(popularity)`.

### A.2 Classical retrieval models

**Popularity baseline.** Recommends the most-consumed items (globally or recently).
*Solves:* provides the non-personalized floor.
*Trade-offs:* identical for everyone.

**Item-kNN / co-occurrence.** Item–item similarity computed from co-consumption (e.g. cosine over item columns).
*Solves:* strong, simple CF; easy to explain.
*Trade-offs:* no cold-start ability; the similarity matrix gets large.
*Libraries:* `implicit` (`CosineRecommender`), NumPy/SciPy.

**Matrix factorization / implicit ALS.** Factorizes the interaction matrix as R ≈ U·Vᵀ, with confidence weights for implicit data, solved by alternating least squares.
*Solves:* scalable, strong pure-CF baseline.
*Trade-offs:* no side features; new users or items need fold-in.
*Libraries:* `implicit`. *Refs:* [Hu et al. 2008].

**BPR (Bayesian Personalized Ranking).** A pairwise loss: score a user's consumed item above a sampled unconsumed one.
*Solves:* optimizes ranking directly for implicit data.
*Trade-offs:* one negative at a time → slow convergence; usually weaker than softmax losses.
*Libraries:* `implicit`, `RecBole`. *Refs:* [Rendle et al. 2009].

**EASE.** A linear item–item autoencoder with a closed-form solution (one matrix inverse).
*Solves:* a surprisingly strong baseline, often competitive with deep models.
*Trade-offs:* needs an items × items dense inverse, so it's only feasible up to ~50–100K items.
*Libraries:* NumPy, `RecBole`. *Refs:* [Steck 2019].

**LightFM.** A hybrid matrix factorization where user and item vectors are sums of feature embeddings.
*Solves:* cold start with side features; essentially a shallow two-tower model.
*Trade-offs:* linear feature fusion; maintenance of the library has stalled.
*Libraries:* `lightfm`. *Refs:* [Kula 2015].

### A.3 Deep-learning building blocks

**Embedding / EmbeddingBag.** A learnable lookup table mapping IDs to dense vectors. `EmbeddingBag` looks up several IDs (e.g. a book's tags) and averages or sums them in one operation.
*Solves:* handles high-cardinality categoricals compactly; similar items end up with similar vectors.
*Trade-offs:* memory grows with vocabulary × dimension; rare IDs get poorly trained vectors.
*Libraries:* `torch.nn.Embedding`, `torch.nn.EmbeddingBag`.

**MLP (multi-layer perceptron).** Linear layers alternating with non-linear activations.
*Solves:* learns non-linear feature interactions.
*Trade-offs:* depth gives diminishing returns in two-tower models; more parameters means more risk of overfitting.
*Libraries:* `torch.nn.Sequential`, `torch.nn.Linear`.

**Activation functions (ReLU, GELU).** Element-wise non-linearities between layers. ReLU = max(0, x); GELU is a smooth variant used in transformers.
*Solves:* without them, stacked linear layers collapse into one linear layer.
*Trade-offs:* ReLU can produce "dead" units; GELU costs slightly more.

**Normalization layers (LayerNorm, BatchNorm).** Re-center and re-scale activations. LayerNorm works per example, BatchNorm per batch.
*Solves:* stabilizes and speeds up training.
*Trade-offs:* BatchNorm behaves differently at training and inference time and interacts badly with in-batch losses. **Prefer LayerNorm in towers.** *Refs:* [Ba et al. 2016].

**Dropout.** Randomly zeroes a fraction of activations during training.
*Solves:* regularization, much like feature bagging.
*Trade-offs:* slows convergence; switch it off at inference (`model.eval()`).

**Residual connections.** Add a layer's input to its output (x + f(x)).
*Solves:* lets deeper networks train stably. *Refs:* [He et al. 2016].

**L2 normalization.** Scale vectors to unit length so the dot product equals cosine similarity.
*Solves:* prevents vector-norm inflation (popularity dominance); bounded, stable scores; clean nearest-neighbor search.
*Trade-offs:* throws away the magnitude, which can carry useful popularity information. Needs a temperature.

**Temperature (τ).** Divides scores before the softmax; a smaller τ means a sharper distribution.
*Solves:* turns bounded cosine scores into usefully sharp probabilities.
*Trade-offs:* too small is unstable, too large learns slowly. Make it learnable.

**AdamW.** An adaptive per-parameter learning-rate optimizer with weight decay correctly decoupled from the gradient update.
*Solves:* robust default for neural networks; little tuning needed.
*Trade-offs:* memory for two moment estimates per parameter. *Refs:* [Kingma & Ba 2015; Loshchilov & Hutter 2019].

**Learning-rate warmup + cosine decay.** Ramp the learning rate up over the first steps, then decay it smoothly.
*Solves:* avoids early instability; ends training with fine adjustments.

**Mixed precision (bf16).** Computes in 16-bit floats while keeping critical values in 32-bit.
*Solves:* roughly halves GPU memory and speeds up training.
*Trade-offs:* rare numerical issues; needs Ampere-generation GPUs or newer (A10, L4, A100, H100).
*Libraries:* `torch.autocast`.

**Early stopping.** Stop when a validation metric stops improving, the same idea as in GBDTs.
*Solves:* prevents overfitting; saves compute.

### A.4 Two-tower models and retrieval learning

**Two-tower model (dual encoder, DSSM).** Two networks map users and items into the same vector space; relevance = dot product. The towers only interact at the very end ("late interaction").
*Solves:* item vectors can be precomputed and indexed, so retrieval over millions of items takes milliseconds; content features give cold-start ability.
*Trade-offs:* can't model user × item feature crosses (that's the ranker's job).
*Libraries:* PyTorch, `torch-rechub`, TensorFlow Recommenders.
*Refs:* [Huang et al. 2013; Covington et al. 2016; Yi et al. 2019].

**Sentence-transformers.** Transformer models fine-tuned so that a sentence's embedding captures its meaning (cosine similarity ≈ semantic similarity).
*Solves:* turns descriptions into strong features without training anything yourself.
*Trade-offs:* generic, not tuned to reader taste; English-centric unless you use a multilingual model.
*Libraries:* `sentence-transformers`. *Refs:* [Reimers & Gurevych 2019; Wang et al. 2020].

**Contrastive loss / InfoNCE.** Pull matching pairs together and push non-matching pairs apart, via a softmax over one positive and many negatives.
*Solves:* learns an embedding space directly from co-occurrence pairs.
*Trade-offs:* quality depends on the number and quality of negatives.
*Refs:* [van den Oord et al. 2018].

**Sampled softmax.** Approximates the softmax over the full catalog by using a sample of items in the denominator.
*Solves:* a full softmax over millions of items per step is infeasible.
*Trade-offs:* biased unless corrected for how negatives are sampled (→ logQ).
*Refs:* [Bengio & Senécal 2008; Jean et al. 2015].

**In-batch negatives.** Uses the other examples' targets in the same batch as negatives.
*Solves:* free negatives, since their vectors are already computed.
*Trade-offs:* negatives are drawn in proportion to popularity (biased); possible false negatives (two users in the batch reading the same book; mask these).

**logQ correction.** Subtract log Q(i), the item's sampling probability, from its logit during training.
*Solves:* corrects the popularity bias of in-batch sampling toward the full-softmax objective.
*Trade-offs:* needs frequency estimates (exact counts here); training only, never at inference.
*Refs:* [Yi et al. 2019; Bengio & Senécal 2008].

**Mixed negative sampling.** Combines in-batch negatives with uniformly sampled catalog items.
*Solves:* in-batch negatives rarely include long-tail items.
*Trade-offs:* extra item-tower forward passes. *Refs:* [Yang et al. 2020].

**Hard-negative mining.** Uses items the current model scores highly but the user didn't consume.
*Solves:* sharpens fine distinctions.
*Trade-offs:* high false-negative risk; can destabilize training. Add it late, at a low proportion.

**Cross-batch memory / momentum queue.** Reuses item vectors from recent batches as extra negatives.
*Solves:* many more negatives without a bigger batch.
*Trade-offs:* stale vectors; still needs logQ. *Refs:* [He et al. 2020].

**Debiased contrastive loss.** Corrects the contrastive objective for the probability that a sampled negative is actually a positive.
*Solves:* false negatives.
*Trade-offs:* needs an estimate of the positive rate. *Refs:* [Chuang et al. 2020].

**Word2vec-style smoothed sampling.** Sample negatives ∝ popularity^0.75.
*Solves:* sits between uniform and popularity sampling.
*Trade-offs:* still needs its own logQ correction. *Refs:* [Mikolov et al. 2013].

**ID dropout (DropoutNet).** During training, randomly replace an item's ID embedding with an "unknown" vector.
*Solves:* forces content features to carry signal on their own → good vectors for new or rare items.
*Trade-offs:* slightly lower accuracy on popular items if p is too high; make p depend on item frequency.
*Refs:* [Volkovs et al. 2017].

**History truncation augmentation.** Randomly shorten user histories during training.
*Solves:* matches the training distribution to short serving profiles (5–7 books).
*Trade-offs:* slightly less signal per example for heavy users.

**SASRec.** A causal transformer over a user's item sequence; the output at the last position predicts the next item.
*Solves:* models order, recency and complex sequential patterns; an upgrade to the user tower.
*Trade-offs:* more compute and tuning; gains depend on how sequential the domain is.
*Libraries:* `RecBole`, plain PyTorch. *Refs:* [Kang & McAuley 2018; Vaswani et al. 2017].

**BERT4Rec.** A bidirectional transformer trained by masking items in the middle of the sequence.
*Solves:* uses context on both sides during training.
*Trade-offs:* the training task doesn't match next-item prediction; replication studies found a properly trained SASRec matches or beats it.
*Libraries:* `RecBole`. *Refs:* [Sun et al. 2019; Petrov & Macdonald 2022].

**Multi-interest models (MIND, ComiRec).** Represent a user with K vectors; score = max over interests.
*Solves:* readers with several distinct tastes get averaged into a vector that matches none of them well.
*Trade-offs:* K× retrieval cost; picking K; harder to train.
*Libraries:* `torch-rechub`, `RecBole`. *Refs:* [Li et al. 2019; Cen et al. 2020].

**NCF (neural collaborative filtering).** Replaces the dot product with an MLP over the [user, item] vectors.
*Solves:* in theory, more expressive matching.
*Trade-offs:* breaks fast nearest-neighbor retrieval; a well-tuned dot product beats it in practice.
*Refs:* [He et al. 2017; Rendle et al. 2020].

### A.5 Nearest-neighbor search

**FAISS (Flat, IVF, PQ).** A library for vector similarity search. *Flat* = exact brute force; *IVF* = cluster first, then search a few clusters; *PQ* = compressed vectors.
*Solves:* fast top-k by inner product or cosine.
*Trade-offs:* approximate indexes trade recall for speed and memory. Exact search is enough at ≤ 1M items.
*Libraries:* `faiss-cpu`. *Refs:* [Johnson et al. 2019].

**HNSW.** A navigable graph index for approximate nearest neighbors.
*Solves:* excellent recall/latency trade-off at large scale.
*Trade-offs:* high memory; slow to build.
*Libraries:* `hnswlib`, FAISS. *Refs:* [Malkov & Yashunin 2020].

### A.6 Ranking models

**Logistic regression.** A linear model on features.
*Solves:* a transparent ranking baseline.
*Trade-offs:* interactions must be hand-built.
*Libraries:* `scikit-learn`.

**Factorization Machines (FM).** Linear model + pairwise feature interactions through latent factors.
*Solves:* learns crosses between sparse categorical features.
*Trade-offs:* only 2nd-order interactions; weaker on dense numeric features.
*Libraries:* `torch-rechub`, `fuxictr`. *Refs:* [Rendle 2010].

**Gradient-boosted decision trees (XGBoost, LightGBM, CatBoost).** Additive ensembles of trees fitted to gradients.
*Solves:* state of the art on tabular features; automatic interactions; native learning-to-rank objectives.
*Trade-offs:* don't learn from raw sequences or embeddings as well as neural models do.
*Libraries:* `xgboost`, `lightgbm`, `catboost`.
*Refs:* [Chen & Guestrin 2016; Ke et al. 2017; Prokhorenkova et al. 2018; Grinsztajn et al. 2022].

**Wide & Deep.** A linear "wide" part (memorizes specific crosses) trained jointly with a "deep" MLP (generalizes through embeddings).
*Solves:* balances memorization and generalization with sparse IDs.
*Trade-offs:* the wide crosses are still hand-specified.
*Libraries:* `torch-rechub`, `fuxictr`. *Refs:* [Cheng et al. 2016].

**DeepFM.** An FM component and a deep MLP that share embeddings.
*Solves:* removes Wide & Deep's manual crosses (the FM learns 2nd-order crosses).
*Trade-offs:* gains depend on having many sparse categorical fields.
*Libraries:* `torch-rechub`, `fuxictr`. *Refs:* [Guo et al. 2017].

**DCN-v2 (Deep & Cross Network v2).** Cross layers that learn explicit bounded-degree feature crosses, combined with an MLP.
*Solves:* efficient higher-order crosses; a strong modern baseline.
*Trade-offs:* more hyperparameters.
*Libraries:* `fuxictr`, `torch-rechub`, plain PyTorch. *Refs:* [Wang et al. 2021].

**DIN (Deep Interest Network).** Attention over the user's history, *weighted by relevance to the candidate item*.
*Solves:* "target attention": only the relevant parts of the history matter for each candidate. This is exactly what the two-tower dot product can't do.
*Trade-offs:* needs sequences at serving time; cost grows with history length × candidates.
*Libraries:* `torch-rechub`, `fuxictr`. *Refs:* [Zhou et al. 2018].

**BST (Behavior Sequence Transformer).** A transformer over [history items + candidate].
*Solves:* models order and item–item interactions within the sequence.
*Trade-offs:* the heaviest model here; needs a GPU and careful tuning.
*Libraries:* `torch-rechub`. *Refs:* [Chen et al. 2019].

**AutoInt / FT-Transformer.** Self-attention across feature fields (each field becomes a token).
*Solves:* learned feature interactions for tabular data.
*Trade-offs:* rarely beats tuned GBDTs on medium-sized tabular data.
*Refs:* [Song et al. 2019; Gorishniy et al. 2021].

### A.7 Learning-to-rank objectives

**Pointwise.** Predict each item's label independently (log loss / regression).
*Solves:* simple, calibrated-ish scores.
*Trade-offs:* optimizes a proxy, not the order.

**Pairwise (RankNet).** Learn that relevant items should score above irrelevant ones, pair by pair.
*Solves:* optimizes relative order.
*Trade-offs:* all pairs weighted equally, including swaps deep in the list that nobody sees.
*Refs:* [Burges et al. 2005].

**LambdaRank / LambdaMART.** Pairwise gradients weighted by the change in NDCG if the pair were swapped; LambdaMART = LambdaRank + boosted trees.
*Solves:* concentrates learning on the top of the list.
*Trade-offs:* needs grouped data (one group per user).
*Libraries:* `lightgbm` (`lambdarank`), `xgboost` (`rank:ndcg`). *Refs:* [Burges 2010].

**Listwise softmax (ListNet-style).** Softmax over each user's candidate list; cross-entropy against the label distribution.
*Solves:* a ranking objective that's easy to use with neural rankers.
*Trade-offs:* sensitive to the label scale and candidate count. *Refs:* [Cao et al. 2007].

### A.8 Evaluation

**Recall@k.** Share of a user's future positives that appear in the top k.
*Use:* retrieval quality and the ceiling for the ranker.

**NDCG@k.** Discounted gain of graded relevance by position, normalized by the ideal ordering.
*Use:* the main ranking metric. *Refs:* [Järvelin & Kekäläinen 2002].

**MRR.** Mean of 1 / (rank of the first relevant item).
*Use:* "how far down is the first hit?"

**Coverage / novelty.** Share of the catalog ever recommended; average popularity of recommended items.
*Use:* detects popularity collapse.

**Sampled metrics (pitfall).** Ranking the positive among ~100 random negatives.
*Problem:* can reverse model comparisons. Evaluate against the full catalog. *Refs:* [Krichene & Rendle 2020].

**Paired bootstrap.** Resample users with replacement and recompute the metric difference between two models.
*Use:* confidence intervals for "model A beats model B". *Refs:* [Efron & Tibshirani 1993].

### A.9 Post-processing and explainability

**MMR (Maximal Marginal Relevance).** Greedy selection balancing relevance against similarity to the items already chosen.
*Solves:* diversity in the final list.
*Trade-offs:* one parameter (λ); a slight NDCG cost. *Refs:* [Carbonell & Goldstein 1998].

**SHAP.** Shapley-value feature attributions (TreeSHAP is exact and fast for GBDTs).
*Solves:* global and per-prediction explanations for the ranker.
*Trade-offs:* explains the model, not causality; correlated features share credit.
*Libraries:* `shap`. *Refs:* [Lundberg & Lee 2017].

**Inference-time popularity penalty.** `score − β · log(popularity)`.
*Solves:* a product knob for how niche recommendations should be. A different thing from logQ, which corrects a *training* bias.
*Trade-offs:* β is a judgment call; evaluate its effect on NDCG and coverage together.

---

## Appendix B: Library cheat sheet

| Task | Library | Notes |
|---|---|---|
| Data wrangling | `polars`, `duckdb`, `pyarrow` | DuckDB for SQL over Parquet; Polars for pipelines |
| Classical CF baselines | `implicit` | ALS, BPR, item-kNN; GPU optional |
| Research model zoo | `RecBole` | SASRec, BERT4Rec, EASE, BPR, …; useful for quick comparisons |
| Text embeddings | `sentence-transformers` | `all-MiniLM-L6-v2`, `bge-small-en-v1.5` |
| Deep learning | `torch` | Plain PyTorch is enough for the two-tower model |
| Neural rankers | `torch-rechub` | Wide & Deep, DeepFM, DIN, BST (+ DIEN, AutoInt) |
| Neural rankers (alt.) | `fuxictr` | Large CTR model zoo incl. DCN-v2; config-driven |
| GBDT rankers | `lightgbm`, `xgboost`, `catboost` | `LGBMRanker`, `XGBRanker` |
| Linear baseline | `scikit-learn` | `LogisticRegression` |
| Vector search | `faiss-cpu`, `hnswlib` | Flat index is enough at ≤ 200K items |
| Hyperparameter tuning | `optuna` | Equal trial budget per model |
| Experiment tracking | `wandb` | Tag runs by model / tier / loss / seed |
| Ranking metrics | `ranx` | NDCG, Recall, MRR + statistical tests |
| Explainability | `shap` | `TreeExplainer` for LightGBM |
| Title search | `rapidfuzz`, SQLite FTS5 | Autocomplete endpoint |
| Compute + serving | `modal` | Volumes, GPU functions, `asgi_app` |
| API | `fastapi`, `pydantic`, `slowapi` | Validation, docs, rate limiting |
| Site + docs | Astro, Starlight | Static build → Netlify; MDX pages, search, sidebar badges |
| Recommender UI | React, TypeScript | Client-side island on `/app` |
| Docs charts | Observable Plot or Recharts | Render the pipelines' metrics JSON |
| Quality | `ruff`, `pytest` | Includes the train/serve feature parity test |

---

## Appendix C: References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD.
- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization.* arXiv.
- Bengio, Y., & Senécal, J.-S. (2008). *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model.* IEEE Transactions on Neural Networks.
- Burges, C., Shaked, T., Renshaw, E., Lazier, A., Deeds, M., Hamilton, N., & Hullender, G. (2005). *Learning to Rank using Gradient Descent.* ICML.
- Burges, C. J. C. (2010). *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research Technical Report MSR-TR-2010-82.
- Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., & Li, H. (2007). *Learning to Rank: From Pairwise Approach to Listwise Approach.* ICML.
- Carbonell, J., & Goldstein, J. (1998). *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries.* SIGIR.
- Cen, Y., Zhang, J., Zou, X., Zhou, C., Yang, H., & Tang, J. (2020). *Controllable Multi-Interest Framework for Recommendation* (ComiRec). KDD.
- Chen, Q., Zhao, H., Li, W., Huang, P., & Ou, W. (2019). *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba.* DLP-KDD Workshop.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- Cheng, H.-T., et al. (2016). *Wide & Deep Learning for Recommender Systems.* DLRS Workshop.
- Chuang, C.-Y., Robinson, J., Lin, Y.-C., Torralba, A., & Jegelka, S. (2020). *Debiased Contrastive Learning.* NeurIPS.
- Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations.* RecSys.
- Dacrema, M. F., Cremonesi, P., & Jannach, D. (2019). *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer). NeurIPS.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?* NeurIPS Datasets & Benchmarks.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). *DeepFM: A Factorization-Machine Based Neural Network for CTR Prediction.* IJCAI.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). *Momentum Contrast for Unsupervised Visual Representation Learning* (MoCo). CVPR.
- He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). *Neural Collaborative Filtering.* WWW.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). *Collaborative Filtering for Implicit Feedback Datasets.* ICDM.
- Huang, P.-S., He, X., Gao, J., Deng, L., Acero, A., & Heck, L. (2013). *Learning Deep Structured Semantic Models for Web Search using Clickthrough Data* (DSSM). CIKM.
- Jean, S., Cho, K., Memisevic, R., & Bengio, Y. (2015). *On Using Very Large Target Vocabulary for Neural Machine Translation.* ACL.
- Järvelin, K., & Kekäläinen, J. (2002). *Cumulated Gain-Based Evaluation of IR Techniques.* ACM TOIS.
- Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-Scale Similarity Search with GPUs* (FAISS). IEEE Transactions on Big Data.
- Kang, W.-C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation* (SASRec). ICDM.
- Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
- Krichene, W., & Rendle, S. (2020). *On Sampled Metrics for Item Recommendation.* KDD.
- Kula, M. (2015). *Metadata Embeddings for User and Item Cold-start Recommendations* (LightFM). CBRecSys Workshop at RecSys.
- Li, C., et al. (2019). *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall* (MIND). CIKM.
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization* (AdamW). ICLR.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS.
- Malkov, Y. A., & Yashunin, D. A. (2020). *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* IEEE TPAMI.
- Meng, Z., McCreadie, R., Macdonald, C., & Ounis, I. (2020). *Exploring Data Splitting Strategies for the Evaluation of Recommendation Models.* RecSys.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* NeurIPS.
- Petrov, A., & Macdonald, C. (2022). *A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation.* RecSys.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
- Rendle, S. (2010). *Factorization Machines.* ICDM.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI.
- Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020). *Neural Collaborative Filtering vs. Matrix Factorization Revisited.* RecSys.
- Song, W., et al. (2019). *AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks.* CIKM.
- Steck, H. (2019). *Embarrassingly Shallow Autoencoders for Sparse Data* (EASE). WWW.
- Sun, F., et al. (2019). *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM.
- van den Oord, A., Li, Y., & Vinyals, O. (2018). *Representation Learning with Contrastive Predictive Coding* (InfoNCE). arXiv.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS.
- Volkovs, M., Yu, G., & Poutanen, T. (2017). *DropoutNet: Addressing Cold Start in Recommender Systems.* NeurIPS.
- Wan, M., & McAuley, J. (2018). *Item Recommendation on Monotonic Behavior Chains.* RecSys. *(UCSD Book Graph)*
- Wan, M., Misra, R., Nakashole, N., & McAuley, J. (2019). *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL. *(UCSD Book Graph)*
- Wang, R., et al. (2021). *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* WWW.
- Wang, W., et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS.
- Yang, J., et al. (2020). *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations.* WWW Companion.
- Yi, X., et al. (2019). *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys.
- Zhou, G., et al. (2018). *Deep Interest Network for Click-Through Rate Prediction.* KDD.
