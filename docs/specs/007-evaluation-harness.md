# 007: Evaluation harness

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, any model that can hand over a ranked list per reader gets scored in the same way: same readers, same catalog, same metrics, same intervals. The popularity baseline is the first to go through it, and its results appear on the site.

## Context

- `docs/roadmap.md`: row 007
- `docs/technical-plan.md`: §6 (Evaluation, Site), §7 (window C), §9
- `docs/decisions.md`: D-014 (history leaves before the top 200), D-015 (readers without a hit score zero), D-018 (simulated demo), D-030 and D-039 (metrics files), D-051 (grades), D-067 and D-079 (bulk imports), D-076 (catalog), D-078 (who is scored is decided here)
- `docs/open-questions.md`: Q7, which this spec answers
- `docs/specs/006-temporal-split.md`: `history`, `targets`, and the two questions it left for 007

## Scope

### Who and what is scored

The rules are the same for every window. Counts are under "Assumptions to verify".

- **Books to predict:** the window's targets that are in the catalog as of its cutoff. Targets outside the catalog are left out, because no model may recommend them. Their share is reported next to the results.
- **Readers:** everyone with at least 3 reads before the cutoff and at least one book to predict. Three is the lowest history any slice needs.
- **Profiles:** what a model is told about a reader.
  - `full`: every read before the cutoff
  - `demo`: 5, 6 or 7 books, drawn at random with a fixed seed from the catalog books the reader rated 4 or 5 (D-018). Readers with fewer than 5 such books have no `demo` profile.
- **Excluded books:** a list may not contain a book from the profile it was made from. For `demo`, that is only the 5–7 books, because the app wouldn't know about the others either.

### `pipelines/evaluation.py`

Run with `uv run python pipelines/evaluation.py`. For `validation` and `B`, it writes to `data/interim/evaluation/<window>/`:

| Output | Rows | Columns |
|---|---|---|
| `readers.parquet` | One per scored reader | `reader` (a number), `user_id`, `reads`, `has_demo` |
| `targets.parquet` | One per book to predict | `reader`, `work_id`, `grade`, `popularity_group` |
| `demo.parquet` | One per book in a `demo` profile | `reader`, `work_id`, `rating` |

It also writes `data/interim/evaluation/manifest.json` (split manifest checksum, code version, settings, seed, rows and columns) and `site/src/data/evaluation.json` (below). As in 004–006, a temporary folder replaces the old one only when everything has succeeded.

### Metrics: `src/grbookrec/eval/`

A model gives a table of `reader`, `work_id` and `rank`, with ranks from 1 to at most 200.

| Metric | Definition |
|---|---|
| Recall@10, 50, 100, 200 | Share of the reader's books to predict that are in the top k |
| NDCG@10 | Gain 2^grade − 1, discount 1 / log2(rank + 1), divided by the best possible top 10 for that reader. Grades follow D-051: rated 5 → 3, rated 4 → 2, any other read → 1. |
| MRR | 1 / rank of the first book to predict in the list, or 0 if there is none |
| Coverage@10, 200 | Share of the catalog that appears in at least one reader's top k |

- The first three are averaged over readers. A reader with no hit, or for whom the model gave no list, scores 0.
- A list is refused, with an error that names the problem, if it has a repeated book or rank, a rank outside 1–200, a book outside the catalog, a book from the profile, or an unknown reader.

**Slices**

| Slice | What it is |
|---|---|
| `all` | All readers, `full` profile |
| `short_history` | The readers in `all` with 3–7 reads before the cutoff |
| `demo` | Readers with a `demo` profile, using lists made from it |
| Popularity groups | Recall@200 on `all`, counting only books to predict with 50–199, 200–999, 1,000–9,999, or 10,000 or more ratings at the cutoff. The first group is the "rare books" slice. Readers with nothing to predict in a group are left out of it. |

**Intervals.** 95% percentile intervals from 1,000 bootstrap resamples of readers, with a fixed seed. Every model gets the same resamples, so two models can be compared pair by pair. `paired_difference` returns the mean difference between two models and its interval. Coverage has no interval, because it isn't an average over readers.

### Popularity baseline: `pipelines/popularity.py`

Run with `uv run python pipelines/popularity.py`. It ranks catalog books by their reads in the 3 months before the cutoff, with ties going to the lower work ID. Each reader gets the first 200 that aren't in their profile. It scores both profiles in `validation` and `B`, and writes:

- `data/interim/results/popularity/<window>-<profile>.parquet`: the scores of each reader, for paired comparisons in later features. Never published.
- `site/src/data/results/popularity.json`

### Exported files

Pydantic models in `grbookrec.eval` are the schema. They reject unknown fields, and both writing and reading go through them.

- **`site/src/data/evaluation.json`**: for each window, the readers in the window, those left out and why, the scored readers and how many are in each slice, the books to predict, the share of the scored readers' targets that is in the catalog, and each popularity group's books and targets.
- **`site/src/data/results/<model>.json`**: the model's name, code version, seed and settings. For each window and slice, the number of readers, and each metric with its interval. Each later model adds one file of its own, so no run rewrites another's results.

### Site and documents

- **`/docs/retrieval/`** becomes `In progress`. It gets a section on how we keep score (who is scored, what counts as a hit, why books outside the catalog are left out, what the interval means and doesn't mean) and a results table with the popularity baseline, by slice and by popularity group.
- **`site/src/components/ResultsTable.astro`** renders results files. Later models are added by listing their file.
- `docs/technical-plan.md` §6 and §8, and the README's list of pipelines, are updated. Q7 leaves `docs/open-questions.md`.
- New decisions are added after the user confirms.

## Out of scope

- Any other model, MLflow (008), and results with and without tags (009 on). Popularity uses no tags.
- Exporting paired differences. That starts with the second model, in 008.
- Window C. Both pipelines accept only `validation` and `B`. 017 opens it.
- Choosing which readers train or tune the rankers (013, 015)

## Acceptance criteria

Default tests use the synthetic book graph or small hand-made tables.

**Who is scored**

- **AC1:** Given readers with 2 and 3 earlier reads, then only the second is scored. Given a reader whose targets are all outside the catalog, then they aren't scored, and they are counted as left out for that reason.
- **AC2:** Given targets inside and outside the catalog, then only the first are books to predict, and the reported share matches a hand count.
- **AC3:** Every `demo` profile has 5–7 different catalog books rated 4 or 5, all read before the cutoff. A reader with 4 such books has none. The same seed gives the same profiles whatever the order of the input rows, and another seed gives different ones.
- **AC4:** Given any change to reads on or after the cutoff that leaves the scored readers the same, then `demo` profiles, popularity groups and popularity lists don't change.

**Metrics**

- **AC5:** Given a hand-made example with several readers and grades, then recall at each k, NDCG@10, MRR and coverage match values worked out by hand in the test. One reader has more than 10 books to predict, and one has a hit at rank 10 and another at rank 11.
- **AC6:** Given a reader with no hit and one with no list, then both score 0 and both count in the average.
- **AC7:** Each kind of invalid list described above raises an error that names the problem.
- **AC8:** Given books to predict in two popularity groups, then each group's recall counts only its own books and only the readers who have one.
- **AC9:** Given readers with 3, 7 and 8 earlier reads, then only the first two are in `short_history`.

**Intervals**

- **AC10:** The same seed gives the same interval. When every reader has the same score, the interval has no width. On a large simulated sample, it agrees with the textbook formula for the error of a mean within 10%.
- **AC11:** Given two models where one scores exactly 0.1 higher for every reader, then `paired_difference` gives 0.1 with an interval of no width, although each model's own interval has some.

**Popularity**

- **AC12:** Given reads inside and before the 3 months, then only the first count. The lists are in the expected order, ties included, and the first read outside the profile takes the place of each excluded book.
- **AC13:** Given a reader who has read many of the most popular books, then they still get 200 books when the catalog has them.

**Records**

- **AC14:** Given evaluation tables made from other split tables, then `popularity` names the problem, exits with code 1 and leaves earlier results unchanged. The same holds for `evaluation` with missing split tables.
- **AC15:** Given two runs on the same input, then the tables and the exported numbers are the same.
- **AC16:** Given an export with a missing, extra or out-of-range value, then the schema rejects it. The committed files pass, hold no IDs of users or books, have no entry for window C, and agree with each other on the number of readers.
- **AC17:** Given `C` as a window, then both pipelines refuse, and `docs/window-c-log.jsonl` is not created.

**Real data**

- **AC18** (`live`): For `validation`, popularity's recall is worked out a second way: a book's place in a reader's list is its overall rank minus the excluded books above it. The result matches `popularity.json`. The test builds no lists.
- **AC19** `[manual]`: Run both pipelines on the real files. Peak memory stays under 24 GB. The hand-off gives the commands, the peak, the time and the disk space.

**Site**

- **AC20** (`site`): Given a finished build, then `/docs/retrieval/` is marked `In progress` and shows the figures from both files, with intervals. The existing site tests pass unchanged.
- **AC21** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/007-evaluation-harness`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | Only derived tables are read, through `grbookrec.data.windows` and the split folder. |
| 6 | The committed outputs are `site/src/data/evaluation.json` and `site/src/data/results/popularity.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline. The real tables are `live`. |
| 10 | No ignore comments are planned. |
| 11 | Approving this spec approves two entries: **`numpy`**, for the bootstrap, and **`pydantic`**, for the schema. Pydantic is already installed through `pydantic-settings`, and is declared because it is now imported directly. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | See Out of scope. |
| 14 | One seed for the `demo` profiles and one for the resamples, both recorded with the data and code versions. |
| 15 | Per-reader tables stay in `data/`. The exports hold aggregates only (AC16). |
| 16 | No GPU job. |
| 17 | Profiles, groups, the catalog and popularity counts use only reads before the cutoff (AC4). |
| 18 | Window C stays locked (AC17). The one setting chosen here, the 3 months, was chosen on `validation`. |
| 19, 20 | Not applicable: no features or published artifacts yet. |

## Assumptions to verify

Measured on 2026-12-26 while drafting, on `validation` and `B` only:

| | `validation` | `B` |
|---|---|---|
| Readers in the window | 234,361 | 460,910 |
| Left out: fewer than 3 earlier reads | 13,948 | 101,354 |
| Left out: nothing to predict in the catalog | 13,393 | 16,362 |
| **Scored readers** | **207,020** | **343,194** |
| In `short_history` | 4,163 | 12,372 |
| With a `demo` profile | 201,557 | 328,457 |
| Books to predict | 1,234,543 | 6,611,109 |
| Share of the scored readers' targets in the catalog, about | 77% | 67% |
| Books to predict per reader, median | 4 | 10 |

The share in the catalog was measured over all readers with at least 3 earlier reads, including those left out for having nothing to predict.

**Recall@200 of popularity, by how far back it counts:**

| Counting | `validation` | `B` |
|---|---|---|
| **3 months** | **0.182** | 0.181 |
| 6 months (the design document) | 0.172 | 0.180 |
| 12 months | 0.165 | 0.171 |
| All time | 0.121 | 0.130 |

- **Popularity groups in `B`,** from rare to popular: 80,641, 34,713, 9,692 and 805 works, holding 18%, 26%, 35% and 20% of the books to predict.
- **Half of the scored readers in `B` have more than 10 books to predict,** so even a perfect list can't reach a Recall@10 of 1. The site has to say so. NDCG@10 doesn't have this limit.
- **What `demo` excludes matters.** With 3 months not yet chosen, this was measured at 6 months: Recall@10 in `B` is 0.022 when only the 5–7 books are excluded, and 0.028 when the whole history is.
- The measurements took under 3 minutes in total. Scoring real lists of 200 for every reader, about 69 million rows per window and profile, has not been timed.

## Open questions

None that block the work. Approving this spec accepts these choices. The first three affect every result on the site:

1. **Books outside the catalog don't count as misses.** The alternative caps every model at roughly 67–77% and mixes the catalog's limits into the model's score. The share left out is reported beside the results instead.
2. **Readers need 3 earlier reads.** The 101,354 readers in `B` with fewer are mostly new members with none, and the app never serves anyone with fewer than 5 books.
3. **`demo` excludes only the 5–7 books.** This is what the app will do, so it is the honest estimate. It is also harsher: suggesting a book the reader had already read counts as a miss.
4. **Baselines are not refit (Q7).** All models train on window A. Histories and popularity counts run up to the start of the evaluated window.
5. **Popularity counts 3 months, not the design document's 6.** It did best on `validation`, and a baseline should be as strong as we can honestly make it.
6. **NDCG uses gains of 0, 1, 3 and 7.** This is LightGBM's default, so the ranker will be trained on what we measure.
7. **All scored readers are used,** not a sample.
8. **`numpy` and `pydantic`** are added as dependencies.
