# 008: ALS baseline

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, the site shows how far "readers with habits like yours" gets without knowing anything about the books. ALS is the second model on the scoreboard, the first that is trained, and the first compared with another reader by reader.

## Context

- `docs/roadmap.md`: row 008
- `docs/technical-plan.md`: §5 (MLflow), §6 (Retrieval, Evaluation), §8 (memory for ALS, `OPENBLAS_NUM_THREADS`)
- `docs/decisions.md`: D-008 (done means correct, not winning), D-042 (ratings as weights), D-045, D-059 (MLflow), D-075 (`validation` is for settings), D-078 (the 5-core is for training), D-081 to D-084 (who is scored, no refit)
- `docs/open-questions.md`: Q6, which this spec answers
- `docs/specs/007-evaluation-harness.md`: `score_model`, `paired_difference`, and the paired export it left for 008

## Scope

### The model: `src/grbookrec/models/als.py`

Implicit ALS from the `implicit` library, on the CPU. Every reader and book gets a vector, and a high product of the two means "likely to read".

- **Training reads:** `history(window, core_only=True)`, limited to catalog books. For `B` this is window A (D-084).
- **Weights:** a read counts more when the rating was high: 0.25, 0.5, 1, 1.5 and 2 for 1 to 5 stars, and 1 without a rating. `alpha` multiplies them all. Every read is still a positive, including a 1-star one (D-042).
- **Fold-in:** a reader's vector is always worked out from their profile and the finished book vectors, including for readers who were in training. This is the only way to place someone new, so everyone is treated alike. It uses all catalog books in the profile, also for readers outside the 5-core.
- **Lists:** the 200 catalog books with the highest scores, without those in the profile. Ties go to the lower work ID. A reader with no catalog book in their profile gets no list and scores 0 (45 readers in `validation`, 140 in `B`).

### `pipelines/als.py`

| Command | What it does |
|---|---|
| `uv run python pipelines/als.py --tune` | Trains every combination in the grid on a quarter of the training users of `validation`, and scores each on a tenth of its scored readers. Logs each to MLflow and prints a table. Changes no results file. |
| `uv run python pipelines/als.py` | Trains with the chosen settings, once for `validation` and once for `B`, and scores both profiles in each with `score_model`. |

The second command writes:

- `data/interim/als/<window>/`: book vectors, their work IDs, and a manifest with the split manifest's checksum, code version, settings and seed. 012 and 017 reuse the `B` model. Never published.
- `data/interim/results/als/`: the scores of each reader, as for popularity
- `site/src/data/results/als.json`

**Settings** are in `configs/als.toml`: the chosen values, the grid and the seed. Pydantic checks them. The winner of the grid is copied in by hand, so a change of settings is a visible change in git.

### MLflow

A small helper, `src/grbookrec/tracking.py`, opens a run in `mlflow.db` at the root of the repository, which is already ignored by git. Each training run records its settings, seed, code version, data checksum, window, training time and metrics. No reader IDs, vectors or model files are logged. The helper also switches off MLflow's usage telemetry, which is on by default.

### Comparing two models

- `score_model` takes the name of an earlier model to compare with. It then adds `compared_with` to the results file: for each window and slice, the mean difference in Recall@10, Recall@200, NDCG@10 and MRR with its 95% paired interval, and the difference in Recall@200 for each popularity group.
- It refuses if the two models didn't score the same readers.
- The field is optional, so `popularity.json` stays valid and unchanged.

### Site and documents

- **`/docs/retrieval/`** gets a section on matrix factorization: the idea, why ratings are weights, how a stranger is placed on the map, what the settings do, the results next to popularity, the paired differences, and where it fails. ALS joins the existing tables. The page stays `In progress`.
- `docs/technical-plan.md` §8 and the README's list of pipelines are updated. Q6 leaves `docs/open-questions.md`.
- New decisions are added after the user confirms.

## Out of scope

- Content kNN (009), the two-tower (010 on) and the FAISS index (012)
- Importing logs from Modal into MLflow (011)
- Disliked books as negative signals, and any mix of ALS with popularity
- Window C. 017 opens it.
- Improving ALS beyond the grid

## Acceptance criteria

Default tests use the synthetic book graph, or small hand-made tables.

**Model**

- **AC1:** Given a synthetic graph with planted groups of readers who mostly read their own group's books, then at least 80% of the top 10 books of each reader, on average, are from their own group. Popularity stays below 50% on the same graph.
- **AC2:** Given a small matrix, then a folded-in vector matches the exact solution of the ALS equations, worked out with NumPy in the test.
- **AC3:** Given a reader who wasn't in training, with 5 books from one group, then their list is mostly from that group.
- **AC4:** Given two copies of a profile that differ only in the ratings, then the books rated 5 pull the vector more than the same books rated 1.
- **AC5:** Every list passes the checks of 007: only catalog books, none from the profile, ranks from 1. Equal scores are ordered by work ID. A reader with no catalog book in their profile gets no list and scores 0.

**No future data**

- **AC6:** Given any change to reads on or after the cutoff that leaves the scored readers the same, then the book vectors and lists don't change.
- **AC7:** Given `C` as a window, then the pipeline refuses, and `docs/window-c-log.jsonl` is not created. `--tune` only ever loads `validation`.

**Records**

- **AC8:** Given two runs with the same seed, then the vectors and exported numbers are the same. Another seed gives different vectors.
- **AC9:** Given a training run, then MLflow holds one run with the fields listed above, and its metrics equal the ones in the results file. Given `--tune`, then there is one run per combination, and no results file changes.
- **AC10:** Given an unknown, missing or out-of-range setting in the TOML file, then the pipeline names it and exits with code 1. A failed run leaves earlier results and models unchanged.
- **AC11:** Given two hand-made models, then `compared_with` holds the differences worked out by hand. Given models that scored different readers, then it refuses.
- **AC12:** The committed `als.json` passes the schema, holds no IDs of users or books, has no entry for window C, and agrees with `evaluation.json` on the number of readers. `popularity.json` still passes.
- **AC13:** Default tests make no network calls with MLflow in use, and telemetry is off.

**Real data**

- **AC14** (`live`): For 200 readers of `validation`, their Recall@200 worked out from the saved vectors with plain NumPy matches the saved scores.
- **AC15** `[manual]`: Run both commands on the real files. Peak memory stays under 24 GB. The hand-off gives the commands, the peak, the time and the disk space. `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` shows the runs.

**Site**

- **AC16** (`site`): Given a finished build, then `/docs/retrieval/` shows the figures of `als.json` with intervals, and the paired differences. The existing site tests pass unchanged.
- **AC17** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/008-als-baseline`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. MLflow needs no account. |
| 5 | Only derived tables are read. |
| 6 | The one committed output is `site/src/data/results/als.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC13). The real tables are `live`. |
| 10 | `implicit` ships no type information, so its results get explicit types. No ignore comments are planned. |
| 11 | Approving this spec approves three entries: **`implicit`** and **`mlflow`**, both named in the plan, and **`scipy`**, which `implicit` installs anyway and is declared because the matrix is built with it. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `evaluation.py`, `results.py` and `ResultsTable.astro` belong to 007 and change only for the comparison. |
| 14 | The seed is in the settings file and recorded with the data and code versions. |
| 15 | Vectors and per-reader scores stay in `data/`. The export holds aggregates only (AC12). |
| 16 | No GPU job. |
| 17 | Training and profiles use only reads before the cutoff (AC6). No tags are used, so the exception doesn't apply. |
| 18 | Settings are chosen on `validation` only, and window C stays locked (AC7). |
| 19, 20 | Not applicable: no features or published artifacts yet. |

## Assumptions to verify

Measured on 2026-12-26 while drafting, on `validation` only, with 5 iterations. Scores are for a tenth of the scored readers (20,723, of whom 20,188 have a `demo` profile). `B` was not scored.

**On the full matrix (70 million reads of catalog books), next to popularity on the same readers:**

| Model | Recall@200, `all` | Recall@200, `short_history` | Recall@200, `demo` | Recall@10, `all` | Recall@10, `demo` | NDCG@10, `all` | NDCG@10, `demo` |
|---|---|---|---|---|---|---|---|
| Popularity | 0.181 | 0.249 | 0.166 | 0.031 | **0.025** | 0.026 | **0.021** |
| ALS, 128 factors, alpha 10 | 0.258 | 0.347 | 0.160 | 0.038 | 0.016 | 0.028 | 0.011 |
| ALS, 256 factors, alpha 10 | 0.268 | 0.345 | 0.154 | **0.040** | 0.017 | **0.031** | 0.012 |
| **ALS, 256 factors, alpha 30** | **0.273** | **0.384** | 0.166 | 0.037 | 0.016 | 0.028 | 0.011 |

`short_history` has only 412 readers here, so its differences between ALS settings are uncertain.

**On a quarter of the training users** (regularization 100 and rating weights, unless noted):

| Factors | Alpha | Recall@200, `all` | Recall@200, `demo` | Coverage@200, `all` |
|---|---|---|---|---|
| 64, no rating weights, regularization 0.01 | 1 | 0.213 | 0.132 | 7% |
| 64, no rating weights, regularization 0.01 | 10 | 0.239 | 0.158 | 13% |
| 64, no rating weights, regularization 0.01 | 30 | 0.241 | 0.161 | 19% |
| 64, no rating weights, regularization 0.01 | 100 | 0.231 | 0.155 | 28% |
| 64, regularization 0.01 | 10 | 0.243 | 0.162 | 15% |
| 128 | 10 | 0.259 | 0.162 | 19% |
| 128, regularization 1,000 | 10 | 0.195 | 0.151 | 5% |
| 256 | 3 | 0.261 | 0.154 | 17% |
| 256 | 10 | 0.270 | 0.160 | 25% |
| **256** | **30** | **0.271** | **0.167** | 33% |
| 512 | 30 | 0.283 | 0.164 | 41% |

- **ALS wins clearly for everyone, and doesn't for simulated visitors.** With 5–7 books it only ties with popularity on Recall@200, and it is well behind in the top 10. The site has to say so. It is also the gap the two-tower is meant to close.
- **More factors still help `all` at 512,** but not `demo`. Training and scoring took about 2.5 times as long as with 256.
- **10 iterations did little more than 5** (0.241 against 0.239, at 64 factors and alpha 10).

- **Memory is not a concern.** Peak was 6.5 GB while building the matrix and under 3 GB while training. This settles the open item in §8 of the technical plan.
- **Runs repeat exactly.** The vectors were identical bit for bit across two runs and with 1, 4 and 8 threads. With another seed, two lists of 200 shared about 82% of their books.
- **A quarter of the users is enough to choose settings.** The full matrix put the three settings tried on both in the same order, with Recall@200 within 0.003.
- **Books outside the catalog don't help.** Training on all 515,832 books of the core instead of the 122,356 in the catalog gave the same Recall@200 (0.210, at 64 factors).
- **Not timed:** scoring all readers. From the sample, the estimate is 15 to 25 minutes for the whole pipeline and about 10 for `--tune`.
- **Not checked:** whether `implicit` gives the same numbers on Linux. CI checks only properties, never exact values.

## Open questions

None that block the work. Approving this spec accepts these choices. The first two shape the baseline that every later model is compared with:

1. **Settings are chosen by Recall@200 on `all` in `validation`,** the same rule as for popularity. The alternative is to choose by `demo`, which is closer to what the app does.
2. **The grid stops at 256 factors:** 64, 128 and 256 factors with alpha 3, 10 and 30, at regularization 100 and 5 iterations. This leaves some strength on the table, since 512 reached 0.283 against 0.271. The reasons to stop: 256 is already twice the two-tower's 128 dimensions, and 512 did nothing for `demo`. The site will say that a larger ALS would score higher.
3. **Settings live in TOML files under `configs/`, not YAML (Q6).** Python reads TOML without another dependency, and `tags.toml` already uses it.
4. **Ratings are weights from 0.25 to 2,** and a 1-star read is still a weak positive.
5. **ALS trains on catalog books only,** because the others didn't help.
6. **Everyone is folded in,** including readers who were in training.
7. **MLflow's usage telemetry is switched off.**
8. **`implicit`, `mlflow` and `scipy`** are added as dependencies. MLflow brings many packages of its own, which will make CI installs slower.
