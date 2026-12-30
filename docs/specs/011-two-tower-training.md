# 011: Two-tower training

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, the two-tower is trained on all readers on a Modal GPU and saved on the laptop, so that 012 can compare it with the baselines and 013 can build on it. Its two open settings, how many months of targets and how many epochs, are chosen on `validation`.

## Context

- `docs/roadmap.md`: row 011
- `docs/technical-plan.md`: §3, §4 (GPU steps are thin wrappers), §5 (Modal, MLflow), §6 (Retrieval), §8
- `docs/decisions.md`: D-003 (Modal for GPU runs), D-004 (budget and approval), D-007, D-072 and D-095 (tags, genres, titles and descriptions as exceptions), D-024 and D-084 (no refit), D-059 (metrics log, imported into MLflow), D-075 (`validation`), D-087 (how settings are chosen), D-089 (TOML), D-102 (6 months, to be compared with 12)
- `docs/specs/010-two-tower-model.md`: the model, the examples and the rehearsal. Their design doesn't change here.

## Scope

### Three steps

| Step | Command | Where |
|---|---|---|
| 1. Prepare | `uv run python pipelines/two_tower.py --prepare` | Laptop |
| 2. Train | `uv run modal run --detach pipelines/two_tower_modal.py --job <short, tune or full>` | Modal |
| 3. Fetch | `uv run python pipelines/two_tower.py --fetch <short, tune or full>` | Laptop |

GPU jobs start only through `modal run`, because that is the command the approval prompt watches. `--detach` lets the training go on when the laptop sleeps or the terminal closes.

### 1. Prepare

- Writes what training needs to `data/interim/two-tower/inputs/`, for `validation` and `B`: the reads as numbers (reader, book, rating and day), the book inputs of 010, and for `validation` the tenth of the readers that the rehearsal scores.
- **What leaves the laptop:** these files, about 1.3 GB per window, to a private Modal Volume. Readers are numbered, and no user ID is included. No title or description is included, only the text vectors.

### 2. Train

Three jobs. Each needs the user's go-ahead, with a cost estimate (rule 16):

| Job | What it trains | Purpose |
|---|---|---|
| `short` | One model on a quarter of the `validation` readers, for 2 epochs. It is stopped on purpose after the first and continued. | Shows that everything works on a real GPU, and measures speed and cost before the larger jobs |
| `tune` | Four on `validation`: 6 and 12 months of targets, each with 5 and 10 epochs | Chooses the settings |
| `full` | Four with the chosen settings: `validation` and `B`, each with and without tags and genres | The models that later features use |

- **One container per training,** at most four at a time, each with one GPU, 4 processor cores and 16 GB of memory. The GPU is an L4, or an A10 when no L4 is free. The user allowed the A10 on 2026-12-28, after the first job had waited in vain for an L4.
- **The Modal file is a thin wrapper.** The training function lives in `src/grbookrec/`, and the tests run the same function on the laptop's processor.
- **A checkpoint after every epoch** holds the weights, the optimizer, the schedule and the state of the random numbers. Modal can interrupt a container at any time. The restarted container continues from the last checkpoint.
- **Limits on cost:** each attempt stops after 60 minutes, and a training gets at most 3 attempts. Even if everything went wrong, `tune` or `full` could cost about $16 at most, and the workspace budget of $30 stays the final limit. The `short` job shows whether 60 minutes is right.
- **Metrics** are printed and written to a log file after every epoch: the loss, and for `validation` the recall and coverage of the rehearsal, worked out by the same scoring code. `B` reports only its loss, because 012 measures it.
- The container uses the versions in `uv.lock`, with the GPU build of PyTorch from PyPI. The laptop, CI and the API keep the CPU-only build.

**How the settings are chosen, fixed now:** the highest Recall@200 for `all` after the last epoch wins, as for ALS (D-087). The winner is copied into the settings file by hand. There is no early stopping: the learning rate falls to zero over a planned number of epochs, so stopping early would cut that plan short.

### 3. Fetch

- Downloads the logs, and for `full` the models. It checks their checksums before anything is replaced.
- Imports each log into MLflow as one run, with its curves. Fetching again adds no second run.
- Writes `site/src/data/two-tower-tuning.json` for `tune`, and `site/src/data/two-tower-training.json` for `full`. `short` writes neither.
- Saves the models in `data/interim/two-tower/models/<window>/<with-tags or without-tags>/`.

### What a saved model holds

- The weights.
- **What the numbers inside it stand for:** the work IDs, author IDs, and tag and genre names in their order, which books were targets, and the averages and spreads used to standardize the four numbers. Today these are worked out anew from each window's catalog, so the same author can get another number in another window.
- A manifest: settings, seed, checksums of the split tables and the embeddings, code version, PyTorch version, GPU, counts, training time and cost. The cost is worked out from the time and Modal's list price for the GPU that was used. The exact bill is in Modal's dashboard.

A loader rebuilds the model on the laptop for the catalog of any window. A book or author that is new gets the "unknown" vector, and a new tag is ignored. 017 needs this for window C, and 018 for the app.

### Settings: `configs/two_tower.toml`

- A new `[full]` table holds the chosen months and epochs, and a new `[grid]` table holds the ones to try. Both are optional in the file, but the jobs that use them require them.
- `[training]` keeps the settings of the rehearsal, so its committed file and its tests stay as they are.

### Site and documents

- **`/docs/retrieval/`**: a new section after the rehearsal tells what the full training showed: 6 against 12 months, how the model improves and levels off, how much it relies on tags, and why it was trained on a rented GPU. It doesn't compare the model with the baselines, which is 012's job. The page stays `In progress`.
- `docs/technical-plan.md` (§6 and §8) and the README describe the three steps, and how to delete the Modal Volume afterwards.
- New decisions are added after the user confirms.

## Out of scope

- The FAISS index, results in window B, intervals, slices and the comparison with the baselines (012)
- Other settings, such as the learning rate, the sizes or the dropout
- Several GPUs for one training, or mixed precision
- Changes to the design of the model or the training examples of 010
- The multi-interest tower (031)

## Acceptance criteria

Default tests use the synthetic book graph, with made-up text vectors. They run the training function on the processor, and a folder takes the place of the Volume.

**Training**

- **AC1:** Given a training that is stopped after an epoch, when it is started again, then it continues from its checkpoint, and its weights and log are identical to those of an uninterrupted one.
- **AC2:** Given a grid of two months and two epochs, then `tune` trains all four, and each log has one point per epoch. `full` trains four models: two windows, each with and without tags.
- **AC3:** Given two trainings with the same seed on the processor, then the weights are identical. Another seed gives different ones.
- **AC4:** Given the model without tags, then changing any tag or genre changes no vector.
- **AC5:** Given any change to reads on or after the cutoff of `B`, then the prepared files for `B` are identical.

**Fetching and loading**

- **AC6:** Given a finished training, when it is fetched, then the MLflow run holds the same settings, seed and values as the log, and so does the exported file. Fetching twice leaves one run.
- **AC7:** Given a saved model, when it is loaded, then the vectors of all books and of a set of readers are identical to those before saving.
- **AC8:** Given a model trained for `B`, when it is loaded for a catalog with a new book, a new author and a new tag, and with other averages, then the book has the "unknown" identity, the author the "unknown" vector and the tag no effect. A book whose own inputs didn't change keeps its vector.
- **AC9:** Each manifest records settings, seed, checksums, code version, counts, time and cost. The cost matches one worked out by hand.
- **AC10:** Given a missing or damaged file, or a job that isn't finished, then `--fetch` says so, exits with an error, and leaves earlier models, exports and MLflow runs unchanged.

**Rules**

- **AC11:** The prepared files hold no user ID, title or description.
- **AC12:** Given `C`, every step refuses, and `docs/window-c-log.jsonl` is not created. `tune` uses only `validation`.
- **AC13:** Given a missing `[full]` or `[grid]`, a setting out of range, or missing or outdated embeddings, then the step says so and stops before any container starts.
- **AC14:** The settings in `[full]` are those of the training with the highest final Recall@200 for `all` in the committed `two-tower-tuning.json`.
- **AC15:** The two committed files pass their schemas, hold no IDs, and don't mention window C. `two-tower-training.json` has no recall for `B`.
- **AC16:** Every function in the Modal file has a time limit, a limit on attempts and at most four containers.
- **AC17:** Default tests make no network calls and need no Modal token. Existing tests pass unchanged.

**Real systems**

- **AC18** `[manual]`: Run `short` on Modal, after the go-ahead. It continues from its checkpoint on the GPU. The report gives the time per batch, peak GPU memory, and a new cost estimate for `tune` and `full`.
- **AC19** `[manual]`: Run `tune` and then `full`, each after its own go-ahead. The hand-off gives the time and cost of each, next to the bill in Modal's dashboard.
- **AC20** (`live`): The four saved models load on the laptop, their manifests match the exported file and the current tables, and all their book vectors have length 1. For the `validation` models, the last Recall@200 worked out again on the laptop is within 0.001 of the logged one.

**Site**

- **AC21** (`site`): Given a finished build, then `/docs/retrieval/` shows the figures of both files, says that they come from a tenth of the readers, and discloses tags, genres, titles and descriptions next to them.
- **AC22** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/011-two-tower-training`. The user merges. Nothing is committed before the user confirms. |
| 2 | Modal's token stays where `modal setup` stored it. The containers get no secret. |
| 5 | Only derived tables are read. |
| 6 | The two committed outputs are `site/src/data/two-tower-tuning.json` and `site/src/data/two-tower-training.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC17). The saved models are `live`. |
| 10 | No ignore comments are planned. |
| 11 | No new dependency. `modal` came with 001. The GPU build of PyTorch is installed only in the container, at the locked version. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `features/books.py` and `two_tower.py` belong to 010. They change only so that a model can run on a GPU, continue from a checkpoint, and be saved and loaded for another catalog. |
| 14 | The seed, checksums and code version are recorded. On the processor, runs repeat exactly (AC3). On a GPU they may not: see the assumptions. |
| 15 | The Volume is private to the user's workspace, and nothing on it is published. Weights and IDs on the laptop stay in `data/`. The exports hold averages and counts only (AC15). |
| 16 | Three jobs, each with its own go-ahead and estimate. |
| 17 | Everything a model learns from comes before its cutoff (AC5). Tags, genres, titles and descriptions are the disclosed exceptions. The limit described in the 010 spec still applies: ratings are as of the cutoff, also for targets some months earlier. |
| 18 | Settings are chosen on `validation` only, and window C stays locked (AC12, AC14). |
| 19 | Features stay defined once in `grbookrec.features`. The loader uses the same code. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2026-12-28 while drafting, on the laptop. No GPU was used.

**A trial of the full training** with the current settings (6 months, tags included), 5 epochs, on all 302,577 readers of `validation`. The scores are for the same tenth of the readers as the rehearsal. There is one seed and no intervals.

| Epochs | Loss | Recall@200, everyone | Recall@200, simulated visitors | Share of the catalog suggested |
|---|---|---|---|---|
| 1 | 7.223 | 0.343 | 0.260 | 16% |
| 2 | 6.983 | 0.366 | 0.272 | 23% |
| 3 | 6.874 | 0.373 | 0.274 | 29% |
| 4 | 6.805 | 0.376 | 0.276 | 34% |
| 5 | 6.770 | 0.377 | 0.277 | 36% |

- **It is well ahead of the baselines here.** In the 008 trial, on practically the same readers, ALS reached 0.273 for everyone and 0.166 for simulated visitors, the same 0.166 as popularity. This is an early sign, not a result: 012 makes the comparison.
- **It now finds rare books.** It found 14% of the reading of books with 50–199 ratings. In the 010 trial, it found under 1% for books with fewer than 200.
- **How much of this comes from tags isn't known.** They were collected in late 2017. The models without tags will tell.
- **It levels off, but that doesn't settle the epochs.** The learning rate falls to zero by the end, so any run flattens there. A run planned for 10 epochs may go further, which is why the grid includes it.

**Size of the jobs.** An epoch has 2.9 million examples with 6 months of targets, and about 4.3 million with 12, in both windows. So at the same number of epochs, 12 months also gets more training. The grid shows whether that matters: 6 months with 10 epochs sees more examples than 12 months with 5.

**Why a small GPU.** Of each batch on the laptop, 84 ms went into preparing it and 292 ms into the network, measured on a quarter of the readers. A GPU speeds up only the second part, so a larger one would mostly wait for the first.

**Estimated time and cost,** with Modal's list prices on 2026-12-28: $0.74 an hour for an L4, and $1.06 with its processor cores and memory. The table is for an L4. An A10 costs $1.31 in all, so up to a quarter more. I assume 0.1 to 0.2 seconds per batch, which hasn't been measured on Modal.

| Job | Waiting time | Cost |
|---|---|---|
| `short` | about 10 minutes | about $0.20 |
| `tune` | 25 to 45 minutes | $1.20 to $2 |
| `full`, if 6 months and 5 epochs win | 10 to 20 minutes | $1 to $1.30 |
| `full`, if 12 months and 10 epochs win | 25 to 45 minutes | $1.70 to $3 |
| **All three** | | **$2.50 to $5** |

The first upload of about 2.6 GB comes on top, and depends on the connection.

Not checked:

- Speed, memory and interruptions on Modal. `short` measures the first two before anything larger runs.
- **Whether a GPU run repeats exactly.** Some GPU operations add numbers in a varying order. If two runs differ, the site and the manifest will say so. The saved models stay the reference.
- Whether the same vectors come out of a model on the GPU and on the laptop. Tiny differences are likely, which is why AC20 has a tolerance.

## Open questions

None that block the work. The user chose Modal over the laptop on 2026-12-28, because several hours on the laptop is too long. Approving this spec accepts these choices:

1. **Reading histories go to a private Modal Volume,** with numbers in place of user IDs. The technical plan already expects this. The Volume can be deleted after this feature.
2. **Eight full trainings, not one.** The roadmap speaks of one full run. The comparison of 6 and 12 months (D-102) and the results without tags (D-007) need the others.
3. **The grid is 6 and 12 months with 5 and 10 epochs,** and the winner is the best Recall@200 for everyone, not for simulated visitors. It is the same rule as for ALS.
4. **The settings are chosen with tags,** and the models without tags use the same ones.
5. **The models for `B` aren't scored here.** 012 does that once, with intervals and by the rules of 007.

Approving the spec doesn't start a GPU job. Each of the three is asked for separately.
