# 031: Multi-interest tower

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, we know whether giving each reader several points on the map finds more of what they read than one point does, for whom and by how much. The retriever that 013 builds on is then final.

## Context

- `docs/roadmap.md`: row 031
- `docs/technical-plan.md`: §5 (Modal, MLflow), §6 (Retrieval, Evaluation), §8
- `docs/decisions.md`: D-101 (why this feature exists), D-047 and D-048 (the simple tower and its loss), D-104 (ratings as weights), D-108 to D-110 (training on Modal, 12 months and 10 epochs, no separate search without tags), D-111 (031 may replace the winner by its own rules), D-112 (the version with tags is the main one), D-114 (search)
- `docs/specs/011-two-tower-training.md` and `docs/specs/012-retrieval-evaluation.md`: the jobs, the saved models, the search and the scoring that this reuses

## Scope

### The model

The book tower, the inputs, the training examples and the settings stay as they are. Only the way a history becomes a reader's place changes:

- **Today,** the history books are averaged, weighted by rating, and the average goes through the last layers.
- **With several points,** a small attention network gives every history book a share in each point. The shares start from the same rating weights, so "loved" still counts more than "liked". Each of the averages goes through the same last layers and gets length 1.
- **A book's score is that of the reader's closest point,** in training and in search alike. ComiRec trains differently: it picks the point closest to the right answer first. That did worse in the trial below.
- **It is a setting of the existing model:** `points` in `Params`. Without it, the model is the simple one, and everything 010 to 012 made still loads and gives the same results.

### Search: `src/grbookrec/models/search.py`

For a reader with several points, FAISS is asked for each point's best books, 200 plus the size of the largest profile in the batch. The lists are merged, each book keeps its best score, the reader's own books are dropped, and the list is cut to 200. This is exact, so D-114 holds.

### Training on Modal

Two new jobs, through the same commands and with the same machines, limits and Volume as in 011. Each needs the user's go-ahead (rule 16).

| Job | What it trains | Purpose |
|---|---|---|
| `points-tune` | Four on `validation`, with tags: 1, 2, 4 and 8 points | Chooses the number of points |
| `points-full` | Four with the chosen number: `validation` and `B`, each with and without tags and genres | The models that are compared |

- **The same conditions:** 12 months, 10 epochs, seed 42 and the same prepared inputs as the simple models of 011. Those aren't trained again.
- **One point is in the grid** because it separates two effects: attention instead of a plain average, and several points instead of one.
- The numbers to try and the chosen one go in a new table `[points]` of `configs/two_tower.toml`. As in 011, the winner is copied by hand.
- `--fetch` saves the models in `data/interim/two-tower/multi-interest/`, apart from the ones of 011. It writes `site/src/data/multi-interest-tuning.json` and `site/src/data/multi-interest-training.json`, and imports the logs into MLflow.

### Scoring: `uv run python pipelines/retrieval.py --multi-interest`

Scores the two new versions, in `validation` and `B` and for both profiles, through `score_model`:

| Version | Compared with, reader by reader | Exported |
|---|---|---|
| `multi-interest-without-tags` | `two-tower-without-tags`, popularity, ALS, content | `site/src/data/results/multi-interest-without-tags.json` |
| `multi-interest` | `two-tower`, popularity, ALS, content, and the version above | `site/src/data/results/multi-interest.json` |

It also writes `site/src/data/multi-interest.json`, with:

- **The check of the search,** as in `search.json`: the share of readers with the same 200 books as brute force, and the median time for one visitor.
- **The gain by breadth of taste.** Readers are split in thirds by how alike the descriptions of their last 50 books are, and each third gets the paired difference in Recall@200 from the simple tower. This tests the reason for the feature: if averaging blends separate tastes, broad readers should gain most.

### How the choice is made, fixed now

1. **The number of points:** the best Recall@200 for `all` after the last epoch, on the tenth of the `validation` readers. It is the rule of D-109.
2. **Several points or the simple tower:** decided on all scored readers of `validation`, with tags. The new model replaces the simple one only if all of these hold:
   - Its Recall@200 for `all` is at least 0.005 higher.
   - The paired 95% interval of that difference excludes zero.
   - For simulated visitors, the paired interval isn't entirely below zero.
3. **Otherwise the simple tower stays.** Window B is reported and doesn't decide. Window C isn't touched. Both models are on the site, whichever wins.

### Site and documents

- **`/docs/retrieval/`:** a new section after "The fourth score", on the idea, the number of points, the comparison with the simple tower, whether broad readers gain most, and the choice. "Searching the map" describes the search of the winner. The sentences that announce this experiment are updated.
- **Disclosure** of tags, genres, titles and descriptions stands next to the new tables.
- The page becomes `Done`, because retrieval ends here.
- `docs/technical-plan.md` (§6 and §8) and the README are updated. New decisions are added after the user confirms.

## Out of scope

- Any other change of settings, more seeds, or a second round if the new model loses
- Other designs: capsules as in MIND, a penalty that pushes points apart, a separate last layer for each point, SASRec
- Rules that share the 200 places among the points. Diversity belongs to 016.
- Window C (017), and the candidates and labels for the ranker (013)

## Acceptance criteria

Default tests use the synthetic book graph, with made-up text vectors and small models trained on the processor. A folder takes the place of the Volume.

**Model**

- **AC1:** Every point has length 1, also for a history of one book. Empty places in a history change nothing.
- **AC2:** Given attention that treats all books alike, then every point equals the one the simple tower gives with the same weights.
- **AC3:** Given a small batch worked out by hand, then the loss matches, with logQ, temperature and masking, and each book scored by the closest point.
- **AC4:** Given two histories that differ only in ratings, then the points differ.
- **AC5:** Given planted readers who mix two groups, then after a short training at least 80% of their top 10, on average, are from those two groups, and both groups appear.
- **AC6:** Given a model, job or manifest saved by 011, then it still loads, its vectors are the same, and the job keeps its ID.

**Search**

- **AC7:** Given one point per reader, then the list is that of the ordinary search, with the tolerance of 012 (scores that differ by less than 1e-6 may swap).
- **AC8:** Given several points and profiles of different sizes, then each list holds the same books as brute force over the best score of each book, with the same tolerance.
- **AC9:** No list holds a book twice or an own book, and each has 200 when the catalog allows it. This includes points that are identical, and a reader with more than 200 own books.

**Training and fetching**

- **AC10:** `points-tune` trains one model per number in the grid, on `validation` only. `points-full` trains four. Apart from `points`, their settings, seed and inputs equal those of the models of 011.
- **AC11:** Given a training that is stopped after an epoch and started again, then its weights and log are identical to those of an uninterrupted one.
- **AC12:** Given a saved model with several points, when it is loaded, then all vectors are identical to those before saving.
- **AC13:** Given a fetch of a new job, then the models of 011 and their exports are unchanged. Fetching twice leaves one MLflow run per training.
- **AC14:** Given a missing `[points]`, a number below 1, or a job that isn't finished, then the step says so, exits with an error and changes nothing.
- **AC15:** The chosen number is the one with the highest final Recall@200 for `all` in the committed `multi-interest-tuning.json`.

**Scoring**

- **AC16:** Both results files hold every slice, group and metric of 007 for `validation` and `B`, and the differences listed above. The differences match ones worked out from the readers' scores.
- **AC17:** The thirds match a small example worked out by hand, use only books read before the cutoff, and leave out readers with fewer than two history books.
- **AC18:** Given results on either side of each condition, then the rule for the choice gives the expected answer. The site shows the answer it gives for the committed files.
- **AC19:** Given `C`, every step refuses, and `docs/window-c-log.jsonl` is not created.
- **AC20:** Given a missing or outdated model, or missing scores to compare with, then the step names the problem, exits with code 1 and leaves earlier results unchanged.

**Records**

- **AC21:** The five committed files pass their schemas, hold no IDs and don't mention window C. The committed files of 007 to 012 are unchanged.
- **AC22:** Default tests make no network calls. Existing tests pass unchanged, apart from one line that the user approved (rule 8 below).

**Real systems and data**

- **AC23** `[manual]`: Run `points-tune` and then `points-full`, each after its own go-ahead. The hand-off gives the time and cost of each.
- **AC24** (`live`): The saved models load on the laptop. For the `validation` ones, the last Recall@200 worked out again is within 0.001 of the logged one.
- **AC25** `[manual]`: Run the scoring on the real files. The hand-off gives the time, and peak memory, which stays under 24 GB.

**Site**

- **AC26** (`site`): Given a finished build, then `/docs/retrieval/` shows the figures of all five files with their intervals, both models side by side, and the disclosure next to them.
- **AC27** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/031-multi-interest-tower`. The user merges. Nothing is committed before the user confirms. |
| 2 | Modal's token stays where `modal setup` stored it. The containers get no secret. |
| 5 | Only derived tables and saved models are read. |
| 6 | The five committed outputs are `multi-interest.json`, `multi-interest-tuning.json` and `multi-interest-training.json` in `site/src/data/`, and `multi-interest.json` and `multi-interest-without-tags.json` in `site/src/data/results/`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | One existing test changes, approved by the user on 2026-12-31: AC20 of 007 expected this page to be "In progress", and now expects "Done". |
| 9 | Default tests are offline (AC22). The saved models are `live`. |
| 10 | No ignore comments are planned. |
| 11 | No new dependency. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | The model, training, search and pipelines of 010 to 012 change only to allow several points and the two jobs. |
| 14 | Seeds, checksums and code version are recorded, as in 011. |
| 15 | Vectors, weights, lists and readers' scores stay in `data/` and on the private Volume. The exports hold aggregates only (AC21). |
| 16 | Two jobs, each with its own go-ahead and estimate. Approving this spec starts neither. |
| 17 | Examples and profiles are those of 010 and 012, which use only earlier reads. Tags, genres, titles and descriptions are the disclosed exceptions. |
| 18 | Both choices use `validation` only. Window C stays locked (AC19). |
| 19 | Readers and books are described by the code in `grbookrec.features`, unchanged. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2026-12-31 while drafting, on the laptop, with throwaway code. No GPU was used. All trials trained on a quarter of the `validation` readers with 12 months of targets, and were scored on the usual tenth (20,694 readers, 20,163 simulated visitors).

| Model | Epochs | Seed | Everyone | Simulated visitors |
|---|---|---|---|---|
| Simple | 1 | 42 | 0.282 | 0.221 |
| Simple | 1 | 43 | 0.279 | 0.221 |
| 1 point with attention | 1 | 42 | 0.284 | 0.222 |
| **4 points, closest one counts** | 1 | 42 | **0.288** | **0.222** |
| 4 points, trained as in ComiRec | 1 | 42 | 0.273 | 0.209 |
| Simple | 3 | 42 | 0.328 | 0.242 |
| Simple | 3 | 43 | 0.328 | 0.244 |
| **4 points, closest one counts** | 3 | 42 | **0.337** | **0.244** |

Paired differences in Recall@200 after three epochs, with approximate 95% intervals:

| Difference | Everyone | Simulated visitors |
|---|---|---|
| 4 points minus simple, seed 42 | +0.009 ± 0.002 | +0.001 ± 0.002 |
| 4 points minus simple, seed 43 | +0.009 ± 0.002 | 0.000 ± 0.003 |
| Simple, seed 43 minus seed 42 | 0.000 ± 0.002 | +0.001 ± 0.002 |

- **Expect a small gain for everyone, and none for visitors.** The people the app is for may not notice a difference.
- **The reason for the feature isn't confirmed so far.** After three epochs, the gain over seed 42 was +0.011 for the third with the broadest taste, +0.005 for the middle one and +0.011 for the narrowest, each ± 0.003 to 0.004. Broad readers don't stand out.
- **The points stay close together.** Their average cosine similarity was 0.93, and one point supplied about half of each list.
- **An interval that excludes zero isn't enough.** After one epoch, two seeds of the same simple model differed by 0.003 ± 0.002. After three they didn't. That is why the rule asks for at least 0.005.
- **A quarter of the readers and three epochs aren't the full training,** which reaches 0.389. The gain may shrink or grow there.

**Search:** on random vectors for the real number of books, the merged list was that of brute force for 100 of 100 readers, with 1, 4 and 8 points. One visitor took a median of 2.3 ms with 1 point, 3.6 with 4 and 3.4 with 8.

**Estimated time and cost.** On the laptop, 4 points took about 2.5 times as long to train as the simple tower, while other work was running. On a GPU I expect much less, because preparing the batches takes much of the time and doesn't change. I assume 1 to 1.7 times the 15 minutes of 011, on an A10 at $1.31 an hour.

| Job | Waiting time | Cost |
|---|---|---|
| `points-tune` | 15 to 30 minutes | $1.30 to $2.20 |
| `points-full` | 15 to 30 minutes | $1.30 to $2.20 |
| **Both** | | **$2.60 to $4.40** |

The limits of 011 stay: 60 minutes per attempt and 3 attempts per training.

Not checked:

- Speed and GPU memory with 8 points. The simple tower used 1.1 GB, so I expect no problem.
- Whether the inputs of 011 are still on the Volume. If not, they are sent again (0.9 GB).
- The time and memory of scoring all of `B` with several points. The simple versions took 26 minutes and 10.6 GB.

## Open questions

None left. The user approved this spec on 2026-12-31.

1. **When does the new model replace the simple one?** Answered: by the rule above, which was the recommended one. It asks for a real gain for everyone and no loss for visitors. The alternatives were to also ask for a gain for simulated visitors, or to take the best Recall@200 for `all`, however small the lead.

Approving also accepted these choices:

2. **A book is scored by the closest point in training too,** not as in ComiRec.
3. **The grid is 1, 2, 4 and 8 points,** and all other settings are those of the simple tower. That is the same condition for both, but not necessarily the best one for the new model.
4. **One seed per model.** A second seed for both finalists would cost about $1 more and show how much is luck.
5. **The split by breadth of taste is new.** It is reported and doesn't decide.
6. **The new model is trained for `B` and without tags even if it loses,** so that the report covers both fully.
