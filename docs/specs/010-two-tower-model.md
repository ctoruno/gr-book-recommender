# 010: Two-tower model

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, the two-tower exists and learns: a network that places books and readers on the same map, using both who read what and what the books say. It is trained on a small sample on the laptop, which shows that every part works before 011 pays for the full training.

## Context

- `docs/roadmap.md`: row 010
- `docs/technical-plan.md`: §6 (Retrieval), §8 (speed and memory)
- `docs/decisions.md`: D-007, D-072 and D-095 (tags, genres, titles and descriptions as exceptions), D-011 (aggregates as of the cutoff), D-013 (short histories), D-016 (logQ), D-042 (ratings as weights), D-047 (architecture), D-048 (loss), D-059 (MLflow), D-067 (bulk imports aren't targets), D-075 (`validation`), D-089 (TOML), D-100 (only catalog books have embeddings)
- `docs/specs/006-temporal-split.md`: AC3, which keeps the `bulk_import` flag away from models because it can depend on the future
- `docs/specs/008-als-baseline.md` and `docs/specs/009-text-embeddings.md`: the list-making code and the vectors this reuses

## Scope

### Inputs: `src/grbookrec/features/`

Rule 19 wants each feature defined once, so this feature starts the package. 014 adds the ranker's features to it.

**A book** is described by:

| Input | How | Size |
|---|---|---|
| Title and description | The frozen vectors of 009 | 384 |
| Tags | Average of a learned vector per tag, weighted by the tag's share | 64 |
| Author | Learned vector of the first author. Authors with fewer than 3 catalog books share one "unknown" vector. | 32 |
| Identity | Learned vector per book, hidden at random during training (ID dropout, 20%) | 64 |
| Genres | The ten shares, as they are | 10 |
| Numbers | Ratings count (log), average rating, pages (log) and publication year. Counts and averages are as of the cutoff. All are standardized, and a missing value becomes the average. The year is limited to 1900 up to the cutoff's year. | 4 |

- A switch leaves out tags and genres, because every headline result is also needed without them (D-007, D-072).
- A book that was never a target in training gets the "unknown" identity and relies on its content. 3,495 books are new to the catalog in window B, and another 21,571 in window C.

**A reader** is described only by the last 50 catalog books they read, with a weight for each. The weights are those of ALS (D-090): 2 for 5 stars and 1.5 for 4 stars, which are a visitor's "loved" and "liked". Books read on the same day are drawn in a fixed random order.

### The model: `src/grbookrec/models/two_tower.py`

- **Book tower:** the inputs above, through a network of 512, 256 and 128 units (GELU, LayerNorm, dropout 0.1).
- **User tower:** each history book is a second learned vector (64), next to its text vector reduced to 64. Their weighted average goes through 256 and 128 units.
- **Both outputs** have length 1. Their product is divided by a learned temperature that starts at 0.05.
- **Loss:** in-batch softmax with logQ (D-048). For each reader, the other targets in the batch are wrong answers, except books that the reader is known to have read at any time before the cutoff. This includes books that were cut from the history.

### Training examples: `src/grbookrec/data/examples.py`

- **Reads:** `history(window, core_only=True)`, limited to catalog books. The model sees only what came before the cutoff of `window`.
- **Targets:** each read of the last 6 months before the cutoff with at least 3 earlier ones, except bulk imports. The number of months is a setting. Histories still reach back to the start.
- **Bulk imports are found again here,** as days on which a reader has 20 or more catalog books. The stored flag is off limits, because it can depend on books finished after the cutoff. The two agree on 96% of reads.
- **At most 20 targets per reader in each epoch,** drawn anew each time.
- **History:** only reads dated before the target's day. Reads of the same day don't count.
- **Short histories:** 40% of the examples get only 3–10 random books from the reader's history, or all of it if it is shorter.
- **logQ** is worked out exactly from this procedure: a book's expected share of the targets, given the limit of 20.

### `pipelines/two_tower.py`

`uv run python pipelines/two_tower.py --sample` trains once on a quarter of the readers of `validation`, about 730,000 examples, and measures Recall@200 five times along the way, on a tenth of the scored readers and for both profiles. It writes `site/src/data/two-tower-sample.json`: the settings, the sample's size, and the loss and recall at each point. Nothing else is saved.

- **`--sample` is required for now.** 011 adds the full run.
- **Settings** are in `configs/two_tower.toml`, checked by Pydantic.
- **MLflow** gets one run per training, now with curves. `tracking.log_run` learns to record a metric at several steps, which 011 also needs.
- It refuses if the embeddings are missing or outdated, as `content.py` does.

### Site and documents

- **`/docs/retrieval/`**: the sections about the two towers and the wrong answers change from plan to what was built: what a tower is made of, how it learns from batches, why only recent reads are targets, and the learning curve of the sample. The page says clearly that this is a rehearsal and not a result. It stays `In progress`.
- `docs/technical-plan.md` §6 and §8, and the README's pipelines, experiments and project structure, are updated.
- New decisions are added after the user confirms.

## Out of scope

- The full training, checkpoints, early stopping, any GPU and Modal (011)
- Saving model weights
- The FAISS index, results in window B, and the comparison with the baselines (012)
- A search for the best settings. The sample is too small to choose them well.
- Ranker features (014), and everything under "Later features" in the technical plan

## Acceptance criteria

Default tests use the synthetic book graph or small hand-made tables, with made-up text vectors.

**Model**

- **AC1:** Every vector from both towers has length 1, also for a book with no tags, genres, pages, year or known author, and for a history of one book.
- **AC2:** Given a small batch worked out by hand, then the loss matches, with logQ, temperature and masking.
- **AC3:** Given a batch in which a reader has already read another reader's target, then changing that book's vector doesn't change the first reader's loss. The same holds for two readers with the same target.
- **AC4:** Given one tiny batch, when it is trained on repeatedly, then the loss falls below a tenth of where it started.
- **AC5:** Given a planted graph, then after a short training at least 80% of the top 10 of each reader, on average, are from their own group. This also holds for a profile of 5 books from someone who wasn't in training.
- **AC6:** Given a book that was never a target in training, then it gets the "unknown" identity, and its vector still depends on its text.
- **AC7:** Given the switch without tags, then changing any tag or genre changes no vector.
- **AC8:** Given two histories that differ only in empty places at the end, then the reader's vector is the same. Given two that differ only in ratings, then it isn't.

**Training examples**

- **AC9:** No history holds the target, a book read on the target's day or later, or more than 50 books. Every example has at least 3 history books.
- **AC10:** No target is part of a bulk import, or older than the setting allows. No reader has more than 20 targets in an epoch, and a second epoch draws others.
- **AC11:** Given many simulated epochs, then the share of each book among the targets matches logQ.
- **AC12:** About 40% of the histories are cut to 3–10 books. The rest are the latest 50.
- **AC13:** Given any change to reads on or after the cutoff, then the examples, the book inputs and logQ don't change. This includes a book finished after the cutoff that was added on an early day with 19 others.

**Pipeline**

- **AC14:** Given two runs with the same seed, then the exported numbers are the same. Another seed gives different ones.
- **AC15:** Given `C` as a window, then the code refuses, and `docs/window-c-log.jsonl` is not created. The pipeline loads only `validation`.
- **AC16:** Given an unknown, missing or out-of-range setting, missing or outdated embeddings, or no `--sample`, then the pipeline says so and exits with an error. A failed run leaves the earlier file unchanged.
- **AC17:** Given a run, then MLflow holds one run with its settings, seed, origin and curves, and the last values equal those in the exported file.
- **AC18:** The committed `two-tower-sample.json` passes its schema, holds no IDs, and names `validation` only.
- **AC19:** Default tests make no network calls. Existing tests pass unchanged.

**Real data**

- **AC20** (`live`): On the real tables, the number of targets, readers and examples per epoch match the exported file, and AC9 and AC10 hold for 100,000 examples.
- **AC21** `[manual]`: Run `--sample` on the real files. The hand-off gives the time, peak memory (under 24 GB) and the estimated time of a full epoch.

**Site**

- **AC22** (`site`): Given a finished build, then `/docs/retrieval/` shows the learning curve's figures from the file, and says it is a sample.
- **AC23** `[manual]`: Read the changed sections in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/010-two-tower-model`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | Only derived tables are read. |
| 6 | The one committed output is `site/src/data/two-tower-sample.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC19). The real tables are `live`. |
| 10 | No ignore comments are planned. |
| 11 | No new dependency. PyTorch came with 009. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `tracking.py` belongs to 008 and changes only to record curves. |
| 14 | One seed drives the draws, the starting weights and dropout. The seed, data checksum and code version are recorded. |
| 15 | No weights, vectors or examples are saved. The export holds averages and counts only (AC18). |
| 16 | No GPU job. |
| 17 | Histories stop before each target's day, and everything else before the cutoff (AC9, AC13). See the first assumption for a limit of this. Tags, genres, titles and descriptions are the disclosed exceptions. |
| 18 | Only `validation` is used. Window C stays locked (AC15). |
| 19 | Book and history inputs are defined once in `grbookrec.features`, and all of them work for a visitor with 5–7 undated books. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2026-12-27 while drafting, on `validation` only.

**One thing the rules allow but you should know.** A book's ratings count and average are as of the cutoff, also when the model practices on a target from six months earlier. So in training these numbers know slightly more than they could have known then. No evaluated window is affected, because the cutoff is always before it. Recomputing them for every target's date would be exact, but far more complex.

**Training examples:** with 6 months of targets, there are 4.4 million from 302,577 readers, of which 2.9 million are used per epoch. Half the histories have 177 books or more, and only 2% have 10 or fewer, which is why cutting them matters. In 48% of the histories longer than 50, the cut at 50 falls inside a single day, so the order within a day has to be drawn.

**Book inputs:** 347 tags and 10,215 first authors with at least 3 books, who cover 76% of the catalog. 6% of the books have no page count and 0.2% no year.

**A trial model** with this design, trained on 700,000 examples and scored by Recall@200 on 5,094 readers:

| Model | Everyone | Simulated visitors |
|---|---|---|
| Popularity | 0.182 | 0.169 |
| ALS | 0.263 | 0.160 |
| Content | 0.033 | 0.025 |
| Two-tower, targets from all years | 0.207 | 0.165 |
| Two-tower, last 24 months | 0.230 | 0.187 |
| Two-tower, last 12 months | 0.249 | 0.204 |
| **Two-tower, last 6 months** | **0.267** | **0.220** |

The same trial with targets from all years, with one change at a time and its paired 95% interval:

| Change | Everyone | Simulated visitors |
|---|---|---|
| Bulk imports are targets too | −0.011 ± 0.003 | −0.011 ± 0.003 |
| Recent history books weigh more | +0.001 ± 0.003 | 0.000 ± 0.001 |
| Ratings are ignored | 0.000 ± 0.002 | −0.001 ± 0.001 |
| No logQ | −0.158 ± 0.008 | −0.129 ± 0.008 |

- **After this small sample, the two-tower ties with ALS on everyone** (+0.005 ± 0.010) **and is ahead for simulated visitors** (+0.060 ± 0.009). Beating popularity there is what ALS couldn't do.
- **It ignores rare books so far.** Only about 4% of the catalog is ever suggested, and it finds under 1% of the reading of books with fewer than 200 ratings. That may change with more training. It is the thing to watch in 011 and 012.
- **Recent targets help most.** Two cautions: with a fixed number of examples, a shorter period gets a more thorough look, and `validation` comes right after the cutoff, while window B lasts a year.
- **Readers with 3–7 books** can't be judged here. The sample has only 105 of them, and their results moved in the other direction (0.347 with all years, 0.287 with 6 months), with intervals of about ±0.03 to 0.05.
- The all-years runs in both tables used the stored import flag, which the feature won't use. At 12 months, both rules gave the same score within the interval.
- One seed per run, so the intervals cover the choice of readers but not the luck of training.

**Speed:** a batch of 4,096 takes about 0.5 to 0.65 seconds on the laptop's processor, so **a full epoch takes about 6 to 8 minutes without a GPU**. `--sample` should take around 5 minutes. This matters for 011: see the open questions.

Not checked:

- Whether two runs of PyTorch on several threads give exactly the same numbers. If not, AC14 needs one thread or a small tolerance, and I will say so.
- Peak memory. The reads alone take about 1 GB.
- Whether the trial's conclusions hold in a full training.

## Open questions

None left for this feature. The user approved this spec on 2026-12-28.

1. **Learn only from targets of the last 6 months?** Answered: 6 months here, and 011 compares it with 12 months in a full training on `validation`. Six months did best by a clear margin, and it fits what we saw with popularity, where 3 months beat longer periods. Twelve months covers every season. Shorter than 6 months wasn't tried.
2. **Not answered yet, and to be decided with the 011 spec: train on the laptop instead of a Modal GPU?** Ten epochs would take about 1 to 1.5 hours here. As in 009, that would save code and an approval, and fit D-003. The neural benchmark (027, 028) would then be the first GPU work. If you agree, I will write 011 that way.

Approving also accepts these choices:

3. **Bulk imports aren't targets in training either,** and they are found again from earlier reads only.
4. **No extra weight for recent books in the history.** The design document and the site's current text plan it, but it made no difference, and a visitor's books have no dates. The last 50 books are still the only ones used.
5. **Rating weights stay, although they made no difference.** They are the same as for ALS, and they are the only way a visitor's "loved" can count more than "liked".
6. **Only the first author counts,** and the identity is hidden equally often for every book. The design document suggests hiding it more often for rare books.
7. **A rehearsal is shown on the site,** as a learning curve without intervals, marked as a sample.
8. **No settings search here.** Everything else follows the design document.
