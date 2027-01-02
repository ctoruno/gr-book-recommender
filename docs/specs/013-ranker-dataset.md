# 013: Ranker dataset

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, there is one fixed set of examples for every ranker to learn from and be compared on: about 100,000 window B readers with 200 candidates each, graded by what they went on to read. 014 adds features to it, and 015 trains on it.

## Context

- `docs/roadmap.md`: row 013
- `docs/technical-plan.md`: §6 (Ranking, Evaluation)
- `docs/decisions.md`: D-012 (rankers are chosen on a held-out part of window B), D-013 (short histories too), D-014 (own books leave before the top 200), D-015 (readers without a hit leave the training only), D-050 (about 100,000 readers), D-051 (grades), D-067 (bulk imports aren't predicted), D-083 (visitors exclude only their 5–7 books), D-112 and D-117 (the retriever)
- `docs/specs/007-evaluation-harness.md`: the readers, grades and simulated visitors, reused as they are
- `docs/specs/031-multi-interest-tower.md`: the saved models. Nothing is trained here.

## Scope

### The readers

Everything is drawn from the 343,194 scored readers of window B. The draw depends only on the seed and the user, as in 007.

| Part | Readers drawn | History the retriever sees | Readers without a hit |
|---|---|---|---|
| `training` | 120,000 | The full one for 60%, and 5–7 favorites for 40%. Each reader appears once. | Left out. About 100,000 stay. |
| `tuning` | 20,000 others | Both, as two separate lists for each reader | Kept, and they score 0 |

- **The 5–7 favorites** are those of the simulated visitors of 007: books rated 4 or higher. Only readers with at least five of them can get a short history, and the share of 40% counts all drawn readers.
- **`tuning`** is where 015 stops the training and chooses settings, and where the benchmark compares rankers. It holds both lists because the app serves visitors, while most results so far are for full histories.

### The candidates

- The best 200 catalog books by the two-tower with 8 points per reader, trained for window B, through the search of 012 and 031.
- **Grade:** 3 for a rating of 5, 2 for a 4, 1 for any other read in window B, and 0 for the rest. They come from the `targets` table of 007.
- **Score:** the closeness to the reader's closest point. A small function in `grbookrec.models.search` works it out, so that the app can use it too (019).
- **Books the reader had read but the retriever wasn't told about** exist only for short histories. They are marked in both parts, and **left out of `training`** (question 1 below). Ranks stay those of the retriever, so a list can have gaps.
- **Both versions of the retriever,** with and without tags, get a set with the same readers and histories. The plan asks for every headline result with and without tags, and the version without needs its own candidates.

### The command: `uv run python pipelines/ranker_data.py`

It reads `configs/ranker.toml`, which is new and holds the seed, the two numbers of readers and the share of short histories. It writes to `data/interim/ranking/`, replaced only if the whole run succeeds:

| File | Columns |
|---|---|
| `readers.parquet` | `reader`, `part`, `profile` (`full` or `demo`) |
| `with-tags/training.parquet`, `with-tags/tuning.parquet` | `reader`, `profile`, `work_id`, `rank`, `score`, `grade`, `already_read` |
| `without-tags/training.parquet`, `without-tags/tuning.parquet` | The same |
| `manifest.json` | Checksums of what it was made from, settings, seed, code version, row counts |

`readers.parquet` holds everyone who was drawn, including those left out later. A reader in `tuning` has a row per profile.

It also writes `site/src/data/ranker-data.json`. For each version, part and profile, it gives the readers drawn and kept, the candidates, the count of each grade, and how many candidates had already been read, in the whole list and in the top 10.

### Site and documents

- **`/docs/ranking/`** becomes `In progress`. "Grading the past" says what we did and shows the figures. It explains the already-read books, because that is the most surprising finding. "We will shorten the history of some readers" becomes what we did.
- **Disclosure** of tags, genres, titles and descriptions stands next to the figures.
- `docs/technical-plan.md` (§6 and §8) and the README's list of pipelines are updated. New decisions are added after the user confirms.

## Out of scope

- Any feature beyond the retriever's rank and score (014)
- Any ranker, and the dependency on LightGBM (015)
- Training of the retriever, GPU jobs, and adding read books that the retriever missed
- Candidates for `validation`, and for window C (017)
- The genre filter and other rules of 016

## Acceptance criteria

Default tests use the synthetic book graph, with made-up text vectors and small models trained on the processor.

**Readers**

- **AC1:** Given the config, then each part has the number of drawn readers it asks for, and no reader is in both. If there are too few scored readers, the step says so and exits with an error.
- **AC2:** The share of drawn `training` readers with a short history is the one in the config, within one reader. Each `training` reader has one profile.
- **AC3:** Every short history is the 5–7 favorites that 007 drew for that reader.
- **AC4:** Every kept `training` reader has at least one candidate with a grade above 0. Every drawn `tuning` reader is in `readers.parquet`, also those without a hit, and those without a list because none of their books is in the catalog.

**Candidates**

- **AC5:** Given a small example made by hand, then the grades are 3, 2, 1 and 0 as in D-051. A bulk import in window B gets 0.
- **AC6:** No candidate is in the history that the retriever saw. In `training`, no candidate had been read before the cutoff at all.
- **AC7:** In `tuning`, `already_read` is true for exactly the candidates read before the cutoff. It is never true with a full history, or with a grade above 0.
- **AC8:** The `tuning` lists are those that `retrieval.py` makes for the same readers, with the same books and ranks and the tolerance of 012. The `training` lists are too, apart from the books left out.
- **AC9:** Each score is the highest product of the book with any of the reader's points, as worked out by hand, and scores never rise by more than 1e-6 as the rank grows.
- **AC10:** Both versions hold the same drawn readers and profiles.

**No future data, and failures**

- **AC11:** Given changed ratings in window B that leave the scored readers the same, then books, ranks, scores and `already_read` of the `tuning` lists don't change. Only grades do.
- **AC12:** The step never loads window C, has no option for it, and doesn't create `docs/window-c-log.jsonl`.
- **AC13:** Given two runs with the same inputs, then the tables are identical. Another seed draws other readers.
- **AC14:** Given a missing or outdated model or evaluation table, or a config with a share outside 0–1 or a number below 1, then the step names the problem, exits with code 1 and leaves the earlier files unchanged.

**Records**

- **AC15:** The committed `ranker-data.json` passes its schema, adds up, holds no IDs and doesn't mention window C. The retriever used is the one that `multi-interest.json` names as chosen.
- **AC16:** Default tests make no network calls. Existing tests pass unchanged.

**Real data**

- **AC17** (`live`): For the `tuning` readers, Recall@200 worked out from the candidates is within 0.0001 of the mean of the same readers' scores from 031, for both versions and profiles.
- **AC18** `[manual]`: Run the command on the real files. The hand-off gives the time, the size, and peak memory, which stays under 24 GB.

**Site**

- **AC19** (`site`): Given a finished build, then `/docs/ranking/` is `In progress`, and shows the figures of `ranker-data.json` with the disclosure next to them.
- **AC20** `[manual]`: Read the page in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/013-ranker-dataset`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | Only derived tables and saved models are read. |
| 6 | The one committed output is `site/src/data/ranker-data.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC16). The real tables are `live`. |
| 10 | No ignore comments are planned. |
| 11 | No new dependency. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `search.py` gains the function for scores. The code of 007, 012 and 031 is reused. |
| 14 | The manifest records the seed, settings, checksums and code version (AC13). |
| 15 | Readers, candidates and scores stay in `data/`. The export holds counts only (AC15). |
| 16 | No GPU job. |
| 17 | Histories use only reads before the cutoff (AC11). Grades come from window B, which is what rankers learn to predict. Tags, genres, titles and descriptions are the disclosed exceptions. |
| 18 | Window C stays locked (AC12). |
| 19 | Readers and books are described by the code in `grbookrec.features`, unchanged. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2027-01-01 while drafting, on the laptop, with throwaway code: one in 50 scored readers of window B (6,844, of whom 6,545 have five favorites), with the chosen retriever. Shares of readers are good to about one percentage point.

| | Full history | 5–7 favorites | 3–10 random books |
|---|---|---|---|
| Readers with at least one hit | 84.5% | 79.2% | 78.5% |
| Hits per list, among those readers | 6.7 | 4.9 | 4.8 |
| Hits in the top 10 | 9.8% | 4.1% | 4.1% |
| **Already read, per list of 200** | 0 | **33.0** | 31.2 |
| **Already read, in the top 10** | 0 | **41.7%** | 38.5% |
| Bulk-imported in window B, per list | 0.8 | 0.6 | 0.6 |

- **Already-read books outnumber hits by about eight to one** in short histories, and by ten to one in the top 10. They are mostly the retriever's best guesses. With grade 0, they would teach a ranker that a very good match is a bad sign.
- **Grades are balanced.** In full histories, 0.9%, 1.0% and 0.9% of candidates have grades 1, 2 and 3.
- **Two kinds of short history give almost the same lists.** So the choice between them matters little for retrieval. It may matter for features such as the mean rating.
- **Size:** I expect about 99,000 readers and 18.5 million rows in `training`, and 7.8 million rows in `tuning`, for each version. That is about 400 MB in all.
- **Time:** about 20 minutes for both versions, from 3.8 ms per full list and 2.6 ms per short one. Peak memory was 9.2 GB in the trial. I expect it to stay below 14 GB.

Not checked:

- How much a ranker gains or loses from leaving the already-read books out. That needs the features of 014.
- Whether 40% is the best share of short histories. Changing it later means running this step again, which costs 20 minutes and no money.

## Open questions

None left. The user approved this spec on 2027-01-01.

1. **What happens to already-read books when a ranker trains on short histories?** Answered: they are left out of `training` and marked in `tuning`, which was the recommended option. The ranker learns nothing from them, good or bad. They stay in `tuning`, because D-083 counts them as misses there. The alternatives were to keep them with grade 0, or to search deeper so that every list has 200 unread books.

Approving also accepted these choices:

2. **A short history is the 5–7 favorites of a simulated visitor,** not 3–10 random books as in the training of the two-tower. D-013 says "as the two-tower does", so this departs from its wording. It is what the app will see.
3. **40% of the `training` readers get a short history,** the same share as for the two-tower.
4. **120,000 readers are drawn, so that about 100,000 stay** after those without a hit leave. D-050 says to sample about 100,000, which would leave about 82,000.
5. **One part of 20,000 readers serves for stopping, tuning and comparing rankers.** Scores on it will be slightly flattering, equally for all of them. Window C gives the honest figure.
6. **Bulk imports in window B get grade 0,** as in the evaluation. They are few.
7. **The version without tags gets its own candidates now,** which doubles the time of the run.
