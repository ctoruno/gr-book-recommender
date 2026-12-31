# 012: Retrieval evaluation

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, we know whether the two-tower beats the three simple methods, for whom and by how much, with and without tags. The site shows the answer, and the retriever that 013 builds on is settled.

## Context

- `docs/roadmap.md`: row 012
- `docs/technical-plan.md`: §3, §6 (Retrieval, Evaluation), §8
- `docs/decisions.md`: D-007 and D-095 (disclosed exceptions), D-008 (what happens if the two-tower loses), D-014 (own books are removed before the top 200), D-049 (`IndexFlatIP`), D-081 to D-084 (who is scored), D-101 (031 comes next), D-109 and D-110 (the trained models)
- `docs/specs/007-evaluation-harness.md`: `score_model`, the slices and the intervals, reused as they are
- `docs/specs/011-two-tower-training.md`: the four saved models. Nothing is trained here.

## Scope

### Search: `src/grbookrec/models/search.py`

- Builds an exact FAISS index (`IndexFlatIP`) from the book vectors of a model.
- Finds the best 200 catalog books for one reader or many, without the books in their profile. It asks FAISS for 200 plus the size of the largest profile in the batch, drops each reader's own books, and then cuts to 200. The result is exact, and D-014 holds.
- Evaluation uses this function now, and the app can use the same one later (019).
- **The index isn't saved.** Loading a model takes about 3 seconds, and building its index about half a second more. 018 decides what goes in the bundle.

### Scoring: `pipelines/retrieval.py`

`uv run python pipelines/retrieval.py` scores the two saved versions of the two-tower, first without and then with tags and genres. Each covers both profiles in `validation` and `B`, through `score_model`. For each version it writes:

| Version | Scores of each reader, never published | Exported |
|---|---|---|
| With tags and genres | `data/interim/results/two-tower/` | `site/src/data/results/two-tower.json` |
| Without | `data/interim/results/two-tower-without-tags/` | `site/src/data/results/two-tower-without-tags.json` |

- **Paired differences:** each version minus popularity, ALS and content. The version with tags is also compared with the one without. The results schema gets an optional list for this, because it holds only one comparison today. The three earlier results files stay as they are, and remain valid.
- It refuses if a model is missing, or was made from other split tables or embeddings than the current ones.
- Nothing is trained, so nothing goes to MLflow.

`uv run python pipelines/retrieval.py --measure` checks the search itself, on the tenth of the `validation` readers that 010 and 011 used. It writes `site/src/data/search.json`: the number of books and readers, the share of readers whose 200 books are the same as with brute force, and the median time for one visitor on the laptop.

### What happens with the result, fixed now

- **Which retriever goes on:** the one with the best Recall@200 for `all` in `validation`. It is the rule of D-087 and D-109. Window B is reported, and doesn't decide.
- **If the two-tower loses:** it has lost if ALS or content is ahead by that measure and the paired interval excludes zero. Then I stop and report, and you decide on the improvement round of D-008.
- **With or without tags:** the version with tags is the main one, as designed. The other is reported next to it, and isn't a candidate.
- 031 still comes before 013, and may replace the winner by its own rules.

### Site and documents

- **`/docs/retrieval/`:** a new section, "The fourth score", after the real training: the results next to the three baselines, the paired differences, the rare books, the short histories and simulated visitors, coverage, and the results without tags. It also says where the model is weak. The two-tower joins the existing tables.
- "Searching the map" says what we did and measured, instead of what we expect. The sentences that call this comparison future work are updated.
- **Disclosure** of tags, genres, titles and descriptions stands next to the new tables.
- The page stays `In progress`, because 031 adds to it.
- `docs/technical-plan.md` (§6 and §8) and the README's list of pipelines are updated. New decisions are added after the user confirms.

## Out of scope

- Any training, GPU job or change of settings, including the improvement round of D-008
- The multi-interest tower (031)
- Window C (017), and the candidates and labels for the ranker (013)
- The genre filter (016), the bundle (018), and the latency of a whole request (019)
- Approximate search
- Moving ALS and content to FAISS. Their lists are exact already, and their published results stay as they are.

## Acceptance criteria

Default tests use the synthetic book graph, with made-up text vectors and small models trained on the processor.

**Search**

- **AC1:** Given random vectors and profiles of different sizes, then each reader gets the same 200 books as with brute force. Books whose scores differ by less than 1e-6 may swap places.
- **AC2:** Given readers whose own books are their nearest ones, one of them with more than 200, then no list holds an own book, and each still has 200 when the catalog allows it.
- **AC3:** Given a small hand-made example, then the order of the list matches the one worked out by hand.
- **AC4:** Given one reader alone and the same reader in a batch, then the list is the same, with the tolerance of AC1.
- **AC5:** Given a catalog with fewer than 200 books outside the profile, then the list holds all of them, once each, and nothing else.

**Scoring**

- **AC6:** Given finished models and baselines, then both files are written, with every slice, popularity group and metric of 007 for `validation` and `B`.
- **AC7:** Each file holds the differences from popularity, ALS and content, and the one with tags also from the one without. They match differences worked out from the readers' scores.
- **AC8:** Every list passes the checks of 007. A reader with no catalog book in their profile gets no list and scores 0.
- **AC9:** Given any change to reads on or after the cutoff that leaves the scored readers the same, then the lists don't change.
- **AC10:** Given a missing model, one made from other split tables or embeddings, or missing baseline scores, then the step names the problem, exits with code 1, and leaves earlier results unchanged.
- **AC11:** Given `C`, then the step refuses, and `docs/window-c-log.jsonl` is not created.
- **AC12:** Given two runs on the same models, then the exported numbers are the same, apart from the time in `search.json`.

**Records**

- **AC13:** The three committed files pass their schemas, hold no IDs and don't mention window C. The two results files agree with `evaluation.json` on the number of readers. The files of the three baselines are unchanged.
- **AC14:** Default tests make no network calls. Existing tests pass unchanged.

**Real data**

- **AC15** (`live`): For the tenth of the `validation` readers, both models give the last Recall@200 that 011 logged, within 0.001, for `all` and `demo`.
- **AC16** (`live`): For 1,000 of those readers, the 200 books are the same as with brute force, with the tolerance of AC1.
- **AC17** `[manual]`: Run both commands on the real files. The hand-off gives the time, and peak memory, which stays under 24 GB.

**Site**

- **AC18** (`site`): Given a finished build, then `/docs/retrieval/` shows the figures of all three files, with intervals and paired differences, and discloses tags, genres, titles and descriptions next to them.
- **AC19** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/012-retrieval-evaluation`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | Only derived tables and saved models are read. |
| 6 | The three committed outputs are `two-tower.json` and `two-tower-without-tags.json` in `site/src/data/results/`, and `site/src/data/search.json`. |
| 7 | Tests use generated or hand-made rows. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC14). The saved models are `live`. |
| 10 | No ignore comments are planned. |
| 11 | Approving this spec approves one dependency: **`faiss-cpu`**, named in the plan. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `evaluation.py` and `results.py` (007) change only to allow several comparisons, and `ResultsTable.astro` only to name the new models. |
| 14 | The results record the code version, and the seeds and checksums of the models. Nothing is random but the bootstrap, which has a fixed seed. |
| 15 | Vectors, lists and scores of readers stay in `data/`. The exports hold aggregates only (AC13). |
| 16 | No GPU job. |
| 17 | Profiles use only reads before the cutoff (AC9). Tags, genres, titles and descriptions are the disclosed exceptions. |
| 18 | The retriever is chosen on `validation`. Window C stays locked (AC11). |
| 19 | Readers and books are described by the code in `grbookrec.features` that training used. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2026-12-30 while drafting, on the laptop. FAISS 1.16.1 was borrowed for these trials and isn't in the project yet. Window B was used only to load profiles, never to score.

**Early signs.** Recall@200 for a tenth of the `validation` readers, for the version with tags. The last column is the paired difference from ALS, with an approximate 95% interval.

| Readers or books | Readers | Popularity | ALS | Content | Two-tower | Minus ALS |
|---|---|---|---|---|---|---|
| Everyone | 20,694 | 0.182 | 0.276 | 0.032 | **0.389** | +0.114 ± 0.004 |
| 3–7 earlier reads | 438 | 0.274 | 0.390 | 0.061 | **0.447** | +0.057 ± 0.029 |
| Simulated visitors | 20,163 | 0.168 | 0.166 | 0.025 | **0.268** | +0.102 ± 0.004 |
| Books with 50–199 ratings | 9,152 | 0.000 | 0.007 | 0.034 | **0.137** | +0.130 ± 0.006 |
| Books with 10,000 or more | 10,343 | 0.569 | 0.524 | 0.016 | **0.624** | +0.100 ± 0.009 |

- **The two-tower will probably win everywhere,** also for simulated visitors, where ALS couldn't beat popularity. So I don't expect the improvement round of D-008.
- **Tags matter little:** without them, 0.387 for everyone and 0.268 for simulated visitors.
- **Window B may look less good.** The settings were chosen on `validation`, which comes right after the training period and lasts two months. B lasts a year.
- **The intervals don't cover the luck of training.** There is one seed per model.

**Search**

- With brute force as the reference, 5,000 readers got the same 200 books in both profiles. About 1% had two books in swapped places. In a larger trial, the scores of swapped books differed by less than 0.000001.
- FAISS can also skip each reader's own books itself. That was exact too, but took two to three times as long for many readers.
- One visitor took a median of 3.5 ms with that second way. The way chosen here wasn't timed for a single visitor. `--measure` will do it.
- FAISS and PyTorch run in one process on Windows without a conflict.

**Time and memory:** loading all 343,054 profiles of `B` takes 19 seconds, with a peak of 9.2 GB. I estimate about 30 minutes for the whole scoring run, from the search times above and the 11 minutes that content took.

Not checked:

- Peak memory while scoring all of `B`. The baselines stayed at or below 10 GB.
- Whether the type checker accepts FAISS, which has no complete type information. If it doesn't, I'll wrap the calls rather than ignore the errors.

## Open questions

None that block the work. Approving this spec accepts these choices:

1. **The rule for choosing the retriever, and what counts as losing,** as fixed above.
2. **The version with tags is the main one,** even if the other does equally well. Dropping tags would make the model simpler and remove one of the exceptions to the no-future-data rule, at a small loss in the trial. 016 can use genres for its filter either way.
3. **The index isn't saved.**
4. **The baselines keep their own search code.**
5. **The speed of the search is shown on the site,** as measured on the laptop. It is the one exported number that changes from run to run.
