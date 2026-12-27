# 009: Text embeddings

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, every book in the catalog has a vector made from its title and description, ready for the two-tower. The site shows how far those vectors get alone, as the third and last baseline: books that sound like the ones you named.

## Context

- `docs/roadmap.md`: row 009
- `docs/technical-plan.md`: §2 (Stages), §6 (Retrieval), §8 (a CPU-only PyTorch build)
- `docs/decisions.md`: D-002 (embeddings are never published), D-003 (laptop first), D-007 (the one exception to the no-future-data rule), D-008 (done means correct, not winning), D-045, D-046 (frozen model, encoded once), D-081 to D-084 (who is scored)
- `docs/specs/007-evaluation-harness.md` and `docs/specs/008-als-baseline.md`: `score_model`, the paired comparison and the list-making code this reuses

**This draft changes the plan in one way: no GPU run.** The roadmap expects one, but the laptop encodes the catalog in about half an hour (see Assumptions). D-003 says to use the laptop for whatever it can handle.

## Scope

### Encoding: `pipelines/embed.py`

`uv run python pipelines/embed.py` encodes the books and saves the vectors.

- **Model:** `all-MiniLM-L6-v2`, frozen, 384 numbers per book, at a pinned revision. It is downloaded once from Hugging Face (about 90 MB). Encoding runs on the laptop, so no text leaves it. Hugging Face's usage telemetry is switched off.
- **Books:** the 147,422 works that are in the catalog of any window. The catalog before window C is built only from earlier reads (006), so this doesn't open window C.
- **Text:** `title. description`. A book without a description gets its title alone. Every catalog book has a title. The model reads the first 256 tokens and ignores the rest.
- **Vectors** have length 1.
- **Cache:** `data/interim/embeddings/` holds the vectors, their work IDs, a checksum of each text, and a manifest with the model, revision, text rule, code version and checksum of the clean manifest. A rerun encodes only new or changed texts. Another model, revision or text rule starts over.
- **Interruptions:** finished parts are saved along the way, so a stopped run continues where it was.
- **What is cut:** `uv run python pipelines/embed.py --measure` encodes nothing. It counts the tokens of every text and writes `site/src/data/embeddings.json`: how long the texts are, how many books are cut and how much they lose. Totals and shares only. Added on 2026-12-27 with the user's approval, after they read the site.

### Content kNN: `src/grbookrec/models/content.py` and `pipelines/content.py`

- **Centering:** the average vector of the window's catalog is subtracted from every book, and the length is set back to 1. Descriptions all sound somewhat alike, and this removes what they share.
- **A reader** is the plain average of the catalog books in their profile. Ratings are not used as weights.
- **Lists:** the 200 catalog books with the highest cosine similarity, without those in the profile. Ties go to the lower work ID. A reader with no catalog book in their profile gets no list and scores 0, as in 008.

`uv run python pipelines/content.py` scores both profiles in `validation` and `B` with `score_model`, compared with popularity. It writes:

- `data/interim/results/content/`: the scores of each reader
- `site/src/data/results/content.json`

It refuses if the embeddings are missing, don't cover the catalog, or were made from other clean tables. Nothing is trained, so nothing goes to MLflow, as for popularity.

### Site and documents

- **`/docs/retrieval/`** gets a section on content similarity: what an embedding is, why the model is frozen, what happens to a book without a description, the results next to popularity and ALS, what happens with rare books, and where it fails. It also explains why MiniLM was chosen over other models, and how much text the 256-token limit leaves out. Content joins the existing tables. The page stays `In progress`.
- **The limits are disclosed there:** the descriptions are a late-2017 snapshot, and long ones are cut.
- `docs/technical-plan.md` §2, §3 and §8, row 009 of `docs/roadmap.md` and the README's list of pipelines are updated.
- New decisions are added after the user confirms.

## Out of scope

- Any GPU run or Modal code. 011 brings both, with the CUDA build of PyTorch.
- Vectors for books outside the catalog. If 010 needs them, the cache can be extended: all 619,817 works in any 5-core or catalog would take over 2 hours.
- Tags, genres and authors as content, fine-tuning, and a mix of content with ALS
- The FAISS index (012). The catalog is small enough for NumPy here.
- Window C. 017 opens it.

## Acceptance criteria

Default tests use the synthetic book graph and a fake encoder. They never load the real model.

**Encoding**

- **AC1:** Given a finished run, when it is run again, then the encoder receives no texts and the vectors don't change.
- **AC2:** Given one changed description and one new book, then only those two are encoded.
- **AC3:** Given a run that fails partway, then the next run encodes only what is left, and the result equals that of an uninterrupted run.
- **AC4:** Given another model, revision or text rule, then everything is encoded again.
- **AC5:** Given a book without a description, then its text is its title alone, and it gets a vector.
- **AC6:** Every work in the catalog of any window has exactly one vector of length 1, with no missing values.

**Content kNN**

- **AC7:** Given planted groups of books with similar vectors, then at least 80% of the top 10 of each reader, on average, are from their own group.
- **AC8:** Given a small hand-made example, then the reader's vector and the order of the list match the ones worked out by hand, including centering.
- **AC9:** Every list passes the checks of 007. Equal scores are ordered by work ID. A reader with no catalog book in their profile gets no list and scores 0.
- **AC10:** Given any change to reads on or after the cutoff that leaves the scored readers the same, then the lists don't change.
- **AC11:** Given `C` as a window, then `content.py` refuses, and `docs/window-c-log.jsonl` is not created.
- **AC12:** Given missing, incomplete or outdated embeddings, then `content.py` says so and exits with code 1. A failed run leaves earlier results unchanged.

**Records**

- **AC13:** Given two runs of `content.py` on the same embeddings, then the exported numbers are the same.
- **AC14:** The committed `content.json` passes the schema, holds no IDs or text, has no entry for window C, and agrees with `evaluation.json` on the number of readers. The earlier results files are unchanged.
- **AC15:** Default tests make no network calls.
- **AC20:** Given texts of known lengths, then `--measure` reports the figures worked out by hand. The committed `embeddings.json` describes the same encoding as `content.json`, and the page shows its figures (`site`).

**Real data**

- **AC16** (`live`): Encoding 20 catalog books again with the real model gives the saved vectors, within 1e-5.
- **AC17** `[manual]`: Run both commands on the real files, then `embed.py` a second time. The second run encodes nothing. The hand-off gives the commands, time, peak memory (under 24 GB) and disk space.

**Site**

- **AC18** (`site`): Given a finished build, then `/docs/retrieval/` shows the figures of `content.json` with intervals, and the paired differences. The existing site tests pass unchanged.
- **AC19** `[manual]`: Read the new section in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/009-text-embeddings`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. The model is public and needs no account. |
| 5 | Only derived tables are read. |
| 6 | The two committed outputs are `site/src/data/results/content.json` and `site/src/data/embeddings.json`. |
| 7 | Tests use generated or hand-made rows and text. |
| 8 | No existing test changes. |
| 9 | Default tests are offline and use a fake encoder (AC15). The real model is `live`. |
| 10 | No ignore comments are planned. |
| 11 | Approving this spec approves two entries: **`sentence-transformers`**, and **`torch`**, which it needs anyway and which is declared to choose the CPU-only build. Both are named in the plan. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | `ResultsTable.astro` belongs to 007 and changes only to name the new model. |
| 14 | The model revision, data checksum and code version are recorded. Nothing is random. |
| 15 | Vectors, texts and per-reader scores stay in `data/`. The exports hold aggregates only (AC14, AC20). |
| 16 | No GPU job. |
| 17 | Profiles use only reads before the cutoff (AC10). The descriptions themselves are a late-2017 snapshot: see open question 2. |
| 18 | The design was chosen on `validation` only, and window C stays locked (AC11). |
| 19 | Not applicable yet: `grbookrec.features` starts in 014. |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2026-12-27 while drafting. `B` was used only to count catalog books and describe their texts, never to score.

**The texts** (catalog before window C, unless noted):

- 3.5% of the books have no description, mostly less-read ones.
- Half the descriptions are under 136 words. In a sample of 5,000 books, 24% of the texts were longer than 256 tokens, so their ends are ignored.
- In the catalog before window B, 185 descriptions are shared by 540 books. With the title in the text, those with different titles still get different vectors.

**Speed on the laptop**, from a sample of 1,000 books:

| Model | Books per second | 147,422 catalog books | All 619,817 works |
|---|---|---|---|
| **`all-MiniLM-L6-v2`, 256 tokens** | 77 | **32 minutes** | 2 h 15 min |
| `bge-small-en-v1.5`, 256 tokens | 34 | 71 minutes | 5 h |
| `bge-small-en-v1.5`, 512 tokens | 26 | 95 minutes | 6 h 40 min |

Long runs may be slower, because laptops slow down when they get hot. On Modal, a T4 costs about $0.54 to $0.59 an hour, depending on the source, so the run would cost well under $1. The saving is not the money but the extra code and sending the texts elsewhere.

**Quality**, on 2,500 random catalog books and the 19,943 `validation` readers who had read at least one of them and went on to read another:

| Method | Recall@5 | Recall@50 |
|---|---|---|
| Random order | 0.000 | 0.034 |
| Popularity, all time | 0.103 | 0.234 |
| MiniLM, title and description, plain average | 0.018 | 0.095 |
| **MiniLM, title and description, centered** | 0.018 | **0.108** |
| MiniLM, description only, centered | 0.018 | 0.109 |
| MiniLM, title and description, weighted by rating | 0.017 | 0.094 |
| MiniLM, title and description, nearest single book | 0.017 | 0.091 |
| `bge-small`, 256 tokens, title and description, centered | 0.017 | 0.103 |
| `bge-small`, 256 tokens, title and description, nearest single book | 0.021 | 0.082 |

The 95% intervals are about ±0.002 for Recall@5 and ±0.004 for Recall@50. The numbers can't be compared with those on the site, because the catalog here is 50 times smaller and each reader has only a few books.

- **Content kNN will probably lose clearly to popularity and ALS.** It is about three times better than chance at Recall@50, and less than half as good as popularity. That is a result to report (D-008). Its chance to shine is the rare books, where ALS finds almost nothing.
- **The bigger model isn't better here,** and takes more than twice as long.
- **Centering helps,** and costs one line.
- **Rating weights don't help.**

Not checked:

- Whether the same order holds on the full catalog
- `bge-small` with its full 512 tokens, for quality
- Simulated visitors, who weren't scored separately
- That CI can lock the CPU-only PyTorch build for Linux next to the Windows one. This is the open item for 009 in §8 of the technical plan. The CUDA half of that item moves to 011.
- Peak memory and the time to score everyone. 008 took 14 minutes with vectors of 256 numbers, and these have 384.

## Open questions

None left. The user approved this spec on 2026-12-27 with the recommendation in both of the first two.

1. **Encode on the laptop, without a GPU run?** Recommended. It replaces "Modal GPU" for this step in the technical plan, and the roadmap's check that the cost is approved. The alternative is to do it on Modal now, as a small rehearsal for 011.
2. **Accept descriptions and titles as they were in late 2017?** Recommended, with disclosure on the site. No earlier version exists. Rule 17 allows only shelf tags as an exception, and D-007 says everything else is strict, so this needs your decision. The leak looks small: of the descriptions in the catalog before window B, 0.08% mention 2016 or 2017, and 0.1% mention a film or TV version. But 10% say "bestseller" and 6% mention an award or prize, and we can't tell when those words were added. The alternative is to drop descriptions, which would remove this baseline and the two-tower's main content signal.

Approving also accepts these choices:

3. **MiniLM, not `bge-small`.**
4. **Title and description together.** Description only did equally well. With the title there is one rule for every book, including those with no description or a very short one.
5. **Centered, unweighted average.** There is no `--tune` step, because nothing else is left to tune.
6. **Catalog books only,** as for ALS (D-091).
7. **Compared with popularity only,** as for ALS. The tables show all three side by side.
