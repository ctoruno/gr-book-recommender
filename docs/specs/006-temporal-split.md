# 006: Temporal split

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, every later step asks one module for "what was known before this window" and "what happened in it", and gets an answer that can't contain the future. Window C stays locked until a reporting run opens it.

## Context

- `docs/roadmap.md`: row 006
- `docs/technical-plan.md`: §6 (Time windows, Retrieval, Evaluation), §7 (future data leaks, window C)
- `docs/decisions.md`: D-011 (aggregates as of each cutoff), D-012 (window C), D-043 (5-core), D-044 and D-065 (windows), D-064 (event time), D-067 (bulk imports)
- `docs/specs/005-clean.md`: the tables this feature reads, and its warning about `bulk_import`

## Scope

### Windows and cutoffs

`src/grbookrec/data/windows.py` is the only place that defines them. A window's cutoff is its first day. "Before" means an event date strictly earlier than the cutoff.

| Window | Period | Used for |
|---|---|---|
| `validation` | 2015-11-01 to 2015-12-31 | Early stopping and settings of the retrieval models. These are the last two months of window A. |
| `B` | 2016-01-01 to 2016-12-31 | Training and choosing rankers |
| `C` | 2017-01-01 to 2017-10-31 | Reporting only |

Window A has no cutoff of its own, because nothing comes before it. **Training on window A means using the history of `B`**, and training while tuning means using the history of `validation`. The third cutoff exists because of rule 17: a filter computed at the end of 2015 would already know what happened in November and December.

### `pipelines/split.py`

Run with `uv run python pipelines/split.py`. It reads `data/interim/clean/` with DuckDB and writes to `data/interim/split/`, one folder per window, using only reads before that window's cutoff:

| Output | Rows | Columns |
|---|---|---|
| `<window>/works.parquet` | One per work with at least one earlier read | `work_id`, `reads`, `ratings`, `average_rating`, `rating_variance`, `in_core`, `in_catalog` |
| `<window>/users.parquet` | One per user with at least one earlier read | `user_id`, `reads`, `in_core` |
| `manifest.json` | See below | |

- **Aggregates** count all earlier reads, not only those in the core. A rating of 0 means "not rated", so it counts in `reads` but not in `ratings`, the average or the variance. The variance is the population variance. A work with no ratings has an empty average and variance.
- **`in_core`**: the user or work is in the 5-core (D-043). Users with fewer than 5 reads and works with fewer than 5 reads are removed, and this repeats until nothing changes.
- **`in_catalog`**: the work has at least 50 ratings, the served catalog of `docs/technical-plan.md` §6.

As in 004 and 005, the tables are built in a temporary folder that replaces the old one only when everything has succeeded.

### Loading

`grbookrec.data.windows` gives later features two views of the reads. Both have `user_id`, `work_id`, `rating` and `event_date`, and neither has `bulk_import`.

- **`history(window)`**: every read before the cutoff, bulk imports included. An option keeps only reads whose user and work are both in that cutoff's core, for training.
- **`targets(window)`**: the reads in the window that a model should predict, without bulk imports (D-067). The same rule applies to `validation`, so that it measures the same thing as `B`.

They filter the clean reads instead of copying them. They refuse to run if the split tables were made from different clean tables.

**Targets are not filtered any further.** Readers with a short history or none, and books outside the catalog, stay in. 007 decides who and what is scored.

### Window C

- `targets("C")` raises an error unless it is called inside `reporting_run("<purpose>")`.
- Opening a reporting run adds one line to `docs/window-c-log.jsonl`: date, purpose, git commit, and whether there were uncommitted changes. The file is committed, and the first use creates it. That is planned for 017.
- `history("C")` is open. It holds only reads before 2017.
- `split` never reads window C, so the report has no figures for it.

### Manifest

The checksum of the clean manifest, the git commit and whether there were uncommitted changes, the DuckDB version, the settings (window dates, 5, 50, memory limit), and for each table its rows, bytes, and column names and types. There is no seed, because nothing is random.

### Site and documents

- **`site/src/data/split.json`**, written by `split`:
  - For each cutoff: reads, users and works before it, the same three in the core, the number of rounds the filter took, and the catalog size
  - For `validation` and `B`: reads, targets and their readers, readers with at least 5 earlier reads, and the share of targets in the catalog, below 50 ratings, and never read before
- **`/docs/data/`** gets a section on what was known at each cutoff: why there are three, what the 5-core removes, how the catalog grows, and how many of the books to predict are out of reach. It also discloses the two leaks listed under Safety checks. The page becomes `Done`.
- **`README.md`**: `split` joins the list of pipelines.
- **`docs/technical-plan.md`**: the `validation` window in §6, and the measured figures in §8.

## Out of scope

- Who is evaluated, how targets outside the catalog are scored, metrics and slices (007)
- Popularity as a model (007)
- Order within a history, truncation and sampling of targets (010)
- Features built from the aggregates (014)
- Integer IDs for matrices or embeddings (008, 010)
- Any change to the clean tables or to `pipelines/clean.py`

## Acceptance criteria

Tests live in `tests/acceptance/006-temporal-split/`. All run offline on made-up graphs unless marked.

**No future data**

- **AC1:** Given a graph run from raw files through `split`, when interactions dated on or after a cutoff are added, removed, re-rated or moved to another later date, then `works`, `users` and `history` for that cutoff are identical. This holds for each of the three cutoffs.
- **AC2:** Given a read on the last day before a cutoff and one on the cutoff itself, then only the first is in the history and the aggregates, and only the second is in the targets. The same holds for the last day of each window and the day after.
- **AC3:** No split table and no loaded view has a `bulk_import` column.

**Aggregates and filters**

- **AC4:** Given a work with ratings 5, 4 and 0, then `reads` is 3, `ratings` is 2, and the average and variance match values computed by hand. A work with only unrated reads has an empty average and variance.
- **AC5:** Given a graph where removing one user pushes a work below 5, which pushes another user below 5, then all three are out of the core. In the result, every core user has at least 5 reads of core works, and every core work has at least 5 reads by core users.
- **AC6:** Given works with 49 and 50 ratings before a cutoff, and one with 50 reads of which one is unrated, then only the second is in the catalog.

**Loading**

- **AC7:** Given bulk imports before and inside a window, then the first are in `history` and the second are not in `targets`.
- **AC8:** Given a reader with no history and a target outside the catalog, then both stay in `targets`.
- **AC9:** Given the core option, then `history` holds exactly the reads whose user and work are both in that cutoff's core.
- **AC10:** Given clean tables rebuilt after `split`, then loading raises an error that says to run `split` again.

**Window C**

- **AC11:** Given no reporting run, then `targets("C")` raises an error that names `reporting_run`, and nothing is logged. After a reporting run ends, it raises again.
- **AC12:** Given a reporting run, then `targets("C")` returns the reads of window C, and the log has one new line with the four items above. Earlier lines are unchanged. An empty purpose is refused.

**Records**

- **AC13:** Given a missing or incomplete clean folder, then `split` names the problem, exits with code 1, and leaves earlier split tables unchanged. A run never changes the clean folder.
- **AC14:** Given two runs on the same input, then both give the same rows.
- **AC15:** Given a finished run, then the manifest holds every item listed above, and its rows and columns match the tables.
- **AC16:** Given the committed `split.json`, then its parts add up, it holds only window names and numbers, and it has no figures for reads in window C.

**Real data**

- **AC17** (`live`): Given the tables made from the real files, then their counts match `split.json`; the core at each cutoff satisfies AC5; and no user–work pair is in both the history and the targets of `validation` or `B`. The test reads the finished tables and doesn't split again.
- **AC18** `[manual]`: Run `split` on the real files. Peak memory stays under 24 GB. The hand-off gives the command, the peak, the time and the disk space.

**Site**

- **AC19** (`site`): Given a finished build, then `/docs/data/` is marked `Done` and shows the figures from `split.json`. The existing site tests still pass, with the three edits described below.
- **AC20** `[manual]`: Read the new section in the local preview. The voice matches the rest of the page.

**Three existing tests have to change.** The site tests in `003-data-probe/test_report.py`, `004-ingest/test_report.py` and `005-clean/test_report.py` each expect the data page to be `In progress`, because it stayed that way until this feature. The expected status becomes `Done`, and nothing else in them changes. Approving this spec approves those three edits (rule 8).

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/006-temporal-split`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | `split` reads only the clean tables. `data/raw/` and `docs/reference/` are untouched. |
| 6 | The committed outputs are `site/src/data/split.json` and, from its first use, `docs/window-c-log.jsonl`. |
| 7 | Tests use generated rows. |
| 8 | The expected page status changes in three site tests, as described above. No other test changes. |
| 9 | Default tests are offline. The real tables are `live`. |
| 10 | No ignore comments. |
| 11 | No new dependency. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | See Out of scope. |
| 14 | The manifest records data and code versions. No result depends on row order. |
| 15 | Tables stay in `data/`, which git ignores. `split.json` holds aggregates only (AC16). |
| 16 | No GPU job. |
| 17 | This is the feature that enforces it (AC1–AC3). Two small leaks remain, described below. |
| 18 | Window C is locked (AC11), and its uses are logged (AC12). No choice in this spec used its figures. |
| 19, 20 | Not applicable: no features or published artifacts yet. |

**Leaks that remain, and are disclosed on the site:**

- **Late edits.** The dataset holds only the last version of each record. About 5% of the reads before 2016 were last changed in 2016 or later, and 3% of those before 2017 in 2017 or later. Some of those changes may be to the rating. The old values don't exist, so this can't be repaired.
- **Which books are targets.** Whether a day counts as a bulk import can depend on books finished after the window. This wrongly leaves out reads equal to about 1% of the targets in `validation` and 0.4% in `B`. It affects only which books are predicted, never what a model knows.

**A limit of the lock:** it protects the loader, not the files. Code that opens `data/interim/clean/reads/` directly gets everything. From this feature on, only `split` and `grbookrec.data.windows` may read that folder.

## Assumptions to verify

Measured on 2026-12-25 while drafting, reading the clean tables without changing them:

| | Before `validation` | Before `B` | Before `C` |
|---|---|---|---|
| Reads | 77,385,361 | 79,782,544 | 95,157,240 |
| Users | 658,311 | 672,709 | 775,727 |
| Works | 995,718 | 1,020,220 | 1,166,575 |
| Core reads | 76,316,152 | 78,690,722 | 93,927,265 |
| Core users | 596,229 | 609,473 | 702,210 |
| Core works | 515,832 | 530,542 | 619,817 |
| Works with at least 50 ratings | 122,356 | 125,851 | 147,422 |
| Works with at least 50 reads | 127,786 | 131,579 | 155,754 |

- The 5-core removes about half of the works but only 1.4% of the reads. It settles after 5 rounds, and a sixth confirms it.
- Every catalog work is also in the core, at all three cutoffs.
- Of the targets in `B`, 69.5% are in the catalog, 18.6% are works with fewer than 50 ratings, and 11.9% were never read before 2016. In `validation`, the figures are 77.8%, 18.5% and 3.7%.
- `B` has 11,390,677 targets from 460,910 readers. Of those readers, 353,589 have at least 5 earlier reads, 15,227 have 1 to 4, and 92,094 have none.
- 4,843 reads are dated before 2007, some absurdly early. They stay in the history. 13,251 are dated after October 2017 and are in no window.
- The volume of window C was counted once, as in 003: 9,625,859 targets from 433,068 readers. Nothing here depends on it.
- The shares under "Leaks that remain" come from a 10% sample of users, before any work or language is dropped.
- The filters took under a minute per cutoff on the laptop with a 12 GB memory limit. Peak memory was not measured.

**For 007 to decide:** about 30% of the targets in `B` are outside the catalog, so no model can score above roughly 70% if they count as misses. 007 has to say whether they do. It also has to say what the "short histories (3–7 books)" slice does with readers below the 5-book line.

## Open questions

None that block the work. Approving this spec accepts six choices:

- `validation` is a third cutoff, with its own core, catalog and aggregates
- The catalog needs 50 **ratings**, not 50 reads, which makes it about 4–5% smaller
- Aggregates count all earlier reads, not only those in the core
- The core is for training. Histories and targets keep everybody.
- Bulk imports are left out of the `validation` targets too, which extends D-067
- Uses of window C are logged in a committed file, `docs/window-c-log.jsonl`
