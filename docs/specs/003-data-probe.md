# 003: Data probe

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, the user can check that the raw files are complete and unchanged, and read one report with the figures needed to choose the event-time rule, the borders between windows A, B and C, and the rule for books with no language code.

## Context

- `docs/roadmap.md`: row 003, and the stop after it
- `docs/open-questions.md`: Q4 and Q5, which the user answers from this report, and V1–V6, which it must cover
- `docs/technical-plan.md`: §6 (Data, Time windows), §8 (assumptions to verify in 003)
- `docs/decisions.md`: D-002 (what is never published), D-010 (event time is settled by a probe), D-012 (window C), D-030 (metrics arrive by pull request), D-036 (English only), D-042 (a positive is a read book), D-044 (time split)

**The raw files are already on the laptop, as decompressed JSON in `data/raw/`.** The plan expected `.json.gz`. The JSON files become the raw originals. DuckDB can read them in parallel, which it can't do with one large `.gz`.

**The probe measures. It doesn't decide.** The report recommends no event-time rule, border or language rule.

## Scope

### Raw files

- **`pipelines/download.py`**, run with `uv run python pipelines/download.py`. It covers six files: books, authors, works, series, genres and interactions.
  - **File present:** compare its size and SHA-256 with the values pinned in the code, and report `ok` or `FAILED`. Nothing is downloaded.
  - **File missing:** download the official `.json.gz`, decompress it while downloading into a `.part` file, check it against the pinned values, then rename it to `.json`.
  - It never overwrites, renames or deletes an existing `.json` file, even one that fails its check.
- **Pinned values** are computed once from the files in `data/raw/`, which were checked against the official archives while drafting (see Assumptions).
- `goodreads_interactions.csv`, `book_id_map.csv` and `user_id_map.csv` are not used. The CSV has no dates.

### Probe

- **`pipelines/probe.py`**, run with `uv run python pipelines/probe.py`. It reads `data/raw/` with DuckDB and writes one file, `site/src/data/data-probe.json`.
- To avoid scanning 78 GB for each question, it first copies the interaction fields it needs into a temporary Parquet file in `data/interim/probe/`. Feature 004 builds the real tables. This file can be deleted at any time.
- DuckDB gets a memory limit and a temporary folder under `data/interim/probe/`.
- **Dependency:** `duckdb`, which the approved plan names.

### What the report holds

"Reads" are interactions with `is_read` true. Dates count by the calendar day written in the text, without converting time zones.

| Question | Figures |
|---|---|
| Files | Size, row count and SHA-256 of each raw file |
| Schemas | Field names, types and share of empty values, per file |
| **V1** Dates | For each of the four dates, among reads: share missing, share that can't be parsed, share before 2007 and share after the last `date_updated`. Share of reads in each wrong order: started after read, added after updated, read after updated. Share read before being added, which is normal for books entered later. |
| **V1** Uncertainty | For reads with no `read_at`: how often `date_added` and `date_updated` fall on the same day, in the same year, or in different years |
| **V2** Bulk imports | Share of reads and of users with days on which one user added at least 20, 50 or 100 read books, and how many of those reads have a `read_at` |
| **V3** Volume | Reads per year and per month under each candidate rule, with one group before 2007 and one after 2017 |
| **V3** Windows | For each candidate rule and each year from 2013 to 2017: reads, users, and users with at least 5 earlier reads and at least 1 read in that year |
| **V4** Missing fields | Share with no `language_code`, `work_id`, description or series, counted by book and weighted by reads |
| **V4** Language | The 20 most common codes, with the rest grouped. Books, works and reads kept under each language option below. |
| **V5** Series | Share of books in a series, in more than one series, and with a position such as "#2" in the title |
| **V6** Disk | Raw size, temporary Parquet size, the current size of the Open Library dump, and free space |

**Candidate event-time rules:**

| Rule | Event time |
|---|---|
| Added | `date_added` |
| Updated | `date_updated` |
| Read only | `read_at`. Reads without one are dropped. |
| Read, else added | `read_at` if present, otherwise `date_added` |
| Later of the two | The later of `read_at` and `date_added`, or `date_added` if `read_at` is missing |

"Later of the two" is there because a read becomes visible to a recommender only once it is entered. A book read in 2005 and added in 2012 wasn't known in 2005.

**Language options:** (1) keep only works with an English edition; (2) also keep works where no edition has a code; (3) keep every work. English means `eng` or a code starting with `en-`. The first two already use the codes of a work's other editions.

### Site and documents

- **`/docs/data/`** becomes `In progress`. It renders the report's tables from the JSON file and explains, in the site's voice, what we found, what surprised us and what is still to be decided. `data.md` becomes `data.mdx` so it can read the file. Tables only, with no charts and no new site dependency.
- **`docs/open-questions.md`:** V1–V6 are removed once the report answers them. Q4 and Q5 stay until the user decides.
- **`docs/technical-plan.md`:** §6 names the raw files as JSON, and §8 records what was verified.
- **`AGENTS.md`:** the free disk space figure is corrected.

## Out of scope

- Choosing the event-time rule, the window borders or the language rule. The user does this after reading the report, and it is recorded in `docs/decisions.md` before 004.
- Converting the raw files to Parquet for later features (004)
- Moving raw files to the cloud. The user does this, and not before 004 has converted and checked them.
- Merging editions, cleaning tags, the 5-core filter (005, 006)
- Detecting language from the text
- The synthetic book graph shared by later tests (004). This feature uses a few made-up rows of its own.
- Review files

## Acceptance criteria

Tests live in `tests/acceptance/003-data-probe/`. All run offline on made-up files unless marked. Downloads are tested against a small server on the local machine.

**Raw files**

- **AC1:** Given a missing file, when `download` runs, then the decompressed `.json` file is in the raw folder, its checksum matches, and no `.part` file remains.
- **AC2:** Given all files present and correct, when `download` runs again, then it contacts no server, every file keeps its content and modification time, and the exit code is 0.
- **AC3:** Given a present file with the wrong content, when `download` runs, then it names the file, leaves it unchanged and exits with code 1.
- **AC4:** Given a download that is cut off or arrives with the wrong content, when `download` runs, then no `.json` file appears and the exit code is 1. A later run with a working server succeeds.
- **AC5** (`live`): Given the real files in `data/raw/`, when `download` runs, then all six report `ok`.

**Report**

- **AC6:** Given made-up files with known gaps, wrong orders, a bulk import, several languages and series titles, when `probe` runs, then the figures for V1 to V5 match values worked out by hand.
- **AC7:** Given one made-up read whose four dates fall in different years, when `probe` runs, then each of the five rules counts it in the expected year, and "Read only" drops a read with no `read_at`.
- **AC8:** Given a date of 31 December, 23:30, with a UTC offset, when `probe` runs, then it counts in December of that year.
- **AC9:** Given made-up files where every user ID, book ID, review ID, title, description and author name contains a marker word, when `probe` runs, then the marker appears nowhere in the report.
- **AC10:** Given the committed `data-probe.json`, then it has a section for every row of the report table, and its only text values are field names, types, file names, checksums, rule names, dates and language codes.
- **AC11:** Given the same files, when `probe` runs twice, then the figures are identical, apart from free disk space and the size of the Open Library dump.
- **AC12:** Given a run of `probe`, then no file in the raw folder is changed or added.
- **AC13** (`live`): Given the real files, when `probe` runs, then it finishes and the interactions row count is reported. The time taken is given at hand-off.

**Site**

- **AC14** (`site`): Given a finished build, then `/docs/data/` shows `In progress` and contains figures read from `data-probe.json`. The existing site tests still pass.
- **AC15** `[manual]`: Read `/docs/data/` in the local preview. The figures are enough to answer Q4 and Q5, the page recommends no answer, and the voice matches the other pages.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/003-data-probe`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets. The dataset host and Open Library need no login. |
| 5 | `download` only adds missing files (AC2, AC3), and `probe` only reads (AC12). `docs/reference/` is untouched. |
| 6 | The only committed output is `site/src/data/data-probe.json`, listed here. |
| 7 | Tests use made-up rows. |
| 8 | No existing test is weakened. |
| 9 | Default tests use a server on the local machine. Real files and hosts are `live`. |
| 10 | No ignore comments. |
| 11 | Only `duckdb`, added with `uv add`, with `uv.lock` committed. |
| 12 | No decision entry changes. New ones wait for the user's choices. |
| 13 | See Out of scope. |
| 14 | No randomness. The report records checksums of the raw files. |
| 15 | The report holds schemas and aggregates only (AC9, AC10). Raw and temporary files stay in `data/`, which git ignores. |
| 16 | No GPU job. |
| 17, 19, 20 | Not applicable: no features, windows or artifacts yet. |
| 18 | The report counts reads and users in 2017, because the borders can't be chosen without them. It measures no model on them. |

## Assumptions to verify

Checked on 2026-12-23 while drafting, reading the files without changing them:

- All six JSON files match the official archives. Their CRC-32 and size equal the values stored at the end of each `.gz` on the dataset host.
- There are 2,360,655 books and about 1.52 million works.
- 44.9% of books have no `language_code`. Of those, 28.6% share a work with an edition that has one.
- 17.5% of books have no description, 68.7% have no series, and 0.02% have no `work_id`.
- The series file has no position for each book. A position appears in the title of 56% of the books in a series, so V5's likely answer is "only partly".
- DuckDB 2.0.1 reads the books file in about 10 seconds. In the first 3 million interactions, every date that is present can be parsed. About 55% of reads there have no `read_at`, but the file is grouped by user, so that isn't a random sample.
- Those 3 million rows take 58 MB as Parquet with the probe's fields, which suggests roughly 4 to 5 GB for all 229 million.
- 106 GB of disk is free, not the 150 GB in the plan. The Open Library dump is 12.7 GB.

To check during implementation:

- The grouping by user and day stays within the memory limit for all 229 million rows.
- The share of missing dates over the whole file.

## Open questions

None that block the work. Approving this spec accepts three choices that shape the report:

- The five candidate event-time rules
- The bulk-import thresholds of 20, 50 and 100 books in a day
- The three language options
