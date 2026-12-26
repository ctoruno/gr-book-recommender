# 004: Ingest

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, every later step can read the dataset from typed Parquet tables in seconds, instead of parsing 88 GB of JSON. The user can also move the raw files off the laptop, knowing the tables were checked against them.

## Context

- `docs/roadmap.md`: row 004
- `docs/technical-plan.md`: §6 (Data), §8 (memory and disk), §9 (synthetic book graph)
- `docs/decisions.md`: D-003 (laptop first), D-040 (Parquet, interactions partitioned by year), D-063 (raw files leave the laptop after this feature), D-064 to D-067 (event time, windows, language, bulk imports)
- `site/src/data/data-probe.json`: row counts and empty shares from 003, which the tables are checked against

**Ingest changes types, never values.** Odd values, such as a publication year of 65535 or a book added in the year 101, are kept as they are. Cleaning is 005.

## Scope

### Conversion

- **`pipelines/ingest.py`**, run with `uv run python pipelines/ingest.py`. It reads `data/raw/` with DuckDB and writes to `data/interim/ingest/`:

| Output | Rows |
|---|---|
| `books.parquet` | One per edition |
| `authors.parquet` | One per author |
| `works.parquet` | One per work |
| `series.parquet` | One per series |
| `genres.parquet` | One per edition |
| `interactions/year_added=YYYY/*.parquet` | One per user and edition |
| `manifest.json` | See below |

- **Raw files are checked first**, against the size and SHA-256 pinned in 003. If one is missing or different, ingest names it and stops.
- **All or nothing.** Tables are built in a temporary folder that replaces `data/interim/ingest/` only when every table is finished and its row count equals the raw file's. A failed run leaves the previous tables as they were.
- **Strict types.** A value that doesn't fit its type stops the run. It is never turned into an empty value.
- DuckDB gets a 12 GB memory limit and a temporary folder on disk, as in 003.

### Types

| Raw value | In the table |
|---|---|
| Empty text | Null |
| IDs of books, works, authors and series | Whole number |
| `user_id` | Text |
| Counts, pages, publication year, month and day | Whole number |
| `average_rating` | Decimal number |
| `is_ebook`, `numbered`, `is_read` | True or false |
| `rating` | Whole number. 0 stays 0, which means "not rated". |
| The four dates | Date and time as written, without the UTC offset (D-064 counts days as written) |
| `series`, `similar_books` | List of whole numbers |
| `authors`, `popular_shelves`, `genres` | List of records: author ID and role, or name and count |
| Everything else, including ISBN and ASIN | Text |

### What is left out

Every field of the five smaller files is kept. Two interaction fields are not:

- `review_text_incomplete`: text written by users, which no planned feature uses
- `review_id`: only useful to join the review files, which the project doesn't use

Without them the interactions take about 3.6 GB instead of about 9.4 GB. They can still be recovered from the raw files.

### Partitions

Interactions are partitioned by the year of `date_added`, which is never missing. The event time (D-064) is never earlier than `date_added`, so a reader that needs events before a cutoff can skip every later partition. Computing the event time itself is left to 005 and 006.

### Manifest

`manifest.json` records, for the whole run, the raw checksums, the git commit and whether there were uncommitted changes, the DuckDB version, and the memory limit. For each table it records rows, bytes, and column names and types. There is no seed, because nothing is random.

### Synthetic book graph

A seeded generator shared by later tests, in `tests/`. It writes the six raw files in the dataset's own format: a few hundred users and books, with several editions per work, series, missing values and awkward dates. Planted taste groups are added in 008, the first feature that needs them.

### Site and documents

- **`site/src/data/ingest.json`**, written by `ingest`: for each table, its rows, its size in Parquet and the size of its raw file. Parquet sizes are rounded to two digits, because parallel writes change them slightly between runs.
- **`/docs/data/`** says what was converted, shows that table, and explains what was left out and why. It stays `In progress` until 006.
- **The same page still says that the event-time, window and language rules are open.** They were decided after 003, so those sentences are updated to state D-064 to D-067, including the weakness that D-064 says the site must disclose.
- **`docs/technical-plan.md`** §8: the memory and disk assumption moves to "checked", with the measured figures.

## Out of scope

- Merging editions, tags, the language filter, positives, and marking bulk imports (005)
- Event time, windows, k-core and aggregates (005, 006)
- Moving or deleting raw files. The user does this.
- Deleting `data/interim/probe/`, which is no longer needed after this feature
- Uploading anything to Modal

## Acceptance criteria

Tests live in `tests/acceptance/004-ingest/`. All run offline on the synthetic book graph unless marked.

**Conversion**

- **AC1:** Given the synthetic raw files, when `ingest` runs, then each table holds the same rows as its source file, compared value by value, with the types listed above.
- **AC2:** Given rows with empty text, empty lists, an ISBN with a leading zero, non-English characters, a rating of 0 and an impossible publication year, when `ingest` runs, then empty text is null and every other value is unchanged.
- **AC3:** Given a date of 31 December, 23:30, with a UTC offset, when `ingest` runs, then the table holds 31 December, 23:30, and the row is in that year's partition.
- **AC4:** Given the interactions table, then it has no `review_id` or `review_text_incomplete` column, and each partition holds only rows added in its year.

**Safety**

- **AC5:** Given a raw file that is missing or has the wrong content, when `ingest` runs, then it names the file, exits with code 1 and writes no table.
- **AC6:** Given finished tables and a raw file with a value that doesn't fit its type, when `ingest` runs, then it exits with code 1 and the earlier tables and manifest are unchanged.
- **AC7:** Given a run of `ingest`, then no file in the raw folder is changed or added.
- **AC8:** Given the same files, when `ingest` runs twice, then both runs give the same rows, and the old partitions are replaced, not added to.

**Records**

- **AC9:** Given a finished run, then the manifest holds every item listed above, and its row counts and columns match the tables.
- **AC10:** Given the committed `ingest.json`, then it lists the six tables, and holds only file names, table names and numbers.
- **AC11:** Given the same seed, the synthetic generator writes identical files. A different seed gives different ones.

**Real data**

- **AC12** (`live`): Given the tables made from the real files, then the row counts equal those in `data-probe.json`, and so does the share of empty values in every field that was kept. The test reads the finished tables and doesn't convert again.
- **AC13** `[manual]`: Run `ingest` on the real files. Peak memory stays under 24 GB. The hand-off gives the command that measures it, the peak, the time taken and the disk space used.

**Site**

- **AC14** (`site`): Given a finished build, then `/docs/data/` shows the figures from `ingest.json`. The existing site tests still pass.
- **AC15** `[manual]`: Read `/docs/data/` in the local preview. It no longer calls a decided rule open, and the voice matches the other pages.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/004-ingest`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | `ingest` only reads `data/raw/` (AC7). `docs/reference/` is untouched. |
| 6 | The only committed output is `site/src/data/ingest.json`, listed here. |
| 7 | Tests use generated rows. |
| 8 | No existing test is weakened. |
| 9 | Default tests are offline. The real files are `live`. |
| 10 | No ignore comments. |
| 11 | No new dependency. `duckdb` is already installed. |
| 12 | No decision entry changes. |
| 13 | See Out of scope. The page updates for D-064 to D-067 are the one addition, listed above. |
| 14 | The manifest records the raw checksums and code version. The generator is seeded. |
| 15 | Tables stay in `data/`, which git ignores. `ingest.json` holds only names and numbers (AC10). |
| 16 | No GPU job. |
| 17 | The book and work files carry rating counts and averages from late 2017. They are kept here as raw facts. 005 keeps them out of its tables. |
| 18 | No model or choice uses the 2017 rows. |
| 19, 20 | Not applicable: no features or published artifacts yet. |

## Assumptions to verify

Checked on 2026-12-23 while drafting, reading the raw files without changing them:

- IDs are unique in the books, works, authors, series and genres files. Every edition with a work ID has its work in the works file, and every interaction has its edition in the books file.
- No user has the same edition twice, over all 228,648,342 interactions.
- Every ID, count and date part in the books and works files is a whole number or empty. Turning those in the books file into numbers loses nothing, such as a leading zero.
- The strict types above work on the whole books file: 1.7 GB of Parquet, from 9.2 GB.
- In samples of 1 to 2 GB from different parts of the interactions file, all dates convert and lose nothing but the offset, which is always `-0700` or `-0800`. The rating is always 0 when `is_read` is false.
- Those samples suggest about 3.6 GB for all interactions. 105 GB of disk is free.
- 103 rows have a `date_added` before 1990, one of them in the year 101. They get small partitions of their own.

To check during implementation:

- Strict conversion of all 229 million interactions, with peak memory under 24 GB

## Open questions

None that block the work. Approving this spec accepts three choices:

- Leaving `review_id` and `review_text_incomplete` out of the interactions table
- Partitioning by the year a book was added, not by event time
- Updating `/docs/data/` with the decisions made after 003, as part of this feature
