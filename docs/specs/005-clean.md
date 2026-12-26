# 005: Clean

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, every later step reads two clean tables: one row per English-language work, and one row per reader and work they read, with a single date. Nobody has to think about editions, languages, messy shelves or missing dates again.

## Context

- `docs/roadmap.md`: row 005
- `docs/technical-plan.md`: §6 (Data, Time windows), §7 (future data leaks), §9 (synthetic book graph)
- `docs/decisions.md`: D-007 (shelf tags), D-011 (no rating snapshots), D-041 (works), D-042 (positives), D-064 (event time), D-066 (language), D-067 (bulk imports)
- `docs/specs/004-ingest.md`: the tables this feature reads

**This feature applies no cutoff.** It covers all years. Windows, the 5-core filter and book aggregates are 006.

## Scope

**`pipelines/clean.py`**, run with `uv run python pipelines/clean.py`. It reads `data/interim/ingest/` with DuckDB and writes to `data/interim/clean/`:

| Output | Rows |
|---|---|
| `works.parquet` | One per kept work |
| `editions.parquet` | One per edition of a kept work: `book_id`, `work_id` |
| `reads/year=YYYY/*.parquet` | One per user and kept work that they read, partitioned by the year of the event date |
| `manifest.json` | See below |

As in 004, the tables are built in a temporary folder that replaces the old one only when everything has succeeded.

### Which works are kept

- A work is kept if any of its editions is English (`eng` or `en-…`), or if none has a language code (D-066). This is the rule that 003 measured.
- The 524 editions with no work ID are dropped. They have no title or description, and hold 8,540 of 112 million reads.
- Works marked as periodicals, articles or "not a book" stay. They hold about 0.4% of reads, and no decision excludes them.

### One record per work

Editions are put in order: English first, then unlabeled, then other languages. Within each group, the edition that Goodreads calls the best one comes first, then the lowest `book_id`. Each field takes the first value present in that order, with these exceptions:

| Column | Rule |
|---|---|
| `title`, `title_without_series` | First edition with a title |
| `description` | English and unlabeled editions only |
| `authors` | List of ID and name. Authors with no role, or all of them if every one has a role such as "Editor". |
| `series` | List of series IDs |
| `num_pages` | 0 counts as missing |
| `publication_year` | The work's original year, or else the earliest edition year from 1000 on. A year after 2018 counts as missing. |
| `genres`, `tags` | List of name and share. See below. |

Looking past the best edition gives a description to 1,007,029 of the 1,285,209 kept works, instead of 935,291.

### Tags

Shelf names are typed by readers: 1.6 million different ones, most of them bookkeeping such as `to-read`, `owned`, `read-in-2016` or `5-stars`.

- **Only reviewed names become tags.** `src/grbookrec/data/tags.toml` lists each tag with the shelf names that mean it, such as `science-fiction` for `sci-fi`, `scifi` and `sf`. Any other name is dropped. A list of names to *remove* could never be complete, because readers invent new ones without end.
- **How the list is made.** Every name on at least 2,000 kept works is reviewed, about 2,350 names. A name is kept if it describes the book's subject, genre, form, setting, tone or audience. It is dropped if it describes the reader's plans, ownership, file format, dates, source or opinion.
- **The user reviews the list** before the feature is done. It holds words only, with no counts.

### Shares, not counts

The raw shelf counts are from late 2017, so a big number reveals that a book became a hit. That is the leak D-011 closes for ratings, and D-007 allows tags only as descriptions. So the tables hold **shares**: a tag's count divided by the total of all the work's tags. Genres are treated the same way, since the dataset's authors made them from the same shelves.

- Counts of names that mean the same tag are added up within one edition.
- Across editions the **highest** count is used, not the sum. In 70% of works with several editions, every edition carries identical shelves, so a sum would count the same shelving many times.

### Reads

- A positive has `is_read` true (D-042). Books that are only shelved are left out.
- Columns: `user_id`, `work_id`, `rating` (0 means not rated), `event_date`, `bulk_import`.
- `event_date` is the later of `read_at` and `date_added`, or `date_added` alone (D-064).
- `bulk_import` is true when the same user added at least 20 read books on the day this one was added (D-067). All their reads count towards the 20, before any work or language is dropped, as in 003.
- **One row per user and work.** If someone read several editions, the row with the earliest event date is kept whole, then the higher rating, then the lowest `book_id`. The earliest read never changes because of something that happens later, so 006 can apply any cutoff. This affects about 0.6% of reads.

### What never reaches the output

`average_rating`, `ratings_count`, `ratings_sum`, `rating_dist`, `reviews_count`, `text_reviews_count`, `books_count`, `similar_books`, and raw shelf or genre counts. All are snapshots from late 2017.

### Manifest

The checksum of the ingest manifest, the checksum of `tags.toml`, the git commit and whether there were uncommitted changes, the DuckDB version, the settings (20 books, year limits, memory limit), and for each table its rows, bytes, and column names and types. There is no seed, because nothing is random.

### Site and documents

- **`site/src/data/clean.json`**, written by `clean`: works and reads remaining after each step, how often each field is filled, the number of shelf names reviewed and kept, the share of shelvings they cover, and the 30 tags found on the most works.
- **`/docs/data/`** explains how editions were merged, why only reviewed names become tags, why shares replace counts, and what was lost at each step. It says that genres share the exception made for tags. It stays `In progress` until 006.
- **`docs/technical-plan.md`** §8: the measured figures move to "checked".

## Out of scope

- Windows, cutoffs, catalog, 5-core and book aggregates (006)
- Number of tags per book and tag vocabulary for the model (010)
- A book's position in its series, read from the title (014)
- Cover matching (020). `editions.parquet` leads back to the ISBNs.
- Planted taste groups in the synthetic graph (008)
- Any change to the ingest tables or to `pipelines/ingest.py`

## Acceptance criteria

Tests live in `tests/acceptance/005-clean/`. All run offline on the synthetic book graph unless marked.

**Works**

- **AC1:** Given two editions of one work, when `clean` runs, then `works` has one row for it, both editions point to it, and reads of either one belong to it.
- **AC2:** Given works with an English edition, with only unlabeled editions, with only editions in another language, with unlabeled and other-language editions, and an edition with no work ID, then only the first two are kept, along with their reads.
- **AC3:** Given a best edition with no description or in another language, then each field comes from the edition the order above names, and a description never comes from an edition in another language.
- **AC4:** Given an author with a role next to one without, a work whose authors all have roles, 0 pages, and publication years of 65535 and −400, then each follows its rule in the table.

**Tags**

- **AC5:** Given shelves such as `to-read`, `owned`, `read-in-2016`, `favorites` and one that nobody reviewed, then none appears in `tags`. No name in `tags.toml` belongs to two tags.
- **AC6:** Given shelves `sci-fi` and `scifi` on one edition and the same shelves on a second edition, then the work has one `science-fiction` tag, with the share computed by hand.
- **AC7:** Given every shelf and genre count of a work multiplied by ten, then the output is unchanged.

**Reads**

- **AC8:** Given a book shelved but not read, then it is not in `reads`, whatever its shelves or dates.
- **AC9:** Given reads with a later, an earlier and a missing `read_at`, then `event_date` follows D-064, by the day as written, and the row is in that year's partition.
- **AC10:** Given a user who added 20 read books on one day and another who added 19, then only the first user's reads are marked `bulk_import`. Books only shelved that day don't count, and books in other languages do.
- **AC11:** Given a user who read two editions of one work, then one row remains, as described above. Changing or removing the later read leaves that row unchanged, apart from `bulk_import`.

**Safety and records**

- **AC12:** Given different values in every field listed in "What never reaches the output", other than shelf and genre counts, then the output tables are identical. No output column has one of those names.
- **AC13:** Given a missing or incomplete ingest folder, then `clean` names the problem, exits with code 1, and leaves earlier clean tables unchanged. A run never changes the ingest folder.
- **AC14:** Given two runs on the same input, then both give the same rows, and the old partitions are replaced.
- **AC15:** Given a finished run, then the manifest holds every item listed above, and its rows and columns match the tables.
- **AC16:** Given the committed `clean.json`, then the steps add up, and it holds only step, field and tag names, and numbers.

**Real data**

- **AC17** (`live`): Given the tables made from the real files, then the read counts start from the 112,131,203 reads in `data-probe.json` and add up to the rows in `reads`; `works` has 1,285,209 rows; no user has a work twice; and every read has its work. The test reads the finished tables and doesn't clean again.
- **AC18** `[manual]`: Run `clean` on the real files. Peak memory stays under 24 GB. The hand-off gives the command, the peak, the time and the disk space.
- **AC19** `[manual]`: Read `tags.toml` and object to any tag that is wrong, missing or misplaced.

**Site**

- **AC20** (`site`): Given a finished build, then `/docs/data/` shows the figures from `clean.json`. The existing site tests still pass.
- **AC21** `[manual]`: Read `/docs/data/` in the local preview. The voice matches the other pages.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/005-clean`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | `clean` reads only the ingest tables. `data/raw/` and `docs/reference/` are untouched. |
| 6 | The only committed output is `site/src/data/clean.json`, listed here. `tags.toml` is hand-reviewed code, not an output. |
| 7 | Tests use generated rows. |
| 8 | No existing test is weakened. |
| 9 | Default tests are offline. The real tables are `live`. |
| 10 | No ignore comments. |
| 11 | No new dependency. TOML reading is part of Python. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | See Out of scope. |
| 14 | The manifest records data and code versions. Every tie is broken by a fixed rule. |
| 15 | Tables stay in `data/`, which git ignores. `clean.json` holds aggregates and tag names (AC16). |
| 16 | No GPU job. |
| 17 | Snapshot fields never reach the output (AC12), and shares hide the size of tag counts (AC7). Three traces of late 2017 remain: the tag and genre shares, the choice of the "best" edition, which only selects text, and `bulk_import`, described below. |
| 18 | No choice here uses the 2017 reads. |
| 19, 20 | Not applicable: no features or published artifacts yet. |

## Assumptions to verify

Checked on 2026-12-25 while drafting, reading the ingest tables without changing them:

- 1,285,209 works are kept: 609,551 with an English edition and 675,658 with no language code. They hold 107,525,005 reads before repeated editions are merged.
- In a 10% sample of users, 0.5% of user–work pairs have several read editions, and 37% of those have different ratings.
- Where editions differ in their `to-read` count, the highest is usually within 2% of the lowest. That supports the highest count over the sum.
- 47,911 kept works list only authors with a role, and 6 list none.
- 4,464 shelf names are on at least 1,000 kept works, 2,348 on at least 2,000 and 972 on at least 5,000. The first two were counted on one edition per work.

To check during implementation:

- Peak memory under 24 GB while merging and marking 112 million reads
- How many kept works end up with at least one tag. If few do, the 2,000 limit is lowered with the user's approval.

**For 006 to handle:** `bulk_import` can depend on later events. Someone may add 20 books on one day in 2015 and finish one of them in 2016. The mark is meant only for choosing books to predict in windows B and C, so it must not be used as a feature or in a table built for a cutoff.

## Open questions

None that block the work. Approving this spec accepts five choices:

- Tags come from a list of reviewed names, not from a list of names to remove
- Tags and genres are stored as shares, not counts
- Genres fall under the same exception as tags (D-007), so results "without tags" also leave out genres
- When someone read several editions of a work, the earliest read is kept
- Periodicals, articles and items marked "not a book" stay
