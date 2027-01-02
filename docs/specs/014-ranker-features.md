# 014: Ranker features

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, every candidate of 013 comes with up to 26 numbers that describe the reader, the book and how the two fit. One function works them out, for training now and for a visitor of the app later. 015 trains on them.

## Context

- `docs/roadmap.md`: row 014
- `docs/technical-plan.md`: §6 (Ranking) and §9 (parity and leakage tests)
- `docs/reference/book-recommender-design-brief.md`: §2.3, the list of features this one starts from
- `docs/decisions.md`: D-007, D-072 and D-095 (the exceptions to the no-future-data rule), D-011 and D-077 (aggregates as of the cutoff), D-013 (drop what serving can't compute), D-105 (first author), D-117 (the retriever), D-121 and D-122 (short histories)
- `docs/specs/013-ranker-dataset.md`: the candidates. They aren't changed.

## Scope

### The features

"The reader's books" are all the catalog books in the history that the retriever was told about: everything read before the cutoff for a full history, and only the 5–7 favorites for a short one. A book without a rating counts as read, and is left out of average ratings.

| Group | Feature | What it says | In the design document |
|---|---|---|---|
| Retrieval | `score`, `rank` | From 013, unchanged | Yes |
| Series | `series_books` | How many of the reader's books share a series with this one | Yes |
| | `series_rating` | Their average rating of those | Yes |
| | `series_step` | This book's number in the series, minus the highest number they have read. 1 means it is the next one. | Yes |
| Author | `author_books`, `author_rating` | How many of their books have the same first author, and their average rating | Yes |
| Taste | `genre_share`, `genre_rating` | The share of this book's main genre in their books, and their average rating there | Yes |
| | `tag_match` | How alike the tags of the book and of all their books are (cosine) | Yes |
| | `page_difference`, `year_difference` | The book's pages (as a logarithm) and year, minus the average of their books | Yes |
| Closeness | `closest`, `average_closeness` | On the retriever's map, the closeness to the nearest of their books, and the average over all | **New** |
| | `closest_rating` | Their rating of that nearest book | **New** |
| | `closest_text` | The same closeness, by title and description | **New** |
| Reader | `history_books`, `mean_rating`, `genre_spread` | How many books, their average rating, and how varied their genres are | Yes |
| Book | `popularity`, `average_rating`, `rating_variance` | From all ratings before the cutoff. Popularity is a logarithm. | Yes |
| | `recent_popularity` | Reads in the 3 months before the cutoff, as a logarithm (the window of D-085) | **New** |
| | `age`, `pages`, `series_position` | Years since publication at the cutoff, pages (as a logarithm), and the number in the title | Yes |

- **Missing values stay missing** (NaN), for example the rating of an author the reader doesn't know. Trees handle that by themselves. 026 decides what other models get instead.
- **The version without tags** has 22 features. It leaves out `genre_share`, `genre_rating`, `tag_match` and `genre_spread`, and uses its own retriever for the closeness.
- **No feature depends on the other candidates** in the list, or on who the other readers are.
- **Dropped from the design document:** activity rate, and time since the last book by an author. Both need dates, which a visitor doesn't give. "Rating strictness" is `mean_rating` itself, because subtracting the same global average from everyone adds nothing.

### Linking the books of a series

The series IDs in the book file can't be used as they are: **each one belongs to a single book.** *The Hunger Games* has 339872, and *Catching Fire* has 339873. Books of one series do share the same record in the series file, so books are linked when their records have the same name, description, note and counts. The counts only help to recognize a series. They are never a feature, because they are from late 2017.

The number of a book in its series is read from its title, such as `(The Hunger Games, #2)`. A title with a range, such as `#1-3`, has no number.

### The code

- **`src/grbookrec/features/ranking.py`** holds the list of features, a table of facts about the catalog books as of a cutoff, and **one function**. It takes that table, one reader's books and ratings, and their candidates with scores and ranks. It returns the features. It needs no database, so the app can call it as it is (019). Training calls it once per reader.
- **`pipelines/ranker_features.py`**, run with `uv run python pipelines/ranker_features.py`, writes to `data/interim/ranker-features/`, replaced only if the whole run succeeds:

| File | Columns |
|---|---|
| `with-tags/training.parquet`, `with-tags/tuning.parquet` | `reader`, `profile`, `work_id`, `grade`, `already_read`, and the 26 features as 32-bit numbers |
| `without-tags/training.parquet`, `without-tags/tuning.parquet` | The same, with 22 features |
| `manifest.json` | Checksums of what it was made from, settings, code version, row counts |

- **`site/src/data/ranker-features.json`** is the one committed output. For each version, history and feature, it gives the share of `training` candidates that have a value. For three questions (same series, next in the series, same author), it gives how often the answer is yes, and how often those books are hits.

### Site and documents

- **`/docs/ranking/`** stays `In progress`. It gets a section on the questions we ask about each pair, with the figures. It explains the series IDs, what we dropped and why, and that a visitor's 5–7 books rarely answer the questions about series and authors. The sentence on the data page about the series file is completed.
- **Disclosure** of tags, genres, titles, descriptions and series stands next to the figures.
- `docs/technical-plan.md` (§6 and §8) and the README's list of pipelines are updated. New decisions are added after the user confirms.

## Out of scope

- Any ranker, and the dependency on LightGBM (015)
- Choosing between features by how well a ranker does with them. 017 reports what happens without some groups.
- Saving the facts about books for the app (018), and the app's pipeline (019)
- Features for window C (017), and inputs for models that read the history book by book (028)
- Changes to the tables of 005 or 013

## Acceptance criteria

Default tests use the synthetic book graph, with made-up text vectors and small models trained on the processor.

**Values**

- **AC1:** Given a small example made by hand, with a full history, a short one, an unrated book, an unknown author and a book without pages, then every feature has the value worked out by hand, or is missing where it should be.
- **AC2:** Given books whose series IDs differ but whose series records are the same, then they count as one series. Two series with the same name and different records don't.
- **AC3:** Given titles with `#2`, `#2.5`, `#1-3`, no number, and a `#` that isn't a series number, then `series_position` is 2, 2.5 and missing for the rest.
- **AC4:** A publication year after the cutoff gives an age of 0.

**Training and serving agree**

- **AC5:** Given a reader of `tuning` with a short history, when the function gets only their 5–7 work IDs, ratings and candidates, in any order of the books, then the features equal the table's exactly, for both versions.
- **AC6:** Given only some of a reader's candidates, then their features don't change, within 1e-5.
- **AC7:** Given a visitor with 5 books, rated only 4 or 5, then every feature can be worked out. Those about the reader and the closeness are never missing. The others are missing only for the reasons in the list that the code keeps.
- **AC8:** With a short history, changing the reader's other earlier reads changes no feature about the reader, or about the reader and the book.

**No future data**

- **AC9:** Given reads on or after the cutoff that were changed, added or removed, then the facts about books and all features stay the same.
- **AC10:** The step never loads window C, has no option for it, and doesn't create `docs/window-c-log.jsonl`. The late-2017 fields `ratings_count`, `average_rating`, `series_works_count` and `primary_work_count` are never a feature.

**Tables**

- **AC11:** Each table has the rows of the matching table of 013, with the same grades, scores, ranks and `already_read`.
- **AC12:** The version without tags has none of the four tag and genre features, and changing tags and genres changes none of its features.
- **AC13:** Given two runs with the same inputs, then the tables are identical.
- **AC14:** Given missing or outdated candidates, models, embeddings or split tables, then the step names the problem, exits with code 1 and leaves the earlier files unchanged.

**Records**

- **AC15:** The committed `ranker-features.json` passes its schema, lists exactly the features in the code, holds no IDs and doesn't mention window C.
- **AC16:** Default tests make no network calls. Existing tests pass unchanged.

**Real data**

- **AC17** (`live`): On the real tables, the four files match those of 013 row by row (AC11). For 200 readers, the function gives the table's values again. *The Hunger Games* and *Catching Fire* are in one series.
- **AC18** `[manual]`: Run the command on the real files. The hand-off gives the time, the size, and peak memory, which stays under 24 GB.

**Site**

- **AC19** (`site`): Given a finished build, then `/docs/ranking/` shows the figures of `ranker-features.json` with the disclosure next to them.
- **AC20** `[manual]`: Read the page in the local preview. The voice matches the rest of the site.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work goes on `feature/014-ranker-features`. The user merges. Nothing is committed before the user confirms. |
| 2 | No secrets are used. |
| 5 | Only derived tables and saved models are read. |
| 6 | The one committed output is `site/src/data/ranker-features.json`. |
| 7 | Tests use generated or hand-made rows. A few well-known titles may serve as examples. |
| 8 | No existing test changes. |
| 9 | Default tests are offline (AC16). The real tables are `live`. |
| 10 | No ignore comments are planned. |
| 11 | No new dependency. |
| 12 | No existing decision changes. New ones are added after the user confirms. |
| 13 | The code of 010, 012 and 013 is reused. |
| 14 | Nothing is drawn at random. The manifest records the checksums, settings and code version (AC13). |
| 15 | The tables stay in `data/`. The export holds shares only (AC15). |
| 16 | No GPU job. |
| 17 | Every count and average ends at the cutoff (AC9). Tags, genres, titles and descriptions are the disclosed exceptions. Which books share a series is another, approved with this spec (question 1). |
| 18 | Window C stays locked (AC10). The trial below used only `training` readers of window B. |
| 19 | Each feature is defined once, in `grbookrec.features.ranking`. Two features of the design document are dropped because a visitor can't provide them (AC5, AC7). |
| 20 | Not applicable: nothing is published. |

## Assumptions to verify

Measured on 2027-01-02 while drafting, on the laptop, with throwaway code and the version with tags.

**What a yes is worth.** 15,000 drawn `training` readers, 2.3 million candidates:

| | Full history | 5–7 favorites |
|---|---|---|
| Hits among all candidates | 3.4% | 3.1% |
| Hits among books that are next in a series | 12.0% | 9.9% |
| Share of hits that are next in a series | 8.2% | 1.3% |
| Share of hits in a series the reader knows | 20.0% | 5.9% |
| Share of hits by an author the reader knows | 37.2% | 12.0% |

**What each group adds.** A stand-in for the ranker (boosted trees from scikit-learn, one seed, hit or no hit) learned from two thirds of these readers, and was checked on the other third. The figures are NDCG@10 among the candidates. They only compare groups, and aren't results, because all these readers have at least one hit. The ± is a 95% interval over readers. "Series" includes the number in the title.

| | Full history | 5–7 favorites |
|---|---|---|
| The retriever's own order | 0.164 | 0.141 |
| The 26 features above | 0.214 | 0.174 |
| The 22 without tags and genres | 0.215 | 0.180 |

| Change when a group leaves a slightly longer list of 29 | Full history | 5–7 favorites |
|---|---|---|
| Recent popularity | −0.006 ± 0.003 | −0.006 ± 0.005 |
| Closeness on the map | −0.005 ± 0.003 | −0.001 ± 0.003 |
| Series | −0.005 ± 0.004 | −0.001 ± 0.004 |
| Author | −0.004 ± 0.003 | −0.005 ± 0.004 |
| Closeness by text | −0.002 ± 0.003 | −0.002 ± 0.003 |
| Pages and year | −0.002 ± 0.003 | −0.002 ± 0.003 |
| Genres and tags | 0.000 ± 0.003 | +0.001 ± 0.004 |
| Number of books and average rating | +0.001 ± 0.003 | +0.001 ± 0.004 |

- **Series matter less than the site expects,** above all for visitors. The page says we expect that question to be among the most useful.
- **Series:** 49% of catalog books share one with another catalog book. In 73 of about 15,000 groups there are more books than the series should have, so a few unrelated series with the same name and no description are merged.
- **Missing:** 6.1% of catalog books have no page count and 0.2% no year. 78% of the books in a series have a number in the title.
- **Time:** 3.6 ms per list, so about 8 minutes for each version. **Size:** at most 2.7 GB for each version before compression. 90 GB of disk are free.

Not checked:

- Peak memory of the full run.
- Whether the gains hold with LightGBM, LambdaRank and all readers. 015 and 017 show that.

## Open questions

None left. The user approved this spec on 2027-01-02, with the recommended answers.

1. **May we use which books belong to the same series, although that list is from late 2017?** Answered: yes, and it is disclosed. Both books were already in the catalog before the cutoff, so the list can't reveal that a sequel is coming. At worst, somebody linked two existing books later. A new decision records it, and hard rule 17 in `AGENTS.md` names series. The alternative was to go without the three features about series, which costs at most about 0.005 for full histories and nothing measurable for visitors.
2. **Do we add the five new features?** Answered: yes. Recent popularity and closeness on the map helped in the trial. Closeness by text didn't clearly help. It is there so that 017 can show what the content is worth.
3. **Do the groups that didn't help stay?** Answered: yes. Genres, tags, pages, year and the two about the reader showed no clear gain. They are in the design, cost nothing at serving, and one small trial with a stand-in is thin evidence for dropping them. 017 reports what happens without them.

Approving also accepted these choices:

4. **A full history means all catalog books read, not the last 50** that the retriever uses. Otherwise an author or series read long ago would look unknown.
5. **Books outside the catalog don't count** in a reader's history, because a visitor can't pick them.
6. **Features are saved as tables,** not worked out again by each ranker, so that all of them get the same numbers.
