# Decision log

Add new entries above the template. Never edit an old entry: supersede it with a new one and update only the old one's status, with the user's approval.

A rationale marked `*TODO: add.*` still needs the user's own reason.

## D-001: Public demo

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The demo is public and launches without waiting for a reply from the dataset maintainers. The dataset page's terms are academic use only, no redistribution and no commercial use.
- **Rationale:** This is a one-shot exercise for the user's personal academic portfolio.

## D-002: What is never published

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Raw dataset files, user-level records, book descriptions, embeddings and model weights stay unpublished. The site footer carries the dataset citation and a non-commercial notice.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the dataset's terms forbid redistribution.

## D-003: Laptop first, Modal only when needed

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Work runs on the user's laptop where it can. Modal is used for GPU runs and for hosting the API. Raw data stays on the laptop. This replaces the design document's plan to run every pipeline on Modal with data on a Modal Volume.
- **Rationale:** This is a one-shot exercise, not a recurring production system. Use the laptop for whatever it can handle, and Modal for what needs extra compute.

## D-004: Modal budget and GPU approval

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Set a $30 monthly Modal workspace budget. The agent asks before each GPU run and gives a cost estimate.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the free plan's credits are $30 a month, and the two GPU-heavy steps are the only likely source of cost.

## D-005: LightGBM, then the app, then the neural benchmark

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Build the LightGBM ranker, ship the app with it, then run the neural benchmark. This replaces the design document's order, which finishes the benchmark first.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: building the app tests whether every ranker feature can be computed for a visitor with 5–7 books. Finding a bad feature after the benchmark would mean retraining all eight approaches.

## D-006: Twenty tuning trials

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Each benchmark configuration gets 20 Optuna trials, not 50. All eight approaches stay: sort by two-tower score, logistic regression, XGBoost, LightGBM, Wide & Deep, DeepFM, DIN and BST.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: 50 trials would mean about 600 neural runs.

## D-007: Shelf tags are the one exception to the no-future-data rule

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Keep shelf tags, disclose the exception, and report results with and without them. Everything else is strict.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: tags exist only as a late-2017 snapshot, so they can't be rebuilt for an earlier date.

## D-008: Done means correct, not winning

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** A modeling feature is done when it is correct, reproducible and reported. If the two-tower loses to ALS or content kNN, allow one time-boxed improvement round, then ship whichever retriever did best on validation and change the headline.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: results can't be guaranteed in advance.

## D-009: Public repository with branch protection

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The GitHub repository is public from the first commit, with rulesets protecting `main`. `docs/reference/` is therefore public too.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: rulesets are free on public repositories.

## D-010: Event time is settled by a probe

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Compare `date_added`, `date_updated`, `read_at` and `started_at` in feature 003 before any split. The user then chooses the event-time rule and the A/B/C boundaries.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: a 2025 study of this dataset found errors in the earlier timestamps, and a book shelved in 2014 and read in 2017 keeps its 2014 `date_added`.

## D-011: Aggregates are computed as of each cutoff

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Recompute counts, average ratings, the served catalog and the k-core filter from interactions before each cutoff. Do not use the `ratings_count` and `average_rating` fields in the book file as model inputs.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: those fields are late-2017 snapshots, so they leak the future.

## D-012: Window C is for reporting only

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Choose models on a held-out slice of window B. Use window C only to report.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: choosing and reporting on the same data overstates the result.

## D-013: Rankers train on short histories too

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Truncate a share of ranker training histories, as the two-tower does. Drop any feature that serving can't compute.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the ranker would otherwise train on long histories and serve 5–7 books.

## D-014: Exclude history before taking the top 200

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Remove already-read books before cutting to 200 candidates, in training and in serving.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: excluding them only at re-ranking lets read books fill the candidate list.

## D-015: Evaluation keeps users with no retrieved positive

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Drop them from ranker training only. In evaluation they stay and score zero.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: dropping them inflates the metrics.

## D-016: logQ uses the real sampling distribution

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Compute logQ from how targets are actually sampled, not from raw read counts.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: capping targets at 20 per user changes the sampling odds.

## D-017: LightGBM bagging is switched on

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Set `subsample_freq=1` alongside `subsample=0.8`.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: `subsample_freq` defaults to 0, which disables bagging.

## D-018: Simulated-demo slice

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Report a slice built from 5–7 books each user rated 4 or higher, next to the design document's short-history slice.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: visitors pick favorites, not the first books they read.

## D-019: Artifact versions are immutable

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Each bundle gets its own version folder. Promoting means redeploying the API with a new version number. There is no `current` folder.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: Modal memory snapshots don't refresh when a Volume changes, and deleting files they use breaks restores.

## D-020: Covers by cover ID

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Resolve Open Library cover IDs offline from the monthly dumps, with a placeholder image as fallback.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: lookups by ISBN are limited to 100 per IP every 5 minutes.

## D-021: Skip site builds when nothing changed

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Netlify skips a build when neither `site/` nor a file the site renders has changed.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: credit-based plans charge for every production deploy.

## D-022: Genre filter runs before retrieval

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Apply the optional genre filter to the catalog before taking the top 200. This replaces step 2 of the design document's §2.5.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: filtering afterwards can leave fewer than 10 books.

## D-023: Feedback buttons only exclude

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** "Not for me" and "Already read" both exclude the book. Neither counts as a like.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the models have no negative signal to use.

## D-024: Ship the evaluated model

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Deploy exactly the model that was evaluated. Do not refit it on all the data.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the published metrics then describe the deployed model.

## D-025: Hard rules are enforced in code where possible

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Use Claude Code permission rules and a hook, a pre-commit secret scan and GitHub rulesets.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: Claude Code treats instruction files as context, not enforced configuration.

## D-026: The bootstrap commit goes to main

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The user makes one bootstrap commit on `main` (feature 000). Every later change goes through a pull request.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: an empty repository has no branch to open a pull request against.

## D-027: Synthetic fixtures

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Tests use a small, seeded, synthetic book graph. The probe records only schemas and aggregates.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: recorded rows would contain real user data, against the data rules and the dataset's terms.

## D-028: One decision log

- **Date:** 2026-12-23
- **Status:** Superseded by D-060
- **Decision:** `docs/decisions.md` is the only source, and the site renders it.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: two copies would drift apart.

## D-029: Branch deploys for review

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Netlify builds `feature/*` branches.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the pull request opens only after the user confirms, so there is no pull request preview to check before that.

## D-030: Metrics arrive by pull request

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** A command exports metrics JSON into `site/src/data/`. The spec lists each file, and it is committed with the feature.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: a remote job can't write into the repository.

## D-031: Site tooling rules

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Commit `package-lock.json`, and run `astro check` and a site build in CI.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the brief's commands cover only Python.

## D-032: A docs page is part of done

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The design document's definition of done is a project convention in `AGENTS.md`.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: it was missing from the workflow.

## D-033: Python 3.12

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Pin Python 3.12.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: `implicit` was last released as 0.7.3, so its support for newer versions was uncertain.

## D-034: Site address

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Launch on a free `netlify.app` address. The user's own subdomain comes later.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: the domain wasn't settled.

## D-035: Weights & Biases for neural models only

- **Date:** 2026-12-23
- **Status:** Superseded by D-059
- **Decision:** Use it for the two-tower and the neural rankers. The committed metrics JSON is the official record.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: live training curves help when you're new to deep learning.

## D-036: English-only books

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Keep only English-language works. The probe measures how many language codes are missing, then the user decides how to treat those books.
- **Rationale:** *TODO: add.* Proposed in the kickoff interview and accepted without comment. The reason given with the proposal: many records may have no language code.

## D-037: Names and license

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The repository is `gr-book-recommender`, the package is `grbookrec`, and the code is under the MIT license. The license does not cover the dataset.
- **Rationale:** *TODO: add.*

## D-038: Astro + Starlight for the site

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Documentation and the recommender page live in one static site.
- **Rationale:** From the design document, §0.1: one site holds docs and interactive React pages, ships little JavaScript and matches the user's existing stack.

## D-039: Results rendered from JSON

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The site renders metrics from files that pipelines export.
- **Rationale:** From the design document, §0.3: results stay current and versioned in git, for a small up-front effort.

## D-040: Parquet storage

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Store derived tables as Parquet, with interactions partitioned by year.
- **Rationale:** From the design document, §1.1: it is columnar, compressed and fast to query, and raw JSON is slow to re-parse.

## D-041: Recommend works, not editions

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Collapse editions into works before anything else.
- **Rationale:** From the design document, §1.2: editions fragment the signal and cause near-duplicate recommendations.

## D-042: A positive is a read book

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** A positive has `is_read == True`, and its rating is kept as a weight. To-read shelving is not a positive.
- **Rationale:** From the design document, §1.2: it is the middle ground between dense, noisy shelving and sparse high ratings.

## D-043: 5-core filter

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Keep users and works with at least 5 positives, repeated until stable.
- **Rationale:** From the design document, §1.2: very sparse users and books add noise and cost, while stronger filters bias toward heavy users and popular books.

## D-044: Global time split A / B / C

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Window A trains the two-tower, B trains the rankers, and C is the final test. The boundaries wait for the probe.
- **Rationale:** From the design document, §1.3: it matches deployment, and it stops the ranker from trusting an overconfident two-tower score.

## D-045: Three baselines first

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Build popularity, implicit ALS and content kNN before the two-tower.
- **Rationale:** From the design document, §1.4: metrics mean nothing without a reference, and simple methods are often hard to beat.

## D-046: Frozen sentence-transformer

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Encode descriptions once with a frozen model and cache the result.
- **Rationale:** From the design document, §1.5: it has strong semantics and is cheap to reuse, while fine-tuning raises GPU cost sharply.

## D-047: Two-tower architecture

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The user tower pools the reading history with weights. The book tower is an MLP. Both outputs are L2-normalized, with a learned temperature.
- **Rationale:** From the design document, §1.6: pooling is simple, robust and works for new users, and the book tower is the standard default.

## D-048: In-batch softmax with logQ

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Train with in-batch sampled softmax and logQ correction.
- **Rationale:** From the design document, §1.7: it gives free negatives and a principled popularity correction.

## D-049: Exact FAISS index

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Use `IndexFlatIP`.
- **Rationale:** From the design document, §1.8: exact search takes milliseconds at this catalog size.

## D-050: Ranker training sample

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Sample about 100K users with 200 candidates each, and use the same number of candidates in serving.
- **Rationale:** From the design document, §2.1: it gives about 20M rows and fast iteration.

## D-051: Graded labels

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Label candidates 0–3 from what happened in window B.
- **Rationale:** From the design document, §2.2: LambdaRank and NDCG use the grades directly.

## D-052: LightGBM LambdaRank is the default ranker

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Another model replaces it only if it is clearly better. On a tie, ship the simpler model.
- **Rationale:** From the design document, §2.4: it is fast, explainable and hard to beat on engineered features.

## D-053: MMR plus caps

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Diversify with MMR, and cap results at 2 per series and 2 per author.
- **Rationale:** From the design document, §2.5: it is a good balance with one parameter to set.

## D-054: FastAPI

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Serve the recommender with FastAPI on Modal.
- **Rationale:** From the design document, §3.2: it validates requests, generates API docs and is well supported on Modal.

## D-055: React island in the site

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The recommender is a React component on the site's `/app` page.
- **Rationale:** From the design document, §3.3: there is one site and one deploy, and JavaScript loads only where it is needed.

## D-056: Netlify for the site, Modal for the API

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Host the static site on Netlify and the API on Modal.
- **Rationale:** From the design document, §4.3: the site loads instantly and never sleeps, while the API scales to zero.

## D-057: Name on the license

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The MIT license names Carlos A. Toruño Paniagua as the copyright holder.
- **Rationale:** *TODO: add.*

## D-058: Live-system tests are marked `live`

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Tests against real outside systems are marked `live`, not `uat`. They still run by hand and stay out of the default run.
- **Rationale:** There is no UAT. The project has a single environment.

## D-059: MLflow for all model training

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Track all model training with MLflow, in a local SQLite database on the laptop. GPU runs on Modal print metrics as they train and write them to a log file, and a script imports that file into MLflow on the laptop afterwards. The committed metrics JSON stays the official record. This supersedes D-035.
- **Rationale:** The user doesn't want an extra account.

## D-060: The site teaches, and doesn't publish the decision log

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The site explains why the project does what it does as a narrative, in the voice of a professor. Later features write their pages in the same voice. The site doesn't render `docs/decisions.md`, which stays the only record of decisions. This supersedes D-028.
- **Rationale:** The user wasn't planning to publish the decisions, and wants a professor-like narrative on why we do what we do.

## D-061: Nothing is committed before the user confirms

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The agent commits and pushes only after the user has said that everything seems to work and the feature is marked `done`. Until then the work stays uncommitted on the feature branch. CI and the branch deploy are checked after the push, before the pull request.
- **Rationale:** *TODO: add.*

## D-062: The site stays local until launch

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The site runs only on the laptop until feature 024, which connects it to Netlify. Until then the user reviews it in the local preview, and CI checks that it builds. The branch deploys in D-029 start with that connection.
- **Rationale:** *TODO: add.*

## D-063: Raw files are kept as decompressed JSON

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** The raw originals are the six decompressed JSON files in `data/raw/`, checked against pinned checksums. The `.json.gz` archives are not kept. The user moves the raw files to private cloud storage after 004 has converted them to Parquet and checked the result.
- **Rationale:** The user wants to clear disk space on the laptop once the data is in Parquet.

## D-064: Event time is the later of the read and added dates

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** A read's event time is the later of `read_at` and `date_added`, or `date_added` when `read_at` is missing. Dates count by the calendar day as written. The site discloses the known weakness: about 6% of reads have no `read_at` and were last changed in a later year than they were added, so some of them are dated too early.
- **Rationale:** *TODO: add.* Recommended after the 003 report and accepted without comment. The reason given with the recommendation: it keeps every read, and no read counts before it was entered, which fits the rule against using future data.

## D-065: Window borders

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** By the event time in D-064, window A runs through 2015-12-31, window B from 2016-01-01 to 2016-12-31, and window C from 2017-01-01 to 2017-10-31. Later reads are not used. This settles the boundaries left open in D-044.
- **Rationale:** *TODO: add.* Recommended after the 003 report and accepted without comment. The reason given with the recommendation: full years avoid seasonal bias, window B has far more than the 100K users the ranker needs, and the data ends on 2017-11-05, so November is only a fragment.

## D-066: Keep English and unlabeled works

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Keep a work if any of its editions is marked as English, or if none of its editions has a language code. This settles the missing-language rule left open in D-036.
- **Rationale:** *TODO: add.* Recommended after the 003 report and accepted without comment. The reason given with the recommendation: it keeps 96% of reads instead of 89%, and 98% of the described, unlabeled works with at least 50 reads have a description that looks English in a rough word check.

## D-067: Bulk imports are history, not prediction targets

- **Date:** 2026-12-23
- **Status:** Accepted
- **Decision:** Reads added on a day when the same user added at least 20 read books stay in that user's history. In windows B and C they are not used as books to predict.
- **Rationale:** *TODO: add.* Recommended after the 003 report and accepted without comment. The reason given with the recommendation: predicting them means predicting data entry, not the next book. They are 26% of reads in 2016 and 18% in 2017.

## D-068: Ingest leaves out review codes and review text

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The interactions table leaves out `review_id` and `review_text_incomplete`. Every other field of the interactions is kept. Getting them back means converting the raw file again.
- **Rationale:** *TODO: add.* Proposed in the 004 spec and approved without comment. The reason given with the proposal: the text is written by users and no planned feature uses it, and the code is only useful to join the review files, which the project doesn't use.

## D-069: Interactions are partitioned by the year added

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The yearly partitions in D-040 use the year of `date_added`, not the year of the event time in D-064.
- **Rationale:** *TODO: add.* Proposed in the 004 spec and approved without comment. The reason given with the proposal: the event time is never earlier than `date_added`, so a query for reads before a cutoff can skip every later partition.

## D-070: Tags come from a list of reviewed names

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** Only shelf names listed in `src/grbookrec/data/tags.toml` become tags. Names on at least 2,000 kept works were reviewed, and the ones that describe the book were listed. Every other name is dropped.
- **Rationale:** *TODO: add.* Proposed in the 005 spec and approved without comment. The reason given with the proposal: readers invent new bookkeeping names without end, so a list of names to remove could never be complete.

## D-071: Tags and genres are stored as shares

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The clean tables hold each tag's and genre's share of the work's total, never the raw count. When editions of a work differ, the highest count is used, not the sum.
- **Rationale:** *TODO: add.* Proposed in the 005 spec and approved without comment. The reason given with the proposal: the counts are from late 2017, so a big one reveals which books became hits, as the rating counts in D-011 would. In 70% of works with several editions, every edition carries identical shelves, so a sum would count them many times.

## D-072: Genres share the exception made for tags

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The exception in D-007 also covers the dataset's genres. It is disclosed, and results "without tags" leave out genres too.
- **Rationale:** *TODO: add.* Proposed in the 005 spec and approved without comment. The reason given with the proposal: the dataset's authors made the genres from the same late-2017 shelves.

## D-073: The earliest read of a work is kept

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** When someone read several editions of a work, only the read with the earliest event date is kept. Ties go to the higher rating, then the lowest edition ID.
- **Rationale:** *TODO: add.* Proposed in the 005 spec and approved without comment. The reason given with the proposal: a later event can't change which read came first, so any cutoff can be applied afterwards. It affects about 0.6% of reads.

## D-074: Works that aren't books stay

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** Works marked as periodicals, articles or "not a book" are kept.
- **Rationale:** *TODO: add.* Proposed in the 005 spec and approved without comment. The reason given with the proposal: they hold about 0.4% of reads, and no decision excludes them.

## D-075: A third cutoff for the end of window A

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The last two months of window A, November and December 2015, are a window called `validation`, with its own 5-core, catalog and aggregates as of 2015-11-01. It is for early stopping and settings of the retrieval models. This adds to D-065.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: a filter computed at the end of 2015 would already know what happened in those two months.

## D-076: The catalog counts ratings, not reads

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** A work is in the served catalog when it has at least 50 ratings before the cutoff. Reads without a rating don't count.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: the technical plan says ratings. It makes the catalog about 4–5% smaller than counting reads would.

## D-077: Aggregates count every earlier read

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** Counts, average ratings and variances use all reads before the cutoff, not only those in the 5-core.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: none was given beyond listing it as a choice in the spec.

## D-078: The 5-core is for training only

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The 5-core in D-043 chooses the reads a model trains on. Histories and books to predict keep every reader and work, including readers with a short history and works outside the catalog.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: feature 007 decides who and what is scored.

## D-079: Bulk imports are not predicted in `validation` either

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** The rule in D-067 for windows B and C also applies to `validation`.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: `validation` then measures the same thing as window B.

## D-080: Uses of window C are logged in a committed file

- **Date:** 2026-12-25
- **Status:** Accepted
- **Decision:** Window C loads only inside a reporting run, which adds a line to `docs/window-c-log.jsonl` with the date, purpose, git commit and whether there were uncommitted changes.
- **Rationale:** *TODO: add.* Proposed in the 006 spec and approved without comment. The reason given with the proposal: none was given beyond the technical plan's rule that each use is logged.

## D-081: Only catalog books are scored

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** A model is scored on the window's books that are in the catalog as of the cutoff. Books outside it don't count as misses. Their share is reported next to the results.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: counting them would cap every model at roughly 67–77% and mix the catalog's limits into the model's score.

## D-082: Scored readers have at least 3 earlier reads

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** A reader is scored with at least 3 reads before the cutoff and at least one book to predict. Everyone who qualifies is scored, not a sample.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: 3 is the lowest history any slice needs, most of the readers left out are new members with no reads, and the app never serves anyone with fewer than 5 books. None was given for not sampling.

## D-083: Simulated visitors exclude only their 5–7 books

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** In the slice from D-018, a list leaves out only the 5–7 books the model was told about. Suggesting another book the reader had already read counts as a miss.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: this is what the app will do, so it is the honest estimate, although a harsher one.

## D-084: Baselines are not refit

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** All models train on window A, also when they are evaluated on windows B and C. Histories and popularity counts run up to the start of the evaluated window. This answers Q7.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: none was given beyond it being the default listed in `docs/open-questions.md`.

## D-085: Popularity counts the last 3 months

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** The popularity baseline ranks books by their reads in the 3 months before the cutoff, not the 6 months in the design document.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: 3 months did best on `validation` (Recall@200 of 0.182, against 0.172 for 6 months, 0.165 for 12 and 0.121 for all time), and a baseline should be as strong as we can honestly make it.

## D-086: NDCG gains are 0, 1, 3 and 7

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** NDCG uses a gain of 2^grade − 1, with the grades in D-051.
- **Rationale:** *TODO: add.* Proposed in the 007 spec and approved without comment. The reason given with the proposal: this is LightGBM's default, so the ranker is trained on what is measured.

## D-087: ALS settings are chosen on everyone, not on simulated visitors

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** ALS uses the settings with the best Recall@200 for all scored readers in `validation`: 256 factors and alpha 30, at regularization 100 and 5 iterations. The alternative was to choose by the simulated visitors of D-018, who are closer to what the app does.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: it is the same rule as for popularity.

## D-088: The ALS grid stops at 256 factors

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** `--tune` tries 64, 128 and 256 factors with alpha 3, 10 and 30. The site says that a larger ALS would score higher.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: 256 is already twice the two-tower's 128 dimensions, and 512 did nothing for simulated visitors, although it raised Recall@200 for everyone from 0.271 to 0.283 in a trial on a quarter of the training users.

## D-089: Model settings live in TOML files under `configs/`

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** Settings are TOML, not YAML, and are checked with Pydantic. The winner of a search is copied in by hand. This answers Q6.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: Python reads TOML without another dependency, `tags.toml` already uses it, and copying by hand makes a change of settings visible in git.

## D-090: ALS weighs reads by their rating, from 0.25 to 2

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** A read weighs 0.25, 0.5, 1, 1.5 or 2 for 1 to 5 stars, and 1 without a rating. A 1-star read is still a weak positive, as D-042 requires.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: none was given for these values beyond D-042.

## D-091: ALS trains on catalog books only

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** Reads of books outside the catalog are left out of the training matrix.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: they don't help. Training on all 515,832 books of the 5-core gave the same Recall@200 as on the 122,356 in the catalog.

## D-092: ALS folds in every reader

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** A reader's vector is always worked out from their profile and the finished book vectors, also for readers who were in training.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: it is the only way to place someone new, so everyone is treated alike.

## D-093: MLflow's usage telemetry is off

- **Date:** 2026-12-26
- **Status:** Accepted
- **Decision:** `grbookrec.tracking` switches off the usage reports that MLflow sends by default.
- **Rationale:** *TODO: add.* Proposed in the 008 spec and approved without comment. The reason given with the proposal: none was given beyond them being on by default.

## D-094: Embeddings are made on the laptop

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** The titles and descriptions are encoded on the laptop's processor, not on a Modal GPU. The roadmap's GPU run for 009 is dropped.
- **Rationale:** *TODO: add.* Recommended in the 009 spec and approved. The reason given with the recommendation: D-003 says to use the laptop for whatever it can handle, and Modal would need extra code and the descriptions sent elsewhere.

## D-095: Titles and descriptions are a second exception to the no-future-data rule

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** Titles and descriptions are used as they stood in late 2017, and the site discloses it. This adds to D-007, which named shelf tags as the only exception.
- **Rationale:** *TODO: add.* Recommended in the 009 spec and approved. The reason given with the recommendation: no earlier version exists, only 0.08% of descriptions mention 2016 or 2017, and without them the project loses the content baseline and the two-tower's main content signal.

## D-096: MiniLM encodes the descriptions

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** The frozen model in D-046 is `all-MiniLM-L6-v2` at a pinned revision, not `bge-small-en-v1.5`.
- **Rationale:** *TODO: add.* Proposed in the 009 spec and approved without comment. The reason given with the proposal: the bigger model did no better on a sample of `validation`, and took more than twice as long.

## D-097: The text is the title and the description

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** Each book is encoded as `title. description`, or as its title alone when it has no description.
- **Rationale:** *TODO: add.* Proposed in the 009 spec and approved without comment. The reason given with the proposal: description only did equally well, and with the title there is one rule for every book.

## D-098: Texts are cut at 256 tokens

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** The model reads the first 256 tokens of a text and ignores the rest. That cuts 24% of the catalog's books and leaves out 11% of all text. The site says so. The alternatives were to read long texts in pieces, or to use a model with a longer limit.
- **Rationale:** *TODO: add.* The user chose to keep the limit and disclose it, after a trial in which reading more gave no overall gain.

## D-099: Content kNN uses a centered, unweighted average

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** The average vector of the catalog is subtracted from every book, and a reader is the plain average of their catalog books. Ratings are not used as weights.
- **Rationale:** *TODO: add.* Proposed in the 009 spec and approved without comment. The reason given with the proposal: on a sample of `validation`, centering helped and rating weights didn't.

## D-100: Only catalog books are encoded

- **Date:** 2026-12-27
- **Status:** Accepted
- **Decision:** Vectors exist for the 147,422 works in the catalog of any window, not for every work in the 5-core.
- **Rationale:** *TODO: add.* Proposed in the 009 spec and approved without comment. The reason given with the proposal: it is the same choice as for ALS (D-091), and the cache can be extended if 010 needs more.

## D-101: Test a multi-interest user tower

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Feature 031 trains a user tower that gives each reader several points, and compares it with the simple one of D-047. It runs after 012 and before 013. The alternative was a SASRec-style tower.
- **Rationale:** The user wants to test a more elaborate network as well. The reasons given with the proposal: averaging a history blends separate tastes, SASRec relies on a reading order that visitors don't give, and changing the retrieval model after 013 would mean rebuilding the ranker's data.

## D-102: The two-tower learns from the last 6 months

- **Date:** 2026-12-28
- **Status:** Superseded by D-109
- **Decision:** Only reads of the last 6 months before the cutoff are training targets. Histories still reach back to the start. Feature 011 compares this with 12 months in a full training on `validation`.
- **Rationale:** *TODO: add.* The user chose 6 months, with 12 as the alternative to compare. The reason given with the proposal: 6 months did best in a small trial on `validation`.

## D-103: Bulk imports are found again for training

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Bulk imports aren't training targets either, as in D-067. Training finds them as days on which a reader has 20 or more catalog books, and doesn't use the stored flag.
- **Rationale:** *TODO: add.* Proposed in the 010 spec and approved without comment. The reason given with the proposal: the stored flag can depend on books finished after the cutoff, and targets from bulk imports lowered recall in the trial.

## D-104: History books are weighted by rating, not by date

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The user tower weights the last 50 books by rating, as ALS does (D-090). Recent books get no extra weight, although the design document planned it.
- **Rationale:** *TODO: add.* Proposed in the 010 spec and approved without comment. The reason given with the proposal: neither weight made a difference in the trial, a visitor's books have no dates, and ratings are the only way "loved" can count more than "liked".

## D-105: Only the first author counts

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The book tower learns a vector for a book's first author. Authors with fewer than 3 catalog books share one "unknown" vector.
- **Rationale:** *TODO: add.* Proposed in the 010 spec and approved without comment.

## D-106: Identity is hidden equally often for every book

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** In training, a book's identity is hidden 20% of the time, however rare the book is. The design document suggests hiding it more often for rare books. The same is done to the books in a reader's history, which the 010 spec didn't mention.
- **Rationale:** *TODO: add.* The equal rate was proposed in the 010 spec and approved without comment. Hiding history books was reported at the hand-off, before the user confirmed the feature.

## D-107: The site shows the rehearsal

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The site shows the learning curve of the small laptop run, marked as a sample and not a result. No search for the best settings is made on it.
- **Rationale:** *TODO: add.* Proposed in the 010 spec and approved without comment. The reason given with the proposal: the sample is too small to choose settings well.

## D-108: The two-tower trains on Modal, on an L4 or an A10

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The full trainings run on Modal GPUs, not on the laptop. A job takes an L4 or, when none is free, an A10, which costs up to a quarter more. The reads go to a private Modal Volume, with numbers in place of user IDs.
- **Rationale:** The user finds 2 to 5 hours on the laptop too long. The user allowed the A10 after a job had waited about 17 minutes for an L4.

## D-109: The full training uses 12 months and 10 epochs

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** Reads of the last 12 months before the cutoff are training targets, for 10 epochs. This replaces the 6 months of D-102. It had the best Recall@200 for all scored readers in `validation`: 0.389, against 0.387 for 6 months and 10 epochs. For simulated visitors it was worse: 0.268 against 0.278. There was one seed and no intervals.
- **Rationale:** *TODO: add.* The rule was proposed in the 011 spec before the runs, and approved without comment. The reason given with the proposal: it is the same rule as for ALS (D-087). The user then approved the full training with these settings.

## D-110: The models without tags use the settings chosen with tags

- **Date:** 2026-12-28
- **Status:** Accepted
- **Decision:** The grid runs only with tags and genres. The models without them are trained with the winning settings, and get no search of their own.
- **Rationale:** *TODO: add.* Proposed in the 011 spec and approved without comment.

## D-111: The two-tower is the retriever that goes on

- **Date:** 2026-12-30
- **Status:** Accepted
- **Decision:** The retriever that goes on is the one with the best Recall@200 for all scored readers in `validation`. The two-tower would have lost if ALS or content had been ahead with a paired interval that excludes zero, and then the improvement round of D-008 would have been the user's choice. It won, with 0.387 against 0.275 for ALS, so there is no such round. Window B is reported and didn't decide. Feature 031 may still replace the winner by its own rules.
- **Rationale:** *TODO: add.* Proposed in the 012 spec and approved without comment. The reason given with the proposal: it is the same rule as for ALS (D-087) and the full training (D-109).

## D-112: The two-tower with tags is the main one

- **Date:** 2026-12-30
- **Status:** Accepted
- **Decision:** The version with tags and genres goes on. The version without them is reported next to it and isn't a candidate, although it does almost as well: 0.386 against 0.387 in `validation`.
- **Rationale:** *TODO: add.* Proposed in the 012 spec and approved without comment. The reason given with the proposal: it is the version that was designed. Dropping tags would make the model simpler and remove one of the exceptions to the no-future-data rule, at a small loss.

## D-113: The search index isn't saved

- **Date:** 2026-12-30
- **Status:** Accepted
- **Decision:** The FAISS index is built from the saved book vectors each time a model is loaded. Feature 018 decides what goes in the bundle.
- **Rationale:** *TODO: add.* Proposed in the 012 spec and approved without comment. The reason given with the proposal: building it takes about half a second.

## D-114: Search asks for more than 200 books and drops the reader's own

- **Date:** 2026-12-30
- **Status:** Accepted
- **Decision:** FAISS is asked for 200 books plus the size of the largest profile in the batch. Each reader's own books are then dropped, and the list is cut to 200. ALS and content keep their own search code.
- **Rationale:** *TODO: add.* Proposed in the 012 spec and approved without comment. The reasons given with the proposal: letting FAISS skip the own books is exact too, but took two to three times as long for many readers, and the lists of the baselines are already exact.

## D-115: The site shows the speed of the search on the laptop

- **Date:** 2026-12-30
- **Status:** Accepted
- **Decision:** The site gives the median time to search for one visitor, as measured on the laptop. It is the one exported number that changes from run to run.
- **Rationale:** *TODO: add.* Proposed in the 012 spec and approved without comment.

## D-116: Several points replace the simple tower only for a real gain

- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:** The model with several points per reader replaces the simple two-tower only if, on all scored readers of `validation` and with tags, its Recall@200 is at least 0.005 higher for everyone, the paired interval of that difference excludes zero, and the one for simulated visitors isn't entirely below zero. Window B is reported and doesn't decide.
- **Rationale:** The user chose the recommended rule, before the training. The reason given with the proposal: it asks for a real gain for everyone and no loss for visitors, and an interval alone isn't enough, because two seeds of the same model once differed by 0.003.

## D-117: The two-tower with eight points per reader goes on

- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:** By the rule of D-116, the two-tower with 8 points per reader is the retriever that 013 builds on, in the place of the simple one of D-111. In `validation` it gains 0.022 for everyone and 0.003 for simulated visitors. In window B it gains 0.012 and 0.002, and the order of the list gets slightly worse for simulated visitors.
- **Rationale:** It follows from D-116.

## D-118: Eight points, from a grid of 1, 2, 4 and 8

- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:** The number of points is the one with the best Recall@200 for everyone on a tenth of the `validation` readers: 0.411 with 8, against 0.402, 0.396 and 0.389 with 4, 2 and 1. All other settings are those of the simple tower. 8 was the largest number tried and the score was still rising, but the grid isn't extended. There was one seed.
- **Rationale:** *TODO: add.* The grid and the rule were proposed in the 031 spec and approved without comment. The reason given with the proposal: it is the same rule as in D-109.

## D-119: A book is scored by the reader's closest point, in training too

- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:** Training and search both score a book by the closest of the reader's points. ComiRec picks the point closest to the right answer first when it trains, and that isn't done here.
- **Rationale:** *TODO: add.* Proposed in the 031 spec and approved without comment. The reason given with the proposal: training as in ComiRec did worse in a small trial, 0.273 against 0.288.

## D-120: The gain is also reported by breadth of taste

- **Date:** 2026-12-31
- **Status:** Accepted
- **Decision:** Readers are split in thirds by how alike the descriptions of their last 50 books are, and the gain is reported for each. It doesn't decide anything. The thirds gained about the same, so the reason for trying several points isn't confirmed, and the site says so.
- **Rationale:** *TODO: add.* Proposed in the 031 spec and approved without comment. The reason given with the proposal: it tests the reason for the feature.

## D-121: Already-read books are left out of the ranker's training

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** With a short history, the retriever finds books that the reader had read but that it wasn't told about. Rankers don't see them in training. In the part used for tuning they stay, marked, and count as misses, as in D-083. The alternatives were to keep them with grade 0, or to search deeper so that every list has 200 unread books.
- **Rationale:** The user chose the recommended option. The reasons given with the proposal: they are 42% of the top 10 and hits are 4%, so with grade 0 they would teach a ranker that a very good match is a bad sign, and deeper lists would no longer be the ones the app makes.

## D-122: A ranker's short history is the favorites of a simulated visitor

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** The short histories of D-013 are the 5–7 favorites of D-018, and not 3–10 random books as in the training of the two-tower.
- **Rationale:** *TODO: add.* Proposed in the 013 spec and approved without comment. The reason given with the proposal: it is what the app will see.

## D-123: 120,000 readers are drawn to train rankers, 40% of them with a short history

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** The step draws 120,000 readers, so that the 100,000 or so of D-050 stay after those without a hit leave. 98,116 stayed. The share of short histories is 40% of the drawn readers.
- **Rationale:** *TODO: add.* Proposed in the 013 spec and approved without comment. The reasons given with the proposal: drawing 100,000 would leave about 82,000, and 40% is the share of the two-tower.

## D-124: One held-out part of window B serves for stopping, tuning and comparing rankers

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** The held-out part of D-012 is 20,000 readers who are never trained on. Each has two lists, one from the full history and one from 5–7 favorites, unless they have fewer than five favorites.
- **Rationale:** *TODO: add.* Proposed in the 013 spec and approved without comment. The reasons given with the proposal: the app serves visitors, while most results so far are for full histories. Scores on this part are slightly flattering, equally for all rankers, and window C gives the honest figure.

## D-125: Bulk imports in window B get grade 0

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** A candidate that the reader added in a bulk import in window B has grade 0 in the ranker's examples.
- **Rationale:** *TODO: add.* Proposed in the 013 spec and approved without comment. The reason given with the proposal: it is how the evaluation treats them (D-067), and they are few, less than one per list.

## D-126: The version without tags gets its own candidates

- **Date:** 2027-01-01
- **Status:** Accepted
- **Decision:** Both versions of the retriever, with and without tags and genres, get a set of examples with the same readers and histories.
- **Rationale:** *TODO: add.* Proposed in the 013 spec and approved without comment. The reason given with the proposal: every headline result is needed with and without tags, and the version without needs its own candidates.

## D-127: Which books share a series is a third exception to the no-future-data rule

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** The list of which books belong to the same series is used as it stood in late 2017, and the site discloses it. Hard rule 17 names it. This adds to D-007 and D-095. The alternative was to go without the features about series.
- **Rationale:** The user chose the recommended option. The reasons given with the proposal: both books were in the catalog before the cutoff, so the list can't reveal that a sequel is coming, and at worst somebody linked two existing books later.

## D-128: Books of a series are linked by their records

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** Two books are in one series when the records of their series IDs have the same name, description, note and counts. The IDs themselves can't be used, because every book has its own. The counts are from late 2017, so they only help to recognize a series and are never a feature. The number in a series comes from the title, and with two series only the first number is read.
- **Rationale:** *TODO: add.* Proposed in the 014 spec and approved without comment. The reason given with the proposal: the IDs link no two books. A few unrelated series with the same name and no description are merged.

## D-129: Five features are added to those of the design document

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** Rankers also get the reads of the last 3 months, the closeness to the nearest of the reader's books on the retriever's map, the average closeness to all of them, the rating of that nearest book, and the closeness by title and description.
- **Rationale:** The user chose the recommended option. The reasons given with the proposal: recent reads and closeness on the map helped in a small trial. Closeness by text didn't clearly help, and is there so that 017 can show what the content is worth.

## D-130: Features without a clear gain in the trial stay

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** Genres, tags, pages, year, and the reader's number of books and average rating stay among the features, although they showed no clear gain in a small trial. 017 reports what happens without them.
- **Rationale:** The user chose the recommended option. The reasons given with the proposal: they are in the design, cost nothing at serving, and one small trial with a stand-in for the ranker is thin evidence for dropping them.

## D-131: A ranker's full history is every catalog book read

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** Features about a full history use all the catalog books read before the cutoff, not the last 50 that the retriever uses. Books outside the catalog don't count.
- **Rationale:** *TODO: add.* Proposed in the 014 spec and approved without comment. The reasons given with the proposal: an author or series read long ago would otherwise look unknown, and a visitor can't pick a book outside the catalog.

## D-132: Features are saved as tables

- **Date:** 2027-01-02
- **Status:** Accepted
- **Decision:** `pipelines/ranker_features.py` saves the features of every candidate once. Rankers read them, and don't work them out again.
- **Rationale:** *TODO: add.* Proposed in the 014 spec and approved without comment. The reason given with the proposal: all rankers get the same numbers.

---

## Template

```markdown
## D-00X: Short title

- **Date:** YYYY-MM-DD
- **Status:** Accepted
- **Decision:** What was decided.
- **Rationale:** What the user gave, or *TODO: add.*
```
