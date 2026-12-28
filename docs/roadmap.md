# Roadmap

Statuses: `done`, `next`, `planned`, `blocked`. Exactly one feature is `next`. Each feature needs an approved spec in `docs/specs/` before any code, except 000.

"Proven by" lists the main check. Everything runs offline on the synthetic book graph unless marked `live` (live system) or `[manual]`. No check requires one model to beat another (D-008).

## Phase 0: Foundation

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 000 | workflow-setup | done | This starting kit: agent instructions, guards, plan, roadmap and decision log | `CLAUDE.md` loads `AGENTS.md`, and both rulesets are active on GitHub `[manual]` |
| 001 | scaffold | done | `grbookrec` package, `config.py`, offline and `live` test setup, CI, MIT license, and a `doctor` command that checks Modal, the dataset host and Open Library | Default tests, lint and type checks pass in CI; a test that opens a network connection fails by default; `doctor` reports each system as ok or names what is missing (`live`) |
| 002 | docs-site | done | Astro + Starlight site seeded from the design document, status badges, narrative pages, run locally | Site check and build pass with no broken links |
| 003 | data-probe | done | Raw download with checksums, and a report on schemas, date fields, volume per year, language codes, work IDs and series | The report covers every item in "Answered by a probe" for 003 in `docs/open-questions.md`; a second download never overwrites a file; the committed report holds only schemas and aggregates |

**Stop after 003.** The user chooses the event-time rule, the A/B/C boundaries and the missing-language rule. Record them in `docs/decisions.md` before 004 starts.

## Phase 1: Data and baselines

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 004 | ingest | done | Raw JSON converted to Parquet on the laptop, with a data manifest | Converted synthetic files match their source rows and types; row counts match the probe on real data (`live`); peak memory stays under 24 GB `[manual]` |
| 005 | clean | done | Editions collapsed into works, normalized tags, English filter, positives | Two editions of one work become one work; to-read shelving is never a positive; removed shelves never appear as tags; the book file's rating snapshots never reach the output tables |
| 006 | temporal-split | done | Windows A, B and C, plus catalog, k-core and book aggregates as of each cutoff | Changing any interaction after a cutoff leaves every table for that cutoff unchanged; loading window C outside a reporting run raises an error |
| 007 | evaluation-harness | done | Recall@k, NDCG@k, MRR, coverage, bootstrap intervals, slices, metrics export, site results table, popularity baseline | Metrics match hand-computed examples; users with no hit score zero; exported JSON passes its schema and renders on the site |
| 008 | als-baseline | done | Implicit ALS trained on window A, with fold-in for user histories, tracked in MLflow | ALS recovers planted groups in the synthetic graph; a rerun with the same seed gives the same metrics |
| 009 | text-embeddings | done | Cached description embeddings and the content kNN baseline | Rerunning encodes nothing twice; a missing description gets a defined fallback; the whole catalog is encoded on the laptop, without a GPU `[manual]` |

## Phase 2: Retrieval

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 010 | two-tower-model | done | Book tower, user tower, loss, logQ, data loader, and training on a small laptop sample | Outputs have unit length; loss matches a hand-computed batch; logQ matches the simulated sampling rate; no history item is dated on or after its target; the model overfits a tiny batch |
| 011 | two-tower-training | next | One full training run on a Modal GPU, with a checkpoint, a metrics log file and a script that imports it into MLflow | A short run resumes from its checkpoint; an imported log matches the metrics in the file; the run manifest records seed, data version, code version and cost; the full run is approved first `[manual]` |
| 012 | retrieval-evaluation | planned | FAISS index, comparison with all baselines, slices, results with and without tags | Search returns the same top 200 as brute force; history books never appear in the results; the exported metrics include every baseline and slice |
| 031 | multi-interest-tower | planned | A user tower that gives each reader several points, trained and compared with the simple one under the same conditions | With one point per reader, search matches the ordinary top 200; merged results have no duplicates or history books; the choice between the two never uses window C; the report includes both, whichever wins |

031 runs after 012 and before 013. It was added later, so its number is out of order.

## Phase 3: Ranking

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 013 | ranker-dataset | planned | Window B candidates and graded labels from the frozen two-tower, with truncated histories | Labels match a hand-made example; no candidate is in the user's history; the share of short histories matches the config |
| 014 | ranker-features | planned | Point-in-time feature code in `grbookrec.features` | Changing data after the cutoff leaves features unchanged; training and serving paths give identical values for the same example; every feature works for a visitor with 5 books |
| 015 | lightgbm-ranker | planned | LightGBM LambdaRank, tuned on a held-out slice of window B, and the "sort by two-tower score" floor | Training is reproducible with a fixed seed; no user is in both the training and tuning slices; a saved model reloads with identical scores |
| 016 | reranking | planned | Exclusions, genre filter before retrieval, MMR, series and author caps, explanations | No input book or other edition appears; caps hold; a narrow genre still gives 10 books when the catalog has them; each explanation names one of the input books |
| 017 | end-to-end-evaluation | planned | First report on window C, ablations and SHAP | Metrics cover popularity, ALS, two-tower and the full pipeline; each use of window C is logged with its date and code version |

## Phase 4: App

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 018 | serving-bundle | planned | Versioned artifact folder with a manifest, and upload to a Modal Volume | Writing to an existing version fails; a bundle with a missing file or wrong checksum fails to load; the bundle holds no descriptions or user rows |
| 019 | serving-pipeline | planned | `grbookrec.serving.Pipeline.recommend` | 5 input books give 10 recommendations with reasons; results match the offline evaluation path; warm latency on the laptop is measured and reported |
| 020 | book-covers | planned | Open Library cover IDs for the served catalog | Matching works on a synthetic dump; an unmatched book gets the placeholder; the share of matched books is reported |
| 021 | api | planned | FastAPI app with `/health`, `/search` and `/recommend`, run locally | Invalid or oversized requests are rejected; rate limiting returns 429; responses contain only the allowed fields |
| 022 | api-deploy | planned | Public API on Modal, deployed from CI on merge | `/health` and `/recommend` answer on the public URL (`live`); other origins fail the CORS check (`live`); cold and warm latency are recorded |
| 023 | recommender-page | planned | `/app` page: search, pick 5–7 books, results, feedback buttons, loading and error states | Component tests cover each state against a fake API; the page works with a keyboard and on a phone-sized screen `[manual]` |
| 024 | demo-launch | planned | Site connected to Netlify, with branch deploys, and to the API, preset personas, citation and non-commercial notice | A visitor goes from the home page to 10 recommendations on the public site `[manual]`; every page shows the citation and notice |

## Phase 5: Neural benchmark

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 025 | neural-ranker-probe | planned | Check of `torch-rechub` with a custom softmax loss, plus measured time and cost per trial | One tiny model trains with both losses; the report gives a measured cost estimate for 027 and 028 |
| 026 | classical-benchmark | planned | Logistic regression, XGBoost and LightGBM under the shared protocol | All models read the same candidate file and get 20 trials per configuration; three seeds are recorded |
| 027 | feature-neural-rankers | planned | Wide & Deep and DeepFM | Same protocol checks as 026; the user approves the cost before the GPU runs `[manual]` |
| 028 | sequence-neural-rankers | planned | DIN and BST | Same protocol checks as 026; no history item is dated on or after the cutoff; the user approves the cost first `[manual]` |
| 029 | benchmark-report | planned | Eight-way comparison, the shipping decision, and a new bundle if the ranker changes | The choice uses window B results only; the report on window C is logged; paired intervals are exported |

## Phase 6: Portfolio

| # | Feature | Status | Delivers | Proven by |
|---|---|---|---|---|
| 030 | portfolio-packaging | planned | Home page results, model card, limitations, demo GIF, short README | Every docs page is marked Done or Future work; every number on the site comes from a metrics file; the README commands work from a fresh clone `[manual]` |
