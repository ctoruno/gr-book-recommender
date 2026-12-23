# Open questions

When a question is answered, record the decision in `docs/decisions.md` and remove it here.

## For the user

| # | Question | Default if unanswered | Needed by |
|---|---|---|---|
| Q1 | What name goes on the MIT license? | None. Ask. | 001 |
| Q2 | Which decisions need your own rationale? Entries marked `*TODO: add.*` will show on the public site. | Render them as they are | 002 |
| Q3 | Is the Netlify account on a credit-based plan or a legacy one? | Assume credit-based | 002 |
| Q4 | Which event-time rule, and which boundaries for windows A, B and C? | None. Decide from the 003 report. | 004 |
| Q5 | How should books with a missing language code be treated? | None. Decide from the 003 report. | 005 |
| Q6 | Should experiment settings live in YAML files under `configs/`, checked by Pydantic? The brief puts configuration in `config.py`, while the design document uses YAML. | Yes for experiments. `config.py` keeps paths and secrets. | 008 |
| Q7 | When evaluating on windows B and C, are the baselines refit? | No. All models train on window A. User histories and popularity counts run up to the start of the evaluated window. | 007 |
| Q8 | What is the user's own domain? | Stay on `netlify.app` | After launch |

## For other people

| # | Who | Question | Blocks |
|---|---|---|---|
| P1 | The dataset maintainers (contact on the dataset page) | Is a public, non-commercial demo acceptable under the "academic use only" terms? | Nothing (D-001). Sending it is optional. |

Draft for P1:

> **Subject:** Using the UCSD Book Graph in a non-commercial portfolio demo
>
> Dear Dr. Wan and Prof. McAuley,
>
> I'm building a book recommender on the UCSD Book Graph as a personal, non-commercial academic project, and I'd like to be sure it fits your terms.
>
> The project has a documentation site with aggregate results, and a small demo where visitors pick a few books and get ten recommendations. The demo shows titles, authors and short explanations. I don't publish the raw data, user records, book descriptions, embeddings or model weights, and I cite both papers.
>
> Is a public demo like this acceptable under the "academic use only" terms? If not, would any version of it be?
>
> Thank you for making the dataset available.

## Answered by a probe

| # | Question | Feature |
|---|---|---|
| V1 | How often is each date field missing, out of order or implausible, among rows with `is_read` true? | 003 |
| V2 | How common are bulk imports, where one user adds many books in a day? | 003 |
| V3 | How many reads fall in each year under each candidate event-time rule? | 003 |
| V4 | What share of books has no `language_code`, `work_id`, description or series? | 003 |
| V5 | Do the series records give a usable reading order? | 003 |
| V6 | How large are the raw and Parquet files, and do they fit with the Open Library dump in 150 GB? | 003 |
| V7 | Can `torch-rechub` models train with a softmax loss over each user's candidates? | 025 |
| V8 | How long does one neural trial take, and what will the benchmark cost? | 025 |
