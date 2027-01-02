# AGENTS.md

## Project

`gr-book-recommender` is a hybrid book recommender built on the UCSD Goodreads Book Graph. A two-tower network retrieves about 200 candidates, and a learning-to-rank model re-orders them. Visitors pick 5–7 books they love and get explained recommendations. A public documentation site grows with each feature.

It is a one-shot project for a personal academic portfolio, not a production system. Prefer the simplest thing that is correct and reproducible.

## Where things live

| Path | Contents |
|---|---|
| `docs/roadmap.md` | Feature order and status. Start here. |
| `docs/technical-plan.md` | Architecture and context. Not a task list. |
| `docs/specs/` | One spec per feature, from `_template.md` |
| `docs/decisions.md` | Decision log, the only source. Internal: the site doesn't show it. |
| `docs/open-questions.md` | Unanswered questions, by who answers |
| `docs/reference/` | Original attachments, read-only. Background only: where they disagree with `docs/decisions.md` or `docs/technical-plan.md`, those win. |
| `src/grbookrec/` | Shared package, used by training and serving |
| `pipelines/` | Command-line entry points |
| `api/` | FastAPI app, deployed on Modal |
| `site/` | Astro + Starlight site. Local until feature 024 connects it to Netlify. |
| `tests/acceptance/NNN-<name>/` | Acceptance tests, one folder per feature |
| `data/` | Local data, gitignored. `data/raw/` is read-only once downloaded. |

Folders appear as features create them.

## Stack

- **Python 3.12**, managed by `uv`: Polars, DuckDB, PyTorch, FAISS, LightGBM, `implicit`, FastAPI
- **Site:** Node 22.23.4 or later, Astro 7, Starlight, React, TypeScript 6
- **Compute:** the user's laptop first (Windows 11, Core Ultra 7 268V, 32 GB RAM, about 100 GB free disk, no dedicated GPU). Modal is only for GPU runs and hosting the API.
- **Experiment tracking:** MLflow, for all model training, in a local SQLite database on the laptop. Logs from Modal GPU runs are imported afterwards.

## Hard rules

Rules 1–14 come from the kickoff brief. Rules 15–20 come from the kickoff interview.

**Version control**

1. Never commit to `main`; all work goes through pull requests. The one exception is the bootstrap commit of this kit, which the user makes.
2. No secrets in code, logs, traces, fixtures or commits. `.env` is gitignored, and `.env.example` holds variable names only.
3. Never merge a pull request; the user merges.
4. Never force-push or rewrite history on a branch that has been pushed.

**Data**

5. Never modify raw input data or files in `docs/reference/`. Write derived outputs somewhere else.
6. Never commit data files or large outputs unless the spec lists them.
7. No real personal or confidential data in tests or fixtures. Use synthetic or anonymized data.

**Tests and quality**

8. Never skip, delete or weaken a test to make it pass. If a test is wrong, say so and stop.
9. The default test suite makes no network calls. Tests against live systems are marked and excluded from the default run.
10. Never silence lint or type errors with ignore comments unless the spec allows it, and explain each one.

**Dependencies**

11. Add no dependency that the approved plan doesn't name. Add it with `uv add`, and commit `uv.lock`. In `site/`, use `npm install` and commit `package-lock.json`.

**Process**

12. Never edit an approved spec or an existing decision entry without the user's approval.
13. Never work on anything outside the current feature.

**Analysis**

14. Fix random seeds and record data versions, so results can be reproduced.

**This project**

15. Never publish or commit raw dataset files, user-level records, book descriptions, embeddings or model weights. This covers the site, the API and the repository.
16. Never start a GPU job without the user's go-ahead for that run. Give a cost estimate when asking.
17. Every count, average, filter and feature used for a time window comes only from interactions before that window starts. Shelf tags, titles and descriptions, and which books share a series, are the only exceptions, and they must be disclosed wherever results appear.
18. Never use window C to choose a model, feature or setting. It is for reporting only.
19. Define each feature once in `grbookrec.features`, and use it in both training and serving. Never add a feature that serving can't compute for a visitor with 5–7 books.
20. Never overwrite a published artifact version. Create a new one.

### What enforces the rules

| Rules | Enforced by |
|---|---|
| 1, 3, 4 | GitHub rulesets, `.claude/hooks/guard.py`, `no-commit-to-branch` in pre-commit |
| 2 | gitleaks in pre-commit, `.gitignore`, `.claude/settings.json` |
| 5 | `.claude/settings.json`; the download step refuses to overwrite (feature 003) |
| 6 | `.gitignore`, file-size check in pre-commit |
| 9 | Pytest configuration (feature 001) |
| 11, 12, 16 | Approval prompts from `.claude/settings.json` and `guard.py` |
| 15, 17, 18, 19, 20 | Tests and code guards in features 005, 006, 013, 014, 018 and 021 |
| 7, 8, 10, 13, 14 | `spec-reviewer` and the user's review |

If a guard blocks you, don't look for a way around it. Say what was blocked and stop.

## Commands

| Task | Command |
|---|---|
| Install | `uv sync` |
| Default tests (offline) | `uv run pytest` |
| Live tests | `uv run pytest -m live` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Type check | `uv run pyright` |
| Site: install | `npm ci --prefix site` |
| Site: preview locally | `npm run dev --prefix site` |
| Site: preview the finished build, with search | `npm run preview --prefix site` |
| Site: check and build | `npm run check --prefix site`, then `npm run build --prefix site` |
| Site tests, after a build | `uv run pytest -m site` |

The Python commands work from feature 001 and the site commands from feature 002. Commands must work on Windows natively, so write scripts in Python, not shell.

## Code style and conventions

- Double quotes; type hints on public functions.
- Configuration uses `pydantic-settings` in `src/grbookrec/config.py`: `.env` locally, environment variables in production.
- Specs are `docs/specs/NNN-<name>.md`, and branches are `feature/NNN-<name>`.
- Live-system tests are marked `live`.
- Default test inputs are a small, seeded, synthetic book graph and fake models. Never record real dataset rows as fixtures.
- Pipeline steps are scripts with explicit inputs, outputs and a seed. Notebooks are for exploration only and never produce artifacts.
- **Docs are part of done.** From feature 002 on, a feature isn't ready to hand off until its site page says what was done, the results, and what didn't work.
- **Metrics come from files.** Pipelines export metrics JSON to `site/src/data/`, the spec lists each file, and the site renders it. Never type a result into a page.
- **A modeling feature is done when it is correct, reproducible and reported, not when it wins.** Acceptance criteria never require one model to beat another.
- **Superseding a decision** is the only change allowed to an old entry: its status line, with the user's approval.
- **Reviewing site work:** the user reviews it locally before anything is committed. From feature 024 on, the Netlify branch deploy is also checked after the push, before the PR.

## Workflow: one feature at a time

Know the whole plan, build one feature, prove it works, stop. Never start the next feature in the same run.

**Never commit or push before step 9.** Until the user has said the feature works and it is marked `done`, all work stays uncommitted on the feature branch. Approving a spec or a plan is not permission to commit.

1. **Orient.** Read `docs/roadmap.md`. Work only on the feature marked `next`, or the one the user names. Read `docs/technical-plan.md` for context, not as a task list.
2. **Check the spec.** The feature needs `docs/specs/NNN-<name>.md` with `Status: Approved`. If it is missing or `Draft`, write or refine it from `docs/specs/_template.md`, then stop and ask for approval.
3. **Plan.** Propose a short plan: files to touch, tests to write, what stays out of scope. Wait for the user's go-ahead before writing code.
4. **Tests first.** Write tests from the acceptance criteria in `tests/acceptance/NNN-<name>/`. Run them and confirm they fail for the right reason.
5. **Implement.** Work on branch `feature/NNN-<name>`. Make the smallest change that satisfies the criteria. Do not touch code belonging to other features.
6. **Verify.** Run the acceptance tests, the full test suite, lint, and type checks. Report the exact commands and results.
7. **Independent review.** Run the `spec-reviewer` subagent, giving it only the spec path and the branch name. Do not pass it your plan, reasoning, or summary. Fix any `Verdict: fail` before handing off, or explain why it is wrong.
8. **Hand off and stop.** Report:
   - What changed (files, migrations)
   - How the user can verify it manually, on the laptop
   - Checks that can only run after the push, such as CI and, from 024 on, the branch deploy
   - Skipped: work left undone, and why
   - Unsure: assumptions the user should check
   - Follow-ups discovered
   - The reviewer's verdict

   Then stop, with nothing committed. Do not begin the next feature.
9. **After the user confirms it works.** On the feature branch, mark the feature `done` in `docs/roadmap.md`, mark the next one `next`, and record any non-obvious choice in `docs/decisions.md`. Only then commit and push. Check CI and, for site work from 024 on, the branch deploy. If one fails, fix it and get the user's confirmation again before the next commit. Then open the PR.

## Delegating to subagents

### `scout`: searching and long reads

- Delegate broad codebase searches and long log or documentation scans to the `scout` subagent.
- Read directly any file you will edit, the current spec, and anything covered by a hard rule.
- Treat its "not found" or "none exist" as unconfirmed until checked.

### `spec-reviewer`: independent review

- Run the `spec-reviewer` subagent after verification and before handing off (workflow step 7).
- Give it only the spec path and the branch name, never your plan, reasoning or summary.
- Fix any `Verdict: fail` before handing off, or explain why it is wrong. Report the verdict either way.
- `scout` does not replace this review.

## Decision log

- Record every design or methodology decision in `docs/decisions.md`: changing a default, choosing between code and docs when they disagree, adopting or rejecting an approach.
- Append a new numbered entry (D-001, D-002, …) using the template at the bottom of the file. Never edit an old entry; supersede it with a new one and set the old one's status to "Superseded by D-00X".
- Record only the rationale the user gave. If none was given, write `*TODO: add.*` rather than inventing one.

## Working principles

### 1. Think before coding

Don't assume. Don't hide confusion. Surface tradeoffs.

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them. Don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity first

Write the minimum code that solves the problem, with nothing speculative.

- No features beyond what was asked.
- No abstractions for single-use code.
- No flexibility or configurability that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical changes

Touch only what you must. Clean up only your own mess.

- Don't improve adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it. Don't delete it.
- Remove imports, variables and functions that your changes made unused.
- Don't remove pre-existing dead code unless asked.

Every changed line should trace directly to the user's request.

### 4. Goal-driven execution

Define success criteria. Loop until verified.

- "Add validation" becomes "Write tests for invalid inputs, then make them pass".
- "Fix the bug" becomes "Write a test that reproduces it, then make it pass".
- "Refactor X" becomes "Ensure tests pass before and after".

For multi-step tasks, state a brief plan:

```text
1. [Step] -> verify: [check]
2. [Step] -> verify: [check]
3. [Step] -> verify: [check]
```

