# 001: Scaffold

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, the user can install the project with one command, run offline checks locally and in CI, and run a `doctor` command that says whether each outside system is reachable and what is missing if not.

## Context

This is the first code in the repository. It builds on the kit from feature 000.

- `docs/technical-plan.md`: §4 (layout), §5 (configuration and authentication), §8 (assumptions to verify in 001), §9 (testing)
- `docs/decisions.md`: D-003 (laptop first), D-004 (Modal budget), D-025 (rules enforced in code), D-033 (Python 3.12), D-037 (names and license), D-057 (name on the license), D-058 (`live` marker), D-059 (MLflow)

**There is one environment, and no UAT.** The kit marks tests against live systems `uat`, which suggests a separate environment. This feature renames the marker to `live`. Those tests still exist and still run by hand; only the name changes.

**MLflow replaces Weights & Biases (D-059).** This feature changes the documents, `.env.example` and `.gitignore`. MLflow itself arrives with the first model that needs it.

## Scope

- **Package:** `pyproject.toml`, `.python-version` (3.12), `uv.lock`, and an importable `src/grbookrec/`.
- **Dependencies**, limited to what this feature uses:
  - Runtime: `pydantic-settings`, `modal`
  - Development: `pytest`, `ruff`, `pyright`
- **`src/grbookrec/config.py`:** a `Settings` class with one setting, `GRBOOKREC_DATA_DIR` (default `./data`). It reads `.env` locally. Environment variables win over `.env`, and blank values count as unset. It has no Modal settings, because the Modal library reads its own.
- **`pipelines/doctor.py`:** run with `uv run python pipelines/doctor.py`. It makes three read-only checks and starts no Modal job:

  | System | Check |
  |---|---|
  | Modal | The client connects with the stored or environment token |
  | Dataset host | A `HEAD` request for `goodreads_books.json.gz` succeeds |
  | Open Library | A `HEAD` request for the latest editions dump succeeds |

- **Test setup:** `live` tests are excluded by default. A fixture in `tests/conftest.py` blocks connections to anything but the local machine, except in `live` tests. It needs no extra package.
- **CI:** `.github/workflows/ci.yml` runs lint, format check, type check and default tests on every push, on Ubuntu, with no secrets.
- **`LICENSE`:** MIT, with a note in `README.md` that it does not cover the dataset.
- **`README.md`:** a few lines covering what the project is, install, checks and `doctor`.
- **Marker rename:** `uat` becomes `live` in `AGENTS.md`, `docs/roadmap.md` and `docs/technical-plan.md`.
- **MLflow switch:**
  - Every W&B mention in `AGENTS.md`, `docs/roadmap.md` and `docs/technical-plan.md` is replaced or removed.
  - `WANDB_API_KEY` leaves `.env.example`.
  - `.gitignore` gains `mlflow.db`, `/mlruns/` and `/mlartifacts/`, and loses `/wandb/`.
- Nothing else in those documents changes, apart from the status updates in workflow step 9 and the results of the assumption checks below.

## Out of scope

- Downloading any dataset file (003)
- The docs site and its CI steps (002)
- The synthetic book graph (from 004)
- Adding `mlflow` as a dependency and tracking a first model (008)
- The metrics log file from Modal and the script that imports it into MLflow (011)
- Adding `torch`, `faiss-cpu`, `implicit` or other modeling packages as dependencies
- Empty folders or placeholder modules for later features
- Experiment settings in YAML (Q6, needed by 008)
- Any Modal app, GPU run or deployment

## Acceptance criteria

Tests live in `tests/acceptance/001-scaffold/`. All run offline unless marked.

**Configuration**

- **AC1:** Given no `.env` and no environment variables, when settings load, then the data folder is `./data`.
- **AC2:** Given a `.env` with blank values, as in a fresh copy of `.env.example`, when settings load, then the result is the same as in AC1.
- **AC3:** Given a value in both `.env` and the environment, when settings load, then the environment value is used.
- **AC4:** Given a `.env` that also holds names `Settings` doesn't define, such as `MODAL_TOKEN_ID`, when settings load, then they load without an error.

**Offline tests**

- **AC5:** Given a default test that connects to an outside address, when it runs, then it fails with a message saying network access is blocked. Connections to the local machine still work, because `asyncio` needs them on Windows.
- **AC6:** Given a test marked `live`, when `uv run pytest` runs, then the test is not selected. When `uv run pytest -m live` runs, then it is.

**Doctor**

- **AC7:** Given fake checks that all succeed, when `doctor` runs, then it prints one `ok` line per system and exits with code 0.
- **AC8:** Given one failing check, when `doctor` runs, then it still reports the other two, names what is missing or unreachable, and exits with code 1.
- **AC9:** Given no Modal token, when `doctor` runs, then the Modal line says to run `uv run modal setup`, and nothing prompts for input.
- **AC10:** Given a check whose error text contains the Modal token secret, when `doctor` prints the result, then the secret does not appear.
- **AC11** (`live`): Given valid Modal credentials on the laptop, when `doctor` runs, then all three systems report `ok`.

**Repository**

- **AC12:** Given `AGENTS.md`, `docs/roadmap.md` and `docs/technical-plan.md`, when they are searched for the word `uat`, then there are no matches.
- **AC13** `[manual]`: Push the branch and open the Actions tab on GitHub. The CI run for the latest commit is green, and its log shows lint, format, types and tests as separate steps.
- **AC14** `[manual]`: In the Modal dashboard, the workspace budget is $30 a month.
- **AC15:** Given the three documents in AC12 and `.env.example`, when they are searched for `W&B`, `wandb` or `Weights & Biases` in any letter case, then there are no matches.
- **AC16:** Given `mlflow.db`, `mlruns/` and `mlartifacts/` in the repository root, when git checks them, then all three are ignored.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work stays on `feature/001-scaffold`. The user merges. |
| 2 | Only names in `.env.example`. `Settings` holds no secrets, and AC10 tests that `doctor` never prints the Modal token secret. CI has no secrets. |
| 5, 6 | No data is downloaded or committed. `docs/reference/` is untouched, so the design brief still mentions W&B. |
| 7 | Tests use made-up keys and paths. |
| 8 | Not applicable: there are no earlier tests. |
| 9 | AC5 and AC6. |
| 10 | No ignore comments. |
| 11 | Only the packages listed in Scope, added with `uv add`, with `uv.lock` committed. |
| 12 | The user approved superseding D-035. Only its status line changes. |
| 13 | See Out of scope. Roadmap rows 004 and 022 change only the marker name. Rows 008 and 011 change only to place the MLflow work. |
| 14 | Not applicable: no analysis. |
| 15 | Not applicable: no dataset content is read. |
| 16 | `doctor` only connects to Modal. It starts no job. |
| 17, 18, 19, 20 | Not applicable: no features, windows or artifacts yet. |

## Assumptions to verify

Checked on 2026-12-23 while drafting:

- `goodreads_books.json.gz` and the Open Library editions dump both answer `HEAD` requests without a login.
- The Open Library editions dump is now 12.7 GB, not the "about 9 GB" in the technical plan. This matters for the disk budget in 003 and 020, not here.
- `modal` 1.7.1 installs and imports on this laptop with Python 3.12.
- MLflow 3.19.0 runs on this laptop with a SQLite database, and accepts metrics after the fact with their original steps and timestamps.

To check during implementation, with results recorded in `docs/technical-plan.md` §8:

- `implicit`, `faiss-cpu` and `torch` import and run on Windows, using `uv run --with` and without adding them as dependencies.
- The guard hook and gitleaks run on Windows, and the installed Claude Code supports the hook setting `onFailure` (2.1.295 or later).
- Modal accepts the user's credentials (AC11), and the Modal budget is set (AC14).

## Open questions

None. Q1 is answered: the MIT license names "Carlos A. Toruño Paniagua" (D-057).
