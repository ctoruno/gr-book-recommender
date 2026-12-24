# 002: Docs site

**Status:** Approved

<!-- Draft -> Approved. Only the user sets Approved. -->

## Goal

After this feature, anyone can open a public site that teaches how the recommender is being built and why each step is done that way, and shows which parts are planned, in progress or done. Later features have a page to report on, and the user can review site changes on the laptop before anything is committed.

## Context

- `docs/technical-plan.md`: §4 (layout), §5 (Netlify), §6 (Site), §8 (assumptions to verify in 002)
- `docs/decisions.md`: D-002 (what is never published, footer notice), D-021 (skip builds), D-028 (one decision log, partly replaced here), D-029 (branch deploys), D-031 (site tooling), D-032 (docs are part of done), D-034 (site address), D-038 (Astro + Starlight), D-056 (Netlify)
- `docs/reference/book-recommender-design-brief.md`: §2 (Phase 0), and the sections each page is seeded from

**The site does not publish the decision log.** The user wants a narrative instead: a professor-like explanation of why the project does what it does. This changes D-028, the roadmap row for 002 and the site section of the technical plan. `docs/decisions.md` stays the internal record. It can still be read on GitHub, because the repository is public (D-009).

**The design document is out of date in places.** It describes Weights & Biases, a package called `bookrec`, pipelines that run on Modal, a `current` artifact folder and covers looked up by ISBN. Pages follow the decision log and the technical plan wherever they differ.

## Scope

### Site

- **`site/`**: an Astro + Starlight project with `package.json`, `package-lock.json`, `tsconfig.json`, `astro.config.mjs` and `.nvmrc`. Its address is `https://gr-book-recommender.netlify.app`.
- **Dependencies**, all development-time, limited to: `astro`, `@astrojs/starlight`, `@astrojs/check` and `typescript` (version 6). React arrives with the first component that needs it.
- **Scripts:** `dev`, `check` and `build`, matching the commands in `AGENTS.md`, and `preview`, which serves the finished build. Search only works on a finished build.

### Pages

| Route | Seeded from | First status |
|---|---|---|
| `/` | Pitch, architecture diagram, list of pages with their status | None |
| `/docs/overview/` | §1.1, §1.2, technical plan §1–§3 | In progress |
| `/docs/data/` | Steps 1.1–1.3 | Planned |
| `/docs/retrieval/` | Steps 1.4–1.9 | Planned |
| `/docs/ranking/` | Phase 2 | Planned |
| `/docs/app/` | Phase 3 | Planned |
| `/docs/deployment/` | Phase 4, plus how this site is built and deployed | In progress |
| `/docs/glossary/` | Appendix A | Done |
| `/docs/references/` | Appendix C | Done |

- **Status:** `Planned` means nothing on the page is built, `In progress` means some of it is, and `Done` means all of it is. It is set once, in the page's `sidebar.badge`. The sidebar, the page title and the home page all read it from there.
- **Architecture diagram:** one inline SVG with a text alternative. It needs no Mermaid dependency and no JavaScript.
- **Footer on every page:** the two dataset citations (Wan & McAuley 2018; Wan et al. 2019), a non-commercial notice, "Not affiliated with Goodreads", and a link to the repository. D-002 asks for the first two, and the site is public from this feature on, so they don't wait for 024.
- **Glossary and references** are carried over in full, with outdated entries corrected.

### Narrative

The six pages from overview to deployment are written as a course, not as reference notes:

- **Voice:** a professor walking a student through the project, in plain sentences, using "we".
- **Reader:** someone who knows basic machine learning but has never built a recommender. Terms link to the glossary the first time they appear.
- **Each major choice** answers four questions in prose: what problem we face, what the options are, what we choose and why, and what that choice costs us.
- **Order:** the pages read in sequence, and each ends by leading into the next.
- **Reasons** come from the design document, the technical plan and the decision log. The text explains the technical argument. It never invents a personal motive for the user, and it doesn't mention decision numbers or the kickoff interview.
- **Unbuilt work** is described as a plan. No page reports or implies a result.

A sample of the voice, for the page on data:

> Suppose we shuffle all the reads and hide a fifth of them for testing. It is the first thing most of us learn to do, and here it would quietly ruin the experiment. The model would train on what a reader did in 2017, and then be asked to "predict" what they did in 2016. It would look brilliant, because it had already seen the future. So we cut by date instead: learn from the past, test on what came after. The price is that our scores will look worse. They will also be true.

### Deployment and CI

- **`site/netlify.toml`:** the build command and the publish folder. The base directory, `site`, is set in the Netlify dashboard.
- **Skipping builds (D-021):** no custom rule. The site renders nothing from outside `site/`, and Netlify already skips a build when nothing in the base directory changed.
- **CI:** a `site` job in `.github/workflows/ci.yml` runs `npm ci`, the check, the build and the site tests. The Python job doesn't change.

### Tests and documents

- **Site tests** are Python tests that read `site/dist`. They carry a new `site` marker and stay out of the default run, because they need a build first. Without a build they fail and name the command to run. They don't skip.
- **`docs/decisions.md`:** a new entry, D-060, records that the site explains the reasoning as a narrative and doesn't render the log, and that the log stays the only record of decisions. D-028's status line changes to "Superseded by D-060". Approving this spec approves that change.
- **`docs/roadmap.md`, row 002:** "decision log page" becomes "narrative pages", and the check that every decision is rendered is removed.
- **`docs/technical-plan.md`:** §6 no longer describes a decision log page or a rule that watches it. In §8, the two assumptions for 002 are updated with what was found.
- **`docs/open-questions.md`:** Q2 is removed, because the entries won't show on the site.
- **`AGENTS.md`:** the row for `docs/decisions.md` no longer says the site renders it, and the command table gains `uv run pytest -m site` and the preview command. At the user's request, the workflow now says that nothing is committed or pushed until the user has confirmed the feature works and it is marked `done`. `.claude/agents/spec-reviewer.md` reviews uncommitted work to match, and D-061 records the change.
- **`README.md`:** a link to the site, and the site commands.

## Out of scope

- A decision log page
- A journal page
- The `/app` page and any React code (023)
- Results tables, metrics JSON and charts (007)
- Presets, "Try the demo" and the API connection (023, 024)
- Rendering the roadmap or the specs on the site
- API reference (021)
- An own domain (Q8), analytics, comments, a custom theme
- Making CI a required check in the GitHub ruleset

## Acceptance criteria

Tests live in `tests/acceptance/002-docs-site/`. Those marked `site` need a build and make no network calls.

**Pages**

- **AC1** (`site`): Given a finished build, then every route in the table above exists, and so does a 404 page.
- **AC2** (`site`): Given a finished build, when every internal link and asset path in every page is followed, then each target file exists, and each `#fragment` matches an element on its target page. This covers the home page, footer and sidebar.
- **AC3:** Given made-up pages with one link to a missing page and one to a missing fragment, when the same link check runs, then it reports both.
- **AC4** (`site`): Given the eight docs pages, then each shows one of the three statuses beside its title, and the sidebar and the home page show the same one.
- **AC5** (`site`): Given any built page, then its footer has both citations, the non-commercial notice, the Goodreads disclaimer and the repository link.
- **AC6** (`site`): Given a finished build, then there is no decision log page, and no page contains a decision number such as `D-028`, `TODO` or "kickoff interview".
- **AC7** (`site`): Given any built page, when it is searched for `W&B`, `wandb`, `Weights & Biases`, `yourdomain` or the package name `bookrec`, then there are no matches.
- **AC8** `[manual]`: Read the six narrative pages in order in the local preview. Each major choice says what the problem is, what the options are, what we chose and why, and what it costs. The voice matches the sample above, and nothing claims a reason the user doesn't hold.

**Deployment and CI**

- **AC9:** Given the default run, `uv run pytest`, then no `site` test is selected. Given `uv run pytest -m site`, then they are.
- **AC10** `[manual]`, after the push: Open the Actions tab on GitHub. The `python` and `site` jobs are both green.
- **AC11** `[manual]`, after the push: Connect the repository to Netlify with base directory `site`, and turn on branch deploys for `feature/*`. The branch deploy loads, and its log shows the build was not skipped.
- **AC12** `[manual]`: In the local preview, check the home page and two docs pages on a phone-sized screen, in light and dark mode, and with the keyboard only. Text is readable, nothing overflows, and search finds "logQ".
- **AC13** `[manual]`: After the merge, `https://gr-book-recommender.netlify.app` loads the home page.

## Safety checks

| Rule | How this feature follows it |
|---|---|
| 1, 3, 4 | Work stays on `feature/002-docs-site`. The user merges. |
| 2 | The site needs no secret. The Netlify connection is made in its dashboard, and no token enters the repository. |
| 5 | `docs/reference/` is only read. |
| 6 | No data files. `site/dist` and `node_modules` are ignored by git. |
| 7 | Test pages are made up. |
| 8 | No existing test changes. |
| 9 | Site tests only read local files, and the network block still applies to them. |
| 10 | No ignore comments. |
| 11 | Only the four packages in Scope, added with `npm install`, with `package-lock.json` committed. |
| 12 | Only D-028's status line changes, with the user's approval. D-060 and D-061 are new entries. |
| 13 | See Out of scope. |
| 14 | Not applicable: no analysis. |
| 15 | Pages describe the dataset and its schema. They hold no rows, descriptions, embeddings or weights. |
| 16 | No GPU job. |
| 17, 18, 19, 20 | Not applicable: no features, windows or artifacts yet. The pages explain these rules as they are in `AGENTS.md`, including the shelf-tag exception. |

## Assumptions to verify

Checked on 2026-12-23 with a throwaway prototype outside the repository, on the Windows laptop with Node 26.15.0:

- Astro 7.5.3, Starlight 0.43.4, `@astrojs/check` 0.9.12 and TypeScript 6 install together, and the check and build pass. The five-page prototype built in about 6 seconds.
- `/`, `/app/` and `/docs/...` work side by side in one Starlight site. Docs files go in `site/src/content/docs/docs/`, which is Starlight's documented way to use a subpath.
- A status set in `sidebar.badge` can also be shown beside the page title and on the home page.

To check during implementation:

- Netlify's built-in rule builds the first deploy of a new branch (AC11). Its documentation doesn't say. If it skips that build, a small custom rule fixes it: always build when `CACHED_COMMIT_REF` equals `COMMIT_REF`. That rule worked in a local simulation.
- The name `gr-book-recommender` is free on Netlify. If it isn't, the user picks another.
- Netlify accepts the Node version in `.nvmrc`.

## Open questions

None. The user chose a narrative over a decision log page, approved the voice, set the site name and skipped the journal.
