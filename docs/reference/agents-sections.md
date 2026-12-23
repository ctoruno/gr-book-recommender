<!--
Kickoff Appendix A: standard AGENTS.md sections.
Copy the four sections below into AGENTS.md unchanged unless the kickoff brief says otherwise.
The decision entry template at the end goes at the bottom of docs/decisions.md, not in AGENTS.md.
-->

## Workflow: one feature at a time

Know the whole plan, build one feature, prove it works, stop. Never start the next feature in the same run.

1. **Orient.** Read `docs/roadmap.md`. Work only on the feature marked `next`, or the one the user names. Read `docs/technical-plan.md` for context, not as a task list.
2. **Check the spec.** The feature needs `docs/specs/NNN-<name>.md` with `Status: Approved`. If it is missing or `Draft`, write or refine it from `docs/specs/_template.md`, then stop and ask for approval.
3. **Plan.** Propose a short plan: files to touch, tests to write, what stays out of scope. Wait for the user's go-ahead before writing code.
4. **Tests first.** Write tests from the acceptance criteria in `tests/acceptance/NNN-<name>/`. Run them and confirm they fail for the right reason.
5. **Implement.** Work on branch `feature/NNN-<name>`. Make the smallest change that satisfies the criteria. Do not touch code belonging to other features.
6. **Verify.** Run the acceptance tests, the full test suite, lint, and type checks. Report the exact commands and results.
7. **Independent review.** Run the `spec-reviewer` subagent, giving it only the spec path and the branch name. Do not pass it your plan, reasoning, or summary. Fix any `Verdict: fail` before handing off, or explain why it is wrong.
8. **Hand off and stop.** Report:
   - What changed (files, migrations)
   - How the user can verify it manually
   - Skipped: work left undone, and why
   - Unsure: assumptions the user should check
   - Follow-ups discovered
   - The reviewer's verdict

   Then stop. Do not begin the next feature.
9. **After the user confirms it works.** On the feature branch, mark the feature `done` in `docs/roadmap.md`, mark the next one `next`, and record any non-obvious choice in `docs/decisions.md`. Then open the PR.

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

---

<!-- Decision entry template: goes at the bottom of docs/decisions.md. -->

## Template

```markdown
## D-00X: Short title

- **Date:** YYYY-MM-DD
- **Status:** Accepted
- **Decision:** What was decided.
- **Rationale:** What the user gave, or *TODO: add.*
```
