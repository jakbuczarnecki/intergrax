# T-IGX-146-A | File Exchange acceptance tolerates foreign CI-only changes with a green gate

## Scope

`scripts/governance/file_exchange_accept.py` voids acceptance (`PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`, OPEN)
whenever any commit landing on `development` after the candidate touches a CI-defining path (`tests/`, `.github/`,
`pyproject.toml`, `uv.lock`, `conftest.py`, `scripts/{ci,docs,gates,governance,maintenance,qualification,release}/`).
With four roadmaps merging in parallel and merge freezes rejected by the Operator, a File Exchange cycle almost never
reaches ACCEPTED (EC-0012 was voided by PR #916 touching `tests/`).

This ticket lets a foreign change that touches only CI-defining paths stand, when it touches no SPEC write path, no
Verified (or derived) product path and no File Exchange trust anchor, and the push Regression gate is green on a
commit with P's exact product and CI content. Every other void stays exactly as today; the output lists the tolerated
paths, commits and gate run for auditors.

This changes a security control (acceptance verdict): Operator approval, a delegate signature from a separate session
and an independent audit are required before merge. The implementing session does not certify its own work.

Origin: orchestrator request 2026-12-05 (parallel merge goal: agents merge into `development` in parallel; the
checker must tolerate foreign test merges; no freezes).

Numbering: T-IGX-146-A was free on `origin/development` and in all PRs (`gh pr list --state all`) on 2026-12-05.

Write set: see the plan (`## Write set`).

## Plan digest

Plan digest: 3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083
Plan: governance/tickets/plans/PLAN_T-IGX-146-A.md

## Operator decisions needed

- **D-1** Approve the tolerance rule (a)-(d) and the gate-witness proof of (d) in the plan.
- **D-2** Trust anchors: File Exchange modules, tests, fixtures and workflow only (recommended, as requested), or also
  the Regression gate workflow and `scripts/ci/run_regression_gate_ci.py` (stricter, fewer tolerated cycles).

## Test contract

- `uv run pytest tests/unit/governance/test_file_exchange_accept.py tests/unit/governance/test_file_exchange_accept_foreign_ci.py -q`.
- `uv run ruff check` on the touched files.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Changes to `coordination/README.md`, the File Exchange contract and templates, `check_file_exchange.py`, the
Regression gate workflow, GitHub settings, merge rights, `intergrax/`, `agents/`, `applications/`.

## Approved

## Lifecycle state

plan_pending
