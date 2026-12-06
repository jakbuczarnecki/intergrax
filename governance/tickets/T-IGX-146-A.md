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

## Audit hardening

The independent audit of PR 924 (`T-IGX-146-A_AUDIT_REPORT.md`, PR 937) failed on F-1. The orchestrator decided the
following after the audit. These anchor extensions are stricter than D-2:

- **F-1:** the whole `.github/workflows/` directory is a trust anchor, so a decoy workflow named "Regression gate"
  voids acceptance. When a run record carries `workflowPath`/`path`, the "Regression gate" counts only for
  `.github/workflows/unit-tests.yml`.
- **F-2:** all of `scripts/ci/` is a trust anchor, not only `run_regression_gate_ci.py`. Residual: `tests/conftest.py`
  and the `pyproject.toml` pytest settings stay tolerated CI-defining paths. While `tests/` is tolerated, they cannot be
  anchored.
- **N-3:** introducing commits are computed per commit (`git diff-tree`), so the tolerated paths are no longer passed
  on the command line.
- **N-1:** the CI-defining set misses gate inputs such as `testing_support/`, `fixtures/`, `scripts/codemods/`,
  `scripts/public_adoption/` and `.python-version`. This existed before this ticket and goes to a follow-up ticket.

## Approved

Approved: operator-delegate @ 2026-12-05T10:54:28+01:00
Delegation: governance/tickets/T-IGX-146-A.md@35561905e566daa66586f1cee6aae680567c0e2d
Delegate session: local_69776bbd-74c4-42fc-b343-480ff019d33e

Implementer session: local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Designated session: an independent signing session started by the orchestrator. Scope: record the granted approval of
the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

Operator decision (given 2026-12-05 to the orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`, asked "Do you approve all three plans and decisions per the recommendations?", the question covering T-IGX-145-A (digest e5c41bad6f66821c248d73db072ed15751753dd602fe1f785e8539cf9e5f46c1), T-IGX-146-A (digest 3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083) and T-IGX-147-A (digest 5816f2b50562d17981d5ba580ae1cbbe78ed5ced18cc8bad43b64ffd58808b33); the Operator answered (labelled English rendering: "Yes, I approve."). The designated session recomputed the plan digest of T-IGX-146-A (3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083) at ticket@35561905e (PR 924) and it matches the approved digest.

Decisions approved: D-1 yes (tolerance rule (a)-(d) and the gate-witness proof of (d)); D-2 = the stricter variant: the Regression gate workflow and scripts/ci/run_regression_gate_ci.py are also File Exchange trust anchors.

R-2 attestation supplied by the designated session (`local_69776bbd-74c4-42fc-b343-480ff019d33e`):

> I am a newly started agent session, `local_69776bbd-74c4-42fc-b343-480ff019d33e`, dedicated solely to recording the Operator's granted approval of the T-IGX-146-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Lifecycle state

plan_approved
