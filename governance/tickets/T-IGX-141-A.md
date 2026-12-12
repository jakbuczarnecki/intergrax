# T-IGX-141-A | TENANT-X R1 repair: restore the lost sandbox tenant mechanism registration

## Scope

TENANT-X repair for the TEN-IDENTITY and TEN-FINAL nodes blocking II-W0-05 (T-IGX-079-E) rows 1-2. Restore in the R1
authority resolutions the `mint_positive::wire_application_environment` registration made under T-IGX-051-A
(`f3106110a`) and dropped by merge `4d339bc21`. Test-support only; zero product code.

Origin: Operator chat statement relayed by the orchestrator session on 2026-12-05, verbatim: "Zgoda na ticket
naprawczy TENANT-X dla TEN-IDENTITY/TEN-FINAL". It authorizes opening this ticket; it is not plan approval.

Write set: `tests/qualification/tenant_x/_r1_authority_resolutions.py`, this ticket and its plan.

## Plan digest

Plan digest: 94dcae4252f0a7cd4a0fd3f39542362186681be1c2ef8a6cec4b168dded54bb0
Plan: governance/tickets/plans/PLAN_T-IGX-141-A.md

## Approved

Approved: operator @ 2026-12-05T06:01:24Z (Operator chat reply verbatim "Zatwierdzam 141-A" in the orchestrator session, relayed to and transcribed by the ticket session, which also implements; user turn confirmed by reading that session transcript; Plan digest 94dcae4252f0a7cd4a0fd3f39542362186681be1c2ef8a6cec4b168dded54bb0; scope: this plan only)

## Test contract

- The four nodes listed in the plan pass in one pytest process.
- `uv run pytest tests/qualification/tenant_x`: no node that passes at the base turns red.
- `ruff check` and `ruff format --check` on the changed file.
- `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

Product code, classifiers and AST rules, test assertions, ENT-A-PRD-01, EVOL-X, dependencies, environment, gate records,
register rows, TENANT-X or II-W0-05 acceptance.

## Checkpoint

Implementation commit `52451bee9`, base `b800d72c684097ecb7ae8259395b0e8efc7d158f`, 2026-12-05:

- four plan nodes in one pytest process: 4 passed;
- `uv run pytest tests/qualification/tenant_x`: 213 passed;
- `ruff check` and `ruff format --check` on the changed file: clean;
- `uv run python -m scripts.governance.igx_gov ticket`: exit 0, `PASS push-fast`, `igx_gov ticket: OK`.

Notes: the approved plan names one commit; the branch carries the ticket opening, the repair and this checkpoint
separately. Code check for plan step 3: without a configured sandbox host `resolve_hosted_sandbox_session` returns no
session, so a lab-only session opens only when wiring does not fail closed. Not G6, not II-W0-05 acceptance.

## Lifecycle state

quality_gate
