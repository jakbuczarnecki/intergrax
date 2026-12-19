# T-IGX-181-A | restore green CI on development

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

Fix the red checks on `development` at `8cde53913` without weakening any gate:

- `ticket-governance` (PR #866, base `main`): `T-IGX-073-E` fails strict verification. Its `## Lifecycle state` value
  was a prose line the parser cannot read, and later appended records voided its historical-evidence exception.
  Migrate the ticket to mandate M-002 (T-IGX-178-A).
- `Regression gate / governance-fast`: failing tests in `tests/unit/governance/`. Tests that depended on live
  repository state become fixture-based so the fail-closed behaviour stays proven.

## Test contract

- `uv run python scripts/governance/verify_ticket_approvals.py --since origin/main`
- `uv run pytest` on the changed test modules under `tests/unit/governance/`.
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-181-A.md` (new)
- `governance/tickets/T-IGX-073-E.md`
- `tests/unit/governance/test_cursor_stop_guard.py`
- `tests/unit/governance/test_review_run.py`
- `tests/unit/governance/test_verify_rw_plan_phase_check3_pre_g2_gate.py`
- `tests/unit/governance/test_verify_rw_plan_phase_check3_op_b_closure03.py`

## Lifecycle state

in_progress

## Review

Independent review pending on the pull request.

Review: PASS @ a8c98a0f8507ee9df1da52d13dc6896c5e6830a3
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
