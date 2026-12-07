# T-IGX-200-A | AC-3 Phase 5 lifecycle E2E: compose the production authorities in the test

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Five tests of `test_ac3_phase5_production_lifecycle_e2e.py` failed on `missing package contract authority`
(blocks the review PASS of T-IGX-051-I). Test setup only: the shipped install path and the production agent platform
runtime already persist and read the authority. The requirement comes from `9e92e9376` (revision-bound contract
authority lifecycle); the test never declared the package contract nor installed its authority record.

Behind that first failure the test had drifted from later fail-closed rules: occupied-slot install refusal
(`3cd1e8921`, N+1 is now a real `upgrade_agent`), guarded OTLP (`c4e87f1af`), the A4-007 import allowlist
(`a766d2a7d`, the proof manifest is registered) and the strict host composition prerequisites, now supplied through
the reference production helpers. The injected readiness failure uses the authoritative artifact locator so that it
is the failure actually reached. No assertion is weakened and no product code or default changes.

## Test contract

- `uv run pytest tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py`

## Write set

- `tests/unit/applications/test_ac3_phase5_production_lifecycle_e2e.py`
- `governance/tickets/T-IGX-200-A.md`

## Out of scope

Product code, mandate-excluded paths, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ fe6b33e4522cbc600558796d235e753fc33c096c
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb
