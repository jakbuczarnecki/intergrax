# T-IGX-243-A — EC-17 W2 item replay and EC probe records

- Mandate: governance/mandates/M-003.yaml
- Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc
- Lifecycle state: quality_gate

## Scope

Preregister one hashed pytest probe per EC-17 W2 item (`EQO-W2-01..13`), run them and the WB01-WB12
probes at a named revision, and record the outcome of each item as evidence or an exact blocker.

## Test contract

`uv run pytest tests/unit/qualification/test_ec_evidence_reuse.py -q`

## Write set

- governance/tickets/T-IGX-243-A.md
- scripts/qualification/ec_evidence_reuse.py
- tests/unit/qualification/test_ec_evidence_reuse.py
- docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/w2-01..w2-13/RUN_MANIFEST.json
- docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec17/

## Out of scope

Product code changes, A4-040, ARCH-FREEZE-held items, Operator-reserved decisions.

## Review

Pending.
