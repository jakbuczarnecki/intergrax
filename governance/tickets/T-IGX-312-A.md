# T-IGX-312-A — EC-19 strict GCA result: smoke repair and qualification record

Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

Repair the strict GCA host smoke fixture, which does not configure the post-run governance stores that
strict composition requires, then record the R19 elements on a named revision as evidence or exact blockers.

## Test contract

`uv run pytest applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py -q`

## Write set

- `governance/tickets/T-IGX-312-A.md`
- `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec19/EC19_RECORD.md`

## Out of scope

Product code changes, roadmap edits, A4-040, ARCH-FREEZE-held items, Operator-reserved decisions.

## Lifecycle state

quality_gate

## Review

Pending.
