# T-IGX-272-A | EC-09 / EC-12 / EC-23: record the exact blockers

Mandate: governance/mandates/M-003.yaml
Implementer session: local_0dc738d1-e908-4814-a40c-3b93f86c92de

## Scope

- One dated receipt naming what EC-09 corrections were delivered or verified and the exact blocker of the rest,
  plus the EC-12 and EC-23 blockers.

## Test contract

- `uv run python scripts/maintenance/check_dependency_ownership.py`
- `uv run pytest -p no:xdist tests/unit/test_dependency_governance.py`

## Write set

- `docs/project/maintainers/qualification/EC09_EC12_EC23_BLOCKER_RECEIPT.md`
- `governance/tickets/T-IGX-272-A.md`

## Out of scope

- Changing any finding status, impact, register, checklist or roadmap row.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
