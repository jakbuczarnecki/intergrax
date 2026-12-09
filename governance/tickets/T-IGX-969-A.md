# T-IGX-969-A | AHE-W7 decision package D1-D8 and W7/W8 readiness tooling

Mandate: governance/mandates/M-004.yaml
Implementer session: local_ce9fc5e5-e7fc-4dda-9880-59b5710401c1

## Scope

Offline preparation for the reserved W7 decisions: correct stale statements in the W7 protocol proposal, add a
power analysis command to the AHE-W7 tooling, record dependency readiness, cost and the D1-D8 decision package,
and anchor the W8 consumer-wiring gap with a test. Synthetic and offline only: no paid experiment, no provider
call, no measured W7 run, no verdict, no acceptance.

## Test contract

- `uv run pytest tests/unit/qualification/test_ahe_w7_tooling.py tests/unit/qualification/test_ahe_w8_tooling.py`

## Write set

- `governance/tickets/T-IGX-969-A.md`
- `docs/project/maintainers/qualification/ahe_w7/W7_PROTOCOL_PROPOSAL.md`
- `docs/project/maintainers/qualification/ahe_w7/W7_DECISION_PACKAGE_D1_D8.md`
- `scripts/qualification/ahe_w7/__main__.py`
- `scripts/qualification/ahe_w7/dossier.py`
- `scripts/qualification/ahe_w7/protocol.py`
- `tests/unit/qualification/test_ahe_w7_tooling.py`
- `tests/unit/qualification/test_ahe_w8_tooling.py`

## Not built

- Any decision D1-D8, protocol approval, measured run, consumer wiring or acceptance.

## Lifecycle state

in_progress

## Review

Review: PASS @ 5862144924394dfd0648e2192c30472374187ddd
Reviewer session: cli_e52d7ac2-5c9b-49f5-87e9-653c0e3f04e8
