# T-IGX-966-A - Remove duplicate keyword argument in the SDD delivery test (M-003)

## Scope

`tests/unit/governance/test_sdd_delivery.py` passes `contract_schema=` twice in `_strict_graph_fixture`, a SyntaxError on `development` that makes `igx_gov ticket` fail. Remove the duplicate line only.

## Authorization

Mandate: governance/mandates/M-003.yaml

## Write set

- `tests/unit/governance/test_sdd_delivery.py`
- `governance/tickets/T-IGX-966-A.md`

## Test contract

`uv run pytest tests/unit/governance/test_sdd_delivery.py`; `uv run python -m scripts.governance.igx_gov ticket`.

## Implementer session

Implementer session: local_4a021cde-e8a6-4937-a205-60fb7ad00425

## Lifecycle state

quality_gate

## Review


Review: PASS @ 179c05002805068cc5ef8d6de4547f523044c9d4
Reviewer session: cli_42d981c6-278a-4a09-b732-f392e22acefd
