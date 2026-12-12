# T-IGX-263-A | restore the run binding in the D8 evidence-deletion tests

Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c
Mandate: governance/mandates/M-003.yaml
Base: origin/development 3d28d53d1

## Scope

Four tests in `tests/qualification/pdc_x/d8/test_d8_retention.py` were red: both `delete_for_run` evidence tests, on the memory and SQLite stores.

Cause: commit b4146cbfa changed the default run of the `make_artifact` fixture from `run-1` to `DEFAULT_D8_RUN_ID`. These two tests still called `delete_for_run` with `run-1`, which matched no artifact, so no deletion was attempted and nothing was refused. Product behaviour is correct.

Change: the two calls use `DEFAULT_D8_RUN_ID`. No assertion and no product code changes.

## Test contract

- `tests/qualification/pdc_x/d8/test_d8_retention.py`

## Write set

- `governance/tickets/T-IGX-263-A.md`
- `tests/qualification/pdc_x/d8/test_d8_retention.py`

## Out of scope

- The EX-D8-01 retention composition (PR #1067).

## Lifecycle state

quality_gate

## Review

Independent review pending.
