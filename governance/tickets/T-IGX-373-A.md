# T-IGX-373-A | EC-07/19: supply post-run governance stores to the strict GCA host smoke

Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

The strict GCA host smoke fixture did not set the post-run governance store settings, so its three tests failed at
setup with `strict post-run governance requires trace_db_path`. Test wiring only; no product code changes.
Split out of #1139 (T-IGX-307-A).

## Test contract

- `uv run pytest applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py -q`

## Write set

- `governance/tickets/T-IGX-373-A.md`
- `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py`

## Lifecycle state

quality_gate

## Review

Pending.

Review: PASS @ c9762ba31603d042fdfcb4a0837bd1cd974a107a
Reviewer session: cli_1dff466a-72e7-469d-a4a7-2ed5f8c0ce3c
