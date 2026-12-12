# T-IGX-964-A — apply the reviewed EC-14 severity ratings to the debt register

Ref: governance/tickets/T-IGX-964-A.md
Mandate: governance/mandates/M-003.yaml
Implementer session: local_4a021cde-e8a6-4937-a205-60fb7ad00425

## Scope

Apply Operator decision EC-14 D2 (register README section 11) from the six rating shards:

- set `severity` and `severity_source: OWNER_RATED` on rows rated `INFO`, `LOW` or `MEDIUM`;
- record every shard row in `severity_rating_log.jsonl`;
- keep rows proposed `HIGH` or `BLOCKER` `UNRATED` until the Operator confirms; keep `UNRATED` rows;
- apply the review overrides for D-0325, D-0354, D-0206, X-0008, X-0029 and D-0660;
- run the triage gate and align the severity and lifecycle counts in `reconciliation.json`;
- write the apply receipt with the `HIGH` proposals and the D3 proposals (no exception granted).

## Test contract

`uv run python scripts/qualification/ec_register_triage.py --check`;
`uv run python scripts/governance/check_enterprise_debt_register.py`;
`uv run pytest tests/unit/governance/test_check_enterprise_debt_register.py tests/unit/qualification/test_ec_register_triage.py -q`

## Write set

- `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl`
- `docs/project/maintainers/qualification/enterprise_debt_register/severity_rating_log.jsonl`
- `docs/project/maintainers/qualification/enterprise_debt_register/reconciliation.json`
- `docs/project/maintainers/qualification/ec14_severity_rating/APPLY_RECEIPT.md`
- `governance/tickets/T-IGX-964-A.md`

## Out of scope

Impact classes (including `BLOCKS`), owners, exceptions, limitations, closure of any row, scripts, schema.

## Lifecycle state

quality_gate

## Review

Pending.

Review: PASS @ e02594466f45d2f57e06786526c96d4a5bc04235
Reviewer session: cli_18363237-b0e8-4d6b-8220-391b92c6df29
