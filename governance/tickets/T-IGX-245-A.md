# T-IGX-245-A — record and apply the EC-14 Operator decision (D1–D4)

Ref: governance/tickets/T-IGX-245-A.md
Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

Operator decision of 2026-12-07, relayed by the coordinator session
`local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c`: "Zatwierdzam D1–D4 zgodnie z rekomendacjami."

- D1: set `owner_status=CONFIRMED` on the 132 `OPERATOR_ONLY` rows (owner `OPERATOR`), run the triage
  gate and align the reconciliation counts (including the lifecycle counts, which still read 1073
  `INGESTED` although 167 rows were already `TRIAGED`).
- D2: write the severity rating rubric for the delegated rating session. No row is rated here.
- D3, D4: recorded as no change.

## Test contract

`python scripts/qualification/ec_register_triage.py --check`;
`uv run python scripts/governance/check_enterprise_debt_register.py`;
`uv run pytest tests/unit/governance/test_check_enterprise_debt_register.py tests/unit/qualification/test_ec_register_triage.py -q`

## Write set

- `docs/project/maintainers/qualification/enterprise_debt_register/README.md`
- `docs/project/maintainers/qualification/enterprise_debt_register/SEVERITY_RATING_RUBRIC.md`
- `docs/project/maintainers/qualification/enterprise_debt_register/reconciliation.json`
- `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl`
- `governance/tickets/T-IGX-245-A.md`

## Out of scope

Severity ratings, exception acceptance, impact classes, closure of any row, scripts, schema.

## Lifecycle state

quality_gate

## Review

Pending.
