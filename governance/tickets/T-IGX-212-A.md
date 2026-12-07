# T-IGX-212-A | EC-14 evidence-debt triage gate and EC-15 evidence reuse classifier

Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

- EC-14: apply the C05 triage conditions to all 1073 evidence-debt rows, record the unmet conditions per row,
  and enforce the result in CI. Only `lifecycle_state` and `triage_blockers` change; nothing is rated, owned or closed.
- EC-15: classify each preregistered workstream probe as REUSED, INVALIDATED, REEXECUTED or
  REVALIDATION_REQUIRED, and re-execute the preregistered commands at one revision.

## Test contract

- `uv run pytest tests/unit/qualification/test_ec_register_triage.py tests/unit/qualification/test_ec_evidence_reuse.py tests/unit/governance/test_check_enterprise_debt_register.py`

## Write set

- `.github/workflows/enterprise-debt-register.yml`
- `docs/project/maintainers/qualification/enterprise_debt_register/README.md`
- `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl`
- `docs/project/maintainers/qualification/enterprise_debt_register/register_schema.json`
- `scripts/qualification/ec_evidence_reuse.py`
- `scripts/qualification/ec_register_triage.py`
- `tests/unit/qualification/test_ec_evidence_reuse.py`
- `tests/unit/qualification/test_ec_register_triage.py`
- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec15/results.json`
- `governance/tickets/T-IGX-212-A.md`

## Out of scope

Owner confirmation, severity ratings, BLOCKS impact changes and exceptions (Operator decisions), mandate-excluded
paths, files of other Enterprise Campaign packages, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
