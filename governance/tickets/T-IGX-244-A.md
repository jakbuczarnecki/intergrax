# T-IGX-244-A — register workflow contract requires the EC-14 triage step

Ref: governance/tickets/T-IGX-244-A.md
Mandate: governance/mandates/M-003.yaml
Implementer session: local_2f9a9667-c71f-4b3a-8e66-5259632a21cc

## Scope

Fix the `governance-fast` red on `development`: #1052 added the EC-14 triage step to
`.github/workflows/enterprise-debt-register.yml`, while the PT-R02 workflow contract test still
expected only two commands. The contract now requires all three commands and also rejects removal of
the register integrity step. The workflow and its checks are unchanged.

## Test contract

`uv run pytest tests/unit/governance/test_pt_r02_eder_workflow.py -q`

## Write set

- `governance/tickets/T-IGX-244-A.md`
- `tests/unit/governance/test_pt_r02_eder_workflow.py`

## Out of scope

The workflow file, `scripts/governance/`, register content.

## Lifecycle state

quality_gate

## Review

Pending.
