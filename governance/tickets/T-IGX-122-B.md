# T-IGX-122-B - Triage of four pre-existing test failures (NEW-TRIAGE)

## Scope

ENTERPRISE CAMPAIGN stream S7, task EC-P-20.

## Plan digest

Plan digest: dbb173baeb05ee3e487a959826c193e9b85cc0eea5dbe9e6b32d024912b16491

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-122-B.md`](plans/PLAN_T-IGX-122-B.md). Approval line not yet recorded: it must come from the Operator or a separately commissioned session, not from the implementer.

## Test contract

- `uv run pytest tests/unit/runtime/governance/test_runtime_context_governance.py tests/unit/runtime/governance/test_gov_x2_r3_post_run_tenant_contract.py -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Out of scope

ARCH-FREEZE and EVOL-X work; weakening of dependency admission or any gate; G6, IIAC or FRZ verdicts.

## Lifecycle state

plan_pending
