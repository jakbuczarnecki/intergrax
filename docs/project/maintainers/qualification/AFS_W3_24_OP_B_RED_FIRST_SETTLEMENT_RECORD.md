# AFS W3-24 OP-B red-first settlement record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-24)

Scope: V-RUN evidence that the pre-G2 phase check passes 12/12 over the OP-B rows of `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`. Every run below was executed in this session at the head named here; no earlier output is copied. No product code, test or plan data changed: the rows were already settled by their owner items.

## Run head

`origin/development` at `6003cb0dbec3ae3a833a929369544db9a565411e`.

## Phase check

Command: `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2`

```text
PRE_G2_OP_B_SETTLEMENT=PASS
PLAN_STRUCTURE=PASS
CODE_FIX_OWNERSHIP=39/39
NAMED_NEGATIVE_TESTS=39/39
RED_FIRST_EVIDENCE=COMPLETE
[RW_PLAN_AUDIT] independent RW-PLAN acceptance not performed by mechanical validator
RW_PLAN_AUDIT=NOT_PERFORMED
CHECK3_STRUCTURE_GREEN=YES
```

`RW_PLAN_AUDIT=NOT_PERFORMED` is the mechanical validator stating that the independent RW-PLAN acceptance is a separate step; it is not an OP-B failure.

## The 12 OP-B rows

`validate_pre_g2_op_b_settlement(data["code_fix_inventory"], data=data)` with git validation on returned no errors (`[]`). Each row has `red_first_status` = `RED_AT_PREFIX`.

| Row | Status |
|---|---|
| FRZ-BND-05 | RED_AT_PREFIX |
| FRZ-BND-06 | RED_AT_PREFIX |
| FRZ-DEBT-02 | RED_AT_PREFIX |
| FRZ-DEBT-03 | RED_AT_PREFIX |
| FRZ-DEBT-04 | RED_AT_PREFIX |
| FRZ-EXE-02 | RED_AT_PREFIX |
| FRZ-PLG-05 | RED_AT_PREFIX |
| FRZ-SEC-06 | RED_AT_PREFIX |
| FRZ-TEN-02 | RED_AT_PREFIX |
| FRZ-TYP-01 | RED_AT_PREFIX |
| FRZ-TYP-03 | RED_AT_PREFIX |
| FRZ-TYP-05 | RED_AT_PREFIX |

The item text also names REG-09 and TEN-07; they are not part of the 12-row OP-B set the check validates (`_EVIDENCE_MISSING_OP_B`) and are not claimed here.

## Targeted tests

One run, one shell: `uv run pytest tests/unit/governance/test_verify_rw_plan_phase_check3_pre_g2_gate.py tests/unit/governance/test_verify_rw_plan_phase_check3_op_b_closure03.py -q` gave `46 passed in 38.33s`. No xdist, no broad run.

## Verdict

Acceptance "pre-G2 phase check passes 12/12": MET at the head above. Remaining: the independent RW-PLAN audit (`RW_PLAN_AUDIT`), outside this item.
