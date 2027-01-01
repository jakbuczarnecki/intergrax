# GATE-SFX-ENTRY evaluation (SFS-W0-07)

| Field | Value |
|---|---|
| Date | 2027-01-01 |
| Evaluated SHA | `71c03c36300675487c45c885b9a6c561de7226eb` (branch `sfx-integration`) |
| Platform | `FREEZE_CERTIFICATION_SHA` `af686cd497310f2133eae49caac86428a2a77546` |
| Verdict | **NOT MET**: 7 of 9 conditions met |
| Open | the Operator's confirmation of two recorded facts: the inventory pin and the PF-3 result |

This record was prepared by the implementing session. It opens no gate and contains no signature. GATE-INTELLIGENCE-CONSUME is a separate gate and is not reached.

## Conditions

| Condition | Result | Evidence |
|---|---|---|
| ARCH-FREEZE is CLOSED | MET | [closure publication](../arch_freeze_program/w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md), with declared residuals; the checks at the closure SHA (AFS-W8-08) are not recorded yet, and a failure there returns the matter to the Operator |
| ADR-SFX-001..006 are Accepted | MET | [OD-SFX-06](operator_decisions/OD-SFX-06.md) |
| OD-SFX-05 is signed | MET | [OD-SFX-05](operator_decisions/OD-SFX-05.md) |
| OD-SFX-09 is signed | MET | [OD-SFX-09](operator_decisions/OD-SFX-09.md) |
| OD-SFX-14 is signed | MET | [OD-SFX-14](operator_decisions/OD-SFX-14.md) |
| Inventory pinned at `FREEZE_CERTIFICATION_SHA` | NOT MET | [re-pin record, r3](SFX_CAPABILITY_INVENTORY_REPIN_RECORD.md): the pin exists and resolves; the evaluator requires a signature and none is recorded |
| GEN set is sealed | MET | [seal record](SFX_GEN_SET_SEAL.md), `SFX-GEN-SEAL-02` |
| PF-3 is settled | NOT MET | [walkthrough 4](SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30): `SIMULATED`, accepted with findings under [OD-SFX-26](operator_decisions/OD-SFX-26.md); the evaluator requires a signature and that instruction is recorded as not signed |
| PF-4 is settled | MET | [OD-SFX-23](operator_decisions/OD-SFX-23.md) |

"Signed" for the decisions of 2026-12-13 means the Operator's chat answer as transcribed in the linked record. The signature rule of the evaluator was not relaxed to change this verdict.

## Did the freeze change what the ADRs rely on?

- Every code symbol that the six ADRs name together with a path still exists at the freeze SHA. Of the cited files, one moved: `intergrax/applications/_shared/harness_auth.py` is now `intergrax/http_auth/harness_auth.py` (cited in ADR-SFX-004).
- Some cited files changed content between the ADR acceptance and the freeze. Their changes were not reviewed line by line against each ADR.
- The SFX code was tested at `a472d00b08`. Its `intergrax/` tree differs from the freeze SHA only by the storage change allowed by [OD-SFX-24](operator_decisions/OD-SFX-24.md) (5 files). The only failures in those runs were the 21 known PC-4 cases, which wait for a decision on the door field.

## Runs

`python -m tests.qualification.scenario_factory_x.gates`, at the evaluated SHA:

| Run | Result |
|---|---|
| Recorded evidence | `GATE-SFX-ENTRY`: NOT MET, 7 of 9 conditions, exit 1 |
| The same evidence without `ENTRY-FREEZE` | `GATE-SFX-ENTRY`: NOT MET; `ENTRY-FREEZE`: "no evidence recorded", exit 1 |
