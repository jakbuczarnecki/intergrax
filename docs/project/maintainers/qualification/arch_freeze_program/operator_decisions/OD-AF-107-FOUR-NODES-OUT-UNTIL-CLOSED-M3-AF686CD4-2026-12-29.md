# DECISION - OD-AF-107 (AFS-W6-12) four known-red nodes at the M3 candidate af686cd4 are class OUT until CLOSED

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-107-FOUR-NODES-OUT-UNTIL-CLOSED-M3-AF686CD4-2026-12-29 |
| **Stage** | ARCH-FREEZE AFS-W6-12 (M3 confirmation at the M3 candidate) |
| **Basis** | A question put to the Operator in chat, in Polish, and the Operator's answer. |
| **Date** | 2026-12-29; the answer was given shortly before 18:57:12Z |
| **Transcribed by** | goal item AFS-W6-12-P407, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

## Question

For M3 = `af686cd497310f2133eae49caac86428a2a77546`, a choice between the two options below. The question was asked in Polish; this is the orchestrator's account of it, not a quotation.

- **A.** Class the three `pdc_x` impact-map nodes and the one `prod_q` ext4 probe node as OUT until CLOSED; the register is corrected after CLOSED; pin the same candidate without a new CI run or B6 audit.
- **B.** Fix now: a new candidate, a new L3 replay, a new B6 audit and a G2 change.

## Answer

The Operator answered, verbatim:

> A

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only, until CLOSED, these four nodes are class OUT:

- `tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py::test_xd12_every_pdc_touched_product_module_maps_to_a_domain_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py::test_every_pdc_touched_product_module_maps_to_at_least_one_check`
- `tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py::test_synthetic_mcp_rc_range_leaves_no_pdc_touched_product_module_unmapped`
- `tests/qualification/prod_q/test_prod_q_r1_r7_q_od_r2_03_single_node_production_profile_v1_gate.py::test_od_r2_03_profile_02_ext4_probe_not_target_verified_off_linux`

The register and its gate test are corrected after CLOSED (DF-235, DF-239). The same candidate may be pinned without a new CI run or B6 audit.

## Not covered

- A PASS of any node, row or audit.
- Tolerance of a red result for any other node.
- The M3 pin itself, beyond removing this gap.
- Consent to any CI run.
- ENTRY, admission, CLOSED.
- Any other SHA.
