# DECISION - OD-AF-46 (AFS-W7-05) FCS = M3 ratified at `026479a8`

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-46-W7-FCS-M3-RATIFICATION-2026-12-21 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (FCS and M3 pin) |
| **Basis** | Decision source: Operator chat 2026-12-21T18:07:33Z. Question put to the Operator (Polish): "Czy ratyfikujesz FCS = M3 = `026479a8`?". Answer (verbatim, Polish): "Ratyfikuję FCS = M3". English translation (by the transcriber, not the Operator's words): "I ratify FCS = M3." Precedent: [`OD-AF-43-G2-REPIN-SECRET-TOOLS-AND-PRODUCT-GOVERNANCE-2026-12-21.md`](./OD-AF-43-G2-REPIN-SECRET-TOOLS-AND-PRODUCT-GOVERNANCE-2026-12-21.md), [`OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21.md`](./OD-AF-45-W7-ECS-TESTS-OUT-AND-ENV-PROOF-ROUTE-2026-12-21.md). |
| **Date** | 2026-12-21, Operator chat |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (FCS = M3 = `026479a835588a281517cf302e390e6770b725bc`): Operator chat decision 2026-12-21T18:07:33Z, answer verbatim: "Ratyfikuję FCS = M3". The approval does not cover ENTRY or CLOSED. Publication of this record is not evidence.

## Ratified SHA

**FCS = M3 = `026479a835588a281517cf302e390e6770b725bc`**: merge commit of #2274 (parents `dc69d28b` and `eddc4616`), tree `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`. Previous FCS = M3 = `62568be1ca2cd33e0d5365ce842372a41a72ce04` (OD-AF-37 addendum), which belongs to the earlier G2 `eb81d8fd` and is superseded.

## Facts stated with the question

- G2 `a07699795568a1778e1e7a49528eaccc4d3ee721` (OD-AF-43), R `a2967d93e274ab08ac0d626b6954de0c64886205` (RB-2 phase 2, Operator activation line "Approved IIAC policy activation IIAC-2026-11-05.1: operator @ 2026-12-21T12:30:21Z") and P1 `69170de06abd4113c210a45cb014a3ff8f098737` are ancestors of M3. The held paths at M3 equal G2.
- Section 1.8 checkpoint at M3, all runs success with headSha = M3: governance-fast push run 50853932454 (Regression gate; artifact `governance-fast-026479a835588a281517cf302e390e6770b725bc-50853932454-1`, sha256 `1e27c4a39c1b9aa0aa2bcf4a6e1fcb876a888d68e174832f522f056f9df716c8`), ci full 50854742120, pt_b01 50854163421, pt_b02 50854169213, pt_v03 50854175555, ENT-AUDIT FULL 50854181566, FREEZE 50854187977, boundary-gates 50853932421, held-path-freeze 50853932697, arch-freeze-manifest-drift 50853932566, enterprise-debt-register 50853932388.
- Local evidence: 11830 test cases, 33 red, all registered (22 PENDING-ENV, KR-52 to KR-56, and 11 OUT, KR-47 to KR-51 and OD-AF-45); 121 skipped.

## Open items named in the question (not closed by this ratification)

- 22 environment nodes stay unproven until the service workflow run of OD-AF-45 ruling 2.
- The 121 local skips are not evidence.
- 6 open EDER rows plus one partial marker.
- FRZ-PLG-02 wording.

## Conditions

- Acceptance criteria are unchanged. Publication of this record is not evidence and no row is marked PASS or PROVEN-ENV by it.
- If a held path changes after M3, this pin is void and the pin is redone.
- Lock and run record: [`AFS_W7_01_02_M3_026479A8_LOCK_AND_RUN_RECORD.md`](../w7_records/AFS_W7_01_02_M3_026479A8_LOCK_AND_RUN_RECORD.md).

## Not decided here

ENTRY, CLOSED, any PASS claim, EDER statuses and any qualification status. This decision does not ratify ENTRY or CLOSED and does not accept the open items above as proven or closed.
