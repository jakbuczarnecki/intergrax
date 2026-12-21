# AFS-W7-01 and AFS-W7-02 lock and run record at M3 `026479a8`

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-01, AFS-W7-02, here as relocked and rerun under AFS-W7-05). This record states facts and issues no independent verdict. Publication of this record is not evidence.

## 1. Locked freeze SHA

`IMPLEMENTATION_SHA` = `FREEZE_CERTIFICATION_SHA` = `TEST_EXECUTION_SHA` = FCS = M3 = `026479a835588a281517cf302e390e6770b725bc` in `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md`.

- Basis: [`OD-AF-46-W7-FCS-M3-RATIFICATION-2026-12-21.md`](../operator_decisions/OD-AF-46-W7-FCS-M3-RATIFICATION-2026-12-21.md), Operator chat 2026-12-21T18:07:33Z, answer verbatim "Ratyfikuję FCS = M3". It does not cover ENTRY or CLOSED.
- M3 is the merge commit of #2274 (parents `dc69d28b` and `eddc4616`), tree `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`.
- Superseded history: the three rows read `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (M3', OD-AF-14A; see [`AFS_W7_01_FREEZE_SHA_LOCK_RECORD.md`](./AFS_W7_01_FREEZE_SHA_LOCK_RECORD.md)) and, before that, `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (OD-AF-14). FCS and M3 previously read `62568be1ca2cd33e0d5365ce842372a41a72ce04` (OD-AF-37 addendum).

## 1.1 Ancestry and held paths

- G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`, R `a2967d93e274ab08ac0d626b6954de0c64886205` (RB-2 phase 2) and P1 `69170de06abd4113c210a45cb014a3ff8f098737` are ancestors of M3.
- The held paths at M3 equal G2.
- RB-2 values for G2 recorded in the repository: `audit_execution_sha` `a07699795568a1778e1e7a49528eaccc4d3ee721`, `certification_publication_sha` `b0bf3f90e6d8dd67d319af1b10b4a06715ac7058` (`iiac_evidence/ARCH-FREEZE/RB-2/g5/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G5.json`).

## 1.8 Checkpoint at M3

All runs success with headSha = M3 `026479a835588a281517cf302e390e6770b725bc`.

| Check | Run id | Result |
| --- | --- | --- |
| governance-fast push, Regression gate | 50853932454 | success (artifact `governance-fast-026479a835588a281517cf302e390e6770b725bc-50853932454-1`, sha256 `1e27c4a39c1b9aa0aa2bcf4a6e1fcb876a888d68e174832f522f056f9df716c8`) |
| ci full | 50854742120 | success |
| pt_b01 | 50854163421 | success |
| pt_b02 | 50854169213 | success |
| pt_v03 | 50854175555 | success |
| ENT-AUDIT FULL | 50854181566 | success |
| FREEZE | 50854187977 | success |
| boundary-gates | 50853932421 | success |
| held-path-freeze | 50853932697 | success |
| arch-freeze-manifest-drift | 50853932566 | success |
| enterprise-debt-register | 50853932388 | success |

## 2. Local evidence

11830 test cases, 33 red, all registered in `KNOWN_RED_REGISTER.md`: 22 PENDING-ENV (KR-52 to KR-56) and 11 OUT (KR-47 to KR-51 and OD-AF-45). 121 tests skipped locally; skips are not evidence.

## 3. Not established here

- The 22 environment nodes are unproven until the service workflow run of OD-AF-45 ruling 2.
- 6 open EDER rows plus one partial marker; FRZ-PLG-02 wording.
- ENTRY, CLOSED, any PASS claim and any qualification status.
