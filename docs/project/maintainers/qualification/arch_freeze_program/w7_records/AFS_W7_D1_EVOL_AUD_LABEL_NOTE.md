# AFS-W7-05 D1: OD-AF-08 label normalization (pending record)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.

Status: normalization proposed per OD-AF-08; status cells unchanged until the independent W7 row verdict is committed.
OPEN-BP-01 and PT-AUD-ENFA remain as stated in the checklist and trace rows. This note changes no status cell and no row text
and claims no verdict.

OD-AF-08 allows label normalization only after the independent W7 row verdict. That verdict is not in the repository yet.
Closing action (D): commit the independent verdict record for the EVOL, FRZ-FRZ-11 and AUD families, then apply the labels below.

| Row | Current label (unchanged) | Proposed label | What the proposed label links |
|---|---|---|---|
| FRZ-EVOL-01 | PASS — SCOPED | PASS (limitation LIM-03; SCOPED) | LIM-03 |
| FRZ-EVOL-06 | PASS — SCOPED | PASS (limitations LIM-01, LIM-03, LIM-04; SCOPED) | LIM-01, LIM-03, LIM-04 |
| FRZ-EVOL-07 | PASS (EVOL-X SCOPED) | PASS (limitation LIM-05; SCOPED) | LIM-05 |
| FRZ-EVOL-08 | PASS — SCOPED | PASS (limitation LIM-02; SCOPED) | LIM-02 |
| FRZ-EVOL-09 | PASS — SCOPED | PASS (limitation LIM-06; SCOPED) | LIM-06 |
| FRZ-EVOL-10 | PASS — SCOPED | PASS (limitation LIM-07; SCOPED) | LIM-07 |
| FRZ-FRZ-11 | PASS — SCOPED | PASS (limitation OPEN-BP-01 via IIAC PASS_SCOPED; SCOPED) | the IIAC PASS_SCOPED limitation already cited in the row |
| FRZ-AUD-10 | PASS — COMPENSATING (SCOPED) | to be set from the W7-02 LIVE re-audit once the verdict is committed; the row text "OPEN-BP-01 remains" stays until then | `w7_records/AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md`, `AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md`; `AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md` |

Compatibility facts for whoever applies it (read, not run): keep the word `SCOPED` in every SCOPED row
(`scripts/qualification/evol_x_closure_publication_preflight.py` requires it) and keep `LIVE` or `COMPENSATING` in the
FRZ-AUD-10 status (`ent_audit_x_formal_closure_preflight.py`, `test_iiac_negative_guards.py`). The `evol_x` preflight emitter
(lines 1080-1088) still writes `PASS — SCOPED`.

Not done here (owner D2 or outside D1): `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` labels and `matrix_status` / `checklist_status` of
the same rows; the specification appendix line for the FRZ-AUD-10 label; `ARCH_FREEZE_REQUIREMENT_TRACE.md` rows FRZ-FRZ-11 and
FRZ-AUD-10 (unchanged).
