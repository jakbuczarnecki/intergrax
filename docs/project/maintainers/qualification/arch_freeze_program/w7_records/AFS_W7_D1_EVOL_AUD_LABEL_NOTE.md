# AFS-W7-05 D1: OD-AF-08 label normalization (EVOL rows, FRZ-FRZ-11, FRZ-AUD-10)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.

OD-AF-08 allows label normalization only after the independent W7 row verdict. That verdict exists: audit report a3cf7cd3
(EVOL, FRZ-FRZ-11, AUD families) is 21 of 21 PASS at M3''''. This note changes labels only; the underlying scoped limitations and
acceptance criteria are untouched. It claims no new status.

| Row | Old label | New label | What the label links |
|---|---|---|---|
| FRZ-EVOL-01 | PASS - SCOPED | PASS (limitation LIM-03; SCOPED) | LIM-03 |
| FRZ-EVOL-06 | PASS - SCOPED | PASS (limitations LIM-01, LIM-03, LIM-04; SCOPED) | LIM-01, LIM-03, LIM-04 |
| FRZ-EVOL-07 | PASS (EVOL-X SCOPED) | PASS (limitation LIM-05; SCOPED) | LIM-05 |
| FRZ-EVOL-08 | PASS - SCOPED | PASS (limitation LIM-02; SCOPED) | LIM-02 |
| FRZ-EVOL-09 | PASS - SCOPED | PASS (limitation LIM-06; SCOPED) | LIM-06 |
| FRZ-EVOL-10 | PASS - SCOPED | PASS (limitation LIM-07; SCOPED) | LIM-07 |
| FRZ-FRZ-11 | PASS - SCOPED | PASS (limitation OPEN-BP-01 via IIAC PASS_SCOPED; SCOPED) | the IIAC PASS_SCOPED limitation already cited in the row (OPEN-BP-01, F-W3-001, Path B FRZ-PRD) |
| FRZ-AUD-10 | PASS - COMPENSATING (SCOPED) | PASS (LIVE per W7-02 re-audit; formerly COMPENSATING (SCOPED)) | `w7_records/AFS_W7_02_evidence/FRZ_AUD_10_REAUDIT_VERDICT.md`, `AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md`; `AFS_W4E_04_ENFORCEMENT_ACTIVATION_AUDIT.md` |

Compatibility facts (read, not run): the word `SCOPED` stays in every SCOPED row, because
`scripts/qualification/evol_x_closure_publication_preflight.py` (check `"SCOPED" in disp.upper() and "SCOPED" not in status`)
requires it; every label still starts with `PASS`. The FRZ-AUD-10 label keeps the words `LIVE` and `COMPENSATING`, which
`scripts/qualification/ent_audit_x_formal_closure_preflight.py` and `test_iiac_negative_guards.py` read.

Not done here (owner D2 or outside D1):
- `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, label and `matrix_status` / `checklist_status` of the same rows (D2).
- `ARCH_FREEZE_REQUIREMENT_TRACE.md` rows FRZ-FRZ-11 and FRZ-AUD-10: changed in this item.
- The specification appendix line for the FRZ-AUD-10 label (not owned by D1).
- The preflight emitter (`evol_x_closure_publication_preflight.py`, line 1080-1088) still writes `PASS - SCOPED` for a new
  publication; a later publication would write the old form. OPEN - D: align the emitter when its owner next changes it.
