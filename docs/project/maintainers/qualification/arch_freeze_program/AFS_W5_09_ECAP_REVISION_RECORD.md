# AFS-W5-09 ECAP revision and FRZ recount record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-09; N4, N6).

## Basis

- Base: `development` at `029592f54`; manifests from PR 2132 (G2 `bcb445293`); FCS `65f08e048` (LOCKED). No product, `scripts/` or `.github/` file changed.
- Input: `ECAP_REVISION_DRAFT.md` (W2 draft; reused for content, not edited).

## Revision

`ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md`: section 16 gains 16.1 (contract surfaces and frozen manifests), 16.2 (regression classes, known-red register, expected-red set), 16.3 (canonical evidence identity and the section 2.C executable), 16.4 (recount); history row 1.1. Sections 3, 13, 15, 17, 18 and the F10-parsed family headers and `Primary closing stage(s)` rows are untouched. Draft gaps G-01 (A/B split form) and G-09 (who applies) are not decided here; the revision stores ID counts only, so it does not depend on G-01.

## FRZ recount (read only, `python -I`, method of the draft section 8)

| Measure | Result |
| --- | --- |
| Checklist unique FRZ rows | 225 |
| Families | 26 |
| ECAP section 3 ID set | 225, equal to the checklist, 26 families |
| Result | **225 / 26: matches the target** |

Per family: AUD 10, BND 6, CFG 8, CMP 8, CTL 12, CTR 6, DEBT 6, DOC 6, EVOL 10, EXE 7, FRZ 13, GOV 10, HRN 8, OBS 7, OWN 5, PLG 8, PRD 12, REC 10, REG 10, REL 11, RPL 4, SEC 10, STA 8, TEN 12, TRC 12, TYP 6.

Informative status cells (not a ledger, no promotion): OPEN 109, PASS 108, PASS-labelled variants 8.

Known-red register at this base: 46 rows; FIXED 37, PROVEN-ENV 8, OUT 1; no open or unknown rows.

## Executable run

`scripts/qualification/ecap_section_2c_gate.py` consumes an audit report and a classification register, not the document text. Run against the revision: `tests/unit/qualification/test_ecap_section_2c_gate.py` (existing, FREEZE exit codes on fixtures) and `tests/unit/qualification/test_ecap_w5_09_revision.py` (new: recount 225/26, ECAP section 13 classes equal the executable class set, section 16 structure and referenced files exist). Results are in the commit report.

## Not claimed

No FRZ promotion, no certification, no independent verification, no section 2.C verdict at M3.
