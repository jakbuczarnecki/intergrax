# PLAN T-IGX-046-G — PT-G02 FRZ evidence surface inventory and STATE-X citation verification

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-046-G (W2, RC-1 scaffold). **Sensitivity:** UNVERIFIED until operator review.

## Purpose

PT-G02 inventories integrity of existing FRZ evidence bindings (`governance/qualification/frz_evidence_surface_inventory.v1.json`). It does not create a second FRZ register, does not reassign row owners, and does not replace independent G6 audit.

Inventory integrity is separate from qualification completeness: file presence ≠ PASS; known `EVIDENCE_MISSING` must not auto-PASS.

## Write set (exact)

| Path | Marker |
|---|---|
| `tests/qualification/test_g02_frz_row_evidence_inventory.py` | NT-G02-01 |
| `tests/qualification/state_x/test_g02_citation_targets_exist.py` | NT-G02-02 |

## Out of write set (unauthorized extension)

Edits to `governance/qualification/frz_evidence_surface_inventory.v1.json` for promotion; FRZ matrix status changes; product remediation paths owned by W-F tickets; replacement of `tests/unit/architecture/test_pt_g02_frz_evidence_surface_inventory.py` for canonical NT bindings.

## NT-G02-01 — row evidence inventory

Controls:

- Canonical FRZ row identity in inventory
- Existing evidence path references
- No dangling references for rows declaring present evidence
- Explicit `EVIDENCE_MISSING` for unsettled obligations
- Owner boundary preservation
- Seeded missing evidence reference → failure
- Known `EVIDENCE_MISSING` → not auto-PASS

## NT-G02-02 — STATE-X citation verification

Controls:

- Cited target path exists
- Quoted test identifier in canonical reference exists in target module
- Missing target → failure
- Missing cited node → failure

Does not require running full STATE-X suite for existence proof only.

## Dependencies

- Published inventory: `governance/qualification/frz_evidence_surface_inventory.v1.json`
- Presence tests: `tests/unit/architecture/test_pt_g02_frz_evidence_surface_inventory.py` (adjacent regression only)
- T-AF2-TYP-MEASURE replay dependency for TYP-05 rows (T-IGX-051-G); no replay claimed here

## Verification (post-approval)

- `uv run pytest tests/qualification/test_g02_frz_row_evidence_inventory.py tests/qualification/state_x/test_g02_citation_targets_exist.py -q`
- `uv run pytest tests/unit/architecture/test_pt_g02_frz_evidence_surface_inventory.py -q` (regression)

## Plan digest

`a88fbd3e5ca818182887098dea306bb8f80a2ec9ea14c3c664a979e0642ee7a7`