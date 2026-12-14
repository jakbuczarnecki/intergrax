# AHS-W0-03 addendum: N-3 status, RC-3 settlement, deciders

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-03; milestone table line 100; RC-3).

This addendum supplements `AHS_W0_03_AHE_G0_QUALIFICATION_REPORT.md`, which was bound to `4a71a3c88be8b3f030226f50059a9aebfe53311a`. It records no acceptance, edits no register and changes no status (H14). Where it differs from the report on the points below, this addendum supersedes the report.

## 1. N-3 (finding F-2): done

- At the report's binding SHA N-3 was NOT DONE. It has since landed in PR #1797, merge `b3abc2b240527142084b40426f3b4614bf312dea` (AHS-W0-01-CORR2).
- Evidence, verified on `origin/development` when this addendum was written:
  - `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` section 2.3 ("Five separate states"): the source citation at line 47 reads "architecture §5.4 and §5.10 item 6 (traceability §2)"; the wording at line 50 states that the selected candidate is "a selection outcome, not a candidate status and not an activation".
  - `AHE_REQUIREMENTS_TRACEABILITY.md`, row "Five separate states", line 31: source "AHE-A §5.4; AHE-A §5.10 item 6", note "Selection outcome is not a candidate status; no new requirement".
- Status: N-3 DONE. This supersedes the report's NOT DONE status.

## 2. RC-3 half of N-1: still open

- The specification text (RC-3 and the milestone table, line 100) still refers to an "architecture revision 2.0". Only AHE-A 1.3 exists.
- `AHS_W0_01_DECISION_RECORD.md` allows either a correction by the specification owner or an Architect waiver.
- The specification path is `operator_reserved` (`governance/merge_policy/protected_paths.yaml`), so an agent cannot edit it.
- Settlement is one of:
  - (a) an Architect waiver, recorded in the G0 decision record; or
  - (b) an Operator-authorized specification edit.
- Until one of them is recorded, the RC-3 half of N-1 stays open.

## 3. Deciders

- Specification line 100 names the Operator, the Architect and the program owners as AHE-G0 deciders. The report named only the Operator.
- The G0 decision record must carry all three, or state that the Operator decides on behalf of the others where the same person holds the roles.

## 4. Row 11

Row 11 stays conditional until AHS-W8-04 names the reference scenario. This does not block G0.

## 5. H6

The separate "AHE-G0 for revision 2.0" value in the register and the RM header is written only after the decision.
