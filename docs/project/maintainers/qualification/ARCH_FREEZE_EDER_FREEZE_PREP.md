# ARCH-FREEZE EDER freeze preparation (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03, line 214).
Authorizes nothing: no FRZ-DEBT PASS, no row closed, no register row edited by this change.

## Counter tool

`scripts/qualification/eder_freeze_counters.py` (read-only; tests `tests/unit/governance/test_eder_freeze_counters.py`) maps each
row of `enterprise_debt_register/register.jsonl` to a freeze disposition (FIXED = lifecycle CLOSED, ACCEPTED-RESIDUAL =
EXCEPTION_ACCEPTED, N/A = SUPERSEDED/WITHDRAWN with evidence, DEFERRED, UNDISPOSED). A `NA_DECISION` row in a non-decided
lifecycle state (EDER-X-0044, INGESTED) is UNDISPOSED whatever evidence it carries. PARTIAL cannot be derived: no field has a defined PARTIAL vocabulary
(`disposition` and `lifecycle_state` exclude it in `register_schema.json`; `snapshot_currency` and `entry_kind` are unconstrained there and no row uses them for PARTIAL), so it is reported as
`NOT_ESTABLISHED` (see EDER-F-0182, BLOCKS: the FRZ-DEBT-04/05 reconciliation proves "no new" rows, not a zero inventory). `--check` exits 1
while PARTIAL is not established, or DEFERRED > 0, UNDISPOSED > 0, or an N/A row lacks evidence; it is the "EDER counters output" required by the item.

## Counters at the base commit (`uv run python -m scripts.qualification.eder_freeze_counters`)

| Counter | Value | Item target |
| --- | ---: | --- |
| Rows | 1073 | - |
| PARTIAL | not established | 0 established (open) |
| DEFERRED (`DEFERRED_AS_STATED` 23, `DEFERRED_AS_STATED_IMPACT_CLASS_REQUIRED` 2) | 25 | 0 (open) |
| N/A (decided state) | 0 | all evidenced |
| FIXED / ACCEPTED-RESIDUAL | 0 / 0 | - |
| UNDISPOSED (includes EDER-X-0044) | 1048 | 0 (open) |

UNDISPOSED by `disposition`: TRIAGE_PENDING 312, DOC_PATCH_PENDING 178, ACCEPTED_AS_STATED_RECORD_REQUIRED 199,
CURRENCY_UNVERIFIED 161, DECISION_PENDING 76, VERIFICATION_PENDING 40, STALE_SNAPSHOT_REVERIFY 33, FIX_PENDING_AFTER_PDC 29,
REQUALIFY_PENDING 20. Lifecycle: INGESTED 878, TRIAGED 195, none CLOSED. `owner_status` is CONFIRMED on all rows.
Impact classes: UNKNOWN 489, CONDITIONS 325, NONE 147, BLOCKS 112 (an UNKNOWN row may not be deferred or accepted, register README section 4).

## Acceptance status

- PARTIAL = 0: NOT established. No register field has a defined PARTIAL vocabulary, so a PARTIAL inventory needs a defined field or value (Operator-tier decision) or a documented source list.
- DEFERRED = 0, N/A evidenced, every row disposed: NOT met. 1048 rows have no FIXED/ACCEPTED-RESIDUAL/N/A disposition; closing them needs
  per-row work and independent review that this item cannot do honestly in one change, and rows closed by W3 tasks (AFS-W3-14, AFS-W3-15) depend on those tasks.
- Residual qualification records R01-R03 (PT-R01..R03): outstanding; none exists in this change.
- `--check` cannot pass until PARTIAL is expressible: that needs a code change (a source for PARTIAL fed to the counters) plus register work.
- DEFERRED 25 vs the README count of 26 (DP-51): EDER-D-0111 has `snapshot_currency` DEFERRED but `disposition` is not DEFERRED_*, so the tool counts it UNDISPOSED (still blocking); the 26 DEFERRED snapshot rows would be 25 + EDER-D-0111.
- Known limitation: FIXED and ACCEPTED-RESIDUAL rows are taken from `lifecycle_state` alone; their closure fields (closure_evidence, acceptance record) are not checked. Only N/A rows are checked for evidence.
- Gate: `--check` exits 1 today; it must exit 0 at the M3 pin (AFS-W6-11).

## Operator decisions required

1. C-DEC residual acceptance: which of the 199 `ACCEPTED_AS_STATED_RECORD_REQUIRED` and 25 DEFERRED rows become ACCEPTED-RESIDUAL
   (needs acceptance record, authority, scope; UNKNOWN impact rows cannot be accepted until classified).
2. Disposition of the 76 `DECISION_PENDING` rows (EDER_DECISION_MAP.json in `arch_freeze_program/continuation/`).
3. Whether DEFERRED rows are closed by fix (W3 task) or by acceptance; DEFERRED must reach 0 either way.
4. EDER-X-0044 (`NA_DECISION`, INGESTED): decide it so that it reaches a decided lifecycle state with evidence.
5. How PARTIAL is expressed and inventoried (schema field or source list), per EDER-F-0182.

Per-row proposed dispositions and recommended resolutions (proposal only, nothing decided):
`arch_freeze_program/eder_triage/EDER_TRIAGE_REPORT.md` and `EDER_TRIAGE_OPERATOR_LIST.md`.

Register edits are elevated (`governance/merge_policy/protected_paths.yaml`, directory `enterprise_debt_register/`); none were made here.
`scripts/qualification/` and `tests/unit/governance/` are elevated paths; no Operator-tier path is touched.
