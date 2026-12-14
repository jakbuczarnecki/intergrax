# ARCH-FREEZE EDER freeze preparation (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-03, line 214).
Authorizes nothing: no FRZ-DEBT PASS and no residual acceptance. Residual records:
`ARCH_FREEZE_EDER_RESIDUAL_R01_R03.md`.

## Counter tool

`scripts/qualification/eder_freeze_counters.py` (read-only; tests `tests/unit/governance/test_eder_freeze_counters.py`) maps each
row of `enterprise_debt_register/register.jsonl` to a freeze disposition (FIXED = lifecycle CLOSED, ACCEPTED-RESIDUAL =
EXCEPTION_ACCEPTED, N/A = SUPERSEDED/WITHDRAWN with evidence, DEFERRED, UNDISPOSED). A `NA_DECISION` row in a non-decided
lifecycle state (EDER-X-0044, INGESTED) is UNDISPOSED whatever evidence it carries. PARTIAL has no register field
(EDER-F-0182), so it is read from `enterprise_debt_register/partial_inventory.jsonl` (`reg_id`, `partial`, `basis`;
a row is PARTIAL when its source states that only part of the obligation is delivered). It stays `NOT_ESTABLISHED`
while any row is unassessed. `--check` exits 1 unless PARTIAL is `ESTABLISHED_ZERO` and DEFERRED, UNDISPOSED and
unevidenced N/A are all 0; its output is the "EDER counters output" required by the item.

## Counters (`uv run python -m scripts.qualification.eder_freeze_counters`)

| Counter | Before (`e4f72c4ec`) | After | Item target |
| --- | ---: | ---: | --- |
| Rows | 1073 | 1073 | - |
| PARTIAL | not established | not established (6 assessed, 2 partial, 1067 unassessed) | 0 established |
| DEFERRED (`DEFERRED_AS_STATED` 23, `DEFERRED_AS_STATED_IMPACT_CLASS_REQUIRED` 2) | 25 | 25 | 0 |
| N/A (decided state) | 0 | 0 | all evidenced |
| FIXED / ACCEPTED-RESIDUAL | 0 / 0 | 4 / 0 | - |
| UNDISPOSED (includes EDER-X-0044) | 1048 | 1044 | 0 |

UNDISPOSED by `disposition`: TRIAGE_PENDING 312, DOC_PATCH_PENDING 178, ACCEPTED_AS_STATED_RECORD_REQUIRED 199,
CURRENCY_UNVERIFIED 161, DECISION_PENDING 76, VERIFICATION_PENDING 36, STALE_SNAPSHOT_REVERIFY 33,
FIX_PENDING_AFTER_PDC 29, REQUALIFY_PENDING 20. Lifecycle: INGESTED 877, TRIAGED 192, CLOSED 4. Impact classes:
UNKNOWN 489, CONDITIONS 325, NONE 147, BLOCKS 112 (an UNKNOWN row may not be deferred or accepted, register README
section 6).

Closed here, each with an existing independent verification record: EDER-F-0091 (ECS-S5-19), EDER-F-0134 and
EDER-F-0158 (ECS-S5-20), EDER-F-0159 (ECS-S5-15). Rows partial by their current source: EDER-D-0023, EDER-D-0024
(DG-001 status PARTIALLY ADDRESSED).

## Acceptance status

- PARTIAL = 0: not established; 1067 rows still need a per-row source read.
- DEFERRED = 0, N/A evidenced, every row disposed: not met. N/A (SUPERSEDED, WITHDRAWN), acceptance and deferral are
  Operator acts under the merge guard; other rows need delivery or verification, partly by AFS-W3-14 and AFS-W3-15.
- DEFERRED 25 vs the README count of 26 (DP-51): EDER-D-0111 has `snapshot_currency` DEFERRED but `disposition` is not
  DEFERRED_*, so the tool counts it UNDISPOSED (still blocking).
- Known limitation: FIXED and ACCEPTED-RESIDUAL rows are taken from `lifecycle_state` alone; their closure fields are
  checked by `check_enterprise_debt_register.py`, not by the counters.
- Gate: `--check` exits 1 today; it must exit 0 at the M3 pin (AFS-W6-11).

## Operator decisions required

1. C-DEC residual acceptance: which of the 199 `ACCEPTED_AS_STATED_RECORD_REQUIRED` and 25 DEFERRED rows become ACCEPTED-RESIDUAL
   (needs acceptance record, authority, scope; UNKNOWN impact rows cannot be accepted until classified).
2. Disposition of the 76 `DECISION_PENDING` rows (EDER_DECISION_MAP.json in `arch_freeze_program/continuation/`).
3. Whether DEFERRED rows are closed by fix (W3 task) or by acceptance; DEFERRED must reach 0 either way.
4. EDER-X-0044 (`NA_DECISION`, INGESTED): decide it so that it reaches a decided lifecycle state with evidence.
5. Whether the PARTIAL meaning above stands (EDER-F-0182).

Per-row proposed dispositions and recommended resolutions (proposal only, nothing decided):
`arch_freeze_program/eder_triage/EDER_TRIAGE_REPORT.md` and `EDER_TRIAGE_OPERATOR_LIST.md`.

Independent audit and non-author reading records (AFS-W2-03 P42, P43; citable as `independent_audit_ref`, no row closed):
[C1/C2 cards](arch_freeze_program/eder_triage/EDER_INDEPENDENT_AUDIT_C1_C2_AFS_W2_03_P42.md), [R2 reading and index](arch_freeze_program/eder_triage/EDER_INDEPENDENT_AUDIT_R2_AFS_W2_03_P42.md), [wave A](arch_freeze_program/eder_triage/EDER_INDEPENDENT_AUDIT_WAVE_A_AFS_W2_03_P42.md), [wave B](arch_freeze_program/eder_triage/EDER_INDEPENDENT_AUDIT_WAVE_B_AFS_W2_03_P42.md), [P43 non-author read](arch_freeze_program/eder_triage/EDER_NON_AUTHOR_READ_AFS_W2_03_P43.md).

Register edits, `scripts/qualification/` and `tests/unit/governance/` are elevated paths
(`governance/merge_policy/protected_paths.yaml`); no Operator-tier path is touched.
