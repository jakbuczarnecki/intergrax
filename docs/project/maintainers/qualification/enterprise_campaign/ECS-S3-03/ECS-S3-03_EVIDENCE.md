# ECS-S3-03 FRZ coverage map family-level mapping - disposition record

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-03; contract C-DSP).
- Pin state and the D-5 blocker: `D5_PIN_DECISION_REQUEST.md`; digests: `frz_coverage_digest_record.v1.json`.

## Finding

- EQOA-A6-005 (register EDER-F-0176, owner ENT-AUDIT-X, impact NON_BLOCKING_WITH_EVIDENCE): ten check categories (CMP, DUP, EXE, GOV, OBS, PLG, REC, REL, SEC, STA) were mapped in `frz_coverage.v1.json` only to the aggregator `FRZ-AUD-03`.
- Acceptance preserved by the W4 accounting row: family-level mapping for all checks; no check uses the default in certifying mode; digests that include `frz_mapping` re-rendered where pinned.

## A6-005 disposition

DELIVERED_FIX: the mapping data was corrected by `9e00819f6` (T-IGX-043-I part C, `intergrax/platform/enterprise_audit/digests.py`), an ancestor of this revision.

- Nine categories (CMP, EXE, GOV, OBS, PLG, REC, REL, SEC, STA) map to their own `FRZ-<family>-*` (`test_wd_c01_no_check_uses_the_default_fallthrough`).
- DUP (`ENT-A-DUP-01..03`) stays on `FRZ-AUD-03` through an explicit attribution row, not the default: the freeze checklist has no DUP family, so no other family can be named without a new coverage claim.
- 91 manifest checks, 0 default-fallback checks; strict artifact generation and certifying runs refuse an unmapped check (`tests/qualification/enterprise_campaign/s3_03/`).
- No pinned digest includes `frz_mapping`: the baseline pins `check_manifest_digest` only and the manifest carries no FRZ mapping field. The regenerated coverage digest is in `frz_coverage_digest_record.v1.json`.
- The held D-5 pin comes from manifest changes after the accepted baseline, not from this mapping, so it does not block this finding and the request does not name it.
- No FRZ row changes status; no independent verdict is claimed here. The matrix row (`EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`) is not edited.
