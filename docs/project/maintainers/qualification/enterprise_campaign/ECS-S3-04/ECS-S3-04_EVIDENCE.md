# ECS-S3-04 Audit report header truth - evidence record

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-04)
- Base revision: `a3ca484201a870039925a07d756c21c3fc34400a` (development at start); gap class G-EVD; no product change (I-9, proof only).
- Owning module: `intergrax/platform/enterprise_audit/report.py` (`render_markdown`, header lines Status/Mode/Coverage achieved/Certifying run), fed by `coverage.py::compute_coverage_label` and `runner.py`.

## Finding

- EQOA-A6-008 (register EDER-F-0179): a non-certifying FAST run promotes PARTIAL to PASS when only TRACKED_DEBT drift remains. The runner discloses this (`status_promoted_from=PARTIAL` limitation, tracked_debt_count); promotion is limited to non-certifying FAST with a complete mandatory floor (PT-WD tests D01..D07 already pin this).

## Header behaviour (verified, no defect)

- FAST (any state, promoted or not): header shows `Mode: FAST`, `Coverage achieved: PARTIAL`; the tokens FULL and FREEZE do not occur.
- FULL/FREEZE with a blocking finding or skipped checks: `Coverage achieved: PARTIAL`, never FULL.
- FULL/FREEZE with every check executed and no blocking finding: `Coverage achieved: FULL` (truthful); with TRACKED_DEBT only the Status stays PARTIAL, never PASS, and `Certifying run: no` is shown for non-certifying runs.
- The `Mode` line names the requested mode; it is not a coverage claim, the coverage claim is the separate line.

## Tests and commands

- New: `tests/qualification/enterprise_campaign/s3_04/test_audit_report_header_truth.py` (8 cases, negative and promoted).
- Command: `uv run pytest tests/qualification/enterprise_campaign/s3_04 tests/qualification/ent_audit_x/unit/test_wd_fast_promotion_disclosure.py tests/qualification/ent_audit_x/unit/test_coverage_label.py -q`
- Result: exit 0, 24 passed (test-claim and test-record via `igx_goal`, epoch 1). First run exposed 2 failures that were a wrong test premise (tracked-debt-only runs legitimately report coverage FULL), corrected in the test, not in product code.

## A6-008 disposition

CLOSED_WITH_EVIDENCE: header and promotion disclosure behave correctly on this revision; negative and positive tests exist. The matrix row (`EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`) is not edited here (outside the write set); the orchestrator records the status update.
