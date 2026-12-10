# ECS-S3-10 Evidence-debt register reconciliation

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (S3, ECS-S3-10; contract C-DOC; evidence V-DOC, V-RUN).
Status: **PARTIAL - 1069 of 1073 rows verified; 4 rows held with an exact blocker (section 4).** No register row was edited (Q1: history is append-only).

## 1. Run record (V-RUN)

| Item | Value |
|---|---|
| Revision (base of the run; the result is committed on top of it) | `a3ca484201a870039925a07d756c21c3fc34400a` (`development`) |
| Register | `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` |
| Register sha256 | recorded in `reconciliation_result.json` (`register_sha256`) |
| Command | `uv run python scripts/qualification/enterprise_campaign/s3_10/reconcile_eder.py --output docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-10/reconciliation_result.json` |
| Exit code | **1** (the script fails closed while any row is not verified; here the 4 rows of section 4) |
| Result digest | sha256 `df83fdc38e624e6c239b3f5c4c7691e5f11c1786a8f21b5de6caafcb9bd1ec5e` of `reconciliation_result.json` |
| Determinism | a second run produced a byte-identical file (`cmp`) |
| Existing validator | `uv run python -m scripts.governance.check_enterprise_debt_register` -> `OK`, exit 0 |
| Negative control | the register copied with `EDER-F-0001` appended a second time: the script reports `duplicate_reg_id: ["EDER-F-0001"]`, `rows_total: 1074` |
| Lint | `ruff check` and `ruff format --check` clean on the script |

All counts below are copied from `reconciliation_result.json`, not typed by hand.

## 2. Counts against the acceptance

| Acceptance | Result |
|---|---|
| 1073 unique `reg_id` | 1073 rows, 1073 unique (F 239, D 786, X 44, N 4) |
| 0 duplicate | 0 duplicate `reg_id`, 0 duplicate `origin.id` among non-superseded rows |
| 0 orphan | 0 rows whose origin does not resolve in the dossier; 0 source entries without exactly one accounting category (below) |
| One register only | `register.jsonl` is the only file of that name under `qualification/` |
| Before values verified 1073/1073 | **1069/1073** verified, 0 failed, 4 not verifiable (section 4) |

Source accounting (each source record lands in exactly one category):

- Findings: 240 in `FINDINGS.jsonl` = 239 rows + 1 merged (`EQOA-A2-025`, merged into `EQOA-A2-002`, not a row).
- A7 entries: 1480 = 786 rows + 301 IIAC limitations covered by 39 pointer rows + 155 excluded count/summary rows (`exclusions.jsonl`) + 27 other not-an-entry rows + 211 resolved/closed/superseded not ingested. This equals the equation in `enterprise_debt_register/reconciliation.json`.
- Rows without an A7 or finding origin: 39 IIAC pointer rows, 4 skip-category rows, 1 N/A-category row, 4 post-ingest rows (EDER-N).

## 3. What "before value" was compared

Compared (per row, against the tracked dossier `enterprise_quality_oversight/campaign_a`): origin id and kind resolve; title (first 600 characters); `owner_raw`; `origin.entry_id` and `origin.src_line`; the evidence list; every tracked `path@sha[:line]` pointer resolves to a git blob with the line inside the file; for IIAC pointer rows the uid range exists and the limitation count in the title equals the range size; for skip and N/A category rows the source file exists.
Not compared: severity, classification, disposition, impact. They were rewritten after ingest by later decisions and belong to ECS-S3-11, ECS-S3-14 and ECS-S3-15.

Observed ingest projection (20 rows, listed in the result under `ingest_projection`): a row keeps at most 8 dossier pointers and cuts a narrative string at 240 characters. The kept values equal the source and the dossier holds the full list, so these rows count as verified. This is a property of the ingest, not a defect found here; no row was changed.

## 4. Exact blocker for 4 rows (EDER-N-0001..EDER-N-0004)

- **Missing input:** the primary source of the four post-ingest rows is `.tmp/session/arch-freeze/FOLLOW_UPS.md` (and, for EDER-N-0003, `.tmp/session/arch-freeze/w3-packet-1/REVIEW_PR654.md`), an untracked orchestrator workspace file. It is not in any revision, so its content cannot be compared from a clean checkout.
- **Owner:** the ARCH-FREEZE orchestrator that holds the workspace record.
- **Revision:** `a3ca484201a870039925a07d756c21c3fc34400a`.
- **What was checked instead:** tracked evidence pointers resolve (`6b94d202...`, `cb60f683...` exist as commits); `Q-WA-03`, `Q-WA-07` and `DP-54` are named in the tracked `arch_freeze_program/continuation/EDER_DECISION_MAP.json`; `A4-007-b1b2` has no tracked reference. This is secondary evidence and is not counted as verification.
- **What unblocks it:** a tracked copy of the relevant `FOLLOW_UPS.md` and review text (a documentation record by the ARCH-FREEZE owner), after which the script verifies the four rows; or an Operator or owner statement that the tracked secondary evidence is accepted. The disposition of EDER-N-0001 and EDER-N-0002 stays with ECS-S5-39. No Operator decision (D-2) was taken or needed for this record.

## 5. Consequences for later items

ECS-S3-11 may consume the 1073 rows: identity is unique and every source entry is accounted. The four EDER-N rows carry the blocker above until it is settled; `ECS-S3-10` acceptance "verified for 1073/1073" is met for 1069 rows and held for 4.
