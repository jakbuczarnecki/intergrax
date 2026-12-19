# ECS-S3-10 Evidence-debt register reconciliation

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (S3, ECS-S3-10; contract C-DOC; evidence V-DOC, V-RUN).
Status: **1073 of 1073 rows verified; script exit 0.** The four post-ingest rows were verified against a tracked verbatim excerpt of their former untracked source (section 4). No register row was edited (Q1: history is append-only).

## 1. Run record (V-RUN)

| Item | Value |
|---|---|
| Revision (base of the run; the result is committed on top of it) | `a3ca484201a870039925a07d756c21c3fc34400a` (`development`) |
| Register | `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` |
| Register sha256 | recorded in `reconciliation_result.json` (`register_sha256`) |
| Command | `uv run python scripts/qualification/enterprise_campaign/s3_10/reconcile_eder.py --output docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-10/reconciliation_result.json` |
| Exit code | **0** (the script fails closed while any row is unverified or failed) |
| Result digest | sha256 `621a3a27efd4327d9189262ef47ab934e24f214b4f9ac23884a492459d87550a` of `reconciliation_result.json` |
| Determinism | two further runs (one to the file, one to stdout) were byte-identical (`cmp`) |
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
| Before values verified 1073/1073 | **1073/1073** verified, 0 failed, 0 not verifiable (1069 against the dossier, 4 against the tracked excerpt, section 4) |

Source accounting (each source record lands in exactly one category):

- Findings: 240 in `FINDINGS.jsonl` = 239 rows + 1 merged (`EQOA-A2-025`, merged into `EQOA-A2-002`, not a row).
- A7 entries: 1480 = 786 rows + 301 IIAC limitations covered by 39 pointer rows + 155 excluded count/summary rows (`exclusions.jsonl`) + 27 other not-an-entry rows + 211 resolved/closed/superseded not ingested. This equals the equation in `enterprise_debt_register/reconciliation.json`.
- Rows without an A7 or finding origin: 39 IIAC pointer rows, 4 skip-category rows, 1 N/A-category row, 4 post-ingest rows (EDER-N, verified against the tracked excerpt).

## 3. What "before value" was compared

Compared (per row, against the tracked dossier `enterprise_quality_oversight/campaign_a`): origin id and kind resolve; title (first 600 characters); `owner_raw`; `origin.entry_id` and `origin.src_line`; the evidence list; every tracked `path@sha[:line]` pointer resolves to a git blob with the line inside the file; for IIAC pointer rows the uid range exists and the limitation count in the title equals the range size; for skip and N/A category rows the source file exists; for the post-ingest rows see section 4.
Not compared: severity, classification, disposition, impact. They were rewritten after ingest by later decisions and belong to ECS-S3-11, ECS-S3-14 and ECS-S3-15.

Observed ingest projection (20 rows, listed in the result under `ingest_projection`): a row keeps at most 8 dossier pointers and cuts a narrative string at 240 characters. The kept values equal the source and the dossier holds the full list, so these rows count as verified. This is a property of the ingest, not a defect found here; no row was changed.

## 4. Post-ingest rows EDER-N-0001..EDER-N-0004 (blocker closed)

The primary source of these rows is the untracked orchestrator file `.tmp/session/arch-freeze/FOLLOW_UPS.md` (main checkout). Following the coordinator's instruction, verbatim excerpts of only the cited sections are now tracked under `sources/`:

- `sources/FOLLOW_UPS.L11-L18.txt` (Q-WA-03, Q-WA-07, EQO-A addendum 4 with DP-54) and `sources/FOLLOW_UPS.L28-L31.txt` (A4-007 seams b1/b2, PT-WB merge, ownership correction), extracted by line range with no edits.
- `sources/MANIFEST.json` records the full file's sha256 `b167826345b5db977ecc51dc132ac0506baee3be07196ee6f668b1b0c93a1038`, 59806 bytes, 200 lines, mtime `2026-11-20T06:04:40Z`, the per-excerpt sha256 and the row-to-excerpt map. A grep of the full file for token, secret, password, API key, bearer and `sk-` found no match; the excerpts were read in full.
- The script checks the excerpt digests against the manifest, then requires the origin id (`A4-007-b1b2`: `A4-007`, `b1`, `b2`) and every ticket, node, PR, path and decision token of the row title and owner text to occur in the excerpt. All four rows pass (`post_ingest_excerpt_checks` in the result: 0 tokens missing).
- Limits, stated plainly: the excerpt is a copy made at this revision; the original file remains untracked and its provenance rests on the recorded digest and mtime. EDER-N-0003 also cites `w3-packet-1/REVIEW_PR654.md` as a second workspace pointer; it is not covered by an excerpt (listed under `workspace_pointers_not_covered`). Its title claims are supported by lines 28, 30 and 31 of `FOLLOW_UPS.md`. The disposition of the rows is not part of this item (ECS-S5-39 for EDER-N-0001 and EDER-N-0002).

## 5. Consequences for later items

ECS-S3-11 may consume the 1073 rows: identity is unique and every source entry is accounted. The acceptance "verified for 1073/1073" is met.
