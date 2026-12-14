# W7 FRZ family packages (PREPARED)

Status: PREPARED, not started. Every result cell below is empty or "not measured"; this file records no PASS, signature or verdict. Prepared on `development` @ `1725ee5aa` (2026-12-14). Scope: stage W7 (AFS-W7-01..23) of the [ARCH-FREEZE specification](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (W7 stage ~L1100-1230, Appendix A from L1374, exclusions X-1..X-6 at L60-65).

Supersedes (they stay as history, pinned at `d043a21c6`, Polish, DRAFT): [W7_PT_Q13_PREP_DOSSIER](W7_PT_Q13_PREP_DOSSIER.md), [W7_ENTRY_PREP_DOSSIER](W7_ENTRY_PREP_DOSSIER.md), [W7_PT_VBN_PREP_DOSSIER](W7_PT_VBN_PREP_DOSSIER.md), [W7_DS_ADM_PREP_DOSSIER](W7_DS_ADM_PREP_DOSSIER.md). Decisions are prepared by another item (AFS-PREP-D, `LATER_GATE_DECISION_PACKET.md`); this file only names them.

Row source of truth: row text in [ARCH_FREEZE_REQUIREMENT_TRACE](../../ARCH_FREEZE_REQUIREMENT_TRACE.md); row to task map in spec Appendix A; per-row negative tests in [rw_plan.v1.json](../rw_plan.v1.json) (reference only; the specification is the sole scope and wins on any difference) `code_fix_inventory` (39 rows, 71 node entries, 62 unique nodes); snapshot in [FRZ acceptance matrix](../../ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md) (point in time at `a0624e28`, stale).

## 1. Row count check (spec Appendix A, recounted today)

225 rows, 26 families, matches the spec and `verify_arch_freeze_plan_traceability.py` (exit 0: FRZ=225, families=26, dangling_open_frz=0). Listed counts: TEN 12, CMP 8, BND 6, CTR 6, DEBT 6, DOC 6, OBS 7, OWN 5, PLG 8, PRD 12, REG 10, REL 11, RPL 4, SEC 10, TYP 6 (sum 117): **0 mismatches**. Other 11 families: AUD 10, CFG 8, CTL 12, EVOL 10, EXE 7, FRZ 13, GOV 10, HRN 8, REC 10, STA 8, TRC 12 (sum 108). 117 + 108 = 225.

The trace file has 251 lines beginning `| FRZ-` (extra tables, not duplicates); the matrix has 225 rows.

## 2. Row list by family (all 225 rows)

Row IDs are `FRZ-<FAM>-NN`; the family has rows 01..N. Task = owning W7 task (Appendix A). "Baseline" = status column in Appendix A.

| Family | N | W7 task | Baseline | Spec prerequisites (W7-08..20 table, L1180-1206) |
|---|---|---|---|---|
| BND | 6 | W7-08 | OPEN | W3-01, W3G-09, W5-08 |
| CTR | 6 | W7-09 | OPEN | W3-10, W3-20, W5-08 |
| DEBT | 6 | W7-10 | OPEN | W2-03, W3-14, W3-15 |
| DOC | 6 | W7-11 | OPEN | W2-02, W5-03..06, W5-08 |
| OBS | 7 | W7-12 | OPEN | W3-14, W6-05 |
| OWN | 5 | W7-13 | OPEN | W3-02, W3-20, W6-04 |
| PLG | 8 | W7-14 | OPEN | W3-03, W3-07, W3-13, W3-20 (PLG-02 = X-3) |
| PRD | 12 | W7-15 | OPEN | W3-03..05, W5-02, W5-04 (X-1 rows stay OPEN) |
| REG | 10 | W7-16 | OPEN | W2-05, W2-07, W4E-03 |
| REL | 11 | W7-17 | OPEN | W3-04, W3-10, W3-11 |
| RPL | 4 | W7-18 (and W7-04) | OPEN | W3-17, W7-04 (after VBN acceptance) |
| SEC | 10 | W7-19 | OPEN | W3-07, W3-12, W3-13, W3-18 (X-1, X-2 recorded) |
| TYP | 6 | W7-20 | OPEN | W2-04, W3-16, W3-17 |
| TEN | 12 | W7-06 | PASS | W7-04, W6-06, W2-09, W3-18, W3-19 |
| CMP | 8 | W7-07 | PASS | W7-04, W2-05 |
| EXE 7, GOV 10, TRC 12, STA 8, REC 10, CFG 8, CTL 12, HRN 8 | 75 | W7-02 and W7-05 | PASS | W7-04, W6-05, W6-07 |
| EVOL | 10 | W7-05 | PASS - SCOPED | same |
| AUD | 10 | W7-05 | PASS | same |
| FRZ | 13 | W7-01 (LOCK) and W7-05 | OPEN | same |

Exclusions that keep rows OPEN or N/A (recorded, not hidden): X-1 FRZ-PRD-01, -02, -03 (live part), -08 (live part), FRZ-SEC-04 (live part); X-2 FRZ-SEC-05, -06 (NOT_CLAIMED part); X-3 FRZ-PLG-02 (N/A WITH EVIDENCE). W8 set (closure rows): FRZ-FRZ-01, -02, -09, -10, -13.

## 3. Serial spine and the Q13 certifying run

W7-01 LOCK, then W7-02 (Q13), then W7-03, then W7-04; the family packages in section 4 start after W7-04. W7-21, W7-22 and W7-23 follow all packages.

| Task | Item | Command / check | Prerequisites | Result |
|---|---|---|---|---|
| W7-01 | LOCK (FRZ-FRZ-11 mechanics, ladder rows G2/R/FCS/M3) | `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` (old-plan verifier, reference only; today: PLAN_STRUCTURE PASS, CODE_FIX_OWNERSHIP 39/39, NAMED_NEGATIVE_TESTS 39/39, RED_FIRST COMPLETE, RW_PLAN_AUDIT NOT_PERFORMED) | W5 complete, W6 complete, held-path freeze `held_path_freeze.v1.json` is INACTIVE (`g2_sha` null) until G2 | not measured |
| W7-02 | Q13 certifying run at M3 (TEST_EXECUTION, AUDIT_EXECUTION) | `uv run python scripts/enterprise_audit/run_enterprise_audit.py run --mode FREEZE --output-dir .tmp/proof/arch-freeze-q13/ --evidence-bundle`; certifying runs need a clean detached checkout at M3 (`runner.py` rejects a dirty tree; MEP-AF2 L455); no `--non-certifying`, no `--check-id` subset | M3 pinned; `uv run` extras `dev-ci`, `dev-unit-cert`, `mcp`, `vector-qdrant` installed (see section 6); accepted baseline for the current check manifest | not measured |
| W7-03 | ECAP 2.C verdict | `uv run python scripts/qualification/ecap_section_2c_gate.py --mode FREEZE --expected-sha <M3> --report <f> --classification <f> --as-of <date> --output <f>`; exit 0 PASS, 1 FAIL, 2 contract error | W7-02, W3G-06, W5-09 | not measured |
| W7-04 | VBN verdict (PT-VBN, sections 2.1-2.7 and SQLite annex) | per [ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER](../../ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md) | W5-10 final dossier, W7-02 | not measured |

Expected Q13 duration: **not recorded**. No past FULL run records wall time ([EC17_EVIDENCE_RUNS](../../EC17_EVIDENCE_RUNS.md) L46 has the last FULL attempt: exit 1, 91/91 checks, BLOCKED on `BASELINE:MANIFEST_DIGEST`; WBS cites an earlier 85/85 PASS at `f7ce9dae` with no duration). Plan one background run with a bounded timeout and record the duration on the first run (G2-pre rehearsal, see section 9).

## 4. Parallel qualification packages (after W7-04; disjoint row scope)

Partition of 225 rows: 23 + 24 + 21 + 17 + 12 + 12 + 8 + 108 = 225; no family appears twice.

| Pkg | Families (rows) | W7 tasks | Row count | Environment | Depends on (beyond W7-04) |
|---|---|---|---|---|---|
| P1 structure | BND, OWN, CTR, TYP | 08, 13, 09, 20 | 23 | base `uv run` | W3-01, W3-02, W3-10, W3-16, W3-17, W3-20, W3G-09, W5-08, W6-04 |
| P2 plugin/product/replay | PLG, PRD, RPL | 14, 15, 18 | 24 | base; PRD-01..03, -08 live parts X-1 | W3-03..05, W3-07, W3-13, W3-17, W3-20, W5-02, W5-04 |
| P3 security/reliability | SEC, REL | 19, 17 | 21 | base | W3-04, W3-07, W3-10..13, W3-18 |
| P4 observability/regression | OBS, REG | 12, 16 | 17 | `--extra vector-qdrant` for ENT-A-REG-03 | W3-14, W6-05, W2-05, W2-07, W4E-03 |
| P5 debt/doc | DEBT, DOC | 10, 11 | 12 | base | W2-02, W2-03, W3-14, W3-15, W5-03..06, W5-08 |
| P6 tenant | TEN | 06 | 12 | `--extra mcp` (fastmcp) | W6-06, W2-09, W3-18, W3-19 |
| P7 compatibility | CMP | 07 | 8 | base | W2-05 |
| P8 historical and freeze | EXE, GOV, TRC, STA, REC, CFG, CTL, HRN (75), EVOL 10, AUD 10, FRZ 13 | 05 (plus the W7-02 evidence) | 108 | `dev-ci` (duckdb) | W6-05, W6-07 |

Package output per row: a promotion record in [PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST](../../PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md) with the M3 SHA, the evidence node and the audit row. Result for every row today: not measured.

Coordination rule: all packages write to the same checklist and matrix. Keep each package's edits line-disjoint (family rows only) and merge packages one at a time; W7-21 recounts after the last merge.

## 5. Evidence per family today (verified; nodes are in `rw_plan.v1.json`)

Ownership and acceptance come from the specification only. Node ids, red-first statuses (RED_FIRST_OUT, RED_AT_PREFIX) and `verify_rw_plan_phase_check3` results below are taken from the older `rw_plan.v1.json`: reference, not scope; a difference to the specification is resolved in favour of the specification.

"Nodes" counts the `negative_tests` entries of that family in `code_fix_inventory` (id `NT-<FAM>-nn-k`); each file and function exists today (static check, all 71 entries). `--collect-only` on the 62 unique nodes: 71 tests collected; 2 files fail in the base environment (`fastmcp` missing), collect with `--extra mcp`. No test was run. "Accepted evidence" = matrix `ACCEPTED_EVIDENCE_SHA`; all 40 cited SHAs exist in the repository.

| Family | Code-fix rows | Nodes | Matrix accepted evidence | Stale or missing |
|---|---|---|---|---|
| BND | 04, 05, 06 | 5 | BND-01..05 cited; BND-06 none | BND-06 no SHA; snapshot predates W3-01/W3G-09 |
| CTR | 01, 02, 06 | 4 | not verified | snapshot only; W3-10 legacy work merged (#1497 red-at-prefix record); W3-20 record `AFS_W3_20_REGRESSION_GATES_RECORD.md` |
| DEBT | 02, 03, 04 | 5 | none | all 6 rows without SHA; depends on EDER (section 8) |
| DOC | none | 0 | none | all 6 rows without SHA; D03 closed with 3 lost digests ([AFS_W2_02 record](../../AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md)) |
| OBS | none | 0 | none | all 7 rows without SHA; no negative node |
| OWN | 02, 03, 05 | 4 | OWN-04, -05 none | W3-02 legacy work merged (#1497, `AFS_W3_01_02_10_RED_AT_PREFIX_RECORD.md`) |
| PLG | 01, 02 (OUT), 05, 06, 07 (OUT) | 10 | PLG-03..08 none | PLG-02 is X-3 in the spec; PLG-07 passes at the prefix per the old red-first record |
| PRD | 03, 05, 08 (OUT) | 6 | 10 of 12 none | PRD-08 prefix evidence is historical non-evidence (exit 2 collection error vs exit 0 text) |
| REG | 09 | 2 | REG-04, -07, -10 none | check ENT-A-REG-03 needs `qdrant-client` |
| REL | 07 (OUT), 09, 10 | 5 | 9 of 11 none | REL-07 passes at the prefix |
| RPL | 04 (OUT) | 2 | RPL-04 none | RPL-04 passes at the prefix; needs W7-04 |
| SEC | 04, 06 | 4 | 7 of 10 none | W3-07/W3-13 status to verify |
| TYP | 01, 03, 05 | 5 | TYP-01, -03, -05 none | W3-16 (T-IGX-051-G) and W3-17 (T-IGX-078-C, #892) legacy tickets merged; spec acceptance records not found |
| TEN | 01, 02, 07, 10 | 10 | PASS family | EC17: ENT-A-TEN-01 and -02, TEN-IDENTITY failed on `test_tenant_x_final_current_head.py:16` and `test_tenant_x_r1_current_head.py:23` (2026-12-08) |
| CMP | none | 0 | PASS family | check manifest digest changed since accepted baseline |
| CFG | 02, 06, 08 | 6 | 7 of 8 none | historical rows without SHA |
| EXE | 02 | 2 | 4 of 7 none | historical rows without SHA |
| FRZ | 10 | 1 | all 13 none | FRZ-FRZ-10 is owned by W3G-01, -02, -05 (technical part, legacy tickets merged), W5-07, W5-08, W7-01, W7-05, W8-01, -03, -04, -05 (spec Appendix A, L1573). NT-FRZ-10-1 (matrix L983-994) is covered by `tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_nt_frz_10_1_held_change_without_exception_is_denied` over `scripts/governance/verify_held_path_freeze.py`. The record `held_path_freeze.v1.json` is INACTIVE (`g2_sha` null), so the policy is not yet active: W5-07 activation and W7-01 G2 recording are the open steps |
| GOV, TRC, CTL, HRN, STA, REC, EVOL, AUD | none | 0 | STA 6, REC 8, HRN 7 none; EVOL and AUD all none | re-qualification evidence comes only from the Q13 run (W7-02) |

Row-level node ids: filter `code_fix_inventory` by `frz_id`. Not repeated here.

## 6. Environment matrix

| Need | Used by | Source |
|---|---|---|
| base `uv run` | most families | project default |
| `--extra mcp` (`fastmcp`) | TEN-02, TEN-07 nodes (`test_nt_ten_red_first_probes.py`, `test_rw_tenant_mcp_client_asserted_tenant.py`) | collection error without it; collects 8 tests with it |
| `--extra vector-qdrant` | ENT-A-PRD-01, -02, ENT-A-REG-03 | EC17 rerun table |
| `--extra dev-ci` (`duckdb`) | VBN-REACHABILITY | EC17 rerun table |
| GA2R used `dev-ci`, `dev-unit-cert`, `mcp` | red-first record | rw_plan |
| clean detached checkout at M3 | Q13, FREEZE | MEP-AF2 L455 |

Single pytest process at a time per package, no xdist, at least 3 GB free RAM (core rules).

## 7. Role separation (Q2)

Four mutually distinct auditors, none of whom produced the audited artifact; the certifier of ENTRY is not the activation delegate.

| Auditor | Task | Audited item | Must differ from |
|---|---|---|---|
| A1 PT-Q02 | W4-01 | W4 evidence | A2, A3, A4 |
| A2 ECAP-2C | W7-03 | ECAP 2.C at M3 | A1 (spec: "distinct from AFS-W4-01"), A3, A4 |
| A3 PT-VBN | W7-04 | VBN verdict | A1, A2, A4 |
| A4 W8-INDEP-CONFIRM | W8-03 | 12 confirmation items | A1, A2, A3 |

Family row auditors (V-AUD per row) are independent of the producer of that family's change (W3 ticket author). Named persons: not assigned (decision record, AFS-PREP-D). Activation delegate record: OD-AF-16a delegation file is not published (see section 9).

## 8. Counters and ENTRY inputs

| Item | Check | Command | Result |
|---|---|---|---|
| W7-21 COORD | 225 rows / 26 families; architecture-scoped OPEN = 0, BLOCKED = 0 except W8 set; only X-1 rows OPEN after W8 | `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` (today PASS=116, OPEN=109) | not measured at M3 |
| W7-21 EDER | `freeze_ready` | `uv run python scripts/qualification/eder_freeze_counters.py --check` (today `freeze_ready=false`: 1073 rows; FIXED 78, DEFERRED 25, UNDISPOSED 970; PARTIAL NOT_ESTABLISHED, 698 unassessed) | not measured at M3 |
| W7-22 ENTRY | ladder row ENTRY; L499 check PASS; inputs: LOCK, W7-02..04, all packages, W7-21 | decision record (C-DEC, V-DEC) | not set |
| W7-23 | ladder rows AUDIT_EXECUTION, EVIDENCE_PUBLICATION, CERTIFICATION_PUBLICATION; each SHA ancestor of `development`; `executable_identity_violations(M3, SHA)` empty (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py:816`) | pytest on EBH-7 identity gate | not set |

Ladder today ([ARCH_FREEZE_SHA_LADDER](../../ARCH_FREEZE_SHA_LADDER.md)): G2, R, FCS, M3, AUDIT_EXECUTION, CERTIFICATION_PUBLICATION NOT SET; FREEZE_CERTIFICATION, TEST_EXECUTION, EVIDENCE_PUBLICATION TBD; AUDIT_BASELINE_2 `7960ae7f` PINNED; ACCEPTED_BASELINE_SHA `480550d8` LOCKED.

## 9. Start conditions and blockers (verify before W7-01)

- Merged-task check against git history by legacy ticket id and against records (not by PR subject): present: W3-01, -02, -10 (#1497 record), W3-03, -04 to -09, -11, -12, -13, -14, -15 (T-IGX-051-H, #897), -16 (T-IGX-051-G), -17 (T-IGX-078-C, #892), -18..-24; W3G-01 (T-IGX-052-I guard), W3G-02 (`.github/workflows/held-path-freeze.yml`), W3G-05 (T-IGX-052-B, `.github/workflows/arch-freeze-manifest-drift.yml`), W3G-04, -06, -07, -09. Whether each meets its spec acceptance (V-GATE record) is not verified here. No merge evidence found for W4*, W5-02..11, W6*, W4E-03.
- G2, R, FCS and M3 are NOT SET, so W7 cannot start; W4 to W6 are open.
- Open decisions (prepared elsewhere): OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b OPEN in the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md); EDER-D-0170/0172/0173 in `EDER_DECISION_MAP.json`.
- Spec inconsistency to fix before W7-05 starts: W7-05 scope text names CMP and TEN (owned by W7-07 and W7-06 in Appendix A) and names only FRZ-11, while Appendix A maps all 13 FRZ-FRZ rows to W7-05 (rows 03..08 and 12 are in no scope text; W8-03 covers 01, 02, 09, 10, 13). Section 4 follows Appendix A.
