# AFS-W7: row carry record for M3 `af686cd4` and G2 g9 (AFS-W7-05-P412)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05..W7-23, section 1.8a).

Independent row review of 2026-12-29. **It changes no checklist status, writes no Operator decision, accepts no RESIDUAL,
promotes no FRZ row and requests no ENTRY.** No source run's SHA is altered. A test that was not run is not reported as PASS.

## Pins

| Name | SHA |
|---|---|
| M3 (pinned by delegate, not Operator-ratified) | `af686cd497310f2133eae49caac86428a2a77546` (tree `ab4d80ba897605c28c0705997bbfeabf539a9310`) |
| Previous pin T4 | `277d417a70050850833c078bab1818be92d36145` |
| G2 (g9) | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Branch base of this review | `ba18033ad8e8960892473ce4d79fb76a95cd12f1` |

## Method

1. Input: the 225 per-row verdicts of the [T4 row verdict index](AFS_W7_T4_ROW_VERDICT_INDEX.md) and the files it cites.
2. `git diff --name-only 277d417a70 af686cd497` was screened against each row's cited tests (with their import closure), code and documents.
   The architecture documents (`docs/project/architecture`) and the security architecture and PRD-12 procedure documents are unchanged.
3. A row STANDS when its cited evidence was re-established: cited tests green at a tree identical to M3 outside `docs/` (and/or the
   local run below), or, for rows without a test citation, a checker rerun or a reading stated in the row.
   The CI runs below ran at SHAs whose `git diff --name-only <sha> af686cd497` lists only `docs/` paths.
4. A row whose cited test files were not all executed is PENDING (evidence), whatever its changed-path screen says. No row is carried
   on a changed-path screen alone. The import closure is coarse, so PENDING is the conservative reading, not a finding of a defect.

## Evidence

| Source | SHA | Result |
|---|---|---|
| `ci full` run 52233897973 (marker `gate and not no_ci`) | `924360fe6139d3e9dbb49d865108dfbc734cca14` | every non-skipped job success |
| `ci pt_b01` 52265229407, `ci pt_b02` 52265251696 | `6c0f71a0014a360bcf2464deeff20b237d054874` | success |
| `ci pt_v03` 52268007694 | `6c0f71a0014a360bcf2464deeff20b237d054874` | success |
| EBH-7 L3 run 52577791260 | `5f0d22e111` | success |
| ENT-AUDIT-X nightly 52499075405 | M3 itself | FULL, certifying, PASS, 91 checks, 0 findings |
| `boundary-gates` 52373076317 | `0f80e85213` | success |
| Checkers at the branch base (equals M3 outside `docs/`) | - | manifest drift OK (G2 `4d605cc0`); closed-world reachability OK; debt register OK; EDER counters exit 0 (1073 rows, partial 0, unassessed 0); compatibility seams OK (169) |
| Rulesets read (AUD-10) | live | `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates` required, no bypass |
| Local targeted run, 36 files, Windows | branch base | 829 passed, 11 skipped in 15:07. All 11 skips are `test_reference_physical_egress_qualification.py` (Linux/WSL2 only); that file counts as not run |
| Local run, 2 tenant files under `tests/unit/applications` | branch base | 29 passed |

The local runs have no `igx_goal test-record` entry: the call was refused to this sub-agent with `stale lease ... stand down`.
Logs: `.tmp/proof/w7-rows-g9/` (not committed).

## Re-verdicts

- **TEN-02, TEN-04, TEN-05, TEN-11: PASS** (T4: ND / FAIL). The cross-tenant read found by the
  [T4 triage](rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md) is closed: `intergrax/tools/core/run_tenant_handler.py` and
  `intergrax/tools/providers/rag/run_tenant.py` refuse a missing or foreign tenant and force the run tenant; graph handlers check
  the node owner; raw Cypher/SQL is refused. Negative tests `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py`,
  `tests/unit/tools/core/test_run_tenant_bound_tools.py` and `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` carry the
  `gate` marker and are green in run 52233897973.
- **FRZ-12: PASS** on the ENT-AUDIT-X certifying run at M3.
- **REG-07: FAIL (LOW)** stands; **DOC-01: FAIL (LOW)** stands. Their OD-AF-85 points 2 and 3 carry because the ruled evidence is unchanged.
- OD-AF-85 points 4, 5, 7 and 8 also carry (evidence unchanged). Point 6 (REG-05) does **not** carry: its ruled evidence (the
  `compat_x` reconciliation files) changed and those nodes are now under OD-AF-107.
- The X-1 and X-3 sets are specification scope and are not SHA-bound.

## Per-task result (AFS-W7-05..W7-20, except W7-12)

STANDS = verdict at T4 carried by section 1.8a. RE-PASS = ruled again here. OPERATOR = rests on a decision bound to an older SHA.
PENDING = evidence not re-established at M3. W8 = ruled only in W8-03. W7-06 and W7-07 rows are also inside the W7-05 line.

| Task / families | Rows | STANDS | RE-PASS | FAIL | OPERATOR | PENDING | W8 |
|---|---|---|---|---|---|---|---|
| AFS-W7-05 (EXE GOV TRC STA REC CFG CTL HRN CMP TEN EVOL AUD, FRZ-11) | 116 | 41 | 4 | 0 | 1 | 70 | 0 |
| AFS-W7-06 (TEN) | 12 | 8 | 4 | 0 | 0 | 0 | 0 |
| AFS-W7-07 (CMP) | 8 | 0 | 0 | 0 | 0 | 8 | 0 |
| AFS-W7-08 (BND) | 6 | 6 | 0 | 0 | 0 | 0 | 0 |
| AFS-W7-09 (CTR) | 6 | 4 | 0 | 0 | 0 | 2 | 0 |
| AFS-W7-10 (DEBT) | 6 | 3 | 0 | 0 | 2 | 1 | 0 |
| AFS-W7-11 (DOC) | 6 | 3 | 0 | 1 | 1 | 1 | 0 |
| AFS-W7-13 (OWN) | 5 | 1 | 0 | 0 | 0 | 4 | 0 |
| AFS-W7-14 (PLG) | 8 | 0 | 0 | 0 | 1 | 7 | 0 |
| AFS-W7-15 (PRD) | 12 | 5 | 0 | 0 | 0 | 7 | 0 |
| AFS-W7-16 (REG) | 10 | 1 | 0 | 1 | 0 | 8 | 0 |
| AFS-W7-17 (REL) | 11 | 3 | 0 | 0 | 0 | 8 | 0 |
| AFS-W7-18 (RPL) | 4 | 4 | 0 | 0 | 0 | 0 | 0 |
| AFS-W7-19 (SEC) | 10 | 3 | 0 | 0 | 0 | 7 | 0 |
| AFS-W7-20 (TYP) | 6 | 5 | 0 | 0 | 0 | 1 | 0 |
| FRZ family (W7-05 has FRZ-11 only; rest rows of W6/W8) | 13 | 5 | 1 | 0 | 1 | 1 | 5 |
| **All 225 rows** | 225 | 83 | 5 | 2 | 6 | 124 | 5 |

**No task W7-05..W7-20 meets its acceptance at M3** except as follows: the row sets of W7-06 (TEN), W7-08 (BND) and W7-18 (RPL)
have every row STANDS or RE-PASS. That is a row-verdict fact only; their checklist rows are not promoted here.

## Pending evidence: size

635 distinct cited test files stand behind the PENDING and OPERATOR rows and were not executed at a tree identical to M3 (largest
groups: `ent_audit_x`, `pdc_x`, `prod_q`, `ebh_7`, `evol_x`, `compat_x`). This exceeds the task's limit of about 30 files or 40
minutes, so they were not run. Rows FRZ-PRD-04, 05, 10 and 12 additionally cite a local run list that resolves to no file set.

## AFS-W7-21: counters

`scripts/governance/arch_freeze_counters.py` at the branch base (exit 0, no malformed row): 225 rows, 26 families; checklist
status PASS 116, OPEN 109; architecture-scoped outside the allowed set: CLOSED mode 92 OPEN, 0 BLOCKED; ENTRY mode 87 OPEN,
0 BLOCKED. **Acceptance (OPEN = 0, BLOCKED = 0 except the W8 set) is not met.** No checklist status was changed: promotion is
reserved. The checklist's PASS also stands for rows this record lists as PENDING (DF-271).

## AFS-W7-23: publication ladder rows

`AUDIT_EXECUTION_SHA` = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; `EVIDENCE_PUBLICATION_SHA` and
`CERTIFICATION_PUBLICATION_SHA` = `5fb67accd5bd26ef3334b133da28e271c9683e1e`, as named by the g9 activation record. Both are
ancestors of `development` and identical to M3 outside `docs/`. **Acceptance is met only in part:** the rows are present and
ancestral, but `executable_identity_violations(M3, SHA)` is not empty, because both SHAs precede M3 (DF-270). Accepting that is a
reading of a requirement and is not decided here.

## Consolidated Operator question (bound to M3 `af686cd4` and G2 `4d605cc0`)

OD-AF-82 is bound to G2 `75879377` and M3 `277d417a70` and has no carry clause. No row below is decided by this record.

1. OD-AF-82 point 2: keep DOC-06 and DEBT-02 as X-1 exclusions at `af686cd4`?
2. Point 3: accept the unwired HRN-08 points as RESIDUAL at `af686cd4` (the RAG tenant cause of its FAIL is fixed)?
3. Point 4: accept DEBT-04 (PDC-D6-R024) as RESIDUAL at `af686cd4`?
4. Point 5: accept EX-L-04 and EX-L-14 (FRZ-08) at `af686cd4`?
5. Point 6: keep PLG-02 as N/A WITH EVIDENCE (X-3) at `af686cd4`?
6. Point 13: the W8 rows FRZ-01, 02, 09, 10, 13 are ruled by the independent auditor in W8-03 and ratified by the Operator, as before?
7. Point 14: is the AI row reviewer and auditor independent for row verdicts at `af686cd4` (OD-AF-106 covers B6 only)?
8. W7-23: do publication SHAs that precede M3, with an identical tree outside `docs/`, satisfy its identity acceptance?

- **Option A (recommended):** yes to 1-8, each bound to `af686cd4`. Consequence: the six OPERATOR rows and the two ladder values
  become usable at M3; PENDING rows, DEBT-04's unrun tests included, still need their runs. Cost: one answer.
- **Option B:** no. Consequence: the six rows stay open and each needs a repair or a new ruling; W7-23 needs new publication
  records after M3. Cost: at least one further package and, for product changes, a new pin.

The other OD-AF-82 points (1, 7-12) are not re-decided here and no row above is classified OPERATOR because of them.

## Per-row table

| Row | Verdict at T4 | At M3 | Basis at M3 |
| --- | --- | --- | --- |
| FRZ-REG-08 | PASS (A) | PENDING | cited tests not re-run at M3: qual_x 8 |
| FRZ-SEC-01 | PASS (A) | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-SEC-04 | PASS (A) | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-SEC-05 | PASS (architecture part); provider part NOT_CLAIMED | PENDING | cited tests not re-run at M3: tests/integration 1 |
| FRZ-SEC-06 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144, tests/unit 8 |
| FRZ-SEC-09 | PASS (A) | PENDING | cited tests not re-run at M3: pdc_x 2 |
| FRZ-REL-03 | PASS (A) | PENDING | cited tests not re-run at M3: pdc_x 1, prod_q 46, tests/unit 7 |
| FRZ-REL-05 | PASS (A) | PENDING | cited tests not re-run at M3: pdc_x 144, tests/unit 4 |
| FRZ-REL-08 | PASS (A) | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-REL-09 | PASS (A) | PENDING | cited tests not re-run at M3: tests/unit 3 |
| FRZ-REL-10 | PASS (A) | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-REL-11 | PASS (A) | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-PRD-02 | EXCLUDED (X-1), stays OPEN | STANDS | excluded by X-1 (specification scope, not SHA-bound); stays OPEN |
| FRZ-PRD-03 | PASS (A) | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-PRD-04 | PASS (A) | PENDING | cited local run L (prod_q) not re-run at M3 |
| FRZ-PRD-08 | PASS (A) | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-PRD-11 | PASS (A) | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-PRD-12 | PASS (A) | PENDING | cited local run L (prod_q) not re-run at M3 |
| FRZ-BND-01 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-BND-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-BND-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-BND-04 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-BND-05 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-BND-06 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-OWN-01 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-OWN-02 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-OWN-03 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-OWN-04 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 5, tests/unit 4 |
| FRZ-OWN-05 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 5, tests/unit 4 |
| FRZ-CTR-01 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-CTR-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTR-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTR-04 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-CTR-05 | PASS | STANDS | judgement renewed: the change adds no port |
| FRZ-CTR-06 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TYP-01 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 17, pdc_x 144 |
| FRZ-TYP-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TYP-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TYP-04 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TYP-05 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TYP-06 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-PLG-01 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-PLG-02 | N/A WITH EVIDENCE (X-3) | OPERATOR | OD-AF-82 point 6 (N/A WITH EVIDENCE, X-3) |
| FRZ-PLG-03 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 5, tests/unit 4 |
| FRZ-PLG-04 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-PLG-05 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 5 |
| FRZ-PLG-06 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-PLG-07 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-PLG-08 | RESIDUAL (UPGRADE part only) | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 6, tests/unit 4 |
| FRZ-RPL-01 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-RPL-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-RPL-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-RPL-04 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-EXE-01 | PASS | PENDING | cited tests not re-run at M3: governance 2, state_x 13, tests/unit 4 |
| FRZ-EXE-02 | PASS | PENDING | cited tests not re-run at M3: governance 1, state_x 13, tests/unit 2 |
| FRZ-EXE-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-EXE-04 | PASS | PENDING | cited tests not re-run at M3: governance 1, state_x 13 |
| FRZ-EXE-05 | PASS | PENDING | cited tests not re-run at M3: state_x 13, tests/unit 1 |
| FRZ-EXE-06 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-EXE-07 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-GOV-01 | PASS | PENDING | cited tests not re-run at M3: governance 2, state_x 13, tests/unit 1 |
| FRZ-GOV-02 | PASS | PENDING | cited tests not re-run at M3: governance 1, state_x 13 |
| FRZ-GOV-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-GOV-04 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-GOV-05 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-GOV-06 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-GOV-07 | PASS | PENDING | cited tests not re-run at M3: governance 2, state_x 13 |
| FRZ-GOV-08 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-GOV-09 | PASS | PENDING | cited tests not re-run at M3: governance 2, state_x 13, tests/unit 3 |
| FRZ-GOV-10 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-OBS-01 | PASS | PENDING | cited tests not re-run at M3: enterprise_campaign 1 |
| FRZ-OBS-02 | PASS | PENDING | cited tests not re-run at M3: enterprise_campaign 1 |
| FRZ-OBS-03 | PASS | PENDING | cited tests not re-run at M3: enterprise_campaign 1 |
| FRZ-OBS-04 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, enterprise_campaign 1 |
| FRZ-OBS-05 | PASS | PENDING | cited tests not re-run at M3: enterprise_campaign 1 |
| FRZ-OBS-06 | PASS | PENDING | cited tests not re-run at M3: enterprise_campaign 1 |
| FRZ-OBS-07 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, enterprise_campaign 1 |
| FRZ-TRC-01 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-03 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-04 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-05 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-06 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-07 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TRC-08 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TRC-09 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-10 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-11 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TRC-12 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-STA-01 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-02 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-03 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-04 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-05 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-06 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-07 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-STA-08 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-01 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-02 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-03 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-04 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-05 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-06 | PASS | PENDING | cited tests not re-run at M3: state_x 13, tests/unit 1 |
| FRZ-REC-07 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-08 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-09 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-REC-10 | PASS | PENDING | cited tests not re-run at M3: state_x 13 |
| FRZ-CMP-01 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-02 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-03 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-04 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-05 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-06 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-07 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CMP-08 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, ebh_6 1, pdc_x 144 |
| FRZ-CFG-01 | PASS | PENDING | cited tests not re-run at M3: config_x 7 |
| FRZ-CFG-02 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-CFG-03 | PASS | PENDING | cited tests not re-run at M3: config_x 7, tests/unit 2 |
| FRZ-CFG-04 | PASS | PENDING | cited tests not re-run at M3: config_x 7 |
| FRZ-CFG-05 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-CFG-06 | PASS | STANDS | test_frz_cfg_06_* green (CI and local run); web search provider built only in its opens.py |
| FRZ-CFG-07 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CFG-08 | PASS | PENDING | cited tests not re-run at M3: config_x 7 |
| FRZ-SEC-02 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-SEC-03 | PASS | PENDING | cited tests not re-run at M3: pdc_x 1 |
| FRZ-SEC-07 | PASS | STANDS | cited security documents unchanged |
| FRZ-SEC-08 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-SEC-10 | PASS | STANDS | cited security documents unchanged |
| FRZ-REL-01 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144, tests/unit 4 |
| FRZ-REL-02 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-REL-04 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144, tests/unit 4 |
| FRZ-REL-06 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144 |
| FRZ-REL-07 | PASS | PENDING | cited tests not re-run at M3: pdc_x 144, tests/unit 4 |
| FRZ-CTL-01 | PASS | PENDING | cited tests not re-run at M3: control_planes 11, memory_behavior 1, plug_03 2, tests/unit 1 |
| FRZ-CTL-02 | PASS | PENDING | cited tests not re-run at M3: harness_02 1 |
| FRZ-CTL-03 | PASS | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-CTL-04 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTL-05 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTL-06 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTL-07 | PASS | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-CTL-08 | PASS | PENDING | cited tests not re-run at M3: governance 1, plug_03 2 |
| FRZ-CTL-09 | PASS | PENDING | cited tests not re-run at M3: plug_03 2, tests/unit 1 |
| FRZ-CTL-10 | PASS | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-CTL-11 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-CTL-12 | PASS | PENDING | cited tests not re-run at M3: ce_01 3 |
| FRZ-PRD-01 | EXCLUDED (X-1), stays OPEN | STANDS | excluded by X-1 (specification scope, not SHA-bound); stays OPEN |
| FRZ-PRD-05 | PASS | PENDING | cited local run L (prod_q) not re-run at M3 |
| FRZ-PRD-06 | PASS | PENDING | cited tests not re-run at M3: tests/unit 1 |
| FRZ-PRD-07 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-PRD-09 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-PRD-10 | PASS | PENDING | cited local run L (prod_q) not re-run at M3 |
| FRZ-REG-01 | PASS | PENDING | cited tests not re-run at M3: qual_x 8 |
| FRZ-REG-02 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, qual_x 8 |
| FRZ-REG-03 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, qual_x 8 |
| FRZ-REG-04 | PASS | PENDING | cited tests not re-run at M3: qual_x 8 |
| FRZ-REG-05 | PASS (scoped) | PENDING | ruled evidence changed (compat_x reconciliation files), so OD-AF-85 point 6 does not carry |
| FRZ-REG-06 | PASS | STANDS | gate-marked nodes in the CI runtime shard |
| FRZ-REG-07 | FAIL (LOW) | FAIL | FAIL (LOW) stands: the red node file is unchanged; class OUT by OD-AF-85 point 2 |
| FRZ-REG-09 | PASS | PENDING | cited tests not re-run at M3: qual_x 8 |
| FRZ-REG-10 | PASS | PENDING | cited tests not re-run at M3: qual_x 8 |
| FRZ-EVOL-01 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-02 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-03 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-04 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-05 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-06 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-07 | PASS (scoped, LIM-05) | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-08 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-09 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-EVOL-10 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, evol_x 45, qual_x 8 |
| FRZ-HRN-01 | PASS | PENDING | cited tests not re-run at M3: ce_01 3, config_x 7, harness_02 1, plug_03 2, sched_01 1 |
| FRZ-HRN-02 | PASS (scope: the A-Z audit was repeated and reported truthfully, not that rows R and Z are free of defects) | PENDING | cited tests not re-run at M3: bg_01 2, ce_01 3, ce_02 2, config_x 7, harness_02 1, host_01 3, inspect_01 9, mcp_server_x 9, memory_behavior 1, pdc_x 144, plug_03 2, plug_04 1, sched_01 1, session_01 3, state_x 13, tests/integration 1, tests/unit 3 |
| FRZ-HRN-03 | PASS | PENDING | cited tests not re-run at M3: plug_03 2, plug_04 1 |
| FRZ-HRN-04 | PASS | PENDING | cited tests not re-run at M3: harness_02 1, host_01 3 |
| FRZ-HRN-05 | PASS | PENDING | cited tests not re-run at M3: bg_01 2, ce_01 3, sched_01 1, session_01 3, state_x 13 |
| FRZ-HRN-06 | PASS | PENDING | cited tests not re-run at M3: bg_01 2, sched_01 1, session_01 3 |
| FRZ-HRN-07 | PASS | PENDING | cited tests not re-run at M3: ce_01 3, sched_01 1, session_01 3 |
| FRZ-HRN-08 | FAIL (High; RAG tool tenant not bound to the run; supersedes NOT DETERMINABLE) | OPERATOR | OD-AF-82 point 3 (unwired points RESIDUAL); the FAIL cause (RAG tenant) is cleared |
| FRZ-DOC-01 | FAIL (LOW) | FAIL | FAIL (LOW) stands: docs/architecture unchanged; RESIDUAL by OD-AF-85 point 3 carries |
| FRZ-DOC-02 | PASS (one remark) | STANDS | cited architecture documents unchanged; manifest drift check OK |
| FRZ-DOC-03 | PASS | STANDS | cited architecture documents unchanged; manifest drift check OK |
| FRZ-DOC-04 | PASS | STANDS | cited architecture documents unchanged; manifest drift check OK |
| FRZ-DOC-05 | PASS | PENDING | cited tests not re-run at M3: applications/local_workspace_application 1, pdc_x 4, tests/unit 4 |
| FRZ-DOC-06 | EXCLUDED (X-1) | OPERATOR | OD-AF-82 point 2 (X-1 exclusion) |
| FRZ-DEBT-01 | PASS | STANDS | debt register check OK; EDER counters exit 0 (1073 rows, partial 0) |
| FRZ-DEBT-02 | EXCLUDED (X-1) | OPERATOR | OD-AF-82 point 2 (X-1 exclusion) |
| FRZ-DEBT-03 | PASS | STANDS | compatibility seam inventory OK, 169 entries |
| FRZ-DEBT-04 | NOT DETERMINABLE (class E) | OPERATOR | OD-AF-82 point 4 (PDC-D6-R024 RESIDUAL); also unrun: pdc_x 1, tests/unit 4 |
| FRZ-DEBT-05 | PASS | PENDING | cited tests not re-run at M3: compat_x 22, control_planes 11, mcp_server_x 9, pdc_x 144, tests/integration 6, tests/unit 35 |
| FRZ-DEBT-06 | PASS | STANDS | EDER counters exit 0, 0 undisposed |
| FRZ-FRZ-01 | NOT RECORDED (no verdict; W8 set) | W8 | not recorded before W8-03 (W8 set) |
| FRZ-FRZ-02 | NOT RECORDED (no verdict; W8 set) | W8 | not recorded before W8-03 (W8 set) |
| FRZ-FRZ-03 | PASS (carried from T3) | PENDING | cited tests not re-run at M3: compat_x 22, ebh_7 46, evol_x 45, qual_x 8 |
| FRZ-FRZ-04 | PASS | STANDS | ladder rows FCS and M3 hold the exact SHA (pin by delegate, not ratified) |
| FRZ-FRZ-05 | PASS | STANDS | manifest drift check OK (G2 4d605cc0 matches the tree) |
| FRZ-FRZ-06 | PASS | STANDS | manifest drift check OK (G2 4d605cc0 matches the tree) |
| FRZ-FRZ-07 | PASS | STANDS | manifest drift check OK (G2 4d605cc0 matches the tree) |
| FRZ-FRZ-08 | PASS | OPERATOR | OD-AF-82 point 5 (EX-L-04, EX-L-14 accepted) |
| FRZ-FRZ-09 | NOT RECORDED (no verdict; W8 set) | W8 | not recorded before W8-03 (W8 set) |
| FRZ-FRZ-10 | NOT RECORDED (no verdict; W8 set) | W8 | not recorded before W8-03 (W8 set) |
| FRZ-FRZ-11 | PASS (scoped, as recorded) | STANDS | audit code unchanged; ENT-AUDIT-X FULL at M3 |
| FRZ-FRZ-12 | PASS | RE-PASS | PASS: ENT-AUDIT-X FULL certifying run 52499075405 at M3 itself, 91 checks, 0 findings |
| FRZ-FRZ-13 | NOT RECORDED (no verdict; W8 set) | W8 | not recorded before W8-03 (W8 set) |
| FRZ-AUD-01 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-02 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-03 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-04 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-05 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-06 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-07 | PASS | PENDING | cited tests not re-run at M3: ent_audit_x 155 |
| FRZ-AUD-08 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-09 | PASS | STANDS | ENT-AUDIT-X FULL at M3; cited documents unchanged |
| FRZ-AUD-10 | PASS (LIVE) | STANDS | rulesets re-read (same four required checks on main); boundary-gates green at 0f80e85213 |
| FRZ-TEN-01 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TEN-02 | NOT DETERMINABLE | RE-PASS | PASS: run tenant bound on the triaged tool paths; negative tests green in CI |
| FRZ-TEN-03 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TEN-04 | FAIL | RE-PASS | PASS: foreign tenant argument refused; negative tests green in CI |
| FRZ-TEN-05 | NOT DETERMINABLE | RE-PASS | PASS: wired store of another or unknown tenant refused; negative tests green in CI |
| FRZ-TEN-06 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TEN-07 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TEN-08 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TEN-09 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
| FRZ-TEN-10 | PASS | STANDS | cited tests green: CI at M3-identical tree plus the local run |
| FRZ-TEN-11 | FAIL | RE-PASS | PASS: cross-tenant read closed; negative tests green in CI |
| FRZ-TEN-12 | PASS | STANDS | cited tests green in CI at the M3-identical tree |
