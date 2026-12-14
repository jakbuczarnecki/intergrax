# AHS-W1-05: W1 independent certification report (C-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W1-05; contracts C-AUD, C-RUN; evidence V-AUD, V-RUN).
Sources read: RM sections 9 W1, 12, 13 (`ADAPTIVE_HARNESS_EVOLUTION.md`); `W1_W2B01_CURRENT_STATE.md` section 5; REG (`AHE_EXECUTION_REGISTER.md`) sections 2, 3, 5; `AHS_W1_01_WITNESS_MATRIX.md`; `AHS_W1_02_CI_COLLECTION_RECORD.md`; `AHS_W1_03_CERTIFICATION_CANDIDATE.md`; `AHS_W1_04_AHE_0004_DECISION_PACKAGE.md`; `AHS_W1_04_HISTORICAL_FINDING_POSITION.md`; `../ahe_w2/AHS_W2_01_STATIC_GATE_RECORD.md`.

Role: independent certification auditor. The auditor implemented no W1 code and changed no product code. This report certifies nothing by itself: formal acceptance (C-DEC) is reserved to the Operator and is requested in `AHS_W1_05_FORMAL_ACCEPTANCE_REQUEST.md`. Verdicts below rest only on what was run or read, and say which.

## 1. W1-CERT SHA and overall verdict

- **W1-CERT SHA:** `cf0c61d6d2697d0711f81437c2c8c1b599a693e4`
- **Tree:** `8978dc5526402ba1728f4deb8897f2d31c29df5a` (`git rev-parse cf0c61d6d^{tree}`, read in the detached worktree that ran the tests).
- It is the candidate named by AHS-W1-03 (PR #1947); the candidate record's ancestry check applied. Subject: AHS-W1-02, PR #1940.
- **Overall verdict: PASS_WITH_FINDINGS** (LAB scope only). All executed witnesses and the whole `adas-tests` selection passed; the findings are the open conditions in sections 6 to 9. The enterprise-audit condition (REG section 5) is settled only as stated in section 6.

## 2. W1 qualification run (C-RUN, V-RUN)

- Worktree: detached, `D:/Projekty/_wt/intergrax/ahs-w1-05-cert` at `cf0c61d6d`; removed after the run.
- One pytest run for the package (no xdist, no provider calls, `uv sync --extra dev-ci --frozen`). The file list is exactly the `adas-tests` job selection of `.github/workflows/unit-tests.yml` at W1-CERT (two ADAS tiers, adjacent W1 regression families, budget-gate files). All 62 distinct witness-matrix nodes live inside this selection, so one run covers both the matrix and the CI selection.
- Result: **1280 passed, 0 failed, 0 skipped, 1 warning**, 142.41 s, exit 0 (1220 unit-tier cases, 59 integration-tier, 1 outside the two ADAS tiers). Both ADAS tiers are present, so the "no skip, both tiers" assertion of the CI job holds. The count equals the 1280 of the AHS-W1-02 positive CI run.
- Evidence: `.tmp/proof/AHS-W1-05/run-1/junit.xml` (and `pytest.log`) in the report branch worktree (untracked, session artifact).
- Matrix mapping: every `U/...` and `I/...` node named in the matrix was looked up in the junit file by test file and test name (parametrized cases folded): 62 distinct nodes, 84 executed cases, 0 missing, 0 not passed.

## 3. Package verdicts AHE-W1-01..05

Package names per RM section 9 W1. Verdict: PASS, PASS_WITH_FINDINGS, FAIL.

| Package | Verdict | Basis (ran or read) |
|---|---|---|
| AHE-W1-01 contracts and archive foundation | PASS_WITH_FINDINGS | Ran: `test_contracts.py` (85 cases), `test_archive.py` (265, in-memory and SQLite semantics, scope rejection, lineage), `test_sqlite_archive.py` (12; restart, tampered digest rejected, import without side effects), `test_w1_gap_closure.py` (9). All passed. Finding (read): F-AHE-05 and F-AHE-08 historical findings are open and settlement is reserved (`AHS_W1_04_HISTORICAL_FINDING_POSITION.md`); SQLite archive takes a caller path with no enforced LAB directory (ADAS 10.11 residual). |
| AHE-W1-02 baseline and candidate proposal | PASS | Ran: static-gate rows (AUD-05 static gate failure, AUD-01 static gate rejection under cancel), N03 invalid configuration, arm requests differ only in merge strategy. All passed. |
| AHE-W1-03 experimentation and Execution integration | PASS_WITH_FINDINGS | Ran: canonical-root rows (C10, C12, product profile resolver reaching the composer, both arms through the multi-agent graph), AUD-02 binding mismatch, N01/N02 scope, N06 budget. All passed. Finding (read): the matrix drives the loop through the test-owned root port seam (`tests/unit/.../root_port_seam.py`); R-11 and AUD-13 are not closed by W1 (judgement, section 5). |
| AHE-W1-04 comparative evaluation and selection | PASS_WITH_FINDINGS | Ran: AUD-04, AUD-06, AUD-10, N04, N05, N08 ABSTAIN, N09 RETAIN_BASELINE, P4 independent deterministic evaluation. All passed. Finding (read, REG section 4 G-EV): token counts are not re-derivable; AHS-XP-02 owns that. |
| AHE-W1-05 end-to-end loop qualification | PASS_WITH_FINDINGS | Ran: positive row and N01..N10 plus the former argument rows C06, C10, C11, C12, P4, P8; restart in a new process (N10); no external connection (P8). All passed. Findings: AUD-08 product pyright residual (section 7), AUD-09 (section 6), AUD-11 and AUD-12 historical (section 8). |

## 4. Witness matrix, per-row verdict

Rows are those of `AHS_W1_01_WITNESS_MATRIX.md` at W1-CERT. A row is PASS when every node it names passed in the run of section 2; a row without a node is stated as such. "n / c" = distinct nodes / executed cases.

| Row | n / c | Verdict |
|---|---|---|
| AHE-0004 R01 baseline accounting failure | 2 / 4 | PASS |
| AHE-0004 R02 candidate accounting failure | 2 / 8 | PASS |
| AHE-0004 R03 search-wide observations after second-arm failure | 1 / 3 | PASS |
| AHE-0004 R04 fully evidenced behavior unchanged | 2 / 2 | PASS |
| AHE-0005 R01 cancellation after the baseline | 2 / 2 | PASS |
| AHE-0005 R02 candidate-stage admission rejection | 1 / 3 | PASS |
| AHE-0005 R03 baseline-stage admission rejection | 1 / 2 | PASS |
| AHE-0005 R04 every 5.30 row has a witness | 2 / 2 (plus section 4 of the matrix, rows below) | PASS |
| AHE-0005 R05 delivered behavior unchanged | 1 / 1 (plus the AHE-0004 R01..R04 nodes) | PASS |
| AHE-0005 R06 arm, proposal, bridge and ledger failures | 3 / 7 | PASS |
| AUD-01 cancellation never selects or seals | 4 / 5 | PASS |
| AUD-02 baseline binding mismatch blocks dispatch | 2 / 4 | PASS |
| AUD-03 canonical ledger | 1 / 1 | PASS |
| AUD-04 unknown values, evidence integrity | 4 / 4 | PASS |
| AUD-05 failures explicit non-success | 5 / 6 | PASS |
| AUD-06 equal utility retains baseline | 2 / 3 | PASS |
| AUD-07 admission scope authoritative | 2 / 2 | PASS |
| AUD-08 type narrowing in tests | 2 / 2 | PASS_WITH_FINDINGS (witness passes; product write set residual, section 7) |
| AUD-09 CI and enterprise audit on one certification SHA | 0 / 0 | not a behavioral row (the matrix says so); settled in section 6: PASS_WITH_FINDINGS |
| AUD-10 deterministic digests | 2 / 2 | PASS |
| TR 7.1 cancellation | 3 / 4 | PASS |
| TR 7.1 baseline accounting failure | 1 / 3 | PASS |
| TR 7.1 candidate accounting failure | 1 / 3 | PASS |
| TR 7.1 admission rejection | 3 / 6 | PASS |
| TR 7.1 no sealed bundle on failure | 2 / 3 | PASS |
| TR 7.1 unknown consumption never zero | 3 / 3 | PASS |
| TR 7.1 scoped reads | 3 / 6 | PASS |
| TR 7.1 deterministic digests | 3 / 3 | PASS |
| TR 7.1 import without side effects | 2 / 2 | PASS |
| 5.30 positive: identities, markers, SELECT_CANDIDATE, archive, no promotion | 1 / 1 | PASS |
| 5.30 positive: canonical root, multi-agent graph, arms differ only in merge strategy | 2 / 2 | PASS |
| 5.30 positive: independent deterministic evaluation distinguishes the arms | 1 / 1 | PASS |
| 5.30 positive: no external effects | 1 / 1 | PASS |
| 5.30 positive: product profile resolver reaches the composer | 1 / 1 | PASS |
| N01 foreign tenant | 2 / 3 | PASS |
| N02 foreign workspace | 2 / 3 | PASS |
| N03 invalid configuration | 1 / 1 | PASS |
| N04 missing mandatory evaluation evidence | 1 / 1 | PASS |
| N05 missing resource accounting | 1 / 1 | PASS |
| N06 exhausted budget | 2 / 2 | PASS |
| N07 cancellation | 1 / 1 | PASS |
| N08 ABSTAIN | 1 / 1 | PASS |
| N09 RETAIN_BASELINE | 1 / 1 | PASS |
| N10 archive survives restart | 1 / 1 | PASS |
| 5.29 controller imports no agent, provider or tool module | 1 / 1 | PASS |
| C06 same dataset and evaluators | 2 / 2 | PASS |
| C10 canonical LAB root, bounded multi-agent graph | 1 / 1 | PASS |
| C11 FinalResponseComposer consumes the effective configuration | 1 / 1 | PASS |
| C12 real composition path, no mocked final answers | 2 / 2 | PASS |
| P4 independent deterministic evaluation | 1 / 1 | PASS |
| P8 no real external effects | 1 / 1 | PASS |

Limit of this table: it proves the named tests passed, not that the node choice is complete; node-to-requirement completeness rests on the matrix and its own guard `test_w1_witness_matrix.py` (in the selection, passed).

## 5. W1D-7 judgement (R-11, execution port)

Judgement: **the test-owned execution port is sufficient for W1 LAB; the Execution-owned production root execution port is mandatory before W7.**

- Evidence for sufficiency: the W1 loop witnesses (positive row, N01..N10, C10, C12) executed the real composition path with the test seam port, with no external effects (P8 passed). W1 qualifies the mechanism and composition only (RM section 9), which the seam supports.
- Not claimed: that W1 shows a production root composition. The seam is explicitly never registered as production (`root_port_seam.py`).
- Read, not qualified here: at W1-CERT the tree already holds `intergrax/runtime/task/root_execution_port.py`, `canonical_execution_adapter.py` and the files `test_production_execution_path.py`, `test_default_production_composition.py` (AHS-XP-01 work, PRs #1835, #1882). They ran inside the selection and passed, but their qualification and Execution-owner acceptance belong to AHS-XP-01, not to this certification. The "mandatory before W7" part of the judgement stays until that acceptance exists. R-11 and AUD-13 are not closed by this report.

## 6. REG section 5 condition: green regression gate and enterprise audit on a certification SHA (AUD-09)

- Regression gate on W1-CERT: success (push run 49229948828, as read by AHS-W1-03; re-listed here with `gh run list --commit`). `adas-tests` and the guard's required `boundary-gates` green in the push runs.
- Enterprise audit (ENT-AUDIT-X) on W1-CERT: **no push or scheduled run exists.** `gh run list --commit cf0c61d6d...` lists only the pull_request run 49229960736 (`ent-audit-fast` cancelled, not a result; `ent-audit-pr-gate` success). The workflow's push trigger is path-filtered (`intergrax/platform/**`, `scripts/enterprise_audit/**`, `tests/qualification/ent_audit_x/**`, `docs/.../ent_audit_x/**`, `.github/workflows/enterprise-audit*.yml`), and AHS-W1-02 changed none of those paths, so none was triggered. No workflow was dispatched by this audit.
- Adjacent evidence (read): the last push run of the workflow, 49229679568 on `e8d67040e392dc10e0e64deb21ef201ebedeadf6` (the first parent of W1-CERT), concluded success, `ent-audit-fast` success. `git diff --stat e8d67040e cf0c61d6d` touches only `.github/workflows/unit-tests.yml`, the AHS-W1-02 record and one test file `test_w1_regression_inventory.py`: no path watched by the audit workflow. This is an indirect, parent-SHA result, not a result on W1-CERT.
- Local run of the audit's FAST profile at W1-CERT (the `ent-audit-fast` job commands, same arguments, in the detached worktree): (1) `pytest tests/qualification/ent_audit_x/unit .../integration .../l3 -q`, one run: **416 passed, 97 skipped, exit 0**, 312.46 s (skips are conditional, for example the full pre-qualification run needs `ENT_AUDIT_RUN_PREQUAL=1`; skipped is not green evidence). (2) `scripts/enterprise_audit/run_enterprise_audit.py run --mode FAST --non-certifying --output-dir ...`: **did not complete.** It produced only `vbn_domains.v1.json` and no output in 46 minutes (CI took 10 min 9 s for the same step on ubuntu-24.04, job timeout 45 min); the auditor terminated it, exit code 1 from the termination. It is a gap, not a pass and not a fail of the audit. Logs and junit: `.tmp/proof/AHS-W1-05/run-1/ent-*`.
- **Disposition:** **The REG section 5 condition is NOT met on W1-CERT by direct evidence.** What exists: green Regression gate on W1-CERT; a green push enterprise audit on its parent `e8d67040e`, with a diff to W1-CERT outside every audited path; local L1-L3 qualification green on W1-CERT; local FAST CLI inconclusive. This leaves AUD-09 as PASS_WITH_FINDINGS (open finding), not PASS. Recommendation (the Operator decides, see request): dispatch `enterprise-audit` (mode FAST) on `development` and record the run, or accept the indirect parent-SHA evidence as the condition because the diff touches no audited path. Dispatching is a workflow action outside this auditor's remit. Either way a result on a later SHA is not a result on W1-CERT; if the Operator wants the condition on W1-CERT itself, a run on a branch pointing at `cf0c61d6d` is needed.

## 7. ADAS 10.x obligation statuses (LAB scope, set by evidence)

Status vocabulary: VERIFIED_LAB (read in code at W1-CERT and exercised by tests that passed in section 2), VERIFIED_LAB_WITH_RESIDUAL. Acceptance of each remains with the Operator (request D-ACC-1). The register's "REPORTED / NOT_INDEPENDENTLY_VERIFIED" 359-test count is superseded by section 2 (contracts + archive + SQLite = 362 cases in the run; not the same selection, not compared further).

| Obligation | Status | Evidence |
|---|---|---|
| 10.1 package skeleton, no runtime side effects | VERIFIED_LAB | package exists; `test_q16_import_side_effects_isolated`; `test_controller_imports_no_agent_provider_or_tool_module` passed |
| 10.2 `AdasOperationalEnvelope` | VERIFIED_LAB | class at `contracts.py`; `test_contracts.py` passed |
| 10.3 `AgentDesignObjective` | VERIFIED_LAB | class present; AUD-07 / N01 / N02 scope rows passed |
| 10.4 `AgentDesignSearchRun` | VERIFIED_LAB | class present; controller rows passed |
| 10.5 `AgentCandidateDraft` (configuration only) | VERIFIED_LAB, configuration-only | `test_draft_w1_absent_scaffold_fields` passed; scaffold materialization not in W1 (AHI-ADAS-20.5, 20.11 are configuration-only here) |
| 10.6 `AgentCandidateRecord`, `AgentCandidateStatus` | VERIFIED_LAB | `validate_w1_candidate_record_state` present; contract tests passed; promotion lifecycle out of W1 |
| 10.7 `AgentCandidateEvaluationResult` | VERIFIED_LAB | class present; AUD-04, N04 passed |
| 10.8 `AgentCandidateEvidenceBundle` seal and digest | VERIFIED_LAB | `compute_evidence_bundle_digest`, `verify_evidence_bundle_digest` present; AUD-04 tamper rejection, AUD-10, `test_q15` passed |
| 10.9 `AgentDesignArchive` protocol | VERIFIED_LAB | protocol present; scope rows passed |
| 10.10 in-memory archive | VERIFIED_LAB | `InMemoryAgentDesignArchive`; `test_archive.py` passed |
| 10.11 SQLite archive | VERIFIED_LAB_WITH_RESIDUAL | `SQLiteAgentDesignArchive(db_path: Path)`, `test_sqlite_archive.py`, N10 passed; residual: caller-chosen path, no enforced LAB directory (read); production persistence not claimed |
| 10.12 archive lineage queries | VERIFIED_LAB | `test_scoped_listing_parent_child_and_sealed_bundle` passed; promotion lifecycle queries out of W1 |
| 10.13 package exports | VERIFIED_LAB | `__init__.py` read (100 lines); package-import tests passed. Not compared export by export. |
| 10.14 unit tests for contracts and archive | VERIFIED_LAB | 85 + 265 + 12 cases passed |
| 20.5, 20.11 (configuration-only) | VERIFIED_LAB, configuration-only | only as the W1 witnesses exercise merge-strategy configuration; no scaffold execution |
| 40.1 (W1 scope) | not separately audited | covered only as far as the matrix rows above; no independent reading of 40.1 beyond them |

AUD-08: the two witness nodes pass (W1 test modules pyright-clean; product write set not above the recorded baseline). The matrix records an open residual of 11 pyright errors in the product write set (typing-only). The auditor did not run pyright; it read the matrix and ran its witness. Finding: T-IGX-135-A "pyright passes on the write set" is not met for product modules; carried as a finding, not a FAIL, because the baseline is guarded against growth.

## 8. Disposition of the three PENDING_OWNER_DISPOSITION items and open historical items

The auditor assigns no owner approval and invents no waiver. "Position" is the auditor's evidence-based position; the owner still decides.

| Item (AHS-W1-03) | Evidence now | Position |
|---|---|---|
| 1. `ent-audit-fast` no completed result on W1-CERT | section 6 | Still open by direct evidence (section 6). Auditor recommendation: owner (governance, Enterprise audit workflow) runs or accepts the indirect evidence of section 6. Not a FAIL of any W1 witness. |
| 2. `test_tool_loop_integration.py::test_orphan_raw_evidence_basis_rejected_before_second_tool` | ran at W1-CERT (separate one-node pytest run, `tests/integration/runtime/test_tool_loop_integration.py::...`): 1 passed, exit 0; junit `.tmp/proof/AHS-W1-05/run-1/toolloop-junit.xml` | State verified: passes at W1-CERT. It is outside every required job and outside ADAS (W1Q section 3 assigns it to Execution / tool loop); the Execution owner may confirm and classify it as non-ADAS. Not a blocker. |
| 3. Dependabot Updates failure (run 49229984363) | dependency-update automation, not a gate job, not part of any ADAS or required check | Recommend classification as a non-required, non-ADAS automation failure; owner (repository automation) disposition remains pending. Not a certification blocker. |

Historical items (not re-run, read only; settlement reserved to the Operator): F-AHE-05, F-AHE-08, AUD-11 (commit `96079e545`), AUD-12 (PRs #865, #879), W1D-2 (W2-B01 acceptance), W1D-3, W1D-4, W1D-5, W1D-8, W1D-9 remain unresolved per `AHS_W1_04_HISTORICAL_FINDING_POSITION.md`. AHE-0004 is ACCEPTED (AHS-W1-04, binding SHA `3de73c05c...`, R01-R04 behavior only); this report does not rely on it for W1 beyond the R01-R04 rows, which passed.

## 9. AHS-W2-01 digest note (OQ-07)

`../ahe_w2/AHS_W2_01_STATIC_GATE_RECORD.md` pins a pre-W2 W1 baseline (`abd69a64f98f99d2f97e0853e1b03e77f33515ee`) and states that the sealed W1 bundle JSON is not literally byte-identical to that baseline: it carries **exactly four additive keys that serialize as `null`** (`baseline_scenario_outputs`, `candidate_scenario_outputs`, `objective`, `selection_policy`), added by W1 gap closure and W3 work after the pin. The bundle digest is unchanged because `compute_evidence_bundle_digest` drops `None` for these keys.

For this re-check of W1 digests the exception is named and applied as follows: the four null keys are an accepted additive difference and nothing else. At W1-CERT the pinned golden and its test (`w1_pre_w2_baseline_golden.json`, `test_ahs_w2_01_static_gate.py`) are not in the tree (they landed with AHS-W2-01, after W1-CERT), so this auditor did **not** run that golden comparison. What was run at W1-CERT: the digest witnesses AUD-10 (`test_aud10_sealed_bundle_binds_objective_and_dataset_digests`, `test_selection_policy_is_sealed_and_bound_by_the_digest`), `test_q15_tampered_persisted_bundle_digest_rejected` and `test_gev_bundle_written_without_the_added_fields_stays_readable_with_the_same_digest`, all passed. The last one is the direct check that a bundle written without the added fields keeps the same digest.

## 10. Limits

- LAB evidence only; nothing is STRICT or PRODUCT qualified. The deterministic W1 result qualifies mechanism and composition, not intelligent adaptation.
- One pytest run at one SHA, on Windows, with `uv sync --extra dev-ci --frozen`; CI ran the same selection on ubuntu-24.04. No second run, no repeat-for-flakiness.
- Per-row verdicts check test pass, not test adequacy; adequacy is the matrix's own claim (AHS-W1-01) plus this auditor's read of its node names.
- The ADAS 10.x readings are code-presence and test-pass checks, not a line-by-line contract audit.
- Not run: pyright (AUD-08 count), the W2-01 golden comparison, the Execution failures beyond those in the selection, the enterprise-audit FAST CLI to completion (section 6), any workflow dispatch. Run in addition to section 2: one node of `test_tool_loop_integration` (section 8) and the L1-L3 enterprise qualification tests (section 6), each as its own single run.
- AUD-11, AUD-12, F-AHE-05, F-AHE-08, W1D-2..5, 8, 9, R-11, AUD-13, AUD-08 residual, G-EV stay open and are not settled here.
- The Operator-side acceptance is a separate act; see the decision request.
