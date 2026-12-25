# AFS-W7-05-P76: independent row audit, WP-F (AUD, EVOL, FRZ) at the M3 candidate

## 1. Header

- Package: WP-F. Families: AUD (10 rows), EVOL (10 rows), FRZ (13 rows). Owning W7 task: AFS-W7-05 for every audited row (AFS-W7-01 holds the SHA ladder step named under FRZ-FRZ-04). Item: AFS-W7-05-P76.
- Audited SHA (NEW): `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- Documents read at HEAD `a804d6593af265adb1da876f7bfa9343d6b3f91d`; the diff from NEW to that commit touches `docs/` only. `development` had since moved to a commit with one test-file change, so the audit stayed on this HEAD.
- Run index: branch `afs-w7-05-p70-run-index` at `615b183e3e6e38301360b9298b8d30933e30b22c`. Non-run record: branch `afs-w7-05-p71-nonrun-evidence`, read at `4e4d77196e84bd9dd27e332b548e971c8a5c3bca`. EVOL JUnit: branch `afs-w7-05-p66-df140-coverage` at `ddb19b68eee42a7b7f9c3cee0563ab12ff4371b6`.
- M3 is not pinned to NEW when audited. These verdicts are prepared for a pin at exactly NEW. They become the W7 row verdicts only if M3 is pinned to exactly that SHA.
- Independence: I wrote none of the code, tests, documents or evidence audited here.
- This file changes no row status.

## 2. Counts

| Measure | Count |
| --- | --- |
| Rows in package | 33 |
| PASS | 26 |
| FAIL | 0 |
| NOT DETERMINABLE | 2 (FRZ-AUD-07, FRZ-FRZ-04) |
| Outside W7, listed without verdict (W8 set) | 5 |
| Recorded exclusions | 0 (EVOL limitations LIM-01..07 are limitations, not exclusions) |

## 3. Rows

Short names: `EA` = `tests/qualification/ent_audit_x`; `P` = `intergrax/platform/enterprise_audit`; `own` = my run of section 8 (`WP_F_ent_audit_x.xml`, 30 passed, 0 skipped); `FULL` = CI run 51549501975 and `FREEZE` = CI run 51549507150, both at NEW, success (reports: 91/91/0 checks, 0 findings, exit 0, certifying, audit, current and qualification SHA = NEW, baseline `38db01540ecb797108ae6d9a054f23205f96f675`, manifest digest `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`); `evol_x` = the DF-140 JUnit `evol_x.xml` (292 tests, 0 non-pass, sha256 `5186b9e6a7bdab08af6a21c05832598b134e6e204ae8f0bbc78871e1399eac0d`); names like `g_evol_gates` or `compatx_0` are run-index scopes.

| FRZ_ID | verdict | evidence at NEW | delta reading | gap class and closing action |
| --- | --- | --- | --- | --- |
| FRZ-AUD-01 | PASS | `P/runner.py:58,75`; own `EA/integration/test_runner_dry_run.py::test_runner_dry_run_writes_reports`, `::test_sandbox_rejects_mutating_check`, `EA/unit/test_frz_aud_w402_neg.py::test_ent_audit_runner_missing_neg`; FULL | audit product delta is the CHANGED-SINCE mapping only | - |
| FRZ-AUD-02 | PASS | `P/manifest.py:41-64` (91 checks, no duplicate id); own `test_manifest_dag_cycle.py::test_manifest_dag_has_no_cycle_on_default_manifest`, `::test_manifest_dag_rejects_cycle`, `test_frz_aud_w402_neg.py::test_ent_audit_monolith_script_neg` | as above | - |
| FRZ-AUD-03 | PASS | `P/digests.py:63-79,175-186` (strict mode raises on an unattributed check); `frz_coverage.v1.json` of FREEZE: 91 rows, every FRZ family of the checklist mapped, no non-executable check | as above | - (note in section 6) |
| FRZ-AUD-04 | PASS | `P/report.py:30,57,103`; own `test_json_schema_report.py::test_json_report_validates_against_schema`, `test_runner_dry_run_writes_reports`; FULL and FREEZE hold JSON and MD reports | as above | - (0 findings at NEW, so no finding entry was observed in a real report) |
| FRZ-AUD-05 | PASS | `P/repo_identity.py:34`; own `test_repo_identity.py::test_repo_identity_reads_head_and_branch`; FULL and FREEZE reports carry NEW | as above | - |
| FRZ-AUD-06 | PASS | `P/baseline.py:310-333`; own `test_drift_regressed.py` (3 nodes), `test_baseline_bootstrap.py::test_freeze_blocks_no_baseline` (negative), `::test_bootstrap_baseline_flag_allowed`; FREEZE compared with accepted baseline `38db0154...` (signed record `OD_ENT_01_AFS_W5_11.json`) | baseline changed since the older certification; comparison re-run at NEW | - |
| FRZ-AUD-07 | NOT DETERMINABLE | `P/baseline.py:322-332` distinguishes NEW, UNCHANGED, REGRESSED and resolved findings. Own `test_drift_regressed.py::test_drift_regressed_severity`, `::test_drift_regressed_on_schema_bump`, `::test_drift_resolved_when_finding_absent` cover REGRESSED and RESOLVED. No test under `tests/` asserts NEW or UNCHANGED classification, and FULL and FREEZE have 0 findings, so neither class was observed at NEW | code unchanged; the gap predates the delta | E: a test node asserting that `apply_drift` marks a finding absent from the baseline NEW and a matching one UNCHANGED (for example `EA/unit/test_drift_regressed.py::test_drift_new_and_unchanged_distinguished`), passed at the pinned SHA |
| FRZ-AUD-08 | PASS | `P/contracts.py:52,123`; own `test_cli_exit_codes.py::test_cli_exit_codes_fast_dry_run`, `test_ent_audit_cannot_exit_clean_with_skipped_mandatory.py::test_full_mode_exit_not_clean_when_check_skipped` (negative); FULL and FREEZE exit 0 | as above | - |
| FRZ-AUD-09 | PASS | `P/manifest.py:65`, `P/impact_map.py:668`; FULL and FREEZE; own `test_changed_since_git.py::test_changed_since_uses_git_diff`, `test_changed_since_impact_map.py` (12 nodes incl. `::test_unknown_platform_path_fail_closed`, `::test_select_changed_since_requires_ancestor_sha`) | CHANGED-SINCE mapping changed in the delta; re-run at NEW | - |
| FRZ-AUD-10 | PASS | `FRZ_AUD_10_REAUDIT_VERDICT.md` (LIVE); non-run record section D: ruleset `Protect main` active, no bypass actors, requires `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; read by me on GitHub: PR 2137 base `main`, closed unmerged, `boundary-gates` FAILURE (negative trial); PR 866 base `main`, merged 2026-12-19 with the four required checks SUCCESS (positive trial) | `governance/` and `.github/` unchanged from OLD to NEW | - |
| FRZ-EVOL-01 | PASS | `testing_support/change_safety/{intake,graph,assess}`; evol_x `test_frz_evol_01` nodes `impact_is_graph_derived_not_filename_derived`, `unknown_path_is_conservative_never_guessed`, `impact_digests_bind_to_inventory`; `g_evol_frz` 22 passed. Scope: LIM-03 | `change_safety` and `evol_x` unchanged OLD to NEW | - |
| FRZ-EVOL-02 | PASS | evol_x `text_pairs_are_covered_by_graph_edges`, `coverage_report_and_cw06_green`, `omission_is_detected_when_edge_removed` (negative); `g_evol_metrics` 26 passed | unchanged | - |
| FRZ-EVOL-03 | PASS | evol_x `s1_arms_pass`, `every_escape_on_real_inventory_has_a_witness`; `g_evol_experiments` 25 passed | unchanged | - |
| FRZ-EVOL-04 | PASS | evol_x `s2_and_s5_arms_pass`, `no_orphan_consumers_on_real_inventory`; `compatx_0..3` (60, 137, 127, 46 passed), semantic identity gates of `versioning_r1_r5` 13 passed in `compatx_0` | COMPAT-X changes in the delta are re-pins; re-run at NEW | - |
| FRZ-EVOL-05 | PASS | evol_x `s3_dual_arm_passes`, `matrix_total_and_no_unsafe_adoption` (negative) | unchanged | - |
| FRZ-EVOL-06 | PASS | `testing_support/change_safety/selection`; evol_x `s6_arms_pass`, `policy_is_scoped_and_forbids_empty_selection` (negative); `g_evol_gates` 219 passed. Scope: LIM-01, LIM-03, LIM-04 (EVOL conservative-full only) | unchanged | - |
| FRZ-EVOL-07 | PASS | evol_x `s7_arms_pass`, `scope_is_qualification_layer_only`. Scope: LIM-05 (section 7) | unchanged | - |
| FRZ-EVOL-08 | PASS | `testing_support/change_safety/diagnostics`; evol_x `dossier_answers_all_questions_on_real_change`, `stale_evidence_is_flagged_and_scope_is_passive`. Scope: LIM-02 | unchanged | - |
| FRZ-EVOL-09 | PASS | evol_x `s8_and_s4_arms_pass`, `core_edit_without_authorization_is_never_allowed` (negative). Scope: LIM-06 | unchanged | - |
| FRZ-EVOL-10 | PASS | `testing_support/change_safety/evidence`; evol_x `each_trigger_fires_independently_on_real_digests`, `missing_baseline_digest_is_stale_never_fresh` (negative). Scope: LIM-07 | unchanged | - |
| FRZ-FRZ-01 | (no verdict, W8 set) | - | - | closes in W8 |
| FRZ-FRZ-02 | (no verdict, W8 set) | - | - | closes in W8 |
| FRZ-FRZ-03 | PASS | QUAL-X freeze selection, Dimension A (36 modules, 57 mandatory nodes): 28 modules in run-index JUnit with no red and no non-passed node, 53 mandatory nodes passed by name; 8 modules (4 mandatory nodes among them) have no local JUnit and rest on CI run 51553389970 at NEW, jobs `gate-tests-shard (runtime)` and `gate-tests-shard (governance-quality)`, both success, which run their directories with `-m "gate and not no_ci"` (`.github/workflows/unit-tests.yml`); those files carry the markers and no skip or xfail | suite re-run at NEW | - (reading in section 6) |
| FRZ-FRZ-04 | NOT DETERMINABLE | `ARCH_FREEZE_SHA_LADDER.md`: M3, IMPLEMENTATION_SHA, FREEZE_CERTIFICATION_SHA and TEST_EXECUTION_SHA name the older candidate `026479a835588a281517cf302e390e6770b725bc` (M3 row: line 29) | the recorded SHA predates the delta | P: AFS-W7-01 records M3, IMPLEMENTATION_SHA, FREEZE_CERTIFICATION_SHA and TEST_EXECUTION_SHA = `9d91c8120c83b6de36e1d7f164f78e351ee97002` in the SHA ladder |
| FRZ-FRZ-05 | PASS | contract manifest under `arch_freeze_program/manifests/` (869 modules), bound by the index to G2 `ac333eac83a428f0db1f986fe63234cfb826320f`; own `check_arch_freeze_manifest_drift.py check` OK; CI `arch-freeze-manifest-drift` run 51549282765 at NEW success | the drift check compares G2 with NEW | - (note in section 6) |
| FRZ-FRZ-06 | PASS | layer manifest, same G2 binding and drift evidence; CI `boundary-gates` run 51549282779 success | as above | - (LOW note in section 6) |
| FRZ-FRZ-07 | PASS | ownership manifest, same binding and drift evidence; its quoted ownership gaps have a named owner in `AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md` section 3A (citations spot-checked) | as above | - (note in section 6) |
| FRZ-FRZ-08 | PASS | composition manifest (227 modules), same binding and drift evidence; its two quoted questions are closed in `AFS_W5_08_MANIFEST_FREEZE_RECORD.md` (lines 58-60): `tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py` on the CI governance-quality shard (run 51553389970); `HumanDecisionPersistenceNotConfiguredError` in production mode, `test_od_037` 4 passed in `g_runtime` | the delta's `nexus_loop.py` and `harness_host_runtime.py` changes do not touch the composition guard | - |
| FRZ-FRZ-09 | (no verdict, W8 set) | - | - | closes in W8 |
| FRZ-FRZ-10 | (no verdict, W8 set) | - | - | closes in W8 |
| FRZ-FRZ-11 | PASS | signed closure records (`ENT_AUDIT_X_OD_ENT_08_DECISION_RECORD.md`, W4 certifier table: PASS_SCOPED, concur for FRZ-AUD-01..10); FULL and FREEZE green at NEW; own run 30 passed. `AFS_W7_05_FRZ11_AUDIT_REISSUE_RECORD.md` covers the older candidate only | audit product delta is the CHANGED-SINCE mapping; re-run at NEW | - (the FRZ-AUD-07 test gap above does not reopen the recorded independent closure) |
| FRZ-FRZ-12 | PASS | FULL and FREEZE: 91/91/0 with SHA = NEW; CI `boundary-gates` 51549282779 success (it also runs the Tier-2 registry bypass gate the audit does not contain). Holds for freeze SHA = NEW only | re-run at NEW | - |
| FRZ-FRZ-13 | (no verdict, W8 set) | - | - | closes in W8 |

## 4. FAIL rows

None.

## 5. Operator questions

None.

## 6. Document edits, unsupported claims and notes

Document edits proposed (none applied; none conditions a verdict):

1. `ARCH_FREEZE_FINAL_CLOSURE_RUNBOOK.md`, line 5: it names G2 `a07699795` and M3 `026479a8`. Append: "Superseded values: G2 is `ac333eac83a428f0db1f986fe63234cfb826320f`; M3 is the SHA recorded in ARCH_FREEZE_SHA_LADDER.md."
2. `ARCH_FREEZE_SHA_LADDER.md`, ACCEPTED_BASELINE_SHA row (line 18): it names `480550d8...`; the accepted baseline at NEW is `38db01540ecb797108ae6d9a054f23205f96f675` (signed `OD_ENT_01_AFS_W5_11.json`). Part of the FRZ-AUD-06 and FRZ-FRZ-04 record.
3. `manifests/README.md`, status note: it names G2 `a07699795`; replace with `ac333eac83a428f0db1f986fe63234cfb826320f`.
4. Checklist rows FRZ-AUD-02 ("L3 85-check registry") and FRZ-AUD-07 ("certifying FREEZE 85/85/0"): append "At M3: 91 checks, FREEZE 91/91/0."
5. Checklist row FRZ-AUD-06 ("FREEZE vs `480550d80...`"): append "At M3: FREEZE vs `38db01540...`."
6. Checklist row FRZ-AUD-10 ("the ruleset read at M3"): the read and the re-audit linked there are for `026479a8`; append "read at the older candidate; unchanged at the new one (AFS-W7-05 non-run record, section D)."

Notes:

- FRZ-AUD-03: `test_ent_audit_unmapped_frz_neg` exercises a helper defined inside the test, not the product rule. It is not used as evidence for the fail-closed behaviour.
- FRZ-AUD-01..09: the CI qualification step of the nightly workflow reports 433 passed, 189 skipped without node names; no verdict above rests on a node known only from that step.
- FRZ-FRZ-03: "mandatory qualification suite" is read as the QUAL-X freeze selection (FRZ-REG-10), as the matrix appendix defines it. Red nodes of the run index outside it, including 22 without a known-red register row, are not relied on and are not covered by this verdict. CI `ci full` run 51549521490 is red and is not cited.
- FRZ-FRZ-05: the manifest holds 855 PUBLIC_CANDIDATE modules (no hand-reviewed public/internal split), 12 planned moves, 4 unmarked operator decisions, 10 claim exclusions.
- FRZ-FRZ-06 (LOW): rule R4 counts 6 `agents` imports of `intergrax.integrations.contracts.*` as violations although `scripts/maintenance/check_agent_registry_bypass.py` permits that leaf. The manifest over-reports and hides nothing; R4 is not an `AGENTS.md` boundary (R1 = 0, R2 = 0). One open layer question (LAYER-OPEN-1) is recorded, with no edges today.
- FRZ-FRZ-07: two `paths_checked` entries are `exists_at_baseline: false` (`intergrax/integrations/providers/external_work/*`, `intergrax/agents/persistence/*sqlite*`); the composition owner named for the first exists. The quoted gap text still says "must be resolved first" although R6 section 3A assigns owners; the data-retention period is not decided.
- Run-index trees: several relied scopes (`compatx_1`, `compatx_3`, `g_evol_experiments`, `g_evol_frz`, `g_runtime`, `qual_x_0`, `qual_x_2`) ended on a modified tree. The modified files are five generated outputs of the `ai_incident_investigation` scenario; their only Python references are platform_proofs scripts and `test_canonical_reproduction.py`, which none of these scopes runs. The results are carried. EVOL rows also rest on the clean DF-140 run.

## 7. Family requirements

- LIM-05 recorded for EVOL: met. Recorded in the checklist row FRZ-EVOL-07 and in `IIAC_EVOL_X_INDEPENDENT_AUDIT_DOSSIER.md` (line 151): qualification-layer deploy/rollback safety only; production `ActivationService.rollback` durable-state enforcement is not claimed.
- AFS-W7-05 acceptance (independent audit row per scoped row at M3): this file supplies the rows for a pin at NEW; 2 rows remain open.
- OD-AF-08 label normalisation for FRZ-AUD-10: the checklist cell already reads LIVE; nothing further required of this audit.

## 8. Own runs

1. `uv run --extra dev-ci --extra dev-unit-cert pytest <12 files> -q -rs -p no:randomly --basetemp=.tmp/pt/f --junitxml=.tmp/w7rows/WP_F_ent_audit_x.xml`, files under `tests/qualification/ent_audit_x/`: `unit/{test_manifest_dag_cycle, test_frz_aud_w402_neg, test_frz_aud_03_unmapped_neg, test_json_schema_report, test_repo_identity, test_drift_regressed, test_changed_since_impact_map}.py`, `integration/{test_baseline_bootstrap, test_runner_dry_run, test_ent_audit_cannot_exit_clean_with_skipped_mandatory, test_changed_since_git, test_cli_exit_codes}.py`. Exit 0, `30 passed in 23.57s`, tree clean. Published copy `WP_F_ent_audit_x.xml` (hostname redacted), sha256 `31a9af33c3e9a08217a25240d8047edba6caf3561d71b849c5d01b04654a61cc`.
2. `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .`: exit 0, "OK: the final manifests of G2 ac333eac83a428f0db1f986fe63234cfb826320f match the HEAD tree".

## 9. Not checked

- No test files beyond the 12 above were run (section 7 limit of the common brief reached).
- The W8-set rows.
- Line-by-line review of the manifests; only counts, open items and the cited entries were read.
- OPEN-BP-01 (development branch protection) was not re-assessed.
- Live GitHub ruleset state was taken from the non-run record, not re-read; only the two trial PRs were read.

## Leg 2 (2026-12-24): rows re-rated on the addendum 2 runs

Item AFS-W7-05-P92. One row is re-rated, FRZ-AUD-07, at NEW `9d91c8120c83b6de36e1d7f164f78e351ee97002`; all other leg 1 verdicts stand. Evidence read: branch `afs-w7-05-p87-class-e-runs` at `05df2017122cacf8b35ad1418960d745bddbc27a`, `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_2.md` and in its evidence directory `p87_probe_apply_drift.py.txt` (sha256 `af33332e206aaa4aa88837a9a3b15eb99d2dd3e4c07d8601f795b48c6119d073`) and `p87_probe_apply_drift.log.txt` (sha256 `6511d0c84baacb3f227221fd16e3e6150e0c83cb692f74323383274d400b86d0`), both equal to `SHA256SUMS.txt`. I did not produce this evidence and did not re-run it. This section changes no row status.

| row | leg 1 verdict | leg 2 verdict | evidence file and node | reason |
| --- | --- | --- | --- | --- |
| FRZ-AUD-07 | NOT DETERMINABLE (E) | PASS | NEW and UNCHANGED: `p87_probe_apply_drift` (probe, not a repository test; exit 0, `PROBE-ADDED: NEW`, `PROBE-KNOWN: UNCHANGED`). REGRESSED and RESOLVED: my leg 1 run, `test_drift_regressed.py::test_drift_regressed_severity`, `::test_drift_regressed_on_schema_bump`, `::test_drift_resolved_when_finding_absent`. Code: `baseline.py:322-332` and the resolved branch after it, called by `runner.py:232`, emitted by `report.py:23-26` | all four classes are now observed at NEW |

Why the probe is enough for this row:

- The row asks that the four classes are distinguished. It is not a fail-closed requirement and it asks for no standing regression guard. The verdict holds for NEW only.
- The probe calls the product `apply_drift`, not a copy. It builds the baseline with the product `findings_to_baseline_rows`, expects the two classes by enum value, also requires exactly two results, and exits 1 on any mismatch. The function under test is pure, so the single local Windows run does not limit what it shows.
- The addendum records `HEAD` = NEW and a clean tree around the run, with the script outside the tracked tree. Command, exit code, source and output are committed with digests.

What this does not show, and the difference from leg 1:

- Leg 1 named a repository test node as the closing action. No such node exists. The verdict is PASS because the criterion can now be confirmed, not because that action was carried out.
- FOLLOW-UP (LOW, does not condition the row): no repository test would catch a later regression of the NEW or UNCHANGED branch. Add one before the next change to `baseline.py`. Any new candidate SHA that changes that file needs this evidence again.
- The probe does not cover a schema version other than the default or the case without a baseline. FULL and FREEZE have 0 findings, so no NEW or UNCHANGED entry appears in a real report.

Package counts after leg 2: 33 rows; PASS 27; FAIL 0; NOT DETERMINABLE 1 (FRZ-FRZ-04, unchanged, closes with the M3 pin); 5 W8-set rows without verdict.
