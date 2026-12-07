# AHE W1 and W2-B01: decision package for the certification authority

**Tree:** `development` `5617c23b5c46314d407fd979c3f405a22a0b084a` (after PRs 1063, 1064, 1065, 1069).
**Authority:** on 2026-12-07 the Operator stated in chat that the Operator is the certification authority for W1 and W2-B01. This designates the authority; it is not an acceptance.
**This document issues no verdict.** Mandate M-004 reserves W1 and W2 certification and acceptance. Scope of any decision: LAB only; nothing here is STRICT or PRODUCT qualified.

## 1. Recommendation

| Subject | Recommendation | Reason |
|---|---|---|
| W1 (AHE-W1-01..05) | **Reject for now** | The LAB behavior is implemented and its tests pass, but roadmap §9 requires mandatory CI and independent certification (OD-AHE-08): CI on this tree is red and adaptive tests fail (§5), and no independent qualification or AUD disposition exists |
| W2-B01 (AHE-W2-01, AHE-W2-02) | **Reject for now** | Behavior and tests pass, but the batch exit of `PLAN_T-IGX-105-A` §8.1 is not evidenced (no AHE-0006 REPORT, no independent replay record) and its entry conditions were not met |

Neither rejection asks for a change of the ADAS product code. What would change the recommendation to accept:

1. Green regression gate and enterprise audit on one named certification SHA, or a recorded owner disposition of each failing job (AUD-09).
   The six pre-existing test failures of §5 fixed or dispositioned (three are in the adaptive runtime's own tests).
2. An independent qualification of that SHA by a session that implemented none of it.
3. Operator disposition of AUD-11, AUD-12, F-AHE-05, F-AHE-08, commit `96079e545`, and of PR 865 and PR 879 merging before replay.
4. For W1: an explicit judgement that a test-owned root execution port is sufficient for LAB (R-11).
5. For W2-B01, after W1: AHE-0006 REPORT with independent replay, and a disposition of the unmet entry conditions (§3).

## 2. W1 requirements

`P/` = `intergrax/runtime/adaptive/agent_design_search/`, `U/` = `tests/unit/runtime/adaptive/agent_design_search/`, `I/` = `tests/integration/runtime/adaptive/agent_design_search/`. "Pass" means the named tests passed in the run of §5 (none of the six failures is among them).

| Requirement (roadmap §9) | Code | Tests | Result and limit |
|---|---|---|---|
| W1-01 candidate identity, lineage, scope, immutable configuration references; transitions, duplicates, in-memory/SQLite parity, cross-scope rejection, restart, no import side effects | `P/contracts.py`, `P/archive.py`, `P/sqlite_archive.py` | `U/test_contracts.py`, `U/test_archive.py`, `U/test_sqlite_archive.py` | Pass. F-AHE-05 and F-AHE-08 open on its publication |
| W1-02 one bounded candidate against an immutable baseline | `P/strategies.py`, `P/static_gate.py` | `U/test_strategies.py`, `U/test_static_gate.py`, `U/test_w1_audit_witnesses.py` (`test_aud02_*`) | Pass |
| W1-03 baseline and candidate executed through canonical authority; finite limits, cancellation, accounting integrity | `P/search_policy.py`, `P/search_controller.py`, `P/experiment_bridge.py` | `U/test_search_policy.py`, `U/test_search_controller.py`, `U/test_experiment_bridge.py`, `I/test_minimum_adaptive_loop.py` | Pass **with a test-owned execution port**. No production `AdasRootExecutionPort` exists (R-11, Execution owner, required before W7) |
| W1-04 evidence-backed selection, retention or abstention (§5.28 rules) | `P/candidate_evaluator.py` | `U/test_candidate_evaluator.py`, `U/test_w1_audit_witnesses.py`, `U/test_w1_gap_closure.py` | Pass. Token counts cannot be re-derived (G-EV); baseline records are tenant-scoped only |
| W1-05 executable LAB task with positive and ten negative cases (§5.30) | all of `P/` | `I/test_w1_section_530_witnesses.py`, `I/test_minimum_adaptive_loop.py`; row mapping in [gap closure evidence](W1_GAP_CLOSURE_EVIDENCE.md) | Pass. The external-connection witness covers the positive loop; independent behavioral acceptance (AHE-G2) is absent |

Binding detail not covered by a row above: no production activation or promotion is performed (`test_positive_witness_arm_markers_ids_reload_and_no_promotion`); output texts are stored in the LAB archive and need a data classification decision before use outside LAB.

## 3. W2-B01 requirements

| Requirement | Code | Tests (all plan RED/GREEN and KEEP nodes exist) | Result |
|---|---|---|---|
| W2-01 invariant/domain change scopes assigned by an ADAS-owned table; foreign, mis-scoped and excluded surfaces rejected with rule ids | `P/contracts.py`, `P/static_gate.py` | `U/test_static_gate.py` (`test_w2_domain_delta_*`, `test_w2_foreign_*`, `test_w2_excluded_surface_*`), `U/test_contracts.py::test_w2_delta_requires_declared_change_scope` | Pass |
| W2-02 distinct bounded candidates on `merge_strategy` and `max_parallel_nodes` {1, 2, 4}; each gated, rejections archived; finite caps | `P/contracts.py`, `P/strategies.py`, `P/static_gate.py` | `U/test_strategies.py` (`test_w2_*`), `U/test_static_gate.py` (`test_w2_each_candidate_*`, `test_w2_max_parallel_nodes_*`), `U/test_contracts.py::test_w2_unbounded_or_over_cap_limits_rejected` | Pass |
| W1 records and behavior unchanged | same | `U/test_contracts.py::test_w1_profile_records_validate_unchanged`, all W1 nodes | Pass |

Limits: the search controller does not run W2 candidates, so no configuration delta is yet shown to reach a trial (W2-B02).

Process record:

- Entry required an accepted AHE-0004, the F-AHE-05 batch reconciliation and recorded W1 R-10/R-11 judgements. No record of any was found.
- PR 896 states it stays draft until independent replay passes and the W1 audit verdict is in; it was merged, and neither record was found.
- The `coordination/adaptive-harness-evolution/0006-*` directory holds a SPEC and no REPORT.
- `T-IGX-132-A` records the Operator plan approval as given after the local implementation commits and before push.

## 4. Open findings and noncompliance

| Item | State | Decision owed by the Operator |
|---|---|---|
| F-AHE-05 canonical delivery and acceptance reconciliation | Scoped exceptions only (W1-B01; combined candidate PR 815); other phases pending, W2-B01 included | Reconcile or except the remaining phases |
| F-AHE-08 mixed product and documentation write set versus single-kind publisher | Paired-publication exception approved; W1-B01-D authorization recovered; formal reconciliation NOT_CLOSED | Close the reconciliation or record why it does not block |
| Commit `96079e5459e19fe7160735f1ceae82c579372bb3` | Carries a prohibited `Co-authored-by` AI-tool trailer; HISTORICAL_METADATA_NONCOMPLIANCE / DISPOSITION_PENDING; not covered by the F-AHE-01 waiver | Accept or reject as historical noncompliance (history is not rewritten) |
| PR 865, PR 879 | Merged before required replay (FAIL stands) | Disposition (AUD-12) |
| Commits entered through `d20a3eac1` | Gate-coverage accounting open | Disposition |
| PRs 1064, 1065, 1069 | Merged before a review was recorded. T-IGX-231-A and T-IGX-233-A hold a PASS; T-IGX-230-A (the W1 gap closure) and T-IGX-232-A are still pending at `42eb59147` | Require the T-IGX-230-A review record before a W1 decision |

## 5. Test and CI results

Local runs on Windows, Python 3.12, `uv.lock` environment, one pytest at a time, no xdist. Base for comparison: `be5f4150b` (before the four merges).

| Set | Merged tree | Same failures on base |
|---|---|---|
| All 36 test files under `tests/**/adaptive/` (ADAS included) and `tests/unit/applications/test_adaptive_*` | 711 passed, 3 failed | 3 of 3 |
| 30 adjacent files selected by path name (experiments, evaluation, execution budget); not a complete family run | 177 passed, 3 failed | 3 of 3 |

No failure is new with the four merges. All six are open on `development`:

| Failing test | Observed cause |
|---|---|
| `test_nexus_adaptive_signal.py::test_nexus_loop_emits_adaptive_outcome_signal_on_completion` | Test calls `NexusLoop.handle_task` without the required `run_id` |
| `test_adaptive_feature_flag_gate.py` (`test_recommend_downgrades_when_flag_disabled`, `test_recommend_kept_when_flag_enabled`) | Stub feature-flag backend is rejected: not a `FeatureFlagIntegrationContract` |
| `test_ue_8b1_budget_architecture_gate.py::test_child_execution_runner_does_not_inspect_run_budget_fields_directly` | Not analyzed |
| `test_ue_8b2_budget_consumption_gate.py::test_llm_adapter_usage_log_delegates_to_consumption` | Not analyzed |
| `test_check_budget_enforcement.py::test_check_budget_enforcement_passes` | Not analyzed |

GitHub Actions on `5617c23b5`: `adas-tests` passed (588 passed, run 47859097078). Failed: Regression gate `governance-fast` and `evol-x-b4-preflight` (runs 47859097078, 47859112331), `ent-audit-fast` (run 47859112503), `ticket-governance` (run 47859112518). Their causes were not analyzed here.

## 6. Remaining gaps beyond this decision

- R-11 production root execution composition; G-SC scenario execution under one canonical root.
- W2-02 residue and W2-03..05: parallel trials, composition, composite verification (W2-B02 needs W2-B01 and W1 acceptance).
- W3 modules are not wired into the controller; W4 has no production experience authority (default denies); W5 has no durable aggregate accounting implementation.
