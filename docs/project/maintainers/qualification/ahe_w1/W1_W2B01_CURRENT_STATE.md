# AHE W1 and W2-B01: current-state qualification (P16)

**Qualification SHA:** `6bb1734606bce81918f8c74d7d81fedad4991e70` (`origin/development` at the start of P16; tree `88bbdc2cb9c2cba56e460d01e954c507b1fd34d9`). Mandate M-004, ordinary change.
**This document issues no qualification, certification or acceptance verdict.** Those stay with the Operator. No historical FAIL is changed. LAB only; nothing is STRICT or PRODUCT qualified. The earlier [decision package](W1_W2B01_DECISION_PACKAGE.md) (SHA `5617c23b5`) was used only as a checklist.

## 1. Test results at the qualification SHA

Windows, Python 3.12, `uv.lock` environment, no xdist, one pytest call per suite, no model-provider calls. Logs: `.tmp/session/p16/` (not committed).

| Suite | Result |
|---|---|
| Adaptive/ADAS/AHE: `tests/unit/runtime/adaptive`, `tests/integration/runtime/adaptive`, `tests/acceptance/adaptive`, `test_adaptive_feature_flag_gate.py`, `test_adaptive_orchestration_merge_strategy.py`, `test_ahe_w7_tooling.py`, `test_ahe_w8_tooling.py`, `test_adaptive_governance.py`, adaptive debug router, tool-mode resolver, adaptive decision intelligence | **952 passed**, 0 failed |
| AW-7C scoped adaptive integration (5 files) and adaptive self-healing R4-Q | 65 passed (run together with the three budget files below) |
| Experiment workflow, persistence and evaluation regression (T-IGX-093-D lists) | **104 passed** |
| Execution-budget regression, 61 pinned modules (T-IGX-093-D, OD-AHE-08) | **1061 passed, 1 failed, 7 skipped** (15 min) |
| `ue_8b1`, `ue_8b2`, `test_check_budget_enforcement` | **3 failed** (same three as the decision package) |
| Independent replay R01-R04 ([script](../../../../../scripts/qualification/ahe_w1_replay.py), [result](W1_W2B01_REPLAY_RESULT.json)) | exit 0 each: R01 15, R02 15, R03 6, R04 792 passed |

The three adaptive failures of the decision package (`test_nexus_adaptive_signal`, two feature-flag gate tests) pass now. Scripts: `scripts/qualification/ahe_w7` and `ahe_w8` are covered by their tooling tests above; there is no `ahe_w1` tooling besides the new replay script.

Failures outside the M-004 allowed paths (listed, not fixed):

| Failing test | Cause observed | Owner |
|---|---|---|
| `tests/integration/runtime/test_tool_loop_integration.py::test_orphan_raw_evidence_basis_rejected_before_second_tool` | `run_bounded_tool_loop_async` does not raise "unknown basis" for an orphan tool message | Execution / tool loop |
| `test_ue_8b1_budget_architecture_gate.py::test_child_execution_runner_does_not_inspect_run_budget_fields_directly` | `intergrax/runtime/execution/child.py:208` reads `RunBudget.max_wall_time_seconds` | Execution |
| `test_ue_8b2_budget_consumption_gate.py::test_llm_adapter_usage_log_delegates_to_consumption` | LLM adapter source lacks `consume_llm_call` | Execution |
| `tests/unit/scripts/test_check_budget_enforcement.py::test_check_budget_enforcement_passes` | `scripts/check_budget_enforcement.py` does not exist | Execution / scripts |

CI on the qualification SHA (GitHub Actions, push): Regression gate **failure** (`governance-fast`: `test_team_token_settings`, `test_evol_x_real_repo_fresh_clone`; `evol-x-b4-preflight`: `test_w402_02_real_clone_is_clean...`; none touches ADAS); `ticket-governance` failure; boundary-gates, held-path-freeze, enterprise-debt-register, arch-freeze-manifest-drift, RAG guard, LLM adapters guard and Enterprise audit succeeded (pull-request runs). The `adas-tests` job is part of `unit-tests.yml`, not re-read here.

## 2. Defects

No defect was found inside the allowed paths; no product code changed. All failures above are in Execution-owned or governance paths excluded by M-004.

## 3. Status of findings at the qualification SHA

| Item | Status now | Evidence / owner |
|---|---|---|
| F-AHE-05 | **Still open** (scoped exceptions only, other phases pending) | AHE_HISTORICAL_RECORDS.md; needs Operator |
| F-AHE-08 | **Still open** (formal reconciliation NOT_CLOSED) | same; needs Operator |
| Commit `96079e545` | **Still open**: message still carries `Co-authored-by: Cursor`; history is not rewritten | needs Operator |
| AUD-01..07, AUD-10 | **Closed by evidence in code**: `test_w1_audit_witnesses.py` has `test_aud01`..`test_aud07` and `test_aud10` (43 collected test items, several parametrized); all pass at this SHA. This is test evidence, not an audit disposition | PR #911 |
| AUD-08 | **Still open, no witness**: no test under `tests/**/adaptive` names AUD-08; T-IGX-135-A lists it as fixed, but no executable witness was found. Needs the ADAS owner to cite a witness or add one | ADAS owner |
| AUD-09 (CI / enterprise audit on one certification SHA) | **Still open**: no certification SHA; Regression gate red on this SHA (non-ADAS failures above) | needs owner of the failing jobs and Operator |
| AUD-11 | **Still open** (history not rewritten) | needs Operator |
| AUD-12 (PR #865, #879 merged before replay) | **Still open** (process noncompliance cannot be re-run) | needs Operator |
| AUD-13 / R-11 | **Still open**: only protocol and test-owned execution ports exist | Execution owner |
| Three adaptive test failures | **Closed by evidence**: all pass here (PR #1108, T-IGX-280-A) | tests above |
| Three budget failures (ue_8b1, ue_8b2, check_budget_enforcement) | **Still open**, no repair recorded | Execution owner |
| New: `test_tool_loop_integration` orphan-basis failure | **Open**, appeared in the 61-module set | Execution owner |
| T-IGX-300-A review | **Closed by evidence**: `Review: PASS @ 9181b7303` in the ticket (register line said none) | ticket; register corrected |
| PR #1064/#1065/#1069 reviews | Closed (T-IGX-230/231/232/233-A hold PASS) | decision package |
| T-IGX-122-A, T-IGX-135-A | **Still open**: lifecycle `plan_pending` although code and CI job exist | needs Operator |
| T-IGX-132-A | **Still open**: `in_progress` | needs Operator |
| W2-B01 merged without accepted AHE-0004 | **Still open** | needs Operator |
| Gate coverage of `d20a3eac1` commits | **Still open** | needs Operator |
| G-EV, G-SC, G-AUD, G-EXT, G-SF (register section 4) | **Still open**, unchanged | owners as in register |
| STATE-X closed-world check of `sqlite_experience_store.py` | **Not re-run** here (governance path) | needs owner |
| AHE-0006 REPORT | **Not published**, see section 4 | Operator |

## 4. AHE-0006 REPORT

Not published. SPEC section 4 and the Definition of Done require a fresh-session verifier receipt on the exact candidate SHA/tree, CP02 (a RED test commit on unchanged source), CP03 (all pre gates on one frozen candidate) and CP04 (changed paths within the write set). The candidate is the merged PR #896, not this SHA, and CP02 and the entry conditions (accepted AHE-0004, F-AHE-05 batch reconciliation, W1 R-10/R-11 judgements) cannot be produced after the fact. A REPORT written now would claim evidence it does not have. What exists: the R01-R04 witnesses replayed at the current SHA (all exit 0, [result](W1_W2B01_REPLAY_RESULT.json)). Regenerate with `uv run python -m scripts.qualification.ahe_w1_replay --out <file> --expect-sha <sha>`. The replay was run by the P16 session, which implemented none of W1 or W2-B01, but it is not a recorded verifier receipt under the SPEC.

## 5. Operator decisions still unresolved

| # | Decision | Options and consequence | Recommendation |
|---|---|---|---|
| D-1 | W1 acceptance (AHE-W1-01..05) | Accept: closes AHE-G1 evidence, unblocks W2-B02/B03 closure, but AUD-08/09/11/12, R-11 and the Execution failures stay open. Defer: W1 stays PENDING_QUALIFICATION, the W2+ implementation already on `development` stays unqualified | Defer until the Regression gate is green or each red job has an owner disposition; ADAS tests themselves pass |
| D-2 | W2-B01 acceptance | Accept despite missing REPORT, CP02 and entry conditions: records a deviation, no evidence gap closed. Defer, or accept with a recorded disposition of the unmet entry conditions | Accept only with that explicit disposition after D-1; current-SHA replay passes |
| D-3 | F-AHE-05 / F-AHE-08 | Reconcile or except the remaining phases (frees W1 closure), or record them as non-blocking. Leaving them open keeps closure impossible | Record a scoped exception: the paired-publication practice ended and no new publication depends on it |
| D-4 | Commit `96079e545` (AUD-11) | Accept as historical noncompliance (no rewrite), or reject (blocks acceptance, history cannot be rewritten) | Accept as historical, with the trailer recorded as not repeated |
| D-5 | PR #865 / #879 merged before replay (AUD-12) | Disposition as recorded process FAIL with W1-05 witnesses as compensating evidence, or keep as a blocker | Disposition as recorded FAIL, not as PASS |
| D-6 | Red Regression gate and Execution failures (AUD-09, 4 tests above, EVOL-X/governance jobs) | Assign to Execution and governance owners; or accept a certification SHA with dispositioned failures | Assign owners; certify only on a SHA with dispositions recorded |
| D-7 | R-11 root execution composition | Judge a test-owned port sufficient for W1 LAB, or require the Execution-owned port before acceptance | Sufficient for W1 LAB; mandatory before W7 |
| D-8 | Lifecycle of T-IGX-122-A, 132-A, 135-A | Close or approve retroactively, or leave | Operator-tier ticket housekeeping; no product effect |
| D-9 | AHE-0006 REPORT | Operator may accept the replay result as the evidence base, or order a fresh-session verifier replay of a named candidate | Order a replay on the certification SHA, then publish the REPORT as PARTIAL or COMPLETE accordingly |
