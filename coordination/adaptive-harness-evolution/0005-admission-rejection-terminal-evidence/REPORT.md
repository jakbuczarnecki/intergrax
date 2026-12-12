# AHE-0005 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: AHE-0005 (W1-B03) admission rejection and failure terminal evidence / executor and report author: Claude Code session `c438c213-9c56-4aac-b02d-64b7c0fbfcee` / Windows 11, Python 3.12.
- Specification commit: **d49b14e604317d70dc252c7efe88ff40b49dea34** (SDD File Exchange 1.5).
- Candidate / tree: **0a8c40523d25e791cb4d35938cc0d36cc4681a36** / **07915b8b6ec74f6eb893db9251082084b06946b9** (base `d49b14e604317d70dc252c7efe88ff40b49dea34`; test-only parent `ff33fe75476ac45d65c45ad9acbdd37ad02fe65e`, tree `3434eed42831fc1ddcef3c434d50f37bcaa627ff`).
- Status: PARTIAL
- Outcome: non-successful W1 search terminals are now explicit and truthful (specific admission reason codes, kept baseline evidence, failed terminals for arm exceptions, kept ledger cause type); two defects found by planned witnesses were fixed (baseline artifact type not matched, foreign-workspace candidate escaping as a validation error). Merged to `development` through PR #879. Not COMPLETE: CP04 failed on ordering, regression-ci and enterprise-audit failed, certification is pending.

## 2. Verification

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "d49b14e604317d70dc252c7efe88ff40b49dea34",
  "candidate": "0a8c40523d25e791cb4d35938cc0d36cc4681a36",
  "tree": "07915b8b6ec74f6eb893db9251082084b06946b9",
  "executor_session": "c438c213-9c56-4aac-b02d-64b7c0fbfcee",
  "product_commits": [
    "ff33fe75476ac45d65c45ad9acbdd37ad02fe65e",
    "0a8c40523d25e791cb4d35938cc0d36cc4681a36"
  ],
  "witnesses": {
    "R01": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch",
      "exit_code": 0,
      "observed": "2 passed, 1 warning",
      "evidence": ".tmp/session/ahe-w1-b03/report-R01.log"
    },
    "R02": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_admission_rejection_keeps_truthful_evidence",
      "exit_code": 0,
      "observed": "3 passed",
      "evidence": ".tmp/session/ahe-w1-b03/report-R02.log"
    },
    "R03": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_baseline_admission_rejection_is_not_cancellation",
      "exit_code": 0,
      "observed": "2 passed",
      "evidence": ".tmp/session/ahe-w1-b03/report-R03.log"
    },
    "R04": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py",
      "exit_code": 0,
      "observed": "425 passed, 1 warning; row table in this report",
      "evidence": ".tmp/session/ahe-w1-b03/gate-focused.pytest.log"
    },
    "R05": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py",
      "exit_code": 0,
      "observed": "425 passed, 1 warning (includes all earlier ADAS, minimum-loop and AHE-0004 nodes)",
      "evidence": ".tmp/session/ahe-w1-b03/gate-focused.pytest.log"
    },
    "R06": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_failure_keeps_dispatched_evidence tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_ledger_failure_cause_is_kept_in_evidence",
      "exit_code": 0,
      "observed": "6 passed",
      "evidence": ".tmp/session/ahe-w1-b03/report-R06.log"
    },
    "CP01": {
      "status": "PASS",
      "command": "uv run --no-sync python scripts/maintenance/check_environment_conformance.py --profile local",
      "exit_code": 1,
      "observed": "readiness recorded before product edits (conformance.log 18:32:07+01:00, first commit 18:40:49+01:00); the recorded result is ENVIRONMENT_CONFORMANCE FAIL (MANAGED_PYTHON, profile local, exit 1), LOCK_CONSISTENCY PASS",
      "evidence": ".tmp/session/ahe-w1-b03/conformance.log; .tmp/proof/ahe-0005/replay/RECEIPT.md"
    },
    "CP02": {
      "status": "PASS",
      "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/ tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py at test-only ff33fe75476ac45d65c45ad9acbdd37ad02fe65e",
      "exit_code": 1,
      "observed": "15 failed, 410 passed, 1 warning on the stated assertions; product diff 0 lines; reproduced by the verifier",
      "evidence": ".tmp/session/ahe-w1-b03/red.log; .tmp/proof/ahe-0005/replay/RECEIPT.md"
    },
    "CP03": {
      "status": "PASS",
      "command": "full pre gate set on 0a8c40523d25e791cb4d35938cc0d36cc4681a36 / 07915b8b6ec74f6eb893db9251082084b06946b9",
      "exit_code": 0,
      "observed": "425, 111, 29, 75 passed; 61-module 1062 passed 7 skipped; ruff, pyright, compileall, plan digest, igx_gov ticket exit 0",
      "evidence": ".tmp/session/ahe-w1-b03/gates.summary; .tmp/proof/ahe-0005/replay/"
    },
    "CP04": {
      "status": "FAIL",
      "command": "gh pr view 879 --json createdAt,mergedAt,isDraft,headRefOid",
      "exit_code": 0,
      "observed": "frozen candidate, replay and write set passed, but PR #879 was merged at 2026-12-04T18:19:28Z, before the independent verdict existed (receipt file written 2026-12-04T19:01:27Z); a later PASS does not repair the ordering",
      "evidence": "gh pr view 879; .tmp/proof/ahe-0005/replay/RECEIPT.md"
    }
  },
  "gates": {
    "focused-adas": {
      "status": "PASS",
      "evidence": "425 passed, 1 warning, exit 0 on 0a8c40523d25e791cb4d35938cc0d36cc4681a36: .tmp/session/ahe-w1-b03/gate-focused.pytest.log"
    },
    "adjacent-adaptive": {
      "status": "PASS",
      "evidence": "111 passed, exit 0: .tmp/session/ahe-w1-b03/gate-adjacent.pytest.log"
    },
    "experiment-pdc": {
      "status": "PASS",
      "evidence": "29 passed and 75 passed, exit 0: .tmp/session/ahe-w1-b03/gate-experiment.pytest.log, gate-pdc.pytest.log"
    },
    "od-ahe-61-module": {
      "status": "PASS",
      "evidence": "1062 passed, 7 skipped, 1 warning, exit 0: .tmp/session/ahe-w1-b03/gate-od61.pytest.log; skips are not claimed as PASS"
    },
    "ruff": {
      "status": "PASS",
      "evidence": "exit 0: .tmp/session/ahe-w1-b03/gates.summary"
    },
    "pyright": {
      "status": "PASS",
      "evidence": "0 errors, exit 0: .tmp/session/ahe-w1-b03/gates.summary"
    },
    "compileall": {
      "status": "PASS",
      "evidence": "exit 0: .tmp/session/ahe-w1-b03/gates.summary"
    },
    "plan-digest": {
      "status": "PASS",
      "evidence": "2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c, exit 0"
    },
    "ticket-governance": {
      "status": "PASS",
      "evidence": "executor and verifier igx_gov ticket exit 0; CI ticket-governance run 47393022278 success"
    },
    "independent-pass": {
      "status": "FAIL",
      "evidence": "verifier d71ddb29-b0b2-4b16-a8e1-6f32c4a19a9e returned candidate replay PASS, but only after the product merge; the gate requires it before the merge"
    },
    "regression-ci": {
      "status": "FAIL",
      "evidence": "Regression gate run 47393022366: governance-fast and governance-policy-pin failure; adas-tests, ci-smoke, evol-x-b4-preflight success; many jobs skipped"
    },
    "enterprise-audit": {
      "status": "FAIL",
      "evidence": "Enterprise audit run 47393022245: ent-audit-fast failure (BLOCKED; ERROR ENT-A-PRD-01; tracked debt PRD-02, REG-03, TEN-01, TEN-02); ent-audit-pr-gate success"
    },
    "independent-certification": {
      "status": "PENDING",
      "evidence": "not commissioned"
    }
  },
  "verifier": {
    "session_id": "d71ddb29-b0b2-4b16-a8e1-6f32c4a19a9e",
    "result": {
      "verdict": "PASS",
      "candidate": "0a8c40523d25e791cb4d35938cc0d36cc4681a36",
      "tree": "07915b8b6ec74f6eb893db9251082084b06946b9"
    }
  }
}
```

### Executor receipts

Readiness (`.tmp/session/ahe-w1-b03/conformance.log`): `check_environment_conformance.py --profile local` exit 1, **ENVIRONMENT_CONFORMANCE: FAIL** with `MANAGED_PYTHON: FAIL` (uv interpreter outside the managed root), `LOCK_CONSISTENCY: PASS`. This is the result the verifier receipt states for CP01; the CI-profile conformance run inside the verifier's `igx_gov ticket` passed and does not replace it.

| Step | SHA | Result | Exit |
| --- | --- | --- | ---: |
| RED, test-only (focused scope) | `ff33fe754` | 15 failed, 410 passed, 1 warning (78.11s) | 1 |
| focused-adas / R04 / R05, 2026-12-04T17:43:10Z onward | `0a8c40523` | 425 passed, 1 warning | 0 |
| adjacent-adaptive | `0a8c40523` | 111 passed | 0 |
| experiment / PDC | `0a8c40523` | 29 passed / 75 passed | 0 |
| od-ahe-61-module, ending before 17:59:40Z | `0a8c40523` | 1062 passed, 7 skipped, 1 warning (787.17s) | 0 |
| ruff, pyright, compileall, plan digest, igx_gov ticket | `0a8c40523` | clean, 0 errors, digest `2cd224c4...5982135c` | 0 |
| R01, R02, R03, R06 per-ID runs (report session, after the merge) | `0a8c40523` | 2, 3, 2, 6 passed | 0 |

The per-ID runs are executor-side evidence; the verifier replayed the same nodes independently.

### R04 witness table (section 5.30 rows that were partial or missing)

RED/GREEN is read from the test-only run on `ff33fe754` (15 RED nodes, listed in the receipt) and the candidate focused run. "Argument" rows are offered to the certifier and are **not** witnesses.

| Row | Subject | Kind | Witness node or certifier argument | Test-only base -> candidate |
| --- | --- | --- | --- | --- |
| C01 | same tenant and workspace | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` | GREEN -> GREEN (witness) |
| C02 | same task input | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` | GREEN -> GREEN (witness) |
| C03 | same accepted objective | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` | GREEN -> GREEN (witness) |
| C04 | same registered agents | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_both_arms_use_same_registry_and_authority` | GREEN -> GREEN (witness) |
| C05 | same capability and authority | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_both_arms_use_same_registry_and_authority` | GREEN -> GREEN (witness) |
| C06 | same dataset and evaluators | argument | Argument: one injected `AgentCandidateEvaluator` builds both evaluation results with the same required markers and one objective; the two calls differ in execution id, final response and baseline flag. | no node; certifier judgement |
| C07 | same external-effect restrictions | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` | GREEN -> GREEN (witness) |
| C09 | only the admitted merge strategy differs | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_requests_differ_only_in_merge_strategy` (differing fields: merge strategy, label, admitted run budget) | GREEN -> GREEN (witness) |
| C10 | canonical LAB root with bounded multi-agent graph | argument | Argument: the minimum-loop nodes drive both arms through the real LAB composition path (experiment bridge, canonical root); no node was added for this row. | no node; certifier judgement |
| C11 | FinalResponseComposer consumes effective configuration | argument | Argument: the minimum-loop nodes drive both arms through the real LAB composition path (experiment bridge, canonical root); no node was added for this row. | no node; certifier judgement |
| C12 | real composition path, no mocked final answers | argument | Argument: the minimum-loop nodes drive both arms through the real LAB composition path (experiment bridge, canonical root); no node was added for this row. | no node; certifier judgement |
| P2 | baseline loses a marker | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | GREEN -> GREEN (witness) |
| P3 | candidate preserves both markers | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | GREEN -> GREEN (witness) |
| P4 | independent deterministic evaluation distinguishes arms | argument | Argument: the evaluator is a deterministic marker score separate from the composer; no dedicated node. | no node; certifier judgement |
| P7 | no production promotion | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | GREEN -> GREEN (witness) |
| P8 | no real external effects | argument | Argument: offline LAB wiring; no dedicated no-effect node. | no node; certifier judgement |
| N01 | foreign tenant rejected before dispatch | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_foreign_tenant_rejected_with_zero_dispatch` | GREEN -> GREEN (witness) |
| N02 | foreign workspace rejected before dispatch | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_foreign_workspace_candidate_blocks_candidate_dispatch` (candidate side only; see residuals) | RED -> GREEN |
| N03 | invalid configuration rejected before candidate dispatch | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_invalid_configuration_dispatches_baseline_only` | GREEN -> GREEN (witness) |
| N04 | missing mandatory evaluation evidence prevents selection | argument | Argument: `AgentCandidateEvaluator.select` has a distinct branch for a passing candidate with incomplete evidence; no new node. | no node; certifier judgement |
| N05 | missing resource accounting prevents dispatch | AHE-0004 | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_incomplete_baseline_accounting_blocks_candidate` | GREEN on candidate (AHE-0004 node, pre-existing; R05) |
| N07 | cancellation prevents additional dispatch | node (R01) | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting`; `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch` | RED -> GREEN |
| N09 | no improvement gives RETAIN_BASELINE | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_insufficient_improvement_retains_baseline_strictly` | GREEN -> GREEN (witness) |
| L2 | at most two root executions | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py::test_third_root_admission_rejected` | GREEN -> GREEN (witness) |
| L3 | sequential execution | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_roots_dispatch_sequentially_without_retry` | GREEN -> GREEN (witness) |
| L5 | no uncontrolled retries | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_roots_dispatch_sequentially_without_retry` | GREEN -> GREEN (witness) |
| L6 | explicit cancellation | node (R01) | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting`; `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_cancel_between_arms_prevents_candidate_dispatch` | RED -> GREEN |
| L8 | reconcile, no silent zero, no dispatch while unknown | AHE-0004 | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection`; `tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py::test_failed_second_reconciliation_preserves_aggregate_observations` | GREEN on candidate (AHE-0004 node, pre-existing; R05) |
| L9 | offline LAB, zero provider calls | argument | Argument: offline LAB composition; no node counts provider calls. | no node; certifier judgement |
| S1 | reject unqualified, unsafe or out-of-scope candidates | node + argument | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_foreign_workspace_candidate_blocks_candidate_dispatch`; `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_baseline_binding_mismatch_blocks_dispatch` ([artifact_type]); remaining permission rules argued from existing static-gate nodes | RED -> GREEN |
| S2 | no cross tenant, objective or dataset comparison | argument | Argument: one run holds one objective and one evaluator, and the static gate rejects foreign tenant scope; no dedicated cross-objective or cross-dataset node. | no node; certifier judgement |
| S3 | reject missing mandatory evidence | argument | Argument: bundle contract and archive validation require the evidence fields; no new node. | no node; certifier judgement |
| S5 | retain baseline if improvement insufficient | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_insufficient_improvement_retains_baseline_strictly` | GREEN -> GREEN (witness) |
| S8 | abstain if evidence unreliable | AHE-0004 | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection` | GREEN on candidate (AHE-0004 node, pre-existing; R05) |
| S9 | never activate the candidate | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | GREEN -> GREEN (witness) |
| F1 | explicit non-success on exceptions, cancellation, accounting failure | node (R06, R02, R03) | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_arm_failure_keeps_dispatched_evidence`; `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_ledger_failure_cause_is_kept_in_evidence`; `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_admission_rejection_keeps_truthful_evidence`; `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_baseline_admission_rejection_is_not_cancellation` | RED -> GREEN (R03: 2 of its cases RED) |
| F2 | controller never invokes agents, providers or tools directly (section 5.29) | argument | Argument: `search_controller.py` imports no agent, provider or tool module and dispatches through the injected bridge port; no node asserts this. | no node; certifier judgement |
| 10.13 | `__init__.py` exports contracts and stores | argument | Argument: export surface unchanged by this task; no new node. | no node; certifier judgement |
| W1-02 | bounded candidate against immutable baseline | node | `tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_baseline_binding_mismatch_blocks_dispatch` ([digest], [value] GREEN at base; [artifact_type] RED) | mixed -> GREEN |
| W1-03 | both arms through canonical authority | node + argument | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_both_arms_use_same_registry_and_authority`; Argument: the minimum-loop nodes drive both arms through the real LAB composition path (experiment bridge, canonical root); no node was added for this row. | GREEN -> GREEN (witness) |
| W1-04 | evidence-backed selection | node + argument | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_insufficient_improvement_retains_baseline_strictly`; selection synthesis argued | GREEN -> GREEN (witness) |
| W1-05 | executable LAB task with positive and negative cases | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion`; N01, N02, N03 nodes above | mixed -> GREEN |
| E-01 | execution SHA | argument | Recorded in this report: candidate `0a8c40523d25e791cb4d35938cc0d36cc4681a36`, tree `07915b8b6ec74f6eb893db9251082084b06946b9`. | no node; certifier judgement |
| E-02 | exact effective baseline and candidate configurations | argument | Argument: bundle digests plus the arm-difference node (C09); no node asserts the full effective configurations. | no node; certifier judgement |
| E-03 | objective and dataset digests | argument | Argument: digest fields exist in the evidence bundle contract; no new node asserts their values. | no node; certifier judgement |
| E-04 | canonical root execution identities | node | `tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_positive_witness_arm_markers_ids_reload_and_no_promotion` | GREEN -> GREEN (witness) |
| E-05 | evaluation results | argument | Argument: the controller passes both evaluation results into the sealed bundle; no dedicated new node. | no node; certifier judgement |
| E-06 | resource and isolation evidence | argument | Argument: accounting and distinct execution ids are observed by the minimum loop; no node proves arm resource isolation. | no node; certifier judgement |
| E-09 | focused and adjacent regression results | argument | Recorded in this report (gates focused-adas, adjacent-adaptive). | no node; certifier judgement |

### R-10 evidence mapping — disposition proposed for certifier

Per D-07 (a), R-10 is closed in W1-B03; AHE-0005 delivers the evidence below. This report does not close R-10: closure belongs to the certifier / Operator.

| R-10 item | Evidence delivered | Proposed disposition (certifier decides) |
| --- | --- | --- |
| 8 section 5.30 arm conditions `MISSING` | nodes for C01-C05, C07 (and C09); written argument for C06 | nodes sufficient except C06, which needs a judgement |
| Integration negatives N01-N03, N05, N07, N09 `PARTIAL` | new nodes for N01-N03, N07, N09; N05 cited from AHE-0004 | sufficient, with the N01/N02 scope residuals below |
| W1-02..05 `PARTIAL` | nodes for W1-02 and W1-05; node plus argument for W1-03, W1-04 | W1-03 and W1-04 need a judgement |
| Section 5.25 retries `MISSING` | L5 node | sufficient |
| Section 5.28 insufficient improvement `MISSING` | S5 node | sufficient |
| Section 5.29 no direct invocation `MISSING` | written argument only (F2) | certifier must accept the argument or request a node |

### Independent verifier receipt (embedded unchanged)

SHA-256 of the source file `.tmp/proof/ahe-0005/replay/RECEIPT.md`: `e8a0f6112707ed029ab491a6a9cb2fcafcd99dfd44388dfd5dc7ddff27fb3f34`.

````markdown
# AHE-0005 / W1-B03 independent replay receipt

- Verifier session: d71ddb29-b0b2-4b16-a8e1-6f32c4a19a9e (fresh session; not the implementer c438c213; no product edits, commits, pushes or PR comments)
- Commissioned by: local_96f05c42-9e0c-45dc-96de-0c5b6cdc3293 (ADAPTIVE HARNESS EVOLUTION)
- Date: 2026-12-04
- PR: https://github.com/jakbuczarnecki/intergrax/pull/879 (branch ahe-w1-b03)
- Ticket: governance/tickets/T-IGX-093-D.md

## Verdict

**Candidate replay: PASS** (R01-R06, CP01-CP03, all replayed gates).
**CP04 publication ordering: FAIL.** PR 879 is MERGED (mergedAt 2026-12-04T18:19:28Z, head 0a8c40523), before this verdict existed. The SPEC requires merge only after independent replay PASS (CP04, gate independent-pass:pre). This is a process deviation, not a candidate defect; a later PASS does not repair the ordering. The REPORT must record it.

## SHAs
- SPEC_COMMIT / base: d49b14e604317d70dc252c7efe88ff40b49dea34
- product baseline:   157e1dc975ca488c643b1e3f0e27aa0c570ec414, tree 0707c8c981cd6554f76ad9654ea4f50303a59821 (ancestor of candidate)
- test-only (RED):    ff33fe75476ac45d65c45ad9acbdd37ad02fe65e, tree 3434eed42831fc1ddcef3c434d50f37bcaa627ff (parent = base; product diff 0 lines)
- candidate (GREEN):  0a8c40523d25e791cb4d35938cc0d36cc4681a36, tree 07915b8b6ec74f6eb893db9251082084b06946b9 (verified, matches claim)

## Environment
Own detached worktree D:/Projekty/_wt/intergrax/ahe-0005-replay. `uv sync --extra dev-ci`, later plus `--extra llm-ollama`. Every pytest ran under scripts/cursor/igx_test_lock.py, one at a time, no -n. R nodes and CP03 gates additionally ran through `check_file_exchange.py candidate` / `run --sha --tree`. Tree clean at end.

## Replay results (logs in this directory)
| Step | Result |
| --- | --- |
| RED @ff33fe754, ADAS unit + min loop | exit 1, 15 failed / 410 passed (matches claim) |
| GREEN @0a8c40523, same scope (focused-adas, R04, R05) | exit 0, 425 passed (matches) |
| R01/R02/R03/R06 + binding and foreign-workspace nodes, -v | exit 0, 17 passed |
| adjacent-adaptive | exit 0, 111 passed |
| experiment / pdc | exit 0, 29 / 75 passed |
| od-ahe-61-module (61 modules read from the ticket) | exit 0, 1062 passed / 7 skipped (matches) |
| ruff (changed files and SPEC scope) | exit 0 |
| pyright | exit 0, 0 errors |
| compileall | exit 0 |
| plan-digest | 2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c (matches) |
| ticket-governance (igx_gov ticket) | exit 0; environment conformance (CI profile) PASS |

First od61 run: 1 failed / 1061 passed / 7 skipped (gate-od61.first-no-ollama-extra.log), `ModuleNotFoundError: ollama` in test_handle_task_execution_identity: verifier environment lacked the llm-ollama extra. Full inventory rerun with the extra: clean.
Skips (7): 1 INTERGRAX_DECISION_E2E_QUALIFICATION not enabled; 5 Redis unavailable (state_x R3-R2); 1 delegated correlation has no tenant dimension in S2A. No skip was added by this candidate.

The 15 RED failures, all AHE-0005 nodes added in ff33fe754:
- R01 (2): cancel_after_baseline_keeps_baseline_ref_and_accounting; cancel_between_arms_prevents_candidate_dispatch
- R02 (3): admission_rejection_keeps_truthful_evidence[deadline, budget, unknown_ledger] ('cancelled' != 'failed')
- R03 (2): baseline_admission_rejection_is_not_cancellation[deadline, unknown_ledger]
- R06 (6): arm_failure_keeps_dispatched_evidence[5 cases] (refs None; port exception escaped run()); ledger_failure_cause_is_kept_in_evidence
- planned witnesses that exposed defects (2): baseline_binding_mismatch_blocks_dispatch[artifact_type] (2 roots dispatched); foreign_workspace_candidate_blocks_candidate_dispatch (pydantic ValidationError escaped run())

## Hygiene and write set
- Changed paths d49b14e60..0a8c40523 (6): search_controller.py, search_policy.py, static_gate.py, test_search_controller.py, test_search_policy.py, test_minimum_adaptive_loop.py. All within the SPEC write set. static_gate.py change is justified by a failing witness (artifact_type, E4); test_static_gate.py unchanged.
- 2 commits, each exactly one `Ref: governance/tickets/T-IGX-093-D.md`; no AI attribution.
- No added skip / xfail / noqa / type-ignore. Only removed test line is an import line; existing min-loop test bodies untouched. No contract, archive or bridge change.

## Acceptance items
| Item | Verdict | Basis |
| --- | --- | --- |
| R01 cancel after baseline | PASS | cancel is checked first in admission; only REJECTED_CANCELLED maps to cancelled; baseline ref, accounting, generated id kept |
| R02 candidate-stage rejection | PASS | failed + admission_rejected_{budget,deadline,unknown_accounting}, ABSTAIN, baseline evidence, 1 dispatch, no sealed append |
| R03 baseline-stage rejection | PASS | failed + specific reason, 0 dispatch, no refs, empty accounting (ledger unavailable = unknown_accounting) |
| R04 section 5.30 witnesses | PASS (command) | focused command exit 0. The row-by-row witness table belongs in REPORT.md, which does not exist yet: NOT VERIFIED here |
| R05 delivered behaviour unchanged | PASS | 425 passed, including all earlier ADAS and min-loop nodes |
| R06 failures, exceptions, ledger cause | PASS | failed arms keep reason, refs, accounting; non-empty id reconciled, empty id counted as dispatched with None (never zero); only the two arm awaits wrapped by `except Exception`; detail is the type name only; ledger consume error type appended to detail, message absent |
| Foreign-scope candidate gated before archive write | PASS | in_scope (tenant and workspace) guards both DRAFT and STATIC_GATE_FAILED appends; gate rejects with foreign scope rule; 1 root |
| Baseline artifact type match | PASS | ref artifact_type must equal stored ORCHESTRATION record; 0 dispatch on mismatch |
| No sealed bundle on stop/failure paths | PASS | all such paths return before append_sealed_evidence_bundle |
| CP01 readiness | PASS | baseline commit/tree and plan digest verified; implementer conformance.log (18:32 +01:00) predates first commit (18:40); it records ENVIRONMENT_CONFORMANCE FAIL (MANAGED_PYTHON), which the SPEC requires recorded |
| CP02 RED test-only commit | PASS | reproduced above |
| CP03 minimal correction and gates | PASS | all pre gates replayed on the same SHA and tree (independent-pass is this receipt) |
| CP04 frozen candidate, replay, write set, publication order | FAIL | candidate, replay and write set PASS; merge preceded the replay verdict; REPORT pending |

## Non-blocking observations
1. No test witnesses task cancellation propagating through the arm await; verified by code only (`except Exception` does not catch CancelledError).
2. No dedicated witness for a ledger consume failure on a failed (succeeded=False) arm; the code path appends the cause through the same helper.
3. A foreign-scope draft is not archived, yet its id stays in generated_candidate_ids of the completed ABSTAIN run (matches the foreign-workspace witness scope; certifier may note it).
4. regression-ci, enterprise-audit and independent-certification (post gates) were not assessed.

## Verifier object (for the REPORT receipt)
```json
{"session_id": "d71ddb29-b0b2-4b16-a8e1-6f32c4a19a9e", "request_id": "local_96f05c42-9e0c-45dc-96de-0c5b6cdc3293", "spec_commit": "d49b14e604317d70dc252c7efe88ff40b49dea34", "candidate": "0a8c40523d25e791cb4d35938cc0d36cc4681a36", "tree": "07915b8b6ec74f6eb893db9251082084b06946b9", "verdict": "PASS", "scope_note": "candidate replay PASS; CP04 merge-before-verdict FAIL"}
```
````

### Findings, deviations, Definition of Done
- **Deviation CP04:** PR #879 was merged (2026-12-04T18:19:28Z, merge `937c7bb9990367e4a1e1a111ec65ec16c470af6f`) before the independent replay verdict existed. The SPEC allows the merge only after replay PASS. Process cause: the PR was opened ready for review (`isDraft` false, 18:00:09Z), so nothing held the merge while replay was pending. Corrective for future product PRs: open as **DRAFT** until replay PASS. The later PASS does not repair the ordering.
- The merge commit tree is `ea4ac5d617b90ce1c3d0811f845a5a790a8797c8`, not the candidate tree (`development` had advanced); gates are bound to the candidate tree only.
- Tenant isolation verdict: PASS for the witnessed paths (foreign tenant: zero dispatch; foreign-workspace candidate: rejected by the static gate, both draft and gate-failed archive snapshots guarded by tenant and workspace scope, one root). Limits are the first two residuals.
- Changed-file inventory (`d49b14e60..0a8c40523`, 6 files, 821 insertions, 44 deletions), all inside the SPEC write set: `search_controller.py` (+134/-41), `search_policy.py` (+18/-1), `static_gate.py` (+4/-1, justified by the failing artifact-type witness), `test_minimum_adaptive_loop.py` (+261/-1), `test_search_controller.py` (+389/-0), `test_search_policy.py` (+15/-0). `test_static_gate.py`, contracts, archive and bridge unchanged. No new skip, xfail, noqa or type-ignore.
- 61-module inventory classification: executor run 0 failures. Skips (7): 1 `INTERGRAX_DECISION_E2E_QUALIFICATION` not enabled; 5 Redis unavailable; 1 delegated correlation without a tenant dimension in S2A. The verifier's first run had 1 failure (`ModuleNotFoundError: ollama`, verifier environment without the `llm-ollama` extra); its full rerun with the extra was clean. Skips are not claimed as PASS.
- CI on the candidate: `governance-fast` failed (`test_dcp_policy_registry.py::test_verify_trusted_policy_pin_exit_zero`) and `governance-policy-pin` failed (pin mismatch for `governance/agent-control-plane/role_registry.yaml`, a path outside the candidate write set). On `development` head `27f6eff4c` the Regression gate succeeded while Enterprise audit (47398770256) and ticket-governance (47398770247) failed; neither observation reclassifies the candidate results.
- Residuals (executor): a foreign-workspace baseline cannot be expressed (`ProfileVersionRecord` and `BaselineConfigurationRef` carry no workspace field); no dedicated foreign-tenant candidate node; a cancel during the candidate arm still evaluates and completes; cancel combined with a static-gate rejection ends completed / ABSTAIN; strategy, evaluator and archive exceptions still escape `run()`.
- Residuals (verifier observations): no task-cancellation witness through the arm await; no ledger-consume-failure witness on a failed arm; a foreign-scope draft id stays in `generated_candidate_ids`.
- The AHE-0004 ledger-cause finding (broad `except` around `consume_budget`) is corrected here for the cause type; its certification disposition stays with the certifier.
- Formal G6 / IIAC / FRZ review: not reached.
- Definition of Done: R01-R06 have PASS witnesses and verifier replay on the exact candidate; CP01-CP03 met (CP01 with a recorded conformance FAIL); CP04 **not met**; pre gates met except independent-pass (ordering); post gates: regression-ci failed, enterprise-audit failed, independent-certification pending. Overall **PARTIAL**.

## 3. Publication (post-publication facts)
- Commits `ff33fe754`, `0a8c40523` on `development` through PR https://github.com/jakbuczarnecki/intergrax/pull/879, merge `937c7bb9990367e4a1e1a111ec65ec16c470af6f`, 2026-12-04T18:19:28Z.
- CI on candidate SHA: ticket-governance 47393022278 success; Regression gate 47393022366 failure (governance-fast, governance-policy-pin); Enterprise audit 47393022245 failure.
- Report target: `development` / `coordination/adaptive-harness-evolution/0005-admission-rejection-terminal-evidence/REPORT.md` (report-only commit, branch `ahe-0005-report`).
- Still open: CP04 disposition, regression-ci, enterprise-audit, independent-certification.

## 4. ROADMAP PROGRESS & Remaining Work
- Task: AHE-0005 / W1-B03; only the task delta. Closes neither R-10, W1-05 nor W1.
- Package / capability: ADAS W1 LAB truthful non-success terminals and section 5.30 witnesses.
- Roadmap: rows AHE-W1-04 and AHE-W1-05 in `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`.
- Blocker / owner / resume: CP04 disposition and certification of the argument rows and R-10 (certifier / Operator); regression and enterprise audit failures (platform CI / governance owner); open AHE-0004 items stay open.
- Elapsed time / interventions / cost: test-only commit to PR about 20 minutes of recorded timestamps plus replay and report; interventions: orchestrator GO and Operator push authorization relayed by the orchestrator; cost not measured.
