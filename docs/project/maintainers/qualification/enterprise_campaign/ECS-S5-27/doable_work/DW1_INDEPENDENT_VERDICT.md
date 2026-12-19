# ECS-S5-27-DW1: independent verdict on PR 1687

Subject: `9b32ba97d25a6cee9f85bcdd2a027e9dd4bafa66` (branch `ecs-s5-27-dw1-tests`, merge of development into `0cff4ea84`). Verifier is not the producer; no producer file was edited.

## Overall: PASS (with two low findings and owner decisions that stay open)

## Tests run (once, no xdist)

The four changed test files: `test_ctrl_x_r2_security_baseline.py`, `test_rw_bnd05_provider_switch_gate_negative_control.py`, `test_dw1_a4_015_production_mode_posture_probe.py`, `test_dw1_a4_039_proof_receipt_name_separation.py`: 16 passed, exit 0 (231 s). The producer's 24 also count the existing `test_rw_bnd05_provider_switch_gate.py` (8 tests); that is consistent (16 + 8).

## Per finding

| Finding | Verdict | Basis |
|---|---|---|
| A2-047 | Supported | Old three assertions are kept verbatim (15 rows, A/B/C all FAIL, PRE-EXISTING TEST DEBT); a uniqueness check and an AST resolution check were added; the `noqa: E501` edits are cosmetic. Nothing weakened. My mutation (copied tree under `.tmp/`, no tracked edit): renaming a function in the copy and deleting a file in the copy both are reported by `_unresolved_node_ids`. Limit: resolution is by name only, and `CTRL_X_SECURITY_CURRENT_STATUS` is a constant (the `startswith("PASS")` check is a tautology); execution of the 15 tests is not asserted (the record says so, X1 is the evidence). A skipped, xfailed or gutted function is not detected. The old "15 failures" wording was a stale historic claim; the 46-pass X1 log supports the correction. Blocker 2 stays with the ARCH-FREEZE owner. |
| A4-020 | Supported | The test loads the real gate module, re-points the scanner at a temp tree, and the seeded rogue modules are reported and the gate's own assertion form fails on them; the closed-list, clean, docker-mirror and `/tests/` cases are not reported. The blind-spot test pins today's scope. Real behaviour, negative control can fail. Closure of the 59-module list stays an owner call. |
| A4-015 | Supported, scoped | The probe drives a real `production_mode=True` NexusLoop with a recording registry. Control test (router refuses the dev agent) can fail. `OBSERVED_*` constants pin today's behaviour; the docstring and record say it is a characterization and decide no posture. Wording risk (low): the test docstring cites `DW1_A4_015_*.md`, which does not exist. Candidate defect CONFIRMED (see below). Rows 20, 21 are not exercised (stated). |
| A4-039 | Supported | Four definitions pinned by AST, distinct schema ids, no mixing, seeded control returns 3 violations and spares the clean case. Blind spot (low): only absolute `from X import` forms are scanned (`import X as`, package-root re-export imports are not); the record states no root-level consumer exists. The rename decision stays open. |
| A2-031 | Supported; cause found | 27 passed reproduces the claim. Cause: commit `59d0fe5d7` (2026-10-30 16:38, after the 2026-10-29/30 exclusion record) aligned the gate with DUP-X B4: it added `_EXECUTION_OWNER_PREFIX` and `_ALLOWED_MATERIALIZE_HOST_ORCHESTRATION_BACKEND_CALLERS` and changed the accessor check, which clears the "stale allowlist" drift the record describes. The set of files carrying the scanned tokens is identical at `cf788aec2` and now, so the producer was right that `b7b6dce70` is not the cause. Not bisected by a run. The record should cite `59d0fe5d7`; roadmap lines stay a DUP-X owner decision. |
| A7-009 | Supported | Record does not claim end-to-end proof of the five DTO fields; it keeps the disposition structural and an owner decision. |
| A7-031 | Supported | Log shows 4 skips and the routed proofs passing (E2E-07, 11, 04 two tests) and E2E-14 failing for a missing `duckdb`; the second log shows it passing with the extra. Targeted replay only; Operator-mode EBH-7 replay is stated as the owner's call. |
| A5-010 | Supported (not re-run) | Judgement of three names from AST logs; the record leaves the owner confirmation and the semantic matrix to the owner/Operator. I did not re-derive the importer sets. |

## Candidate defect (A4-015): confirmed

`NexusLoop.__init__` builds `TaskPlanner()` (`nexus_loop.py:415`), the classifier (`:414`) and `RetryEngine(...)` (`:418`) without a posture, while its `AgentRouter` gets `production_mode` (`:423-427`). `TaskPlanner` calls `registry.find_by_capability(capability)` at `task_planner.py:73, 106, 189` and `RetryEngine._find_alternate_agent` at `retry_engine.py:149`; `find_by_capability` defaults to `production_mode=False` (`agent_registry.py:142-155`). The retry fallback `list_agent_ids()` (`retry_engine.py:157`) is not routability-filtered at all. The retry then runs the chosen agent via `self._registry.get(...)` (`retry_engine.py:139`), which skips the router. The planner path reaches `registry.get` in `agent_engine.py:150`; I did not trace whether a guard sits before it. So a lifecycle-development agent can be chosen and, on the retry path, executed in a production loop. Severity: medium to high as a product candidate; correctly left to the owner, no red test committed.

## Findings

1. Low: committed logs contain machine-private data (local worktree paths `D:\Projekty\intergrax\.claude\worktrees\agent-a514d0aac85e6c529` in 3 logs, and the local user directory `C:\Users\XPS\...` in the A7 log), against the record's "sanitised, repo-relative paths". No secrets found.
2. Low: the logs do not record a revision; they were taken before the merge of development (base `6e0837090`). I re-ran the four files at the subject SHA (above); the A7, NPSC and X1 logs were not re-run by me.
3. Low: A2-047 current-status constant is not evidence; see table.
4. Low: A2-031 cause is findable in git (`59d0fe5d7`), record says "no cause to name".

## Not verified

X1 (46 passed, 85 s), the A7/EBH-7 targeted run, the NPSC 27-pass run and the duckdb re-run were not re-executed. The A4-015 row-by-row judgement (14 rows) and the A5-010 importer sets were not re-derived. The "6e0837090" base and the roadmap line numbers were not rechecked. Operator-mode runs: none.
