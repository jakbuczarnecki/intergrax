# AHE-0004 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: AHE-0004 (W1-B02) accounting failure terminal integrity / executor: Claude Code session `8b4a0613-e89e-4b87-a63f-3b442da8cffb` (Phase A/B), report author: Claude Code session `c438c213-9c56-4aac-b02d-64b7c0fbfcee` / Windows 11, Python 3.12.11.
- Specification commit: **13801e2686656ec7a9bb839c53068076eeef440b** (SDD File Exchange 1.5).
- Candidate / tree: **36b4b2f184f623f8b8d3a7dd1721bf9706525f2f** / **0691a401e11e3a242fdaae80c7212891e823da71** (base `7729009dda9588f74cb5bfad9c255b8544f25061`; test-only parent `6a4011b01743c7806693fff3632394532ed49ec7`).
- Status: PARTIAL
- Outcome: incomplete baseline or candidate accounting (partial tokens, partial monetary, ledger failure) now ends in an explicit `failed` run with ABSTAIN, reason_code `accounting_incomplete`, real execution references and truthful search-wide observations; no further admission and no selection. Merged to `development` through PR #865. Not COMPLETE: CP01 and CP04 are open, `enterprise-audit` failed, certification is pending and the replay receipt carries no per-ID witness table.

## 2. Verification

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "13801e2686656ec7a9bb839c53068076eeef440b",
  "candidate": "36b4b2f184f623f8b8d3a7dd1721bf9706525f2f",
  "tree": "0691a401e11e3a242fdaae80c7212891e823da71",
  "executor_session": "8b4a0613-e89e-4b87-a63f-3b442da8cffb",
  "product_commits": ["6a4011b01743c7806693fff3632394532ed49ec7", "36b4b2f184f623f8b8d3a7dd1721bf9706525f2f"],
  "witnesses": {
    "R01": {"status": "PASS", "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py::test_incomplete_baseline_accounting_blocks_candidate", "exit_code": 0, "observed": "3 passed", "evidence": ".tmp/session/ahe-0004-report/R01.log"},
    "R02": {"status": "PASS", "command": "uv run --no-sync pytest -q tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py::test_incomplete_candidate_accounting_prevents_selection", "exit_code": 0, "observed": "3 passed, 1 warning", "evidence": ".tmp/session/ahe-0004-report/R02.log"},
    "R03": {"status": "PASS", "command": "uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py::test_failed_second_reconciliation_preserves_aggregate_observations", "exit_code": 0, "observed": "3 passed", "evidence": ".tmp/session/ahe-0004-report/R03.log"},
    "R04": {"status": "PASS", "command": "R04 command of the SPEC (six named min-loop nodes and test_search_policy.py), verbatim in .tmp/session/ahe-0004-report/witness.out", "exit_code": 0, "observed": "18 passed, 1 warning", "evidence": ".tmp/session/ahe-0004-report/R04.log"},
    "CP01": {"status": "PENDING", "observed": "readiness and classification were captured in the earlier execution cycle (conformance recorded FAIL on MANAGED_PYTHON there); not re-captured on the final base and not replayed", "evidence": ".tmp/session/AHE-0004/cp01-readiness.log; .tmp/session/AHE-0004/cp01-conformance.log; .tmp/session/AHE-0004/classification-addendum.md"},
    "CP02": {"status": "PASS", "command": "uv run pytest <min loop> <test_search_controller.py> <test_search_policy.py> -q -rfE --tb=short at test-only 6a4011b01 (independent replay)", "exit_code": 1, "observed": "9 failed, 20 passed, 1 warning on the stated assertions; not bound through check_file_exchange.py run", "evidence": ".tmp/proof/ahe-0004/replay/RECEIPT.md; red.log"},
    "CP03": {"status": "PASS", "command": "Phase B consolidated pytest, ruff, pyright, compileall, plan_digest, igx_gov ticket; experiment, PDC and adjacent-adaptive runs", "exit_code": 0, "observed": "1573 passed, 7 skipped; experiment 29 passed; PDC 75 passed; adjacent 111 passed; static gates exit 0", "evidence": ".tmp/session/ahe-w1-b02/phaseB.log; .tmp/session/ahe-0004-report/"},
    "CP04": {"status": "BLOCKED", "observed": "PR #865 was merged at 2026-12-04T17:13:12Z, before the replay receipt was written (18:17:41+01:00 = 17:17:41Z); no prepublication receipt exists; the replay did not replay CP01 or the full CP03 contract; publication used a PR merge, not DIRECT_DEVELOPMENT", "evidence": "gh pr view 865; .tmp/proof/ahe-0004/replay/"}
  },
  "gates": {
    "focused-adas": {"status": "PASS", "evidence": "independent replay GREEN on 36b4b2f18: 400 passed, 1 warning, exit 0"},
    "adjacent-adaptive": {"status": "PASS", "evidence": "111 passed, exit 0 on 36b4b2f18: .tmp/session/ahe-0004-report/adjacent.log (run after merge)"},
    "experiment-pdc": {"status": "PASS", "evidence": "29 passed and 75 passed, exit 0 on 36b4b2f18: .tmp/session/ahe-0004-report/experiment.log, pdc.log (run after merge)"},
    "od-ahe-61-module": {"status": "PASS", "evidence": "exit 0 as part of one consolidated Phase B run (tests/unit/runtime/adaptive/, min loop, 61 modules): 1573 passed, 7 skipped; skips are not claimed as PASS"},
    "ruff": {"status": "PASS", "evidence": ".tmp/session/ahe-w1-b02/phaseB.log, exit 0"},
    "pyright": {"status": "PASS", "evidence": ".tmp/session/ahe-w1-b02/phaseB.log, 0 errors, exit 0"},
    "compileall": {"status": "PASS", "evidence": ".tmp/session/ahe-w1-b02/phaseB.log, exit 0"},
    "plan-digest": {"status": "PASS", "evidence": "2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c, exit 0"},
    "ticket-governance": {"status": "PASS", "evidence": "Phase B igx_gov ticket exit 0; CI run 47384356642 success"},
    "independent-pass": {"status": "PASS", "evidence": "verifier db6d2c2a verdict PASS (receipt below); obtained after the merge; scope is RED, ADAS plus min-loop GREEN, ruff and write set"},
    "regression-ci": {"status": "PASS", "evidence": "pull_request run 47384356550 for head 36b4b2f18: success; ci-smoke, adas-tests, governance-fast, evol-x-b4-preflight, governance-policy-pin success; other jobs skipped"},
    "enterprise-audit": {"status": "FAIL", "evidence": "pull_request run 47384356623 for head 36b4b2f18: ent-audit-fast failure (BLOCKED, 91 checks, 6 failed; ERROR ENT-A-PRD-01; tracked debt PRD-02, REG-03, TEN-01, TEN-02); ent-audit-pr-gate success"},
    "independent-certification": {"status": "PENDING", "evidence": "not commissioned"}
  },
  "verifier": {
    "session_id": "db6d2c2a-ad43-4e66-a65a-50f7564d50e3",
    "result": {
      "verdict": "PASS",
      "candidate": "36b4b2f184f623f8b8d3a7dd1721bf9706525f2f",
      "tree": "0691a401e11e3a242fdaae80c7212891e823da71"
    }
  }
}
```

### Executor receipts

Phase A, 2026-12-04T16:39:24Z–16:54:37Z (`.tmp/session/ahe-w1-b02/phaseA.log`), on the earlier base `3f24b7bdbba173e84004735a81b23fd6ae892cbd`:

| Step | SHA | Result | Exit |
| --- | --- | --- | ---: |
| RED, test-only | `6daaf07ae8504a9b440dcc7370dadee497e35e8e` | 9 failed (3 controller baseline, 3 min-loop candidate, 3 policy aggregate nodes) | 1 |
| GREEN, focused, adjacent, 61-module inventory | `c425e6c1004765c0ac18bf0d88c30e2a5df6bd1d` | 1573 passed, 7 skipped, 1 warning (840.74s) | 0 |

Phase B, 2026-12-04T16:55:25Z–17:11:15Z (`phaseB.log`), candidate `36b4b2f18`, tree `0691a401e`, base `7729009dd`:

| Command | Result | Exit |
| --- | --- | ---: |
| `uv run --no-sync pytest -q -rfE tests/unit/runtime/adaptive/ <min loop> <61 modules>` | 1573 passed, 7 skipped, 1 warning (897.96s) | 0 |
| `uv run --no-sync ruff check <ADAS source> <ADAS unit tests> <min loop>` | clean | 0 |
| `uv run --no-sync pyright <ADAS source>` | 0 errors | 0 |
| `uv run --no-sync python -m compileall -q <ADAS source>` | clean | 0 |
| `plan_digest.py governance/tickets/plans/PLAN_T-IGX-093-D.md` | `2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c` | 0 |
| `igx_gov ticket` | ticket-ref, push-fast, environment conformance PASS; clean tree | 0 |

Report-session runs, 2026-12-04T17:21Z onward, same candidate in the clean implementation worktree (`.tmp/session/ahe-0004-report/`): R01 3 passed, R02 3 passed, R03 3 passed, R04 18 passed, experiment 29 passed, PDC 75 passed, adjacent-adaptive 111 passed; all exit 0. These are executor-side runs, not verifier witnesses.

### Independent verifier receipt (embedded unchanged)

SHA-256 of the source file `.tmp/proof/ahe-0004/replay/RECEIPT.md`: `73e89e1611401026357b71b152447cf5d0c98bfdbd3e343630bf7583a1ecc98c`.

````markdown
# AHE-0004 / W1-B02 independent replay receipt

- Verifier session: db6d2c2a-ad43-4e66-a65a-50f7564d50e3 (not the implementer; no product edits, commits, pushes or PR comments)
- Date: 2026-12-04
- PR: https://github.com/jakbuczarnecki/intergrax/pull/865 (branch origin/ahe-w1-b02)
- Ticket: governance/tickets/T-IGX-093-D.md

## SHAs
- base (development): 7729009dda9588f74cb5bfad9c255b8544f25061
- test-only:          6a4011b01743c7806693fff3632394532ed49ec7 (parent = base)
- fix:                36b4b2f184f623f8b8d3a7dd1721bf9706525f2f
- tree of fix:        0691a401e11e3a242fdaae80c7212891e823da71

## Commands (worktree D:/Projekty/_wt/intergrax/ahe-0004-replay, after `uv sync`)
`U=tests/unit/runtime/adaptive/agent_design_search`, `M=tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`
- RED @6a4011b01: `uv run python scripts/cursor/igx_test_lock.py --log red.log -- uv run pytest $M $U/test_search_controller.py $U/test_search_policy.py -q -rfE --tb=short` -> exit 1
- GREEN @36b4b2f18: `... --log green.log -- uv run pytest $U/ $M -q -rfEsx --tb=short` -> exit 0
- Ruff @36b4b2f18: `uv run ruff check <5 changed paths>` -> exit 0 (ruff.log)

## Counts
- RED: 9 failed, 20 passed, 1 warning (7.67s). Failures: 3 min-loop candidate-accounting nodes (status 'completed' != 'failed'), 3 controller baseline-accounting nodes ('cancelled' != 'failed'), 3 policy aggregate-observation nodes (root_executions_consumed 1 != 2 shown in evidence).
- GREEN: 400 passed, 0 failed, 1 warning (51.51s)
- Ruff: All checks passed

## Write set (7729009dd..36b4b2f18): exactly 5 paths
- intergrax/runtime/adaptive/agent_design_search/search_controller.py
- intergrax/runtime/adaptive/agent_design_search/search_policy.py
- tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py
- tests/unit/runtime/adaptive/agent_design_search/test_search_controller.py
- tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py

## Review (6a4011b01..36b4b2f18, 2 product files)
- Fail-closed: incomplete baseline (was 'cancelled') and candidate (was 'completed') accounting now return an explicit `failed` run, ABSTAIN, reason_code `accounting_incomplete`, real execution refs.
- Incomplete accounting still sets `_accounting_complete=False` and `_reconciliation_pending=True` (shared `_unreconciled_evidence`); unknown metric stays None; root count = dispatched roots.
- No new except, noqa, type: ignore, skip or xfail in added lines. Existing test assertions that changed were tightened (e.g. status in {cancelled, completed} -> failed).
- Nothing beyond the 5 paths.
- Observation (pre-existing, non-blocking): `except Exception` around `ledger.consume_budget` fails closed but discards the cause (no log/detail).

## Deviations
- Per orchestrator DECISION (option B), RED/GREEN ran under igx_test_lock while foreign roadmap sessions' pytest processes (not using the lock) were seen on the machine shortly before. No MemoryError/OOM.

## Verdict: PASS
````

### Findings, deviations, Definition of Done
- Residual (pre-existing, non-blocking, verifier observation): the broad `except Exception` around `ledger.consume_budget` fails closed but discards the cause. Carried to **W1-B03 E3**.
- Deviation: merged before the independent replay verdict, although the executor checkpoint required replay PASS first and the SPEC requires publication only if every pre gate permits. The merge commit `94096e270299deec085689b8a2cd25fe337d8f16` has the candidate tree `0691a401e`.
- Deviation: SPEC publication mode is DIRECT_DEVELOPMENT; the product was published through PR #865.
- Deviation: experiment-pdc, adjacent-adaptive (separate count) and R01–R04 per-ID runs were executed after the merge. focused-adas and the 61-module inventory were not separate executor invocations.
- Deviation (from the verifier receipt): replay ran under the test lock while foreign pytest processes had been seen.
- `enterprise-audit` failure: cause not diagnosed; the same workflow also concluded `failure` on other branches that day, which does not establish that it is pre-existing.
- Superseded: the earlier candidate `5ba7fe447` (61-module 11 failed) is historical and is not evidence for this candidate.
- Changed paths (5): `search_controller.py`, `search_policy.py`, `test_search_controller.py`, `test_search_policy.py`, `test_minimum_adaptive_loop.py`. Contracts and public schema unchanged.
- Formal G6 / IIAC / FRZ review: not reached.
- Definition of Done: R01–R04 met; CP02 met with the binding caveat; CP03 met; CP01 pending; CP04 not met; post gates: regression-ci met, enterprise-audit failed, independent-certification pending. Overall **PARTIAL**.

## 3. Publication (post-publication facts)
- Commits `6a4011b01`, `36b4b2f18` on `development` through PR https://github.com/jakbuczarnecki/intergrax/pull/865, merge `94096e270299deec085689b8a2cd25fe337d8f16`, 2026-12-04T17:13:12Z.
- CI on candidate SHA: ticket-governance 47384356642 success; Regression gate 47384356550 success; Enterprise audit 47384356623 failure.
- Report target: `development` / `coordination/adaptive-harness-evolution/0004-accounting-failure-terminal-integrity/REPORT.md` (report-only commit, branch `ahe-0004-report`).
- Post gates still open: enterprise-audit (FAIL), independent-certification (PENDING).

## 4. ROADMAP PROGRESS & Remaining Work
- Task: AHE-0004 / W1-B02; only the task delta. Closes neither W1-05 nor W1.
- Package / capability: ADAS W1 LAB fail-closed accounting.
- Roadmap: row AHE-W1-05 in `plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`.
- Blocker / owner / resume: enterprise audit triage (platform CI owner); CP01/CP04 disposition and certification (Operator / certifier); entry of W1-B03 follows the recorded D-01 b decision on report publication. Cause-dropping `except` is handled in W1-B03 E3.
- Elapsed time / interventions / cost: Phase A to Phase B about 32 minutes of recorded gate windows plus replay and report; one orchestrator decision recorded (replay lock, option B); cost not measured.
