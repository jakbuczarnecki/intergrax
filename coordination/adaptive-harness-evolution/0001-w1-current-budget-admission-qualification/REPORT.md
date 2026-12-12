# AHE-0001 — Execution Report

## 1. Identity & Result
- Task / required session name / actual session ID (or UNKNOWN with reason) / actual model and runtime / full specification commit:
  - AHE-0001 / Adaptive Harness Evolution W1 budget admission qualification / Composer session (executor) / composer-2.5 in Cursor / `fec9f34cf83ad7cce7ab3816d42b3cfff8836b8f`
- Starting full SHA / status (COMPLETE, PARTIAL, BLOCKED, FAILED; COMPLETE is conditional on verified report publication):
  - Candidate `cfe60e39d0c3b11e446fc471b95a9513bc8ccfd0` (tree `3876a93ce7d0c4d0b4f12cc9fb19f4ca30b6dc23`); baseline `44c118f28a475f8eea42db35f51ef9cf86475a16` (tree `f53933b47b0696103b20abe1c7df695b7bdf5824`); product delta `db194a97a6fb86ac68fec244a809e180090b7c64`. Status: **COMPLETE** contingent on verified report publication (no product change).
- Actual functional outcome (new behavior versus existing behavior verified):
  - On the integrated candidate, per-root admission token ceiling is `min(aggregate remaining, canonical ledger snapshot)` via `_derive_admitted_run_budget`, stored on policy, and propagated on `AdasRootExecutionRequest` through the experiment bridge and search controller. Fail-closed paths for missing accounting, exhaustion, deadline, and cancellation are exercised by unit and integration witnesses. No product code was modified in this task.

## 2. Verification
- Each requirement and mandatory checkpoint (R/CP ID: PASS, FAIL, BLOCKED, NOT_RUN; exact witness and tested full SHA/tree):
  - **CP01**: PASS — SPEC commit, ticket digest, role (qualification-only), pinned candidate on `cfe60e39` / tree `3876a93c`, db194a97 diff scoped to ADAS admission wiring; working tree clean for product paths.
  - **CP02**: PASS — Mandatory pytest and R01/R02 probes executed on candidate (evidence under `.tmp/session/AHE-0001/`, local-only).
  - **CP03**: PASS — Report-only publication prepared; historical CI blockers recorded without waiver.
  - **R01**: PASS — Unit tests `test_admitted_run_budget_derived_from_aggregate_and_ledger`, `test_admitted_run_budget_caps_to_remaining_aggregate` (first arm 10000, after 9500 consumed ceiling 500); independent probe with ledger snapshot 200 vs aggregate remaining 500 admits **200**, not 500 (`r01_r02_probes.out.txt`).
  - **R02**: PASS — `search_controller.py` passes `admitted_run_budget` into `AdasRootExecutionRequest`; probe observes `policy_admitted_tokens=200` and `port_observed_tokens=200`; integration `CanonicalLabBudgetRootPort` in `test_minimum_adaptive_loop.py` constructs per-root ledger from `request.admitted_run_budget`.
  - **R03**: PASS — Unit: `test_missing_accounting_blocks_dispatch`, `test_budget_exhaustion_blocks_second_root`, `test_deadline_exceeded`, `test_cancellation_blocks_dispatch`; integration: `test_r12_ef_missing_vs_zero_telemetry_distinction`, `test_r13_budget_exhaustion_prevents_select_candidate`, `test_r14_deadline_prevents_additional_controller_dispatch`, `test_r14_cancellation_prevents_controller_dispatch` (all in 19-test witness run).
  - **R04**: PASS — `test_positive_witness_select_candidate_and_archive_restart` and full `test_minimum_adaptive_loop.py` module green in mandatory run; LAB evidence-backed selection and archive/restart behavior preserved; no production effects.

- Required tests/gates (actual commands or evidence links, exit codes, counts, failures; mark reused or not run; distinguish pending CI):
  - `uv run --no-sync pytest -q` (four ADAS modules): exit **0**, **19 passed**, 1 warning, ~1.43s elapsed (`.tmp/session/AHE-0001/pytest-main.txt`).
  - `uv run --no-sync python .tmp/session/AHE-0001/r01_r02_probes.py`: exit **0**, R01/R02 `pass: true`.
  - `uv run --no-sync ruff check intergrax/runtime/adaptive/agent_design_search/ tests/unit/runtime/adaptive/agent_design_search/`: exit **0** (`.tmp/session/AHE-0001/ruff.txt`).
  - `uv run --no-sync pyright intergrax/runtime/adaptive/agent_design_search/`: **0 errors** (`.tmp/session/AHE-0001/pyright.txt`).
  - `uv run --no-sync python -m scripts.governance.igx_gov ticket`: **PASS** push-fast (`.tmp/session/AHE-0001/igx_gov_ticket.txt`) — executed on read-only checkout; no product commits in range.
  - Historical CI (not re-run, not waived): PR #815 regression run `46176998726`, enterprise audit `46176998739`; PR #819 regression `46639884608`, enterprise audit `46639884739`. Full W1 integration regression and formal enterprise audit remain **open** on trunk policy.

- Mandatory separate verification agent: independent read-only verifier via `cursor-agent` CLI, composer-2.5, workspace `D:\Projekty\intergrax`. First dispatch `session_id=2f810ff0-bd5d-4ada-b9b6-a35a9ffb7cbd`, `request_id=2ae4cbda-f8d9-43bc-8916-366741fcd471` — **BLOCKED** (child shell rejected; witnesses NOT_RUN). Effective receipt: retry `session_id=a618c843-5624-4c87-9db3-bb3187daf537`, `request_id=5a0dfc34-5f90-4c41-ad20-7da3b61b17d7`, reviewed SPEC `fec9f34cf83ad7cce7ab3816d42b3cfff8836b8f`, candidate `cfe60e39d0c3b11e446fc471b95a9513bc8ccfd0` — overall scoped verdict **PASS** (stdout JSON: `.tmp/session/AHE-0001/verifier-agent-retry.json`).

- Verifier-returned evidence receipt (preserve actual content and verdict; one row per mandatory R/CP, not Executor-generated PASS claims):

| R/CP ID | Verifier result | Actual independent command/observation, exit/result and evidence locator | Finding |
| --- | --- | --- | --- |
| CP01 | PASS | `git` checkout identity; `cfe60e39` HEAD; no product edits | NONE |
| CP02 | PASS | pytest 19 passed exit 0; probes exit 0 | NONE |
| CP03 | PASS | Publication preconditions only | NONE |
| R01 | PASS | probes: second_admitted_tokens=200 vs aggregate 500 | NONE |
| R02 | PASS | probes: port_observed_tokens=200 matches policy | NONE |
| R03 | PASS | pytest includes fail-closed witnesses | NONE |
| R04 | PASS | positive integration witness in 19/19 | NONE |

- Verifier receipt provenance: `.tmp/session/AHE-0001/verifier-agent-retry.json` (local-only stdout JSON); superseded blocked attempt `.tmp/session/AHE-0001/verifier-agent.json`. Executor numerics: `.tmp/session/AHE-0001/r01_r02_probes.out.txt`, `pytest-main.txt` (local-only).

- Additional formal independent review/certification (REQUIRED or N/A with canonical basis; separate actual role/session, reviewed SHA/tree, verdict and evidence; or NOT_REACHED):
  - **NOT_APPLICABLE** to this isolated technical evidence task per SPEC; **NOT_REACHED** for OD-AHE-08 W1 formal acceptance, G6, and IIAC — remain pending on integrated trunk.

- Definition of Done:
  - R/CP scoped evidence: **PASS** (verifier retry).
  - Mandatory tests/gates on candidate: **PASS** locally; full W1 CI/IIAC: **FAIL/BLOCKED** (historical + policy, not waived).
  - Separate verifier PASS: **PASS** (retry).
  - Formal certification: **NOT_REACHED**.
  - Product publication: **N/A** (no product change).
  - Report publication: pending remote verification after guarded push.

## 3. Publication
- Full product commit/tree, target, PR if applicable, verified remote SHA and publication status:
  - Product candidate unchanged at `cfe60e39d0c3b11e446fc471b95a9513bc8ccfd0` / tree `3876a93ce7d0c4d0b4f12cc9fb19f4ca30b6dc23`; **no product commit** in this task.
- Report target: development / `coordination/adaptive-harness-evolution/0001-w1-current-budget-admission-qualification/REPORT.md`

## 4. Remaining Work & Metrics
- Blocker/owner/resume condition or NONE; unresolved acceptance and formal closure status; completed vs remaining authorized work; preserve unmet prerequisites without recommending an unauthorized publication route:
  - **NONE** for scoped qualification receipt. Remaining: full W1 batch qualification (AHE-W1-03, W1-05), mandatory trunk CI/enterprise audit recovery, IIAC/G6 formal acceptance per OD-AHE-08 — owner: authorized integration/qualification track; resume when integration publication and registers allow.
- Observed elapsed time, operator interventions, tokens/cost if known (otherwise UNKNOWN):
  - Executor pytest ~1.43s; verifier retry ~102s API; operator interventions: **none**; total wall time approximate session-bound.