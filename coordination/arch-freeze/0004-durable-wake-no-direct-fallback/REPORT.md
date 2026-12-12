# AF-0004 — Execution Report

Template version: 1.4.1.

## 1. Identity & Result
- Task / session: AF-0004 / ARCH-FREEZE / `AF-0004-VERIFY` / Composer 2.5 Cursor / SPEC commit `329b38b286dc7866e8c1763fa07029702065ecec` (SDD File Exchange v1.4.1).
- Product candidate: `6910686ce902a2b76253cec1eeffd226a4ebc3f6`; tree `5d53c86a28cebdeb5b07ddfeb8cec76f267d1b5b`; status: PARTIAL pending mandatory post-push CI confirmation for COMPLETE.
- Outcome: Dispatcher entry rejects mismatched durable wake binding (`document_task_id` vs `document_store_task_queue`) via `DocumentStoreWakeClaimNotGrantedError` before rate limiting, reentry, or direct execution; legacy and valid durable paths preserved.

## 2. Verification
- CP01 PASS — RED witness `.tmp/session/af-0004/cp01-red-mismatch-tests.txt` (2 failed mismatch cases pre-fix).
- CP02 PASS — `_assert_durable_wake_mode_consistent` at dispatcher entry; witnesses green on candidate.
- CP03 PASS — Candidate SHA/tree clean porcelain; executor gates `igx_gov ticket` PASS (`.tmp/session/af-0004/igx-gov-ticket.txt`).
- R01–R04 PASS on candidate (mandatory pytest/ruff commands below).
- Mandatory commands (candidate `6910686ce`):
  1. `uv run pytest -q tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py tests/unit/applications/test_fc2_queue_worker_fail_closed.py` — exit 0, 40 passed.
  2. `uv run pytest -q tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py tests/unit/runtime/enterprise_reliability/test_arch_freeze_076_f_unknown_recovery_policy.py tests/unit/runtime/tools/test_arch_freeze_076_f_cross_process_external_effect.py tests/unit/runtime/tools/test_idempotency_durable_effect_admission_r5_9_r3.py` — exit 0, 10 passed.
  3. `uv run ruff check intergrax/queueing/worker/dispatcher.py tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py`; `git diff --check` — exit 0.
- Separate verification agent: read-only cursor-agent; `session_id` `96b20e7c-1f7f-4d20-892a-4b886a8b2cb9`; `request_id` `86157a8d-415e-4f9f-b703-3815a0e89d58`; SPEC `329b38b286dc7866e8c1763fa07029702065ecec`; candidate `6910686ce`; overall scoped PASS for R01–R04/CP01–CP03; CP04 PARTIAL until report publication and CI witness recorded. Raw output: `.tmp/session/af-0004/verifier-agent-stdout.json`.

| R/CP ID | Verifier result | Evidence | Finding |
| --- | --- | --- | --- |
| R01 | PASS | `test_wake_without_durable_queue_refused_before_execution` cmd 1 | NONE |
| R02 | PASS | `test_durable_dispatcher_without_row_id_refused_before_execution` cmd 1 | NONE |
| R03 | PASS | legacy + durable controls cmd 1 | NONE |
| R04 | PASS | commands 1–3 exit 0 | NONE |
| CP01 | PASS | cp01-red-mismatch-tests.txt | NONE |
| CP02 | PASS | guard + green witnesses | NONE |
| CP03 | PASS | HEAD/tree match + independent pytest | NONE |
| CP04 | PARTIAL | product published; CI pending | Await GitHub checks on `6910686ce` |

- Verifier receipt provenance: local-only `.tmp/session/af-0004/verifier-agent-stdout.json`, handoff `.tmp/session/af-0004/verifier-handoff.md`.
- Additional formal B/F/G certification: N/A (scoped slice per SPEC).
- Definition of Done: product scope and independent verifier PASS on candidate — satisfied for R/CP product evidence; COMPLETE withheld until post-push mandatory CI green and this report published on `development`.

## 3. Publication
- Product: `6910686ce` on `origin/development` (verified push `893ad988b..6910686ce`).
- Report target: `development` / `coordination/arch-freeze/0004-durable-wake-no-direct-fallback/REPORT.md` (this file; commit follows).

## 4. Remaining Work & Metrics
- Blocker: record actual GitHub CI disposition for `6910686ce`; then set CP04/DONE CI row and resubmit COMPLETE if green.
- Residuals: AF-0002 Cmd3 legacy dispatcher fixture failures unchanged per SPEC.
- Operator interventions: none; elapsed ~ wall session unmeasured; tokens UNKNOWN.