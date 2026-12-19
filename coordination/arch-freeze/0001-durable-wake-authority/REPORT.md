# AF-0001 — Execution Report

## 1. Identity & Result
- Task AF-0001 / session INTEGRAX | ARCH-FREEZE | AF-0001 | DURABLE-WAKE-AUTHORITY; executor Composer (Cursor); specification commit on `origin/development` at session start `3e3b3e54f55998547bec35cf042e7279a44feea4`.
- Starting SHA `3e3b3e54f55998547bec35cf042e7279a44feea4` / status **COMPLETE**.
- Durable document-store rows now govern Celery wake execution: the envelope must match the stored request (tenant, task name, payload bytes, idempotency key, transport `run_id`) before claim or terminal ack; handler invocation uses the stored row fields, not broker kwargs alone.

## 2. Verification
- **R01** PASS — existing valid/terminal/duplicate wake paths green (`test_arch_freeze_076_b_celery_wake_dispatcher.py`).
- **R02** PASS — parametrized mismatch tests reject spoofed logical name, payload, idempotency key, and transport `run_id`; recovery wake succeeds; terminal mismatch raises `DocumentStoreWakeClaimNotGrantedError` without handler or false ack.
- **R03** PASS — B/F regression suites from SPEC section 4: **29 passed**, exit 0 (witness: local pytest at product SHA `493b1beb8`).
- Required tests (sequential, exit 0): `uv run pytest -q tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py`; `uv run pytest -q tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py tests/unit/runtime/enterprise_reliability/test_arch_freeze_076_f_unknown_recovery_policy.py tests/unit/runtime/tools/test_arch_freeze_076_f_cross_process_external_effect.py tests/unit/runtime/tools/test_idempotency_durable_effect_admission_r5_9_r3.py`.
- `uv run ruff check` on changed paths (push hook) and `git diff --check`: PASS; `uv run python -m scripts.governance.igx_gov ticket`: PASS (exit 0).
- Independent review: **NOT_REACHED** (no separate certified session in this pilot execution).

## 3. Publication
- Product commit `493b1beb8` on `development`, `Ref: governance/tickets/T-IGX-076-A.md`; verified remote `development` advanced `3e3b3e54f..493b1beb8`.
- Report target: `development` / `coordination/arch-freeze/0001-durable-wake-authority/REPORT.md` (this file, published in a follow-up commit).

## 4. Remaining Work & Metrics
- Blocker **NONE** for AF-0001 product slice; formal B/F/G Arch-Freeze closure not claimed; independent G6/IIAC receipt still outstanding per policy.
- Elapsed ~75 min wall time; operator interventions none; token/cost UNKNOWN.
- Evidence: `governance/tickets/T-IGX-076-A.md`, product tree `493b1beb8`.