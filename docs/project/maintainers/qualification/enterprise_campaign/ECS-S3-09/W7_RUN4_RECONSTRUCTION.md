# ECS-S3-09 EQOA-A2-046: reconstruction of W7 run #4 (producer record, not a classification of run #4)

Run #4 of `HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md` ("tenant / identity smoke, 80 passed, 7 failed") recorded neither node ids nor command. Searched for them at `9c16dd418843fd67dbedfb4460994870a55d3e5a`: the W7 record, `ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md`, tracked paths and `git log --all -S` for the session log names: nothing.

Reconstruction at the W7 START_HEAD `f972fecee89a4009f5ecd7d54a65546f74eed34b` (separate detached worktree; the interpreter of the producer's certification environment with `PYTHONPATH` set to that worktree, `intergrax.__file__` checked to resolve there). Logs: `run/w7_start_head_b4.log`, `run/w7_start_head_identity_files.log`.

| Selection (files of the identity or tenant theme named in the W7 record) | Result at f972fecee |
|---|---|
| `tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py` | 50 passed |
| `test_dispatcher_identity_retry.py`, `test_ue_9a_background_identity_redelivery.py`, `test_host_task_resume_lineage_identity.py`, `test_ebh_2e_r6_r1_r2_provider_identity_boundary_convergence.py`, `test_ue_11c_budget_execution_identity_mismatch.py`, `tests/qualification/host_01` | 41 passed, 8 failed |

The 8 failures: `test_ue_9a_background_identity_redelivery.py` (5 nodes: the missing-symbol drift the W7 record already tracks as BG-01 test qualification drift), `test_host_task_resume_lineage_identity.py` (2 nodes: `test_host_task_resume_uses_single_canonical_root_execution_id`, `test_host_task_resume_same_attempt_persists_two_segment_roots`), `test_dispatcher_identity_retry.py::test_celery_dispatcher_bootstrap_receives_celery_transport_ref` (celery was absent in the incomplete W7 environment, as that record states). All of these files pass at the current head (see `W4_CLOSURE_RUN_RECORD.md`).

Limit: 91 passed and 8 failed does not equal the recorded 80 and 7, so this is a same-theme reconstruction, not run #4. Accepting that the 7 failures stay unidentified is a D-2 decision of the Operator; the row is an exact blocker.
