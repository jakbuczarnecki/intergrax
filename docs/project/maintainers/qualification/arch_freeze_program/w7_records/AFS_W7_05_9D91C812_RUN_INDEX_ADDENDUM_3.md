# AFS-W7-05: run index addendum 3, tool and deadline runs, one probe and a clean-checkout manifest at the M3 candidate 9d91c8120c

- Date: 2026-12-24. Item: AFS-W7-05-P88.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Tree under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate).
- Base record: `AFS_W7_05_9D91C812_RUN_INDEX.md`; previous addendum `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_2.md` (branch head `05df201712`).

This addendum lists evidence and states facts. It rates no row, sets no row status, decides no requirement and does not change the PARTIAL declaration in `_p5_freeze_selection_catalog.py`.

## 1. The P87 checkout

The P87 runs were not made in a freshly created checkout. They used the worktree of this agent, in use since P70: its `.venv` was created for P70 and synced several times with other extras before the P87 sync, and its `HEAD` was switched to the candidate. `git status --porcelain` was empty before the first and after the last P87 run and `uv.lock` was unchanged. For this reason a new checkout was created and the P87 files of runs A-D were run in it once more.

## 2. Clean-checkout manifest (FRZ-REG-07)

| item | value |
| --- | --- |
| checkout path | `D:/Projekty/_wt/intergrax/p88-clean` |
| how created | `git worktree add --detach D:/Projekty/_wt/intergrax/p88-clean 9d91c8120c83b6de36e1d7f164f78e351ee97002`; the directory did not exist before. A new linked worktree of the local repository, not a new clone |
| `git rev-parse HEAD` | `9d91c8120c83b6de36e1d7f164f78e351ee97002` before the sync and after the last run |
| `git status --porcelain` before (after creation, before the sync) | empty |
| `git status --porcelain` after (after the last run and the probe) | empty |
| `git diff --stat` after | empty |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.12.11 |
| uv | 0.13.4 (7456b60bc 2026-10-20) |
| `uv.lock` sha256, file in the checkout | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| `uv.lock` sha256, `git show 9d91c812:uv.lock` | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| sync command (exit 0, `p88_sync.log.txt`) | `uv sync --directory D:/Projekty/_wt/intergrax/p88-clean --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` |
| environment | new `.venv` created by that sync, 200 packages installed; the machine uv cache was reused; uv reported that `UV_LOCKED` was ignored because of `--frozen` |
| runs made in it, exit codes | A 0, B 0, C 0, D 0, E 0, F 0, probe 0 |

## 3. Runs

Sequential, no xdist, no `-m` expression, each run once. JUnit and logs were written outside the checkout; pytest cache and `.venv` are ignored paths inside it.

| run | area | exit | collected | passed | failed | errors | skipped | deselected | JUnit | log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `unit_debug` | 0 | 6 | 6 | 0 | 0 | 0 | 0 | `p88_unit_debug.xml` | `p88_unit_debug.log.txt` |
| B | `unit_runtime` | 0 | 260 | 260 | 0 | 0 | 0 | 0 | `p88_unit_runtime.xml` | `p88_unit_runtime.log.txt` |
| C | `integration_runtime` | 0 | 5 | 5 | 0 | 0 | 0 | 0 | `p88_integration_runtime.xml` | `p88_integration_runtime.log.txt` |
| D | `unit_architecture` | 0 | 29 | 29 | 0 | 0 | 0 | 0 | `p88_unit_architecture.xml` | `p88_unit_architecture.log.txt` |
| E | `unit_tools` | 0 | 11 | 11 | 0 | 0 | 0 | 0 | `p88_unit_tools.xml` | `p88_unit_tools.log.txt` |
| F | `unit_runtime` | 0 | 9 | 9 | 0 | 0 | 0 | 0 | `p88_unit_runtime_deadline.xml` | `p88_unit_runtime_deadline.log.txt` |

Runs A-D repeat the P87 files; runs E and F are new.

Commands:

Run A:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_a --junitxml=<worktree>/.tmp/p70/p88/p88_unit_debug.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/unit_debug/a
```

Run B:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py tests/unit/runtime/human/test_afs_w7_05_human_answer_surfaces.py tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py tests/unit/runtime/workspace/test_afs_w7_10_shadow_manager_key.py tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py tests/unit/runtime/sandbox/test_afs_w7_10_session_manager_key.py tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_b --junitxml=<worktree>/.tmp/p70/p88/p88_unit_runtime.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/unit_runtime/b
```

Run C:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/integration/runtime/long_running/test_long_running_scheduler_j4.py tests/integration/runtime/test_declarative_policy_hitl_nexus_e2e.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_c --junitxml=<worktree>/.tmp/p70/p88/p88_integration_runtime.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/integration_runtime/c
```

Run D:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/unit/architecture/test_rw_gates_production_only_bypass.py tests/unit/architecture/test_afs_w3_23_serving_classification.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_d --junitxml=<worktree>/.tmp/p70/p88/p88_unit_architecture.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/unit_architecture/d
```

Run E:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_e --junitxml=<worktree>/.tmp/p70/p88/p88_unit_tools.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/unit_tools/e
```

Run F:

```text
uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python -m pytest tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p88_f --junitxml=<worktree>/.tmp/p70/p88/p88_unit_runtime_deadline.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p88/unit_runtime/f
```

## 4. Per file

All 18 files are present at the SHA.

| row | run | file | collected | passed | failed | skipped | deselected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FRZ-STA-04 | A | `tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py` | 6 | 6 | 0 | 0 | 0 |
| FRZ-HRN-01 | B | `tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py` | 2 | 2 | 0 | 0 | 0 |
| FRZ-HRN-01 | B | `tests/unit/runtime/human/test_inv27_untrusted_intake_runtime_state.py` | 78 | 78 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_claim_reentry.py` | 72 | 72 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_human_answer_surfaces.py` | 36 | 36 | 0 | 0 | 0 |
| FRZ-HRN-06 | B | `tests/unit/runtime/human/test_afs_w7_05_late_approval_routes.py` | 49 | 49 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/workspace/test_afs_w7_10_shadow_manager_key.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_shadow_tenant.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/nexus/orchestration/test_afs_w7_10_orchestration_sandbox_tenant.py` | 5 | 5 | 0 | 0 | 0 |
| FRZ-SEC-01, FRZ-TEN-04 | B | `tests/unit/runtime/sandbox/test_afs_w7_10_session_manager_key.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-SEC-06 | B | `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-SEC-06 | B | `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py` | 4 | 4 | 0 | 0 | 0 |
| FRZ-HRN-01 | C | `tests/integration/runtime/long_running/test_long_running_scheduler_j4.py` | 3 | 3 | 0 | 0 | 0 |
| FRZ-HRN-01 | C | `tests/integration/runtime/test_declarative_policy_hitl_nexus_e2e.py` | 2 | 2 | 0 | 0 | 0 |
| FRZ-SEC-04 | D | `tests/unit/architecture/test_rw_gates_production_only_bypass.py` | 9 | 9 | 0 | 0 | 0 |
| FRZ-SEC-09 | D | `tests/unit/architecture/test_afs_w3_23_serving_classification.py` | 20 | 20 | 0 | 0 | 0 |
| FRZ-DEBT-05 | E | `tests/unit/tools/providers/sandbox/test_afs_w7_10_sandbox_run_tenant.py` | 11 | 11 | 0 | 0 | 0 |
| FRZ-REL-01 | F | `tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py` | 9 | 9 | 0 | 0 | 0 |

## 5. Named nodes

| row | node | line | outcome |
| --- | --- | --- | --- |
| FRZ-REL-01 | `test_parent_expired_before_tool_invocation` | 161 | passed |
| FRZ-REL-01 | `test_parent_budget_shorter_than_tool_timeout` | 177 | passed |
| FRZ-REL-01 | `test_tool_timeout_shorter_than_parent_budget` | 197 | passed |
| FRZ-REL-01 | `test_retry_backoff_bounded_by_remaining_parent_budget` | 215 | passed |
| FRZ-REL-01 | `test_queue_wait_bounded_by_remaining_parent_budget` | 245 | passed |
| FRZ-SEC-04 | `test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` | - | passed |
| FRZ-SEC-09 | `test_no_strict_production_host_composes_an_artifact_store_without_retention` | - | passed |

## 6. Probe for FRZ-OBS-04: probe, not a repository test

- Script `p88_probe_boundary_task_id.py` (kept outside the checkout; committed byte-identical as `p88_probe_boundary_task_id.py.txt`), output `p88_probe_boundary_task_id.log.txt`.
- Command: `PYTHONPATH=D:/Projekty/_wt/intergrax/p88-clean uv run --directory D:/Projekty/_wt/intergrax/p88-clean --no-sync python <worktree>/.tmp/p70/p88/p88_probe_boundary_task_id.py`; exit 0.
- It builds a state with the existing `testing_support.builder.build_runtime_state_for_tests`, sets `request.metadata["task_id"]` to another value, enables boundary export (`side_effects_only`) with a real `BoundaryEventBuffer`, and calls the real `ExecutionBoundaryEmitter.maybe_emit` with a side-effect tool contract. No product code and no file under `tests/` was changed. The event is read back from the private field `BoundaryEventBuffer._rows`.
- Output as observed:

```text
probe, not a repository test
events emitted: 1
request.task_id      = task_387f72913991d7d2b0cc37babb85ad38
metadata['task_id']  = task_ffffffffffffffffffffffffffffffff
event.task_id        = task_387f72913991d7d2b0cc37babb85ad38
metadata differs from request.task_id: True
event.task_id == str(request.task_id): True
event.task_id == metadata['task_id']:  False
```

## 7. What this addendum does not show

- No row rating and no statement that any of these tests or the probe is sufficient for its row.
- One local Windows run per file in this checkout; no Linux run, no CI run, no repeated run for stability.
- The checkout is a new linked worktree on the same machine with a reused uv cache; it is not a new machine or a new clone.
- The probe covers one emission through `maybe_emit` with a state built by test support. It does not go through `RuntimeToolInvoker`, the harness boundary emitter or any host.
- The FRZ-SEC-05 root replay and the G-24 single-process run are not part of this item.

## 8. Files

In `AFS_W7_05_9D91C812_evidence/`; committed logs and JUnit have the agent worktree and home paths and the `hostname` attribute removed (shown as `<worktree>`). Digests of committed copies are in `SHA256SUMS.txt`; originals are preserved in `D:/Projekty/intergrax/.tmp/proof/w7-rows/P88/`.

| original file | sha256 of the original |
| --- | --- |
| p88_integration_runtime.log | `07cf543558f5ba818763064505249be48d0471922499bcdfd56f90bd31104f0d` |
| p88_integration_runtime.xml | `ce30cd36969c0465632bc2b2dfdbed834f52fb2053611b40517a3bccae38d1fd` |
| p88_probe_boundary_task_id.log | `aa52580b2b31c5cf71366a3c272a41595cc6dbe625e99da8f97c477fdb8c6c49` |
| p88_probe_boundary_task_id.py | `ec1c9c81abf046ceb14c6ea745cda663235d320eef9ec80ab7db616e4e9dee83` |
| p88_sync.log | `77dc42a57e7954b9a9f243a16fe0780db8db95d753ea968cfa0352635d9453d2` |
| p88_unit_architecture.log | `a029b0e9ca2e84755fd45891a60e151414d4011266d9493e22d24a803f28f97b` |
| p88_unit_architecture.xml | `2d331ff1b20b78d1f02929dc50ef0a0af6ceb6b6f6c77fdd33950a103426d3b3` |
| p88_unit_debug.log | `f410dbe1a7107917ff48dc4a4891606e3183dadbd4402c9fcb1013fdd66e6a25` |
| p88_unit_debug.xml | `d500da38594aa5464bf10e4d28b75f6bf236cd48694ef92ca72d23416e3665cb` |
| p88_unit_runtime.log | `0f99e4d9f0d676b8d1ccf58de6afd8ce36e64aad6277d7439e379b595d15b9f8` |
| p88_unit_runtime.xml | `78e91941e049c120f634f2cc7fc45e442ceae13edebe40b721f877f312ce630f` |
| p88_unit_runtime_deadline.log | `8af8b9b35d7d69249cc7db00702e785433e605bf60019fac987524bb96dcc64c` |
| p88_unit_runtime_deadline.xml | `4740434c726466ef815062f83c4777c467ed3496027d12ee5f3426b83eb95055` |
| p88_unit_tools.log | `33631c1f986c6ac9bd6427ac1b8009fc326174f04bda85eecb710f66720d8e6a` |
| p88_unit_tools.xml | `25ec3b4147628924ed98c71a29b100aa5d055a58ab377884e9e68041aaf2d5a5` |
