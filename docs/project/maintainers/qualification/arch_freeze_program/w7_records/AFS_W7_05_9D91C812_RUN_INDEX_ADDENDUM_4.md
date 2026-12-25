# AFS-W7-05: run index addendum 4, seven class E test files for FRZ-DEBT-05 in a clean checkout at the M3 candidate 9d91c8120c

- Date: 2026-12-24. Item: AFS-W7-05-P103.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Tree under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate; not pinned as M3).
- Base record: `AFS_W7_05_9D91C812_RUN_INDEX.md`; previous addendum `AFS_W7_05_9D91C812_RUN_INDEX_ADDENDUM_3.md` (commit `8e934240c3`).

This addendum lists evidence and states facts. It rates no row, sets no row status, decides no requirement and does not state that any exception is confirmed.

## 1. Why these files

The WP-I row audit (leg 2) reported that a test file cited for six repaired exceptions had no run at the candidate. These are the seven files named for that closing action.

## 2. Clean-checkout manifest (FRZ-REG-07)

| item | value |
| --- | --- |
| checkout path | `D:/Projekty/_wt/intergrax/p103-clean` |
| how created | `git worktree add --detach D:/Projekty/_wt/intergrax/p103-clean 9d91c8120c83b6de36e1d7f164f78e351ee97002`; a new directory. A new linked worktree of the local repository, not a new clone |
| `git rev-parse HEAD` | `9d91c8120c83b6de36e1d7f164f78e351ee97002` before the sync and after the last run |
| `git status --porcelain` before (after creation, before the sync; again before run A) | empty |
| `git status --porcelain` after (after the last run) | empty |
| `git diff --stat` after | empty |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.12.11 |
| uv | 0.13.4 (7456b60bc 2026-10-20) |
| `uv.lock` sha256, file in the checkout | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| `uv.lock` sha256, `git show 9d91c812:uv.lock` | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| sync command (exit 0, `p103_sync.log.txt`) | `uv sync --directory D:/Projekty/_wt/intergrax/p103-clean --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` |
| environment | new `.venv` created by that sync, 200 packages installed; the machine uv cache was reused; uv reported that `UV_LOCKED` was ignored because of `--frozen` |
| runs made in it, exit codes | A 0, B 0, C 0, D 0 |

## 3. Runs

One run per area, sequential, no xdist, each run once. JUnit and logs were written outside the checkout; pytest cache and `.venv` are ignored paths inside it.

Default selection: no `-m` expression was given and `PYTEST_ADDOPTS` was unset. `addopts` in `pyproject.toml` at the SHA is `-ra --strict-markers --strict-config --import-mode=importlib`; the deselecting hook in `tests/conftest.py` acts only when `-m gate` is given. No run summary reports a deselected test.

Free RAM before the runs, GiB: A 10.44, B 9.28, C 9.51, D 9.78.

| run | area | exit | collected | passed | failed | errors | skipped | deselected | JUnit | log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `tests/unit/queueing` | 0 | 14 | 14 | 0 | 0 | 0 | 0 | `p103_unit_queueing.xml` | `p103_unit_queueing.log.txt` |
| B | `tests/unit/agent_distribution` | 0 | 4 | 4 | 0 | 0 | 0 | 0 | `p103_unit_agent_distribution.xml` | `p103_unit_agent_distribution.log.txt` |
| C | `tests/unit/applications` | 0 | 13 | 13 | 0 | 0 | 0 | 0 | `p103_unit_applications.xml` | `p103_unit_applications.log.txt` |
| D | `tests/unit/runtime` | 0 | 6 | 6 | 0 | 0 | 0 | 0 | `p103_unit_runtime.xml` | `p103_unit_runtime.log.txt` |

No red and no skip, so no cause key and no skip reason is recorded.

Commands:

Run A:

```text
uv run --directory D:/Projekty/_wt/intergrax/p103-clean --no-sync python -m pytest tests/unit/queueing/test_rw_recovery_no_double_execution.py tests/unit/queueing/test_rw_recovery_producer_identity.py tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p103_a --junitxml=<worktree>/.tmp/p103/p103_unit_queueing.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p103/queueing/a
```

Run B:

```text
uv run --directory D:/Projekty/_wt/intergrax/p103-clean --no-sync python -m pytest tests/unit/agent_distribution/test_rw_tenant_install_cas.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p103_b --junitxml=<worktree>/.tmp/p103/p103_unit_agent_distribution.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p103/agent_distribution/b
```

Run C:

```text
uv run --directory D:/Projekty/_wt/intergrax/p103-clean --no-sync python -m pytest tests/unit/applications/test_rw_recovery_durable_cas_projection.py tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p103_c --junitxml=<worktree>/.tmp/p103/p103_unit_applications.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p103/applications/c
```

Run D:

```text
uv run --directory D:/Projekty/_wt/intergrax/p103-clean --no-sync python -m pytest tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py -q -rs -p no:randomly -o cache_dir=.tmp/pt/p103_d --junitxml=<worktree>/.tmp/p103/p103_unit_runtime.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p103/runtime/d
```

## 4. Per file

All 7 files are present at the SHA.

| exception | run | file | collected | passed | failed | skipped | deselected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EX-L-06 | A | `tests/unit/queueing/test_rw_recovery_no_double_execution.py` | 3 | 3 | 0 | 0 | 0 |
| EX-D7-03 | A | `tests/unit/queueing/test_rw_recovery_producer_identity.py` | 2 | 2 | 0 | 0 | 0 |
| EX-D7-03 | A | `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py` | 9 | 9 | 0 | 0 | 0 |
| EX-L-09 | B | `tests/unit/agent_distribution/test_rw_tenant_install_cas.py` | 4 | 4 | 0 | 0 | 0 |
| EX-D1-07 | C | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` | 2 | 2 | 0 | 0 | 0 |
| EX-D2-06 | C | `tests/unit/applications/test_rw_tenant_strict_unscoped_memory.py` | 11 | 11 | 0 | 0 | 0 |
| EX-D8-04 | D | `tests/unit/runtime/nexus/test_rw_tenant_artifact_read_binding.py` | 6 | 6 | 0 | 0 | 0 |

## 5. Nodes

| run | file | node | outcome |
| --- | --- | --- | --- |
| A | `test_rw_recovery_no_double_execution.py` | `test_rw_rec_01_stop_then_start_never_two_consumers` | passed |
| A | `test_rw_recovery_no_double_execution.py` | `test_rw_rec_02_recovery_is_compare_and_set` | passed |
| A | `test_rw_recovery_no_double_execution.py` | `test_rw_rec_01b_in_flight_count_survives_a_failing_settlement` | passed |
| A | `test_rw_recovery_producer_identity.py` | `test_rw_rec_08_every_production_enqueue_site_is_classified` | passed |
| A | `test_rw_recovery_producer_identity.py` | `test_rw_rec_08_adopted_enqueue_sites_pass_identity` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_queued_host_adapter_carries_request_caller` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_queued_host_adapter_fails_closed_without_caller[None]` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_queued_host_adapter_fails_closed_without_caller[]` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_queued_host_adapter_fails_closed_without_caller[  ]` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_vendor_sync_identity_survives_continuation_and_recovery` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_vendor_sync_job_without_origin_principal_fails_closed` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_message_bus_carries_governed_task_principal` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_message_bus_fails_closed_without_caller_of_that_tenant[None]` | passed |
| A | `test_rw_recovery_producer_identity_behaviour.py` | `test_message_bus_fails_closed_without_caller_of_that_tenant[task1]` | passed |
| B | `test_rw_tenant_install_cas.py` | `test_ten_05a_install_over_occupied_slot_refused` | passed |
| B | `test_rw_tenant_install_cas.py` | `test_ten_05b_idempotent_replay_unchanged` | passed |
| B | `test_rw_tenant_install_cas.py` | `test_ten_05c_two_concurrent_installs_one_wins` | passed |
| B | `test_rw_tenant_install_cas.py` | `test_ten_05d_upgrade_with_expected_token_unchanged` | passed |
| C | `test_rw_recovery_durable_cas_projection.py` | `test_rw_rec_05_lifecycle_and_bindings_are_compared` | passed |
| C | `test_rw_recovery_durable_cas_projection.py` | `test_rw_rec_05c_different_slug_is_still_refused` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08a_strict_unscoped_memory_refused` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08b_strict_with_tenant_composes` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08c_lab_host_unchanged` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08d_memory_disabled_no_refusal` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08e_product_default_flags_not_refused` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08f_session_flags_not_counted` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08g_org_only_memory_refused` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08h_product_host_with_flag_refused[enable_user_memory]` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08h_product_host_with_flag_refused[enable_org_memory]` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08h_product_host_with_flag_refused[enable_long_term_memory]` | passed |
| C | `test_rw_tenant_strict_unscoped_memory.py` | `test_ten_08i_bridge_binds_tenant_into_memory_wiring` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06a_read_by_other_run_refused` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06b_read_by_producing_run_allowed` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06c_download_by_other_run_refused` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06d_denied_read_is_audited` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06e_system_actor_paths_unchanged` | passed |
| D | `test_rw_tenant_artifact_read_binding.py` | `test_ten_06f_other_principal_same_run_allowed` | passed |

## 6. What this addendum does not show

- No row rating and no statement that these tests are sufficient for an exception or for FRZ-DEBT-05.
- One local Windows run per file in this checkout; no Linux run, no CI run, no repeated run for stability.
- The checkout is a new linked worktree on the same machine with a reused uv cache; it is not a new machine or a new clone.

## 7. Files

In `AFS_W7_05_9D91C812_evidence/`; committed logs and JUnit have the agent worktree and home paths and the `hostname` attribute removed (shown as `<worktree>` and `<home>`). Digests of committed copies are in `p103_SHA256SUMS.txt`; originals are preserved in `D:/Projekty/intergrax/.tmp/proof/w7-rows/P103/`.

| original file | sha256 of the original |
| --- | --- |
| p103_after.log | `c810fe89ab1b6b03f9bc50430906a544438c987b7bd0c4177ca265e9ca7a94c4` |
| p103_before.log | `271a9ea03da1cfb00241de684920b4a038effa8aade78f5882f20c817963374b` |
| p103_sync.log | `0200151a47d2488053ad60ca7b3906f9abbec92d56b38b1b89d8c4eca0b54794` |
| p103_unit_agent_distribution.log | `39d035eee63ab357c332999fd4c0bd9490e6529f098f71e14ede2a8957e3f99f` |
| p103_unit_agent_distribution.xml | `934571708c612760c8b05cec11abcdebfc58dcd506436fca7a8bda1195e7bcb6` |
| p103_unit_applications.log | `f79b9430f7c6046fb8773338d898cc65aa02170ba1cec391a22c8ef65561311f` |
| p103_unit_applications.xml | `cde58cb4d952b3d1b16feb2d3a2d1e4a58896570d9590fe0005b4eec7ec400c1` |
| p103_unit_queueing.log | `1bc765d6e527b1878cc7ad696bf86bea0893e9f001f0fc5f9b41680fccbaf802` |
| p103_unit_queueing.xml | `92f2a62c61aa5b8d1ce80726b8475a44168f3456e575cba1c5c779635ce7471b` |
| p103_unit_runtime.log | `ae5c47df65a5a1dc6cc7a8098599dd5cba393c98bc87a01684db0c82e51a8341` |
| p103_unit_runtime.xml | `6e05a5986d73539eb7d4c961f7bc1535c31a6b74234c7c0eecaa2cc08bf50f30` |
