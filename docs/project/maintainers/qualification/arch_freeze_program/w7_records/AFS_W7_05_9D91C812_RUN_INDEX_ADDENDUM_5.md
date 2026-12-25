# AFS-W7-05: run index addendum 5, clean-checkout delta run for FRZ-REG-07 at the M3 candidate 9d91c8120c

- Date: 2026-12-24. Item: AFS-W7-05-P104.
- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
- Tree under test: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (the M3 candidate).
- Base record: `AFS_W7_05_9D91C812_RUN_INDEX.md`; base commit of this branch: addendum 3 (`8e934240c3`).

This addendum lists evidence and states facts. It rates no row, sets no row status, classifies no red as acceptable and does not say whether this run is enough for FRZ-REG-07.

## 1. Summary

- 200 files, 50 areas, one pytest run per area with explicit file paths; all 50 runs ran, none stopped by the 3 hour bound (wall clock 3804 s).
- First runs: 7724 test cases, 7567 passed, 25 failed, 0 errors, 132 skipped, 0 deselected. 47 runs exit 0, 3 runs exit 1.
- 25 red nodes. 24 passed when run once more under a named precondition; 1 was not re-run and has no existing class.
- Runs that changed the tree of the checkout: 0.

## 2. Clean-checkout manifest (FRZ-REG-07)

| item | value |
| --- | --- |
| checkout path | `D:/Projekty/_wt/intergrax/p104-clean` |
| how created | `git worktree add --detach D:/Projekty/_wt/intergrax/p104-clean 9d91c8120c83b6de36e1d7f164f78e351ee97002`; a new linked worktree of the local repository, not a new clone |
| `git rev-parse HEAD` | `9d91c8120c83b6de36e1d7f164f78e351ee97002` before the sync and after the last run |
| `git status --porcelain` before (after creation, before the sync) | empty |
| `git status --porcelain` after the sync | empty |
| `git status --porcelain` after the last run and the re-runs | empty |
| `git diff --stat` after | empty |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.12.11 |
| uv | 0.13.4 (7456b60bc 2026-10-20) |
| `uv.lock` sha256, file in the checkout | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| `uv.lock` sha256, `git show 9d91c812:uv.lock` | `9a266804689b3bafe5ce16cab4184bb48dc5f6b7663539097135883d95877541` |
| sync command (exit 0, `p104_sync.log.txt`) | `uv sync --directory D:/Projekty/_wt/intergrax/p104-clean --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` |
| environment | new `.venv` created by that sync, 200 packages installed; the machine uv cache was reused. Set in the shell: `PYTHONDONTWRITEBYTECODE`; no `IGX_*`, `INTERGRAX_*` or `PYTEST_*` variable |

Preconditions: all 200 files exist at the SHA; free RAM before each run was at least 9 GB; free disk at least 118 GB; each base temp parent existed before its run.

## 3. File list

`git diff --name-only --diff-filter=AMR 026479a835588a281517cf302e390e6770b725bc 9d91c8120c83b6de36e1d7f164f78e351ee97002 -- 'tests/**/test_*.py'`: 200 files, `p104_files.txt`, sha256 `339c69454159f1e4c1cbe69e99ca187336a52eeb621812c00ea247ed2df84976`. Identical to the orchestrator copy (compared after removing carriage returns).

## 4. Runs

Sequential, no xdist, no `-m` expression. The repository defaults (`addopts`: `-ra --strict-markers --strict-config --import-mode=importlib`) deselect nothing; `tests/conftest.py` deselects only under `-m gate`. Command of each run (exact text per area in `p104_commands.txt`, runner in `p104_runner.sh.txt`):

```text
uv run --directory D:/Projekty/_wt/intergrax/p104-clean --no-sync python -m pytest <files of the area> -q -rs -p no:randomly -o cache_dir=.tmp/pt/p104_<area> --junitxml=<worktree>/.tmp/p104/p104_<area>.xml --basetemp=D:/Projekty/_wt/intergrax/_scratch/p104/<area>/a
```

One exception: `unit_qualification` (holds `tests/unit/qualification/test_run_campaign_b_w2_alpha.py`) used `--basetemp=D:/Projekty/_wt/intergrax/p104-clean/.tmp/pt/p104_bt_unit_qualification/a`. `test_d2r_test_tree_syntax_gate.py` is not in the delta. Log of each run: `p104_<area>.log.txt`; JUnit: `p104_<area>.xml`. The JUnit digests below are of the original files.

| area | files | start (UTC) | s | exit | collected | passed | failed | errors | skipped | deselected | tree after | JUnit sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `acceptance_agent_os` | 2 | 17:24:25 | 81 | 0 | 9 | 9 | 0 | 0 | 0 | 0 | clean | `ab2ea331ba5b7bdbfbd4bafd5e28df57e718b761b137c545f1e696f20addd15c` |
| `acceptance_dx` | 1 | 17:25:46 | 19 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | clean | `6dd6957916ab6be19b8e2f65d318511b10ffbb1308ecb9cf5654b110ce7afd83` |
| `e2e_rag` | 1 | 17:26:05 | 12 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | clean | `6fe851829094034230637e26a45c0f37252370f128e4ee17b267f5212d22c1ad` |
| `integration_agent_distribution` | 1 | 17:26:17 | 24 | 0 | 4 | 4 | 0 | 0 | 0 | 0 | clean | `d9d0d237bc5dd177a7c5696dcc1bd5a0b7883be6054b3764283a7e8787707420` |
| `integration_applications` | 2 | 17:26:41 | 32 | 0 | 5 | 5 | 0 | 0 | 0 | 0 | clean | `14121655e1bddc1bb5e111d93ecce808138d27353ebc754a90eb4103fa7dae04` |
| `integration_autonomous_work` | 1 | 17:27:13 | 10 | 0 | 7 | 7 | 0 | 0 | 0 | 0 | clean | `26373eccbc2d3da112a6faf7ba4bd4e1883a80b916669b6a262b0d524496226d` |
| `integration_core` | 2 | 17:27:23 | 7 | 0 | 8 | 7 | 0 | 0 | 1 | 0 | clean | `1c8499fd2075557e29950d5b5d5cc01d480f362335a837957bc00c0db6c1c9ab` |
| `integration_distributed` | 1 | 17:27:31 | 9 | 0 | 38 | 0 | 0 | 0 | 38 | 0 | clean | `9a3983362ba3b5495ed300a0667cbd17ebf17f6891f40dbc3b410acca28e94e1` |
| `integration_runtime` | 3 | 17:27:40 | 14 | 0 | 13 | 13 | 0 | 0 | 0 | 0 | clean | `113e35fc9335dfb0b1dc4680d32ea3cf9aee5872b9c89afd20eb7e9c41995034` |
| `integration_scenarios` | 1 | 17:27:54 | 24 | 0 | 15 | 15 | 0 | 0 | 0 | 0 | clean | `a75f203cf2aa108f27a5fd589eb5afc951151998ea2c3b446abeb9668eb17b62` |
| `qualification_compat_x` | 1 | 17:28:18 | 38 | 0 | 25 | 25 | 0 | 0 | 0 | 0 | clean | `796a455f3d797e2c1918397e21bf9297093c7881425c8332f45fb788c701298c` |
| `qualification_ebh_5` | 1 | 17:28:56 | 7 | 0 | 17 | 17 | 0 | 0 | 0 | 0 | clean | `49c99d5c2994bf26236a50a8f46e98051789f5a6d76043902629b0dd15f273f0` |
| `qualification_ebh_7` | 1 | 17:29:03 | 4 | 0 | 6 | 6 | 0 | 0 | 0 | 0 | clean | `086f2067adb620017c5537829355119c5e3e88d5e2779a58d9e18934bc109cc2` |
| `qualification_ent_audit_x` | 2 | 17:29:07 | 6 | 0 | 99 | 8 | 0 | 0 | 91 | 0 | clean | `dc2b0b17f017fd25291e92f1dd86c4f7fa8478490aa479ba582e7c46f1ffdedc` |
| `qualification_harness_01` | 1 | 17:29:13 | 3 | 0 | 29 | 29 | 0 | 0 | 0 | 0 | clean | `21309b3fd131774738de2eecb9d8c1701075efc18c0bb556a380e9ef7b1aabf4` |
| `qualification_pdc_x` | 3 | 17:29:17 | 16 | 0 | 31 | 31 | 0 | 0 | 0 | 0 | clean | `98e68448c12fca32a2e32590842414d2bca5c7262e84405c99c8dbad8d3df912` |
| `qualification_roadmap_replay_x` | 2 | 17:29:34 | 1122 | 0 | 167 | 167 | 0 | 0 | 0 | 0 | clean | `d2d6eeb2f866452912d02f61c3348f535a4028481a1916e838520952ceecd3fb` |
| `qualification_tenant_x` | 1 | 17:48:17 | 26 | 0 | 17 | 17 | 0 | 0 | 0 | 0 | clean | `a365e868a0e0d575e1c1b849c82d30adbced3e7b0c6e6e669b272ab37a4b243b` |
| `qualification_trace_x` | 1 | 17:48:44 | 39 | 0 | 12 | 12 | 0 | 0 | 0 | 0 | clean | `8efb9cec98add0f00bb49af6873a988ade1092f494f087ef0c2f161416f5a7c2` |
| `system_functional_diagnostics_q1` | 1 | 17:49:24 | 9 | 0 | 13 | 13 | 0 | 0 | 0 | 0 | clean | `b2733dbe2bd57efa794e4cef50b9e75538c2bb6a171e0f4670dbc96f352d1612` |
| `system_functional_diagnostics_q2` | 1 | 17:49:34 | 5 | 0 | 4 | 4 | 0 | 0 | 0 | 0 | clean | `c9a0a565febc654a272907ef3a588914aa5b57cf00ccce94288bbf7be82ad3ed` |
| `system_functional_diagnostics_q3` | 2 | 17:49:39 | 9 | 0 | 11 | 11 | 0 | 0 | 0 | 0 | clean | `b5fd64187ad8cc4febd1709d289bcc03c8679a5f5d479cd19b8edd2c1c87d024` |
| `system_functional_diagnostics_q4` | 1 | 17:49:48 | 5 | 0 | 4 | 4 | 0 | 0 | 0 | 0 | clean | `5b6c45b9b771f41870375cc1f8f65234b356e44be0de18b1e65cfa021608cac7` |
| `system_unified_execution` | 1 | 17:49:53 | 5 | 0 | 10 | 10 | 0 | 0 | 0 | 0 | clean | `637898900bc188c9adc43fa8d6f7f0b7f525845cdb369f668098f4f5a0db223b` |
| `unit_agent_distribution` | 1 | 17:49:59 | 12 | 1 | 35 | 12 | 23 | 0 | 0 | 0 | clean | `fae2647d376a5e8d3f9c0641625cac582bf0efcd37a2d7320498c031ee392a4d` |
| `unit_agents` | 2 | 17:50:11 | 9 | 0 | 16 | 16 | 0 | 0 | 0 | 0 | clean | `975e7e88956d2fb68b48169f208632b2586e6786af70967c0bfc79ccfff20dd7` |
| `unit_api` | 1 | 17:50:21 | 10 | 0 | 26 | 26 | 0 | 0 | 0 | 0 | clean | `1e52d503a07edf0bf8f8feda6ccb70096d62ecf12436168a200e88a34a54727e` |
| `unit_applications` | 23 | 17:50:31 | 381 | 0 | 342 | 342 | 0 | 0 | 0 | 0 | clean | `f3340d34f8d4e174c7c41704fbc7337ce2c4c8ca994ba40ff61fb185fe540ea5` |
| `unit_architecture` | 1 | 17:56:53 | 34 | 1 | 41 | 40 | 1 | 0 | 0 | 0 | clean | `6077e10cea943c0e3cb6651cc42d9d98e389060ee0f9c37cf4e9418fe13b621c` |
| `unit_autonomous_work` | 9 | 17:57:27 | 10 | 0 | 118 | 117 | 0 | 0 | 1 | 0 | clean | `4eb1b59bd9265ebbb529b66ef601c5a6d7251b40bea556b277fbbb3a365180b4` |
| `unit_capability_catalog` | 1 | 17:57:38 | 4 | 0 | 11 | 11 | 0 | 0 | 0 | 0 | clean | `42023c65ac29d0cffcec72d1b4706aa3adddd4e6b0b02e63bd2c903981392cf4` |
| `unit_collaborative_work` | 5 | 17:57:43 | 4 | 0 | 49 | 49 | 0 | 0 | 0 | 0 | clean | `1aeb4e53394076039500b34d70fb7476e3ee0540949ab2f52bd1c4f6f9c9fd59` |
| `unit_core` | 4 | 17:57:47 | 5 | 0 | 74 | 74 | 0 | 0 | 0 | 0 | clean | `fc45c62dd3c23153544fef9cac4549cc64fe0b64c165b0757d0cd72e4b6381cb` |
| `unit_cursor` | 1 | 17:57:52 | 16 | 0 | 24 | 24 | 0 | 0 | 0 | 0 | clean | `d771265637dc49baa33795bbc54e62b077563db726494c9e58c75f2498e53c9e` |
| `unit_debug` | 2 | 17:58:08 | 9 | 0 | 10 | 10 | 0 | 0 | 0 | 0 | clean | `4f368640a1ee6d07c2496773eee3fe8fbcb16c6405b6924aecb4fb9b020b6f3b` |
| `unit_governance` | 3 | 17:58:17 | 61 | 0 | 583 | 583 | 0 | 0 | 0 | 0 | clean | `5a1d3ded96ee3830d0f91b2b32ae98339ae410cfbd551160c8968e6faff7978f` |
| `unit_guides` | 1 | 17:59:19 | 3 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | clean | `c9f67991bf621aa6b40989b21fde589572f790604865d2908795183af97b8782` |
| `unit_hosting` | 1 | 17:59:22 | 38 | 0 | 9 | 9 | 0 | 0 | 0 | 0 | clean | `9e984f9b852b09e74fd83a8484b8d1a26d6cf983bd07f2e50bd83b76aa05d187` |
| `unit_integrations` | 18 | 18:00:01 | 65 | 0 | 4312 | 4312 | 0 | 0 | 0 | 0 | clean | `a32c1635a3900a7c4795633aeb68eb366ff25455dc685e6382083ee66b6e821b` |
| `unit_marketplace` | 1 | 18:01:07 | 6 | 0 | 10 | 10 | 0 | 0 | 0 | 0 | clean | `c3f6b835de767ef5d0a493adfdccdc7ffe21f4b157462864a9f00ddda48345a1` |
| `unit_platform_proofs` | 10 | 18:01:13 | 140 | 0 | 103 | 103 | 0 | 0 | 0 | 0 | clean | `685f022064152f9aa2d65c4f6f21dbad965ea048c1567fb3dbde342695d1977b` |
| `unit_qualification` | 1 | 18:03:33 | 6 | 0 | 21 | 21 | 0 | 0 | 0 | 0 | clean | `5f852af75dcd275875988c97ede31ef919946628dcdc8d586e5a5a52ff5fcf89` |
| `unit_queueing` | 5 | 18:03:40 | 19 | 0 | 164 | 164 | 0 | 0 | 0 | 0 | clean | `b11ca5ad0b6b12d5c13e51a93e4f0c0b6e544950e6c2764410e53e6aa1a0c1bc` |
| `unit_rag` | 2 | 18:04:00 | 27 | 0 | 14 | 14 | 0 | 0 | 0 | 0 | clean | `e9c22cfe5478f9113c9c276117f80d378bba77981003b0b6eac17929fc67eef5` |
| `unit_runtime` | 41 | 18:04:28 | 951 | 1 | 923 | 922 | 1 | 0 | 0 | 0 | clean | `9029fbfe1cae58a8ff788673427f43a9cec9871c0031604ca6ff36777a1ab3c5` |
| `unit_scaffold` | 1 | 18:20:20 | 10 | 0 | 3 | 3 | 0 | 0 | 0 | 0 | clean | `7c9fe84b72755075fe700b44191714ab49bcd6d7771cb1b90879230fbbfd06c3` |
| `unit_scripts` | 23 | 18:20:31 | 405 | 0 | 158 | 157 | 0 | 0 | 1 | 0 | clean | `340151076acea4c1131fe2e5d21cb80d72c61a5cae5ca55aa85d6345d9e258f4` |
| `unit_testing_support` | 3 | 18:27:16 | 13 | 0 | 26 | 26 | 0 | 0 | 0 | 0 | clean | `760d9002f18c4db3e73f047b8ded013ec026b3db18435ffc9b578866197bd531` |
| `unit_tools` | 5 | 18:27:30 | 10 | 0 | 60 | 60 | 0 | 0 | 0 | 0 | clean | `88ef364b52ea52887ae0e0b75966480660ce403068c7b58752c9100c548042ee` |
| `unit_websearch` | 1 | 18:27:41 | 8 | 0 | 45 | 45 | 0 | 0 | 0 | 0 | clean | `ffdbf1fd8df549fc92050ebfd525bc21e660198ec2e7701a20deb3ca42c28f5e` |

## 5. Red nodes and re-runs

Each re-run was made once, with only the red nodes, in the same checkout.

| node | run | failure signature | environment of the first run | class | re-run |
| --- | --- | --- | --- | --- | --- |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_test_adapter_stages_graph_authorized_closure` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_lock_reference_embedded_in_staged_artifact` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_oci_adapter_uses_injected_docker_runner` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_oci_build_failure_fail_closed` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_manifest_contains_enabled_agent_digests_without_secrets` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_oci_dockerfile_does_not_use_repository_uv_lock_authority` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_install_manifest_derived_from_materialized_runtime_lock` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_lock_package_absent_from_repo_deps_in_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_package_absent_from_lock_not_in_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_exact_lock_version_preserved_in_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_lock_digest_preserved_when_supported` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_graph_direct_agent_in_physical_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_transitive_lock_package_in_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_repository_uv_lock_change_does_not_alter_install_plan` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_missing_artifact_location_fail_closed` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_artifact_digest_not_caller_supplied_on_oci_path` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_lock_digest_with_matching_artifact_bytes_accepted` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_artifact_provider_used_not_mutable_workspace_directory` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_staged_artifact_layout_is_digest_keyed_and_deterministic` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_third_party_without_package_digest_fail_closed` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_unrelated_workspace_source_does_not_alter_install_manifest` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_builtin_agent_not_installed_from_mutable_source_directory` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/agent_distribution/test_agent_distribution_materialization_adapter.py::test_post_release_installed_agent_uses_exact_artifact_digest` | `unit_agent_distribution` | `FileNotFoundError` on a staged wheel path of 269 characters (over the Windows 260 limit) | short base temp `_scratch/p104/unit_agent_distribution/a` | register row `KR-25` (names this file; `PROVEN-ENV`, Windows MAX_PATH) | passed (base temp `_scratch/p104/ad`) |
| `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py::test_negative_control_static_upward_import_detected` | `unit_architecture` | `ValueError: ... is not in the subpath of '...p104-clean'` | short base temp outside the checkout | cause key `CK-BASETEMP` (same signature); no register row | passed (base temp `.tmp/pt/p104_bt_arch/a` inside the checkout) |
| `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py::test_npsc5f_final_head_matches_origin_development` | `unit_runtime` | `AssertionError: checkpoint: HEAD 9d91c8120c... != origin/development 1b75241d53...` | detached checkout at the candidate; `origin/development` = `1b75241d53` at run time | **no existing class** (no cause key in the run index, no row in `known_red_register.v1.json` at the candidate) | not re-run (no precondition this item can set) |

- Re-run of the 23 adapter nodes: the command of section 4 with the 23 node ids of `p104_rerun_ad_nodes.txt`, `-o cache_dir=.tmp/pt/p104_r_ad`, `--basetemp=D:/Projekty/_wt/intergrax/_scratch/p104/ad`: exit 0, 23 passed (`p104_rerun_agent_distribution.xml`). A first attempt ran no test (exit 4, `not found`: the node list file had CRLF line ends and the ids were passed with a carriage return); its log is `p104_rerun_agent_distribution_attempt1.log.txt`.
- Re-run of the architecture node: `-o cache_dir=.tmp/pt/p104_r_arch`, `--basetemp=D:/Projekty/_wt/intergrax/p104-clean/.tmp/pt/p104_bt_arch/a`: exit 0, 1 passed (`p104_rerun_architecture.xml`).
- Fact next to the unclassified node: `operator_decisions/OD-AF-14B-W7-02-KNOWN-RED-2026-12-18.md` names it and classifies it ENV (PROVEN-ENV), and `AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md` states that this applies to FULL at a non-tip pinned SHA; `DF-054` states that the register cannot carry a row for it. This item does not apply that decision to this run.

## 6. Skips

| count | run | reason |
| --- | --- | --- |
| 1 | `integration_core` | PostgreSQL backend unavailable: ProviderQualificationMaterializationError: provider materialization failed |
| 38 | `integration_distributed` | no Redis server on localhost:6379: Timeout connecting to server |
| 91 | `qualification_ent_audit_x` | full manifest gate matrix requires ENT_AUDIT_X_GATE_MATRIX=1 |
| 1 | `unit_autonomous_work` | PostgreSQL backend unavailable: IntegrationConfigurationError: PostgreSQL Autonomous Work store could not be opened |
| 1 | `unit_scripts` | symlink tests require privileges on Windows |

Node names are in the JUnit files.

## 7. Tree status

`git status --porcelain -uall` of the checkout was recorded after every area run and after each re-run: empty every time (`p104_tree_status.txt`). No restore was needed.

## 8. Limits

- One local Windows run per file; no Linux run, no CI run, no repeated run for stability.
- The checkout is a new linked worktree on the same machine with a reused uv cache; not a new machine or clone.
- No PostgreSQL or Redis server was reachable; the nodes skipped for that reason did not execute. Optional gate-matrix nodes of `ent_audit_x` did not execute.
- Only the changed test files of the delta ran; no other test file.

## 9. Files

In `AFS_W7_05_9D91C812_evidence/`, prefix `p104_`. Committed logs, XML and text files have the agent worktree and home paths and the `hostname` attribute removed and use LF line ends. `p104_originals_sha256.txt` holds the digests of the originals (preserved in `D:/Projekty/intergrax/.tmp/proof/w7-rows/P104/`); `p104_SHA256SUMS.txt` holds the digests of the committed copies. The shared `SHA256SUMS.txt` is not changed.
