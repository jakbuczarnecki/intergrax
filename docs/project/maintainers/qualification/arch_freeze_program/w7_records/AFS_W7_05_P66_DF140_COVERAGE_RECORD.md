# AFS-W7-05-P66: remaining coverage of DF-140 at the M3 candidate

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Facts only. This record gives no verdict and changes no finding status.

## Scope and SHA

- Candidate: `9d91c8120c83b6de36e1d7f164f78e351ee97002`.
- This record is committed on `development` at `a804d6593af265adb1da876f7bfa9343d6b3f91d`; the diff from the candidate to that head names only paths under `docs/`.
- Sources of the list: row DF-140 of `ARCH_FREEZE_DEFERRED_FINDINGS.md`; `AFS_G2_01_CANDIDATE_GATES_RECORD.md`, "Pin identification under AFS-W7-05-P45" and the run record at S2; `AFS_W7_05_P45_NATURAL_ALIGNMENT_FREEZE_RECORD.md`.

The list:

1. `tests/unit/testing_support/decision_e2e/model_matrix/test_model_matrix_qualification.py::test_source_freeze_passes_on_repository`
2. `tests/qualification/roadmap_replay_x`
3. `tests/qualification/evol_x`
4. `tests/qualification/dist_scale_x`
5. "Eleven governance files of the merge guard, review record and publication group"

The eleven files are not named in any of the sources (the gates record says they "were not identified one by one"). They are not guessed here. Instead the whole of `tests/unit/governance` (115 `test_*.py` files at the candidate) is covered below, which contains any eleven of its files.

## Where CI selects each node (read from `.github/workflows` and the conftest files)

| Node | Selected by | Not selected by |
| --- | --- | --- |
| 1 model matrix source freeze | no workflow | `ci full` shard `governance-quality` targets `tests/unit/testing_support` with `-m "gate and not no_ci"`; the node has no `gate` marker. `ci-smoke` marker scope (`tests/unit/conftest.py`) does not include the file |
| 2 `roadmap_replay_x` | `unit-tests.yml`, dispatch `pt_b01`, job `pt-b01-qualification`: one node only (`test_replay_x_closure_counters_computed`) | no workflow runs the directory |
| 3 `evol_x` | `unit-tests.yml`, dispatch `evol_x_p3_l3` (input `evol_test_execution_sha`), job `evol-x-p3-l3-qualification` | `ci full` |
| 4 `dist_scale_x` | no workflow | all |
| 5 `tests/unit/governance` | `unit-tests.yml` job `governance-fast` (push to `main`/`development`, pull request into `main`, pull request into `development` that changes governance or hook paths): whole directory, no marker filter; `ci full` shard `governance-quality`: `gate` subset | |

The enterprise audit workflows run only `tests/qualification/ent_audit_x`.

## Evidence from CI runs at the candidate

| Run | Job (id) | Command or artifact | Result |
| --- | --- | --- | --- |
| `51549282721` (push) | `governance-fast` (159317050470) | `pytest tests/unit/governance/ -n auto`; artifact `governance-fast-9d91c812…-51549282721-1`, `junit.xml` | run success; 115 files, 5000 cases: 4998 passed, 2 skipped, 0 failed |
| `51549282721` (push) | `evol-x-b4-preflight` (159317050053) | `test_evol_x_closure_preflight_b4.py`, `test_evol_x_b4_ruff_evidence_exemption.py` (both under `tests/unit/qualification`, not in the list) | 514 passed, 2 skipped (reasons not printed with `-q`) |
| `51549532238` (`pt_b01`) | `pt-b01-qualification` (159317886872) | artifact `pt-b01-qualification-9d91c812…`, `roadmap_replay_x.xml`; `qualification_sha.txt` = candidate | 1 passed (`test_replay_x_closure_counters_computed`) |
| `51553389970` attempt 2 (`ci full`) | `gate-tests-shard (governance-quality)` (159339572471) | job log | 1977 passed; does not include node 1 |

The two skips of `governance-fast` (Linux runner): `test_sdd_cursor_stop.py::test_host_workspace_root_discovery[leading_slash_posix]` ("Cursor /d:/ workspace roots are Windows-specific") and `test_sdd_cursor_stop.py::test_windows_cmd_launcher_invokes_hook` ("Windows launcher qualification"). Both were run locally (below).

Runs `pt_b02` 51553403412, `pt_v03` 51553964131, enterprise audit 51549501975 and 51549507150 and EBH-7 replay 51553970662 run other test sets and were not used.

sha256 of the downloaded CI files (copies kept outside git, under `.tmp/session/af-orch/df140_coverage/ci/` of the main checkout):

- `governance-fast` `junit.xml`: `9807e2ca7f92ed03a8f57b5f40a9d6f293fec4fb2d3553cdbe4ae28fce2c8939`
- `governance-fast` job log: `6698ed484c6068bb9802f76633093ec54199c03079f3739a58601f95657e3af1`
- `evol-x-b4-preflight` job log: `f2aa99478489d869634db73fd5651083f0f2aaeb455cb6e9ee10e92489120be8`
- `governance-quality` job log: `78b2a4b4ffefe33ea52e02da75c2e98dadd774e8fd4c818ad820d84006f9f96f`
- `pt_b01` `roadmap_replay_x.xml`: `45ca100cf5bc63131f1441172a6243dce166e6b31fd5f1584cae101c6937ca7a` (also in the evidence folder)

## Local runs at the candidate

Environment: Windows 11 (10.0.26300), Python 3.12.11, pytest 8.4.2, uv 0.13.4, `uv sync --extra dev-ci --frozen`, about 13 GB free RAM at start, no other pytest process at start, no PostgreSQL and no RabbitMQ reachable, no xdist. Worktree on branch `afs-w7-05-p66-run-at-candidate`: `git rev-parse HEAD` = candidate; `git status --porcelain` empty before the runs and after them.

Deviation from the brief: `-p no:cacheprovider` was not used in the test runs. With `--strict-config` it makes the `cache_dir` option unknown (`ERROR: Unknown config option: cache_dir`; the `--collect-only` calls with the flag ended with exit 4). The other flags were `-rs -v --basetemp=.tmp/pt/<short> --junitxml=<file>`. The three directory runs went through `scripts/hooks/igx_bounded.py run --limit 2400`; none reached the limit.

| Node | Exit | Result | Log (evidence folder) |
| --- | --- | --- | --- |
| 1 model matrix source freeze node | 0 | 1 passed | `model_matrix.log` |
| 2 `roadmap_replay_x` (217 collected) | 0 | 217 passed, 1378 s | `roadmap_replay_x.log` |
| 3 `evol_x` (292 collected) | 0 | 292 passed, 869 s | `evol_x.log` |
| 4 `dist_scale_x` (194 collected) | 1 | 184 passed, 8 skipped, 2 failed, 106 s | `dist_scale_x.log` |
| 4 one re-run of the two red nodes | 1 | 2 failed (stable) | `dist_scale_x_rerun.log` |
| 5 `test_host_workspace_root_discovery` (4 parameters) and `test_windows_cmd_launcher_invokes_hook` | 0 | 5 passed | `gov_windows.log` |

sha256 of logs and JUnit files: `AFS_W7_05_P66_DF140_evidence/SHA256SUMS.txt`.

### Red results (cause keys)

Both at the candidate SHA, in the environment above; nothing was changed.

| Cause key | Node | Signature |
| --- | --- | --- |
| `ENV-NO-POSTGRESQL` | `test_dist_scale_x_p4_qualification_batch.py::test_dist_scale_x_p4_consolidated_batch_passes` | inner run of `p4_physical_faults.py`, `p4_physical_crash.py`, `p4_physical_restart.py`, `wl_05_persistence_heavy.py`: 10 failed; the printed signature is `QUALIFICATION BLOCKED: PostgreSQL handshake failed for DIST-SCALE-X P4` |
| `ENV-NO-POSTGRESQL-RABBITMQ` | `test_dist_scale_x_p6_qualification_batch.py::test_dist_scale_x_p6_consolidated_batch_passes` | `wl_07_soak_mixed_load.py::test_p6_wl07_mixed_soak_stability`: `QUALIFICATION BLOCKED: WL-7 requires PostgreSQL (MB-1/MB-4 queue and WL-5); RabbitMQ broker (WL-6); no reduced workload is run` |

### Skips of `dist_scale_x`

- 6 nodes of `test_dist_scale_x_p2_l3_l4_qualification.py`: "PostgreSQL not reachable for DIST-SCALE-X P2 qual".
- `test_dist_scale_x_p5_consolidated_batch_passes`: "NOT RUN, not a pass" (`p5_network_unavailable.py` passed 0, skipped 2; `p5_j_evidence_contract.py` passed 1, skipped 5; `p5_resource_exhaustion.py` passed 0, skipped 1).
- `test_dist_scale_x_review_defects.py::test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run`: "NOT RUN, not a pass: no cited commit is in the local Git history or every entry is stale".

## Not shown at the candidate

- `dist_scale_x`: the 2 red and 8 skipped nodes above, including what their consolidated batches would execute against PostgreSQL and RabbitMQ. No CI workflow selects this directory.
- `evol_x`: covered by the local Windows run only. The CI profile for this directory (`Regression gate`, `unit-tests.yml`, `profile=evol_x_p3_l3`, `evol_test_execution_sha` = candidate) has no run at the candidate; none was dispatched.
- Nodes 1 and `roadmap_replay_x` (apart from the one `pt_b01` node): local Windows run only; no CI profile selects them.
- The identity of the eleven governance files is still not established (covered by the superset).
- The DF-140 sources also mention a stopped group with LKW Windows files (7 files, with `evol_x` and `dist_scale_x`) whose failure marks were not classified. The LKW Windows files are not in the list of this item and were not run.

## Commands

| Command | Exit |
| --- | --- |
| `git fetch origin development` | 0 |
| `git switch -C afs-w7-05-p66-run-at-candidate 9d91c8120c83b6de36e1d7f164f78e351ee97002` | 0 |
| `uv sync --extra dev-ci --frozen` | 0 |
| `uv run pytest <directory> --collect-only -q -p no:cacheprovider` (per directory) | 4 (node list printed) |
| the test runs of the table above | as in the table |
| `gh run view`, `gh run download` for the runs above | 0 |
