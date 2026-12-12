# ECS-S5-24 (WB10): EVD manifest

Stage: EVD (producer). Preregistration: `PREREGISTRATION.md`, hash file `PREREGISTRATION.sha256` (committed and pushed in `f9650138d213c881924ae8986d6aaab08fe39ccd` before any probe ran).

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `d979f9c4cf947e741d1eba34aa64b52c894df98b` (branch `ecs-s5-24-wb10` = prereg commit `f9650138d` + merge of `origin/development`) |
| origin/development at run time | `b7cc95a8bcbeb771c44f4ff81f816fdcd067d7e0` |
| Tree vs origin/development | `git diff origin/development --stat -- intergrax agents applications tests` empty; only `docs/` differs |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK |
| Free RAM before run | about 14 GB; one pytest process |

## Commands, exit codes, digests (output in `evidence/`)

| # | Command | Exit | Output | sha256 |
|---|---|---|---|---|
| 1 | `PT24` (5 files, one invocation, via `igx_bounded.py`, 164 s) | 1: 3 failed, 64 passed, 1 skipped | `evidence/cmd1.log` | `5972034111f2883632325a94b689e110d6c1a7cf1de042ee62b3954bafaf04b7` |
| 2 | `ST24` static probe | 0 | `evidence/cmd2.log` | `057fe6d4056b745a487c89fffda2fab4b96e7d6a3a722075ab49972ca048c47f` |
| 3 | DRV after COR: P6 closed-world, P6 directory-prefix and P6 adversarial-bundle files (one invocation, 52 s) | 0: 22 passed, 1 skipped | `evidence/cmd3.log` | `e09a4f050d78fa30f72a8c9ffeec8f277868a686232cbf5b3f699919c85af59b` |

Artifacts: `evidence/junit.xml` `54909e27811fbf6cc767ab05a7f2b1a1b02ba583aee1a6ca58dc9884e13cc791`; `evidence/junit_drv.xml` `33f844d2ab8eb034e081a2a74ceb115fbed2ca5b56c375c07f207bb1abbe7ecb`; `evidence/static_results.json` `057fe6d4056b745a487c89fffda2fab4b96e7d6a3a722075ab49972ca048c47f`. Command 3 ran on the run revision plus the COR change (tests only), see `COR_DRV_CLS_RECORD.md`.

## Per-file results of command 1 (junit)

| File | Passed | Failed | Skipped |
|---|---|---|---|
| trace_x/test_trace_x_p6_closed_world_gates.py | 14 | 3 (`test_txp6_q02_restart_resume_closed_world_parity`, `test_txp6_q08_no_unclear_restart_resume_paths`, `test_txp6_q11_negative_sensitivity_unregistered_restart_path`) | 0 |
| trace_x/test_trace_x_p6_adversarial_bundle.py | 2 | 0 | 1 (`TRACE_X_P6_PASS1` session manifest missing; not run, not a pass) |
| trace_x/test_trace_x_p5_r2_closed_world_gates.py | 15 | 0 | 0 |
| trace_x/test_trace_x_p4_r5_closed_world.py | 14 | 0 | 0 |
| state_x/test_state_x_final_r1_closed_world.py | 19 | 0 | 0 |

The three red nodes fail on one path: `applications/local_workspace_application/host/source_scope_authority.py` is discovered as a restart/resume path and classified `G_UNCLEAR` (`G-class: [(... 'module')]`). Named nodes q10, q03, q04, q13 (P6 and P5) and `test_txp4r5_q04` and `test_sxf_r1_q50` passed.

## Static results (`ST24`)

- `a2_019`: 12 files changed under `long_running`, `retry` and `execution_terminal` since `258bbf6ab`; the 5 gate files exist.
- `a5_012`: 1171 product files changed since `258bbf6ab` (150 added).
- `a2_030`: the named artefact `exports/ROADMAP_REPLAY_X_B6_R2_FINAL_AUDIT.zip` is absent; the audit records do not state "did not re-run" in the searched wording (the finding text cites DUP-X L25 and EBH-7 L16); `dup_x` has 44 test functions. Tracked logs found: `eqo_closure/runs/pre_g2_targeted_recovery_c94745b1/logs/roadmap_replay_x.log` (3 failed), `iiac_evidence/PDC-X/P7-00/addendum_4/logs/ebh7_dir_run.log` (14 failed, 365 passed) and `ebh7_dir_run_at_0fc8badd8.log` (16 failed, 341 passed). They are red runs at other revisions, not the acceptance logs the finding names. The probe label is `ARTEFACTS_RECOVERABLE` (mechanical: a tracked log exists); the preregistered oracle requires a match of revision and subject, which fails, see DIS.
