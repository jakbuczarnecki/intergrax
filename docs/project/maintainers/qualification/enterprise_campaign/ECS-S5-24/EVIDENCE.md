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

## Amendment 01 runs (run 2)

Amendment: `AMENDMENT_01_PREREGISTRATION.md`, hash `AMENDMENT_01.sha256` (`9b19061d07247d10a84e467f248bcb294a4eca3fb272761e9d7d62c58ba3da8b`), committed and pushed in `0d71b721202610f9779565282f7564ea844bc8a0` before any run 2 command.

| Item | Value |
|---|---|
| Run revision (run 2) | `0d71b721202610f9779565282f7564ea844bc8a0`, clean worktree, branch `ecs-s5-24-wb10` |
| origin/development at run time | `aa63f458573ff60e36dd1d215a150236331ae95c` (merged into the branch); product and test trees differ from it only by this item's two test-file changes (16 insertions: the P6 classifier row and its negative test) |
| Free RAM | about 14 GB; one pytest process at a time |

| # | Command (full text in the amendment) | Exit | Result | Output files in `evidence/run2/` |
|---|---|---|---|---|
| 4 | `PT24-D`: 7 `dup_x` files by explicit path, one invocation (83 s) | 0 | 44 passed, 0 failed, 0 skipped | `cmd4_dup_x.log` `ea87f4b5db503d7fef6ace44b25e4a9ae6aeb4715d671ffb88e957a4af322758`; `junit_dup_x.xml` `a4fb9b08f7dd9c01abc9d366df0c1c16dd48fb4253e7443f5358446c4010d5a2` |
| 5 | `PT24-P`: `TRACE_X_P6_PASS1=1`, the 5 modules that hold P6-A..H plus the bundle file (16 s) | 0 | 97 passed, 0 failed, 0 skipped; the session wrote `pass1_observed_nodeids.json` (13091 bytes) | `cmd5_pass1.log` `ebb3739af297bec526937b45b8a2a12e2f462be4f654aff5f639fc93a4e70175`; `junit_pass1.xml` `412d4e654307b7ba807798f7314d1b89bb43e70e52e236a178fc4e8488bebd6f`; `pass1_observed_nodeids.json` `5a6b8070329220cc047bc3cd653cb1616a806fb1cd6c62425b1c70650228da04` |
| 6 | `PT24-P2`: the bundle file alone, variable unset | 0 | 3 passed, 0 skipped (`test_txp6_adv03` runs against the manifest instead of skipping) | `cmd6_bundle.log` `33353afa4188591ab08beef9f473394415037de5e19b7eca1b678bae0e174fb2`; `junit_bundle.xml` `fec957ed4641c0fc687fdf13ebf419c405bd5a862053974cbee037d2bd20a325` |

The Pass 1 manifest is a gitignored local artifact of the session (`.tmp/session/trace-x-p6/`); a copy is kept in `evidence/run2/` so its digest is checkable.

`TRACE_X_P6_PASS1` is a flag with the single value `1` (`_trace_x_p6_pass1_session.py`); it needs a session that runs the P6-A..H tests together with the bundle file. The repository's own skip message documents that procedure; no value was invented.

Not run: EBH-7 (blocker, see DIS: the package names no test file; the profile is the whole `tests/qualification/ebh_7/` directory, 42 files, through the CI workflow `ebh7_p3_l3`, a broad run) and ROADMAP-REPLAY-X (not run here; ECS-S5-36 covers A5-007 only, its 82 passed at `7b85af7ae` is cited in DIS with its limits and is not current at this revision; no result claimed).

## Amendment 02 runs (run 3, merged classifier)

Amendment: `AMENDMENT_02_PREREGISTRATION.md`, hash `AMENDMENT_02.sha256`, committed and pushed in `4ea7721803ba47c927522569c79e38ebfbc223de` before any run 3 command. Reason: #1659 (`609ff979b`) delivered the classifier entry and the committed inventory snapshot in `_trace_x_p6_restart_resume_classification.py`; this branch merged `origin/development` (merge `edab59073`), took development's version of that file and dropped its own entry.

| Item | Value |
|---|---|
| Run revision (run 3) | `4ea7721803ba47c927522569c79e38ebfbc223de`, clean worktree |
| Product and test trees vs origin/development | product trees equal; tests differ only by the kept negative test (11 insertions in `test_trace_x_p6_restart_resume_directory_prefix.py`). Kept because it still asserts the exact-path class `A_CANONICAL_RESUME` of the guard and that a sibling stays `G_UNCLEAR`; #1659's test is generic |

| # | Command (full text in amendment 02) | Exit | Result | Output files in `evidence/run3/` |
|---|---|---|---|---|
| 7 | `PT24-C`: P6 closed-world, directory-prefix and NT-07 files (96 s) | 0 | 22 passed, 0 failed, 0 skipped (q02, q08, q11 pass) | `cmd7_p6_gates.log` `c190693d9c5f12cb41b47118b819e9999ee6339cd0b0bc45f68faac05ebf1180`; `junit_p6.xml` `761c5dee2ca1df98792ae3fe40869c2baf4e7555162179191ac9f708b4437f76` |
| 8 | `PT24-P`: `TRACE_X_P6_PASS1=1`, same 6 files as cmd 5 (16 s) | 0 | 97 passed, 0 skipped; manifest written | `cmd8_pass1.log` `90db10657d39ebed53c9fabf7a9c9379bea3fda8cea9f4c68dd5ba21b8f93e52`; `junit_pass1.xml` `82d4d025bee15b789ed9bf2897f62687cf1bd201b24fcfd5f52dd8492d320a86`; `pass1_observed_nodeids.json` `5a6b8070329220cc047bc3cd653cb1616a806fb1cd6c62425b1c70650228da04` (same as run 2) |
| 9 | `PT24-P2`: bundle file alone, variable unset | 0 | 3 passed, 0 skipped | `cmd9_bundle.log` `d244aebbde68637647696a855a19662fb29e6915c9b68259243401e749b92dd8`; `junit_bundle.xml` `edabf918048fc403105909ad74ff1beb6f78944a2cc5362b3f5983f9c0d9aa17` |

DUP-X not repeated. Check: `git diff --name-only 0d71b7212 HEAD -- intergrax agents applications tests` lists only `tests/qualification/dist_scale_x/{_p2_support,p3_task_load,test_dist_scale_x_review_defects}.py`, `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`, `tests/qualification/trace_x/test_trace_x_p6_nt07_new_file_not_self_inventoried.py`, `tests/unit/campaign_b/{_pt_t01_matrix,test_pt_t01_matrix_registry}.py`: no product file changed and no file under `tests/qualification/dup_x`. The only cross-import of `dup_x` into these areas is `_closed_world_inventory.py` -> `trace_x/_trace_x_p4_production_composition_registry`, which the merge did not touch. Docs changed by the merge are `AFS_W2_09_TENANT_CAMPAIGN_B_RECORD.md` and ECS-S5-34 records, not DUP-X documents. Limit: a DUP-X test that scans all of `docs/` was not searched for beyond the named documents; the 44-passed result is bound to `0d71b7212`.
