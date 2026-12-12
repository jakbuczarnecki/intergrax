# ECS-S5-21 (WB07): EVD manifest

Stage: EVD (producer). Machine manifest: `evidence/manifest.json`. Preregistration: `PREREGISTRATION.md` (amendment 1), hash file `PREREGISTRATION.sha256`.

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `dda5f69752ca5635196ef65af27f6ad9818473b9` (branch `worktree-agent-afab6f7bf27daa67a`; the amended preregistration hash is part of this commit and was pushed before the run) |
| Branch base | `f66ec6449` (origin/development at branch creation) |
| origin/development at run time | `e693f17fe19d11742966769e6bf3fdb77e10414d` |
| Deviation from the revision rule | The tree of the run revision was NOT identical to origin/development: 18 files differ (list in `evidence/manifest.json`, key `diff`). None of them is among the six pytest files of `PT21`, and none is a module named in the static probe results. The audit stage must bind to `dda5f69`, or repeat the run at the current origin/development (stage DRV). |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK (manifest key `prereg_check`) |
| Attempt 1 | `evidence_attempt1/`: pytest exit 4 (no test ran, `Unknown config option: cache_dir`, caused by `-p no:cacheprovider`); handled by DES amendment 1 before the valid run |

## Commands, exit codes, digests

| # | Command (full text in `PREREGISTRATION.md`) | Exit | Output file | Output sha256 |
|---|---|---|---|---|
| 1 | `PT21` pytest, 6 files, one invocation, no xdist | 0 (58 passed, 1 skipped, 116.66 s) | `evidence/cmd1.log` | `0756af3b9adc414b546d7a52539ac9452ade74380aeba6f0fea376b6dc6d23cf` |
| 2 | `ST21` static probe | 0 | `evidence/cmd2.log` | `a72a0ffa9086a2261ab75dbe51f3c9aa6a196718de4acd77cd3d0f73aab0907c` |

Artifacts: `evidence/junit.xml` sha256 `c991c6d237d4eaa9f8c94b265291d0e14aff1241e7f4b154d222aecf43e7bc7d`; `evidence/static_results.json` sha256 `a72a0ffa9086a2261ab75dbe51f3c9aa6a196718de4acd77cd3d0f73aab0907c`. The static results of attempt 1 and of the valid run are identical (determinism check).

## Per-file pytest results (junit)

| File | Passed | Failed | Skipped |
|---|---|---|---|
| tests/unit/runtime/execution/test_decision_durable_recovery.py | 7 | 0 | 0 |
| tests/unit/runtime/resilience/test_decision_durable_recovery_w3_c4.py | 4 | 0 | 0 |
| tests/unit/runtime/resilience/test_decision_durable_recovery_admission.py | 3 | 0 | 0 |
| tests/qualification/trace_x/test_trace_x_p6_adversarial_bundle.py | 2 | 0 | 1 |
| tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py | 1 | 0 | 0 |
| tests/qualification/harness_01/test_harness_01_gates.py | 41 | 0 | 0 |

The single skip: `test_trace_x_p6_adversarial_bundle.py:69`, "adversarial bundle session manifest missing; rerun qualification batch with TRACE_X_P6_PASS1=1 including all P6-A..H tests". It is a skip, not a failure, so the preregistered oracle does not mark it as a regression; it limits the strength of the EQOA-A2-049 pytest evidence and is stated in the disposition.
