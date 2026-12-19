# ECS-S5-23 (WB09): EVD manifest

Stage: EVD (producer). Machine manifest: `evidence/manifest.json`. Preregistration: `PREREGISTRATION.md`, hash file `PREREGISTRATION.sha256` (committed and pushed in `1759368be` before the run).

## Run identity

| Item | Value |
|---|---|
| Run revision (HEAD of the run) | `1759368be150cd02867eb84b93bdef625a204b19` (branch `worktree-agent-afab6f7bf27daa67a`) |
| origin/development at run time | `6867e97183bcb43a2c03e7de399e1389fc86aa10` |
| Tree vs origin/development | product tree diff empty (manifest key `diff`) |
| Preregistration check before run | `sha256sum -c`: 3 of 3 files OK |

## Commands, exit codes, digests

| # | Command (full text in `PREREGISTRATION.md`) | Exit | Output file | Output sha256 |
|---|---|---|---|---|
| 1 | `PT23` pytest, 4 files, one invocation, no xdist | 1 (76 passed, 1 failed, 22.61 s) | `evidence/cmd1.log` | `86afab6aa2e4cc736641886a0c722626c497012ed90e636a2db72c1dc7edd7fd` |
| 2 | `ST23` static probe | 0 | `evidence/cmd2.log` | `850b4cb5c792c2ac15c2d63e4437c1fc0c5492fd801976ba77941deebadcecbc` |

Artifacts: `evidence/junit.xml` sha256 `6951f78aaad287487ba508fcf87d8130cfdf9cd612b911e890bf7d5b178d7fe1`; `evidence/static_results.json` sha256 `850b4cb5c792c2ac15c2d63e4437c1fc0c5492fd801976ba77941deebadcecbc`.

## Per-file pytest results (junit)

| File | Passed | Failed | Skipped |
|---|---|---|---|
| tests/unit/skills/test_skill_x_batch_c_versioning_provenance_recovery.py | 44 | 0 | 0 |
| tests/unit/skills/test_skill_host_lifecycle_batch_a.py | 9 | 0 | 0 |
| tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py | 23 | 0 | 0 |
| tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py | 0 | 1 | 0 |

The one failure is `test_mcp_server_x_p5_consolidated_batch_passes`: `AssertionError: P5 target failed: tests/unit/applications/test_mcp_trust_a_principal_binding.py (exit=2)` (cmd1.log line 4). That test runs a consolidated sub-batch; the sub-target ended with pytest exit code 2 (interrupted or collection error). The cause is not analysed here (no unregistered probe was run).

## Static results

- `a2_027`: `disable_skill`, `remove_skill`, `upgrade_skill` are defined in `intergrax/skills/host_lifecycle.py`; 2 documentation lines still call them unsupported or untested: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:537` and `:2204`. Verdict label `SCOPE_NOTE_STALE`.
- `a4_040`: direct `uvicorn.run` modules: `applications/attestation_demo/host/main.py`, `applications/intergrax_assistant_application/host/main.py`, `applications/lab_application/host/main.py`, `applications/poc_template_application/host/main.py`; `run_hosted_application` callers: `applications/governed_contractor_application/hosting/__init__.py`, `applications/local_workspace_application/hosting/foreground.py`. Verdict label `CONFIRMED_DIRECT_UVICORN`. The record search lists 10 qualification documents naming A4-040 together with the Operator/D-3 wording (`evidence/static_results.json`, key `a4_040_result_record_files`); they are plan and register documents, not a result record (see DIS).
