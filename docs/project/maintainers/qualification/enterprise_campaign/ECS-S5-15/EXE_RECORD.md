# ECS-S5-15 (WB01) stage EXE and EVD record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15 WB01)

- Run revision (`REV`): `2409bd441f293d7c7a40f5885a7aee43c1597e66` (`origin/development`, fetched at EXE start).
- Preregistration: `PREREGISTRATION.md`, SHA256 `59700129f4708b4249b92f9f19c722d3d2a7e985bf15215b9e195acb8d2f3608`, committed and pushed in commit `aaf35c16823e9510b261124af551d088c32cde60` before any probe ran. The branch then merged `REV` (documentation-only difference to the DES base `98892d9f8`); the working tree for pytest is `REV` plus documentation files only.
- Environment: Windows, Python 3.12.11, `uv run pytest`, one pytest process at a time, no `-n`. Git probes address `REV` directly.
- Runner: a local script executed each preregistered command string once through Git Bash with `REV` substituted; command strings, exit codes, durations and output SHA256 are in `EVD_MANIFEST.json`. Outputs under `evidence/` (P05B, 709 KB, is not committed; reproduce with its command at `REV` and compare the digest).
- Aborted first invocation: the runner first called `bash` that resolved to WSL, which could not open the worktree (`fatal: not a git repository`, exit 128 for every git probe). No probe produced a result; the runner was corrected to Git Bash and every probe was run once afterwards. The aborted outputs stay in `.tmp/proof/ecs-s5-15/aborted_wsl_bash/` (untracked).

| Probe | Exit | Result |
|---|---|---|
| P00 `test_iiac_activation_gate.py` | 0 | 37 passed, 1 skipped (symlink creation unavailable) in 454.55s; command SHA256 equals the preregistered `b95cf0cc75c3...` |
| P01 git grep `324ad07d6` | 0 | 8 hits in 5 files: roadmap (2), freeze checklist (1), replay stage matrix (2), debt register `EDER-F-0029` (1), `tests/qualification/roadmap_replay_x/_historical_rows.py` (2); none is an audit artefact |
| P02 git grep `production_mode ... False` | 0 | 46 hits in 33 non-notebook files (listed in `evidence/P02.out`) |
| P03A `test_fc1_host_task_routing_posture.py` | 0 | 4 passed in 115.57s |
| P03B git grep in `nexus_host_execution.py` | 1 | no match (file no longer contains `AgentRouter(` or `production_mode`) |
| P04A GR-10 diff vs `27af801` | 0 | removed-assertion count 5 (`P04A_count`); diff in `evidence/P04A.out` |
| P04B `test_gr10_gates.py` | 0 | 24 passed in 0.87s |
| P04C GR-12 diff vs `27af801` | 0 / 1 | 1 file changed (36 insertions, 11 deletions): `test_gr12_a2_mandatory_cla04_composition.py`; removed-assertion count 0 (grep exit 1 = no match) |
| P05A grep decisions doc | 0 | 27 lines (DS-3 at L296, SSOT-D2 L379-395, SSOT-D3 L401-417, F-03 L148/188, F-04 L149/189) |
| P05B grep `re-audit` | 0 | 862 lines; relevant ones in DIS record |

Unregistered supplementary observation (read-only, labelled as such, not part of the preregistered oracle): `git grep -n -E "agent_router=|_agent_router|AgentRouter\(" REV -- intergrax agents ':!*.ipynb'` shows `nexus_host_execution.py:60` passing `_agent_router=nexus_loop.agent_router`, and `nexus_loop.py:423` building `AgentRouter(registry, production_mode=production_mode, ...)`. Also `graph_executor.py:261` builds a fallback `AgentRouter(..., production_mode=False)`. Output not hashed in the manifest.
