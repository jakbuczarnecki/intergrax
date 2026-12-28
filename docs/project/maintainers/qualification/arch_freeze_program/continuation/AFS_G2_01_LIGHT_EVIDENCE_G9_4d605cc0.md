# AFS-G2-01 light evidence for G2 4d605cc0ce7ed1a469ee4b9a42441a91e411d999

Item AFS-G2-01-P379, updated by AFS-G2-01-P385 (see the update section below). This is an evidence run, not an audit and not a verdict. It does not change the PT-Q02 audit (NOT PASS) or the Session B records.

## Subject

| Name | Value |
| --- | --- |
| G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| HEAD of the first runs | `6c0f71a0014a360bcf2464deeff20b237d054874` |
| HEAD of the second replay attempt (i13b) | `eb45053084c9762141db4c59477e6f00c04580e6` |
| HEAD of the third replay attempt (i13c) | `50990b91afcb2f3a196851c4fb91ab4f5b6cc74e` |
| HEAD of the P385 runs (i14, i15) | `55d4d99d6211fde10008c9ed4659009337bd09e4` |
| G2 to HEAD | every changed path is under `docs/` |
| Obligation list | the (c) list of `audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md` section 7 (50 obligations) |
| Proof | `.tmp/proof/afs-g2-01/light/` (log and exit record per command; local, not committed); P385: `.tmp/proof/p385/` |

## Totals

| evidenced | red | not run | all |
| --- | --- | --- | --- |
| 41 | 2 | 7 | 50 |

Red: R17 and PT-V04. Replay rows 28-35 and 37-50 are evidenced: rows 28-33, 41, 42 and 46-48 by the second attempt, rows 34, 35, 37-40, 43-45, 49 and 50 by the third (with the second for the nodes that already passed).

"Not run" (7): the expected-red probe (waived by OD-AF-101) and six rows accepted as RESIDUAL by OD-AF-101 (R04, R24, R25, replay rows 12, 52, 53). A waiver or RESIDUAL acceptance is not a PASS.

## Update AFS-G2-01-P385, 2026-12-28

The two commands that had not finished were run again at HEAD `55d4d99d6211fde10008c9ed4659009337bd09e4` (`git diff --stat` from G2 outside `docs/` is empty). One at a time, each once, under `igx_bounded.py run --limit 5400 --dir .tmp/proof/p385`, after `uv sync --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` (exit 0). Local preparatory scripts: consent in OD-AF-102.

| Id | Exact command | Exit | Duration (s) | Start to end (UTC) |
| --- | --- | --- | --- | --- |
| i14-strict-certify | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-01/b1` | 0 | 368.6 | 18:49:00 to 18:55:08 |
| i15-r03 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world` | 0 | 133.0 | 18:55:29 to 18:57:42 |

Output line, identical for both (each printed it once):

```text
{"ok": true, "execution_sha": "55d4d99d6211fde10008c9ed4659009337bd09e4", "strict_pass": true, "PRODUCTION_ELIGIBLE_UNVERIFIED": 8707, "LAB_ONLY": 675, "PRODUCTION_EFFECTIVE": 12}
```

From the two `arch_freeze_b1_inventory_summary.json` files: `closed_world_gates_pass: true`, `closed_world_gate_failures: []`, `strict_fail_reasons: []`, `mandatory_undisposed_count: 0`, `module_count: 9394`, `inventory_digest: 7a6050324141f9aff7a40995d4a29661628596443b0460bb5e2a1493303c4a30` in both. `strict_certify` is true for i14 and false for i15 (report-only mode always exits 0, so the R03 reading rests on the summary fields, not on the exit code).

Other records taken into this document:

- CI profile runs under OD-AF-101, all `success` (`gh run view <id> --json conclusion,headSha`): `pt_b01` [52265229407](https://github.com/jakbuczarnecki/intergrax/actions/runs/52265229407) and `pt_b02` [52265251696](https://github.com/jakbuczarnecki/intergrax/actions/runs/52265251696) at `6c0f71a0014a360bcf2464deeff20b237d054874`; `pt_v03` [52268007694](https://github.com/jakbuczarnecki/intergrax/actions/runs/52268007694) with run head `886c25762a32ae13bf083ad886615fc153e47075`. Its log shows the qualified tree is `6c0f71a001` (`QUALIFICATION_SHA`); `886c25762a` was checked out only for `scripts/ci` (`.trusted-ci`).
- R08, R15, R16 and S03 are counted as carried by the `pt_b01` and `pt_b02` job results, following audit section 7.5; no per-node output of those runs was inspected here.
- OD-AF-101: the expected-red probe is waived; R04, R24, R25 and replay rows 12, 52, 53 are accepted as RESIDUAL.
- OD-AF-103 (segmented RB-2 g9 evidence accepted for runbook step 11), merged as `5f882096f4`. It concerns RB-2 and closes no obligation of this table.
- RB-2 g9 Session B final verdict PASS, merged as `55d4d99d62`. It concerns RB-2 and closes no obligation of this table.

R17 and PT-V04 stay red (F10 matrix `STALE`); nothing run here bears on them.

## What the red and incomplete results mean

- R17: exit 1 `STALE`, the result the audit expected. It still needs a disposition.
- PT-V04: the runner reports `complete: false` only because its first step is the same F10 check (exit 1 `STALE`). Its pytest step (190 passed) and traceability step (exit 0) were green, and the tracked tree and HEAD were unchanged.
- Replay rows, first attempt (i13): the command stopped at collection with `ModuleNotFoundError: No module named 'celery'`. No test ran. The attempt is kept below as it was.
- Replay rows, second attempt (i13b): 55 tests ran, 45 passed, 8 failed, 2 errors. All 10 non-passing nodes end in `ModuleNotFoundError: No module named 'qdrant_client'` and `IntegrationConfigurationError` (the `vector-qdrant` extra was not part of the command). That is again an environment miss, but these tests did run, so the rows of the affected files were recorded red after this attempt.
- Replay rows, third attempt (i13c): only those 10 nodes, with the CI shard extras; 10 passed. No assertion failure was seen in any attempt.
- R03 and strict-certify, first attempts (i06, i07): exit 124 after 1200 s with no output, so no result. Both completed with exit 0 in the P385 runs (i14, i15).

Head of the collection traceback of the first attempt:

```text
ImportError while importing test module '...\tests\unit\queueing\providers\test_celery_task_queue.py'.
tests\unit\queueing\providers\test_celery_task_queue.py:15: in <module>
    from intergrax.queueing.providers.celery.celery_task_queue import CeleryTaskQueue
intergrax\queueing\providers\celery\celery_task_queue.py:10: in <module>
    from celery import Celery
E   ModuleNotFoundError: No module named 'celery'
```

## Run conditions

- Each command ran once (item 13 in three attempts, see below), through `python scripts/hooks/igx_bounded.py run --name <id> --limit 1200 --dir .tmp/proof/afs-g2-01/light -- <command>`, without xdist and without `IGX_OPERATOR_HEAVY_TESTS`. No CI run was dispatched.
- Extras: `llm-ollama` for every pytest command and for PT-V04, plus `mcp` for R06. The script commands (i05 to i09) used no extra.
- Deviation from the sequential order: i06, i07, i08 and i09 overlapped (each call moved to the background while the next one started). Contention may have lengthened i06, i07 and i09; this was not measured. The other commands ran one at a time.
- Order of execution: i05, i06, i07, i08, i09, i10, i11 (R07, R09, R11, R12, R14, R22, R13), i13, i12.
- PT-V04 was run after reading its script: it starts three local subprocesses (F10 check, six test files, traceability verifier), with no vendor call and no CI dispatch in the script.

## Second replay attempt, 2026-12-28

Ordered by the coordinator after the first attempt executed no test. Same files, same 1200 s limit, nothing else of this task running. `celery>=5.3` comes from the `dev-ci` extra (`pyproject.toml`; `dev` also carries it).

| Date and time (UTC) | Command id | Extras | Exit | Duration (s) | Counts |
| --- | --- | --- | --- | --- | --- |
| 2026-12-28 08:09:42 to 08:12:46 | i13b-replay | `llm-ollama`, `dev-ci` | 1 | 183.6 | 55 collected: 45 passed, 8 failed, 2 errors |

Exact command: `uv run --extra llm-ollama --extra dev-ci pytest tests/unit/queueing/providers/test_celery_task_queue.py tests/unit/applications/test_queue_worker_active_work_wiring.py applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py applications/research_application/tests/host/test_research_host_tenant_gate.py applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py applications/legal_application/tests/host/test_legal_runs_tenant_binding.py applications/legal_application/tests/host/test_legal_host_app.py applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py`

| Test file | Passed | Failed | Errors | Replay rows |
| --- | --- | --- | --- | --- |
| `tests/unit/queueing/providers/test_celery_task_queue.py` | 23 | 0 | 0 | 28, 29 |
| `tests/unit/applications/test_queue_worker_active_work_wiring.py` | 7 | 0 | 0 | 30 |
| `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` | 2 | 0 | 0 | 31, 32, 46-48 |
| `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py` | 11 | 0 | 0 | 33, 41, 42 |
| `applications/research_application/tests/host/test_research_host_tenant_gate.py` | 0 | 2 | 0 | 34, 49, 50 |
| `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` | 0 | 1 | 0 | 35, 43, 44 |
| `applications/legal_application/tests/host/test_legal_host_app.py` | 1 | 1 | 2 | 45 |
| `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py` | 1 | 4 | 0 | 37-40 |

Head of the first error:

```text
_______ ERROR at setup of test_legal_backend_exposes_health_and_openapi _______
E           ModuleNotFoundError: No module named 'qdrant_client'
E           intergrax.integrations.contracts.base.IntegrationConfigurationError: Qdrant integration requires qdrant-client. Install with: Intergrax-ai[vector-qdrant].
```

## Third replay attempt, 2026-12-28

Ordered by the coordinator. Only the 10 nodes that had not reached their assertions, same 1200 s limit, nothing else of this task running.

Extras set, taken from the CI install of the `gate-tests-shard` job, `.github/workflows/unit-tests.yml:480-483` (job starts at line 394): `--extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset`. `qdrant-client` comes from `dev-unit-cert` (`pyproject.toml:346`), `fastmcp` from the same extra (`pyproject.toml:344`), `celery` from `dev-ci` (`pyproject.toml:324`). This is an inference for this matrix: no shard of that workflow runs `applications/*/tests` (its targets are under `tests/unit`, lines 405-443), so CI defines no environment for the matrix as a whole.

The environment was installed first as a separate step (`uv sync --frozen` with the same set, exit 0, i13c-sync), outside the test limit.

| Date and time (UTC) | Command id | Exit | Duration (s) | Counts |
| --- | --- | --- | --- | --- |
| 2026-12-28 08:41:36 to 08:48:16 | i13c-replay | 0 | 399.8 | 10 passed, 1 warning in 319.95s |

Exact command: `uv run --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset pytest applications/research_application/tests/host/test_research_host_tenant_gate.py::test_research_host_serves_only_its_tenant[research-test-tenant-True] applications/research_application/tests/host/test_research_host_tenant_gate.py::test_research_host_serves_only_its_tenant[tenant-foreign-False] applications/legal_application/tests/host/test_legal_runs_tenant_binding.py::test_runs_are_bound_to_the_authenticated_tenant applications/legal_application/tests/host/test_legal_host_app.py::test_legal_backend_exposes_health_and_openapi applications/legal_application/tests/host/test_legal_host_app.py::test_legal_backend_chat_with_host_execution applications/legal_application/tests/host/test_legal_host_app.py::test_legal_host_hands_runtime_durable_human_decision_store applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py::test_dispute_sim_backend_health applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py::test_dispute_sim_backend_lists_agents applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py::test_dispute_sim_backend_run applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py::test_dispute_sim_backend_refuses_a_run_of_another_tenant`

## RB-2 g9 matrix command

The task order for this item states an earlier diagnosis that the replay failure on `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` (result 222) is a missing `ollama` package. In the second attempt that file passed (2 of 2, the file includes `test_host_execution_serves_only_the_host_tenant`, the node the dossier names) with `llm-ollama` installed. This is consistent with the diagnosis; it does not isolate it, because no run without `ollama` was made and Session B dossier section 10 records the cause as not determined. The same section records 1124 collected tests and a projected duration of about 4100 s (about 70 minutes, a rough figure).

Recommended command prefix for a full replay: `uv run --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset pytest`. The full matrix has not been run with it.

## Commands

| Id | Exact command | Exit | Duration (s) | Start to end (UTC, 2026-12-28) | Summary line |
| --- | --- | --- | --- | --- | --- |
| i05-pre-g2 | `uv run python scripts/governance/verify_rw_plan_phase_check3.py --pre-g2` | 0 | 53.4 | 07:16:43 to 07:17:37 | CHECK3_STRUCTURE_GREEN=YES; PRE_G2_OP_B_SETTLEMENT=PASS; RW_PLAN_AUDIT=NOT_PERFORMED |
| i06-strict-certify | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-01/b1` | 124 | 1200.7 | 07:18:07 to 07:38:07 | no output; ended at the 20 minute limit |
| i07-r03 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --report-only --output-dir .tmp/session/w2-recovery-01/b1/closed-world` | 124 | 1200.9 | 07:21:32 to 07:41:33 | no output; ended at the 20 minute limit |
| i08-r05 | `uv run python scripts/governance/lint_iiac_closure_regex.py` | 0 | 1.9 | 07:25:00 to 07:25:02 | scanned 16 file(s), 0 match(es) |
| i09-r17 | `uv run python scripts/qualification/render_ebh7_f10_normative_matrix.py --check` | 1 | 405.3 | 07:25:41 to 07:32:26 | STALE |
| i10-r06 | `uv run --extra llm-ollama --extra mcp python -m pytest tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line` | 0 | 145.8 | 07:42:17 to 07:44:43 | 41 passed, 19 warnings in 103.44s |
| i11-r07 | `uv run --extra llm-ollama python -m pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q02_restart_resume_closed_world_parity tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py::test_txp6_q10_semantic_owner_discovery_exact_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q03_configured_execution_paths_closed_world_parity tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py::test_txp5cw_q13_semantic_owner_duplicate_matrix -q --tb=line` | 0 | 191.2 | 07:44:44 to 07:47:55 | 4 passed in 38.28s |
| i11-r09 | `uv run --extra llm-ollama python -m pytest tests/qualification/tenant_x/test_tenant_x_p0_fast.py -q --tb=line` | 0 | 6.4 | 07:47:56 to 07:48:02 | 64 passed in 1.20s |
| i11-r11 | `uv run --extra llm-ollama python -m pytest tests/qualification/trace_x/test_trace_x_p0_baseline.py -q --tb=line` | 0 | 97.1 | 07:48:03 to 07:49:40 | 48 passed in 30.99s |
| i11-r12 | `uv run --extra llm-ollama python -m pytest tests/integration/decision_system/test_concurrent_finalization.py -q --tb=line` | 0 | 14.6 | 07:49:40 to 07:49:55 | 1 passed in 3.73s |
| i11-r14 | `uv run --extra llm-ollama python -m pytest tests/qualification/state_x/test_state_x_p0_baseline.py -q --tb=line` | 0 | 8.3 | 07:49:55 to 07:50:04 | 37 passed in 2.60s |
| i11-r22 | `uv run --extra llm-ollama python -m pytest tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q --tb=line` | 0 | 11.6 | 07:50:04 to 07:50:16 | 8 passed in 5.92s |
| i11-r13 | `uv run --extra llm-ollama python -m pytest tests/qualification/ent_audit_x/unit/test_od_ent_02_verifiers.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py -q --tb=line` | 0 | 12.0 | 07:50:16 to 07:50:28 | 38 passed in 6.21s |
| i13-replay | `uv run --extra llm-ollama pytest tests/unit/queueing/providers/test_celery_task_queue.py tests/unit/applications/test_queue_worker_active_work_wiring.py applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py applications/research_application/tests/host/test_research_host_tenant_gate.py applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py applications/legal_application/tests/host/test_legal_runs_tenant_binding.py applications/legal_application/tests/host/test_legal_host_app.py applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py` | 2 | 37.5 | 07:50:30 to 07:51:07 | 1 warning, 1 error in 3.78s (collection error, 0 tests executed) |
| i12-ptv04 | `uv run --extra llm-ollama python scripts/qualification/run_pt_v04_s1_baseline.py` | 1 | 237.2 | 07:51:08 to 07:55:05 | "complete": false (F10 check exit 1 STALE; pytest 190 passed; traceability all checks passed) |

## Obligations

| Obligation | Command | HEAD | Exit | Counts or reason | Verdict |
| --- | --- | --- | --- | --- | --- |
| Expected-red probe | none | 6c0f71a001 | - | waived by OD-AF-101; no run | not run |
| pt_b01 | CI run 52265229407, job `pt-b01-qualification` | 6c0f71a001 | success | run dispatched under OD-AF-101 | evidenced |
| pt_b02 | CI run 52265251696, job `pt-b02-qualification` | 6c0f71a001 | success | run dispatched under OD-AF-101 | evidenced |
| pt_v03 | CI run 52268007694, job `pt-v03-qualification` | 6c0f71a001 (run head 886c25762a) | success | run dispatched under OD-AF-101 | evidenced |
| R03 | i15-r03 | 55d4d99d62 | 0 | `strict_pass: true`, no gate failures (report-only) | evidenced |
| R05 | i08-r05 | 6c0f71a001 | 0 | 16 files scanned, 0 matches | evidenced |
| R17 | i09-r17 | 6c0f71a001 | 1 | STALE (expected until the M3 rebinding; needs a disposition) | red |
| R04 | manifest command | 6c0f71a001 | - | overlay `.tmp/campaign-b-overlay` absent; RESIDUAL per OD-AF-101 | not run |
| R24 | manifest command | 6c0f71a001 | - | overlay `.tmp/campaign-b-overlay` absent; RESIDUAL per OD-AF-101 | not run |
| R25 | manifest command | 6c0f71a001 | - | overlay `.tmp/campaign-b-overlay` absent; RESIDUAL per OD-AF-101 | not run |
| R06 (two mcp_server_x files) | i10-r06 | 6c0f71a001 | 0 | 41 passed | evidenced |
| R07 | i11-r07 | 6c0f71a001 | 0 | 4 passed | evidenced |
| R09 | i11-r09 | 6c0f71a001 | 0 | 64 passed | evidenced |
| R11 | i11-r11 | 6c0f71a001 | 0 | 48 passed | evidenced |
| R12 | i11-r12 | 6c0f71a001 | 0 | 1 passed | evidenced |
| R14 | i11-r14 | 6c0f71a001 | 0 | 37 passed | evidenced |
| R22 | i11-r22 | 6c0f71a001 | 0 | 8 passed | evidenced |
| R13 (two ent_audit_x files) | i11-r13 | 6c0f71a001 | 0 | 38 passed | evidenced |
| R08 | part of `pt_b01 or pt_b02` (runs 52265229407, 52265251696) | 6c0f71a001 | success | carried by the job result, audit section 7.5 | evidenced |
| R15 | part of `pt_b01 or pt_b02` (runs 52265229407, 52265251696) | 6c0f71a001 | success | carried by the job result, audit section 7.5 | evidenced |
| R16 | part of `pt_b01 or pt_b02` (runs 52265229407, 52265251696) | 6c0f71a001 | success | carried by the job result, audit section 7.5 | evidenced |
| S03 | part of `pt_b02` (run 52265251696) | 6c0f71a001 | success | carried by the job result, audit section 7.5 | evidenced |
| PT-V04 | i12-ptv04 | 6c0f71a001 | 1 | F10 check exit 1; 190 passed; traceability OK | red |
| Replay row 28 `intergrax/queueing/providers/celery/celery_task_queue.py` | i13b-replay | eb45053084 | 1 | 23 passed | evidenced |
| Replay row 29 `intergrax/queueing/task_index.py` | i13b-replay | eb45053084 | 1 | 23 passed | evidenced |
| Replay row 30 `intergrax/applications/_shared/queue_worker_wiring.py` | i13b-replay | eb45053084 | 1 | 7 passed | evidenced |
| Replay row 31 `intergrax/runtime/task/host_tenant_gate.py` | i13b-replay | eb45053084 | 1 | 2 passed | evidenced |
| Replay row 32 `intergrax/runtime/execution/host_task.py` | i13b-replay | eb45053084 | 1 | 2 passed | evidenced |
| Replay row 33 `intergrax/applications/_shared/harness_host_runtime.py` | i13b-replay | eb45053084 | 1 | 11 passed | evidenced |
| Replay row 34 `applications/research_application/serving/fastapi_router.py` | i13c-replay | 50990b91af | 0 | 2 passed (i13c) | evidenced |
| Replay row 35 `intergrax/applications/_shared/host_tenant_refusal.py` | i13c-replay | 50990b91af | 0 | 1 passed (i13c); reach of a node not established in the data file | evidenced |
| Replay row 37 `applications/dispute_sim_application/host/factory.py` | i13c-replay | 50990b91af | 0 | 5 of 5 passed: 1 in i13b, 4 in i13c | evidenced |
| Replay row 38 `applications/dispute_sim_application/serving/fastapi_router.py` | i13c-replay | 50990b91af | 0 | 5 of 5 passed: 1 in i13b, 4 in i13c | evidenced |
| Replay row 39 `applications/dispute_sim_application/tests/host/conftest.py` | i13c-replay | 50990b91af | 0 | 5 of 5 passed: 1 in i13b, 4 in i13c | evidenced |
| Replay row 40 `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py` | i13c-replay | 50990b91af | 0 | 5 of 5 passed: 1 in i13b, 4 in i13c | evidenced |
| Replay row 41 `applications/governed_contractor_application/host/factory.py` | i13b-replay | eb45053084 | 1 | 11 passed | evidenced |
| Replay row 42 `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py` | i13b-replay | eb45053084 | 1 | 11 passed | evidenced |
| Replay row 43 `applications/legal_application/host/factory.py` | i13c-replay | 50990b91af | 0 | 1 passed (i13c) | evidenced |
| Replay row 44 `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` | i13c-replay | 50990b91af | 0 | 1 passed (i13c) | evidenced |
| Replay row 45 `applications/legal_application/tests/host/test_legal_host_app.py` | i13c-replay | 50990b91af | 0 | 4 of 4 passed: 1 in i13b, 3 in i13c | evidenced |
| Replay row 46 `applications/local_workspace_application/host/factory.py` | i13b-replay | eb45053084 | 1 | 2 passed | evidenced |
| Replay row 47 `applications/local_workspace_application/serving/tenant_authority.py` | i13b-replay | eb45053084 | 1 | 2 passed | evidenced |
| Replay row 48 `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` | i13b-replay | eb45053084 | 1 | 2 passed | evidenced |
| Replay row 49 `applications/research_application/host/factory.py` | i13c-replay | 50990b91af | 0 | 2 passed (i13c) | evidenced |
| Replay row 50 `applications/research_application/tests/host/test_research_host_tenant_gate.py` | i13c-replay | 50990b91af | 0 | 2 passed (i13c) | evidenced |
| Replay row 12 `intergrax/tools/providers/rag/USAGE.md` | none recorded | 6c0f71a001 | - | no named node; RESIDUAL per OD-AF-101 | not run |
| Replay row 52 `intergrax/applications/_shared/application_owned_tool_wiring.py` | none recorded | 6c0f71a001 | - | no named node; RESIDUAL per OD-AF-101 | not run |
| Replay row 53 `intergrax/applications/_shared/mcp_server_engine.py` | none recorded | 6c0f71a001 | - | no named node; RESIDUAL per OD-AF-101 | not run |
| Pre-G2 phase check | i05-pre-g2 | 6c0f71a001 | 0 | CODE_FIX_OWNERSHIP 39/39; NAMED_NEGATIVE_TESTS 39/39 | evidenced |
| Closed-world strict-certify | i14-strict-certify | 55d4d99d62 | 0 | `strict_pass: true`, no strict fail reasons | evidenced |
