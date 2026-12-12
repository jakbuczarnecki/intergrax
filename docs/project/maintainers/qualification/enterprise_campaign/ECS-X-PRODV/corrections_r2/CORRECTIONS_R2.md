# ECS-X-PRODV-R2 corrections

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27; C-PROD, C-RUN).
Branch `ecs-x-prodv-r2`, base `origin/development` at 4d3accabf (PR 1734).

The posture is read from the one existing source (`production_mode` on the collaborator). No new flag, no second source.

## Findings

| Finding | Decision | Change |
| --- | --- | --- |
| POS-2 validator | Fixed | `validate_nexus_plan(..., production_mode=)`; `NexusPlanningRunner.production_mode` (set by `NexusLoop`). In production a step naming an agent that is registered but not routable fails with `agent_id 'X' is registered but not routable in production`. |
| POS-3 contradictory posture | Fixed | `posture_contract.require_production_collaborator`. `NexusLoop(production_mode=True)` refuses an explicit planner, retry engine or classifier whose `production_mode` is not `True`. `GraphExecutor` with a production router refuses a non-production retry engine or handoff coordinator. Non-production unchanged. |
| POS-4 `set_retry_policy` | Fixed | A retry engine without a bool `production_mode` raises a typed `TypeError` naming the type; otherwise the rebuilt engine keeps the posture. |
| POS-5 `agent_id=None` step | Fixed | In production a step without agent and without a routable candidate fails validation (`no agent is routable in production for a step without agent_id`), through the existing FAILED plus `finish_task` path. |
| N2-2 UNSUPPORTED reason | Fixed | `registered but not routable in production` versus `no agent for capability`. NexusLoop-level test included. The probe `test_dw1_a4_015` now expects the extra non-production read. |
| N2-3 rows 20/21 pin | Fixed | The pin scans every non-test `intergrax/**/*.py`: zero readers of `runtime_config.production_mode`. A seeded negative proves the scanner. The old directory pin is kept. |
| N2-4 `AgentEngine` | Fixed | An executor without `production_mode` raises the same `ValueError` as one with `False`. |
| N2-1 production paths | Tested, one defect fixed | See below. |

## Item 2: compositions that pass such a combination

Only `materialize_host_orchestration_backend` composes a `NexusLoop` with explicit planner and classifier. The wrappers `RulesTaskClassifier`, `LlmTaskClassifier`, `EngineBackedNexusPlanner` and `GraphSpecSeedingPlanner` carried no `production_mode`; the stricter check would have refused a legitimate production host. Defect: each now exposes the posture of what it wraps (`host_orchestration_planner_classifier_wiring.py`, `rules_task_classifier.py`, `llm_task_classifier.py`). `applications/` holds only non-production `NexusLoop` uses (tests, notebooks); not changed. The existing test `test_injected_retry_engine_is_kept_as_given` built a production loop with a non-production retry engine; it now injects a production engine (the intent, identity kept, is unchanged).

## Item 8: production paths (`production_mode=True`)

File `tests/unit/runtime/nexus/test_ecs_x_prodv_r2_production_paths.py`. Each test spies `build_kernel_session` and asserts: requested production, session production, governance identity bound before the build.

- execute: run. worker (`NexusWorkerRuntime.execute_payload`): run. handoff: run (both agents). child (delegated node): run.
- Defect found and fixed: a delegated child node set `request.metadata["run_id"]` to `<task_id>:<node_id>`, which is not a canonical run id; any real context engine refused it (`RunId must start with 'run_'`), in every posture. Now the active canonical run id (`graph_executor.py` line 1064, no line shift).
- Not run: resume (needs an interrupted durable run; covered by the NPSC5E architecture suites, out of scope). Replay: `intergrax/runtime/replay/` builds no kernel session and holds no posture; nothing to assert.

## Line pins

`graph_executor.py` router site `self._router = router or AgentRouter(...)`: line 261 on the base and after. The brief's 286 is stale. Production-posture checks were added after the handoff assignment with a local import so no pinned line moved.

## Changed product paths

`intergrax/runtime/nexus/posture_contract.py` (new), `nexus_loop.py`, `orchestration/planning_runner.py`, `planning/plan_validator.py`, `execution/graph_executor.py`, `agents/agent_engine.py`, `task_classifier.py`, `rules_task_classifier.py`, `llm_task_classifier.py`, `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py`.

## Tests and exit codes

- Corrections file, product reverted (red): 16 failed, 5 passed, exit 1 (`ecs-x-prodv-r2-red3`). Reds are behavioural.
- Corrections file, green: 21 passed, exit 0.
- Paths file: child test red before the run-id fix (exit 1), then 4 passed, exit 0 (`ecs-x-prodv-r2-p8`). The execute, worker and handoff tests are additions that pass at base; they pin the existing behaviour.
- Regression set (posture, planning, retry, orchestration, execution, handoff and delegation tests): 192 passed, 1 failed (the probe, fixed), then green; probe and retry-selection files 18 passed; governance gr13 plus both new files 41 passed.

## Not done or not verified

Explicit `graph_executor` passed to `NexusLoop` is not posture-checked (`GraphExecutor` exposes no `production_mode`). No broad runs. Known reds not mine: ollama, qdrant, OTLP, celery, TRACE-X r5 q04, r5 q05, r6 q02.
