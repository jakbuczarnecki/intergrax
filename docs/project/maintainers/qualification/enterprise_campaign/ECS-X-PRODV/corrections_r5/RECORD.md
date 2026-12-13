# ECS-X-PRODV-R5 record (V3-1, V3-7)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27 / ECS-S5-36).

## Defect (V3-1, MEDIUM)

Reproduced at base `4432b407c`: a `GraphExecutor` built with a production router, retry engine and handoff, but with a
lab `AgentEngine`, a lab UAEP executor or the default `ContextManager`, reported `production_mode=True`, and a
production `NexusLoop` accepted it (6 of the 7 new tests failed at base, the 7th is the V3-7 pin).

## Decision

- `posture_contract.posture_gaps(router, roles)` is the one place that reads the posture (via `declared_production_mode`);
  `effective_posture` now delegates to it, so there is no second definition.
- `GraphExecutor.production_mode` is `not posture_gaps`; `GraphExecutor.posture_gaps` lists the roles that are not
  production: router, retry engine, handoff coordinator, agent engine, UAEP executor (`engine.uaep_executor`),
  context manager. A member that declares nothing counts as not production.
- `AgentEngine.production_mode` (new read property) declares the engine posture.
- `ContextManager.production_mode` (new read property) is true only with a context engine and an LLM adapter. Reason:
  the manager has no posture of its own; without both it assembles the lab way (core assembly, no engine, no model
  facing messages), with both it takes the canonical engine path that a production `NexusLoop` already requires
  (`ProductionContextCompositionError`). No constructor parameter was added, so the line-pinned
  `RuntimeConfig(..., production_mode=False)` statement (TRACE-X P4) did not move.
- `require_production_collaborator` appends `Roles that are not production: ...` when the refused collaborator exposes
  `posture_gaps`; the existing message prefix is unchanged, no refusal is weakened.
- The default engine of a `GraphExecutor` with a production router stays lab (reports lab, not refused at build), as
  before; a laboratory composition works as before.

## Callers (`git grep` outside tests)

| Caller | Outcome |
|---|---|
| `intergrax/runtime/nexus/nexus_loop.py` `AgentEngine(...)`, `GraphExecutor(...)` | production loop passes its production engine (UAEP executor `production_mode=True`), router, retry engine and its context manager (engine and adapter required); handoff default follows the router. Composes: reports production. No change. |
| `intergrax/runtime/execution/environment_orchestration_materialization.py` `NexusLoop(...)` | passes `production_mode=spec.production_mode` and `spec.context_manager` to the loop above; unchanged. |
| `intergrax/runtime/execution/debug_lab_nexus_loop.py` (2x), `testing_support/...` (dg001, obs spine) `NexusLoop(production_mode=False)` | lab, accepted as before. |
| `intergrax/applications/_shared/harness_host_runtime.py` | only a docstring mention; builds via the materialization above. |
| `testing_support/ue_11b_real_root_execution.py` `AgentEngine(registry)` | lab engine, no graph executor posture involved. |

No caller was silently lab while claiming production; none needed a change.

## Tests

`tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py`: full production composition (accepted),
laboratory control, one negative per role (agent engine, UAEP executor, context manager; the loop error names the role),
and the V3-7 pin. Package run: see PR description for the exit code.

Red control: product diff reverted (patch file, restored afterwards): `5 failed, 1 passed`, exit 1; with the change: `6 passed`, exit 0.

## V3-7

A helper started with `loop.run_in_executor` or `threading.Thread` does not copy the Context. Measured: it sees an
empty pending context-assembly id (`""`), never another execution's id; `asyncio.to_thread` keeps the id. This is
detectable (an empty id), not silently wrong, so no code change; the test pins it.
Residual: such a helper cannot attribute its model call to the context assembly. Owner: whoever adds a model call
inside such a helper must start it with `contextvars.copy_context().run` (as `tool_loop.py` does); no product helper of
that kind exists today in the graph path.

## Test results (one package run, 20 files)

The run had 9 failures: 2 were R3 tests (`test_graph_executor_reports_the_effective_posture_of_router_retry_and_handoff`,
`test_production_loop_accepts_a_production_executor`) whose helper I then extended to a full production composition (both
pass afterwards); the other 7 are the ones listed below.

Posture, graph_executor, nexus_loop, agent_engine, context_manager, UAEP posture, bypass gate, handoff/retry
integration, freshness and TRACE-X P4 files. The R3 helper `_production_executor` was extended to a full production
composition (engine with a production UAEP executor, context manager with engine and adapter). After that, the R3 and R5
files: `15 passed`, exit 0. Failures in the package run that are not caused by this change (the lines they assert on are
untouched by it):

- `tests/integration/runtime/test_nexus_loop_echo.py` (3): `active ExecutionId required` at `nexus_loop.py:882`, before any posture code.
- `test_roadmap_replay_x_row_head_freshness.py::test_real_ledger_matches_the_exact_known_set`: reports `nexus_loop.py` and `tools/invoker.py`, files this change does not touch; `context_manager.py` is not reported, so no pending entry was added.
- TRACE-X P4 `q04`, `q05` and R6 `q02`: the registry pins the graph executor router site at line 282, while it is at line 292 on development; this change leaves that line unmoved.
