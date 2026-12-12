# ECS-S5-27-N2: EQOA-A4-015 remaining class-R rows

Base: `a66187466d17d4fead1b7113d6eef86f9151b691` (PR 1731). Pattern followed: PRs 1708, 1715, 1717
(constructor parameter `production_mode`, propagated from the authority that already knows the posture;
no new flag, no new configuration). Scope: product files of the rows, the probe test, one new test file.
This record decides nothing reserved: OD-031 (`uaep_executor.py`, EQOA-A4-031) is untouched.

## Decision per row

| Row | Site | Production caller reaches default False? | Authority of the posture | Decision |
|---|---|---|---|---|
| 19 | `uaep_step_bridge.py` `build_kernel_session` default | Yes: `NexusLoop(production_mode=True)` runs `UAEPExecutor.execute`, which called it without the posture. The kernel session lost the missing-principal denial and the governance-identity requirement. | `NexusLoop.production_mode` (also `AgentEngine.production_mode`) | **Propagated.** `UAEPExecutor(production_mode=...)`, passed to `build_kernel_session`; `NexusLoop` and `AgentEngine` pass it. A production `AgentEngine` refuses an executor built without the posture (ValueError). Production kernel session without an active governance identity refuses (existing `PreModelPolicyConfigurationError`). |
| 16 | `step_kernel.py:118` `StepKernelContext.production_mode` default | Product constructions: `uaep_step_bridge` (now stated), `acp_run` (states the host STRICT posture). `uc11_compliance_golden` omits it; it has no product caller. | `ApplicationEnvironmentProfile.execution_mode` / loop posture | **Default kept.** Pinned: every product construction states the posture except the one lab golden path; a new construction without it, or a new exception, turns the test red. |
| 37, 38 | classifier registry default (`task_classifier.py`, `rules_task_classifier.py`, `llm_task_classifier.py`) | Yes: `NexusLoop` built `ClassifyingTaskClassifier(registry)`; the host spec builds all three kinds. Dev-only capabilities counted as supported, multi-agent or high-risk in production. | `NexusLoop.production_mode`; `HostOrchestrationPlanningSpec.production_mode` (PR 1717) | **Propagated.** Classifier takes `production_mode` and queries `find_by_capability(..., production_mode=...)`. Net effect: a capability served only by a refused agent is `UNSUPPORTED` at classification instead of being refused later by the router (the router refusal is unchanged). |
| 20 | `context_manager.py:239` `RuntimeConfig(..., production_mode=False)` | A production loop reaches it, but no code under the context assembly path reads `production_mode` from that config. Nothing is lost today. | `NexusLoop.production_mode` (not passed to `ContextManager`) | **Kept with proven reason.** The TRACE-X P4 composition registry (`tests/qualification/trace_x`, outside this write scope) pins the site by line 239, so a constructor parameter would also break that registry. Pinned by an AST test: any reader of `production_mode` under `intergrax/context`, `intergrax/runtime/nexus/context`, `context_runtime_bridge` turns it red and the two sites must then take the posture. |
| 21 | `uaep_assemble.py:66` | Same as row 20; reached from `UAEPExecutor.execute`. | `UAEPExecutor.production_mode` (now available) | **Kept with proven reason**, same pin. |
| 8 | `events/store.py:57` `resolve_runtime_event_persistence` default | `NexusLoop` passes the posture. Other callers (`debug/store.py`, `wire_nexus_observability`, `open_runtime_event_store_from_profile`) are lab, debug or profile paths; the observability callers always resolve a path, and with a path the posture changes nothing. | `NexusLoop.production_mode` | **Resolver default kept, pinned** (callers that omit the posture are an exact named set; `NexusLoop` is the only one that passes it). **Host wiring decision left open** (see below). |
| 46 | `task_memory/store.py:54` `resolve_task_memory_persistence` default | Same shape. `wire_task_memory_from_profile` (STRICT) resolves the ambient `INTERGRAX_TASK_MEMORY_DB` or a default path and passes the path on. | `ApplicationEnvironmentProfile.execution_mode` | **Resolver default kept, pinned.** **Host wiring decision left open** (see below). |
| 33, 41 (registry defaults of planner and retry) | Already closed by PRs 1708 and 1715; the probe constant stays True. | | | No change. |

## Rows left for a decision (not mine to decide)

Rows 8 and 46 as host wiring (Governance owner): `wire_task_memory_from_profile` and the observability wiring
let a STRICT host read the ambient environment variable (or a default path) for task memory and runtime
events. Propagating "never read the ambient variable under STRICT" would make STRICT hosts that run today
without an explicit `db_path` refuse at start (`harness_host_runtime.py`, `scenario_runtime_baseline.py`
call it without a path).

* Option A: keep as is, document as an accepted non-strict path. Consequence: ambient environment can
  redirect strict persistence.
* Option B: require an explicit path in the STRICT profile and refuse otherwise (the pattern of
  `NexusLoop`). Consequence: every STRICT host and scenario baseline must supply paths; a requirement
  change.
* Recommendation: B, delivered as its own item with the host list, since it changes behaviour of working
  hosts beyond the existing strict rules.

The probe constants `OBSERVED_STRICT_PROFILE_TASK_MEMORY_READS_AMBIENT_ENV` and
`OBSERVED_DEFAULT_CALL_SHAPE_READS_AMBIENT_RUNTIME_EVENTS_ENV` stay True on purpose.

## Changed product paths

* `intergrax/runtime/nexus/uaep/uaep_executor.py`
* `intergrax/runtime/nexus/agents/agent_engine.py`
* `intergrax/runtime/nexus/nexus_loop.py`
* `intergrax/runtime/nexus/task_classifier.py`
* `intergrax/runtime/nexus/rules_task_classifier.py`
* `intergrax/runtime/nexus/llm_task_classifier.py`
* `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py`

Line numbers inside `uaep_executor.py` shifted by 8 lines after the constructor (including the line named
for OD-031); the logic of that site is untouched. `context_manager.py` and `uaep_assemble.py` are unchanged,
so the TRACE-X line pins (239 and 66) hold.

## Tests and exit codes

Probe `test_dw1_a4_015_production_mode_posture_probe.py`: two expected values changed from False to True
(`OBSERVED_KERNEL_SESSION_PRODUCTION_MODE`, `OBSERVED_REGISTRY_DEFAULT_QUERY_POSTURE`) because the posture is
now propagated; the kernel probe now binds the host governance identity the runtime binds in production.
New `test_ecs_s5_27_n2_posture_rows.py` covers propagation, the refusals and the static pins.

| Run | Result | Exit |
|---|---|---|
| Probe and new file, product fix reverted (red proof) | 10 failed, 8 passed | 1 |
| Probe and new file, with the fix | 18 passed | 0 |
| 16 existing files reading the changed modules (agent engine routing, UAEP executor, LLM classifier, ECS-X-POSTURE planner/retry, FC1 persistence and router posture, OD-037, FC1 task routing, orchestration wiring, GR10 R9/R12 gates, attempt lifecycle gate, PROD-Q EC06 nexus loop and UAEP path, step kernel, UAEP step bridge) | 162 passed | 0 |

Not run: broad suites, the TRACE-X closed-world registry test (sites and lines unchanged), integration tests
of `NexusLoop` with a real runtime.
