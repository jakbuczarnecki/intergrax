# ECS-X-PRODV - independent verdict on five merged product corrections

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27, ECS-S5-13; C-RUN, C-DSP).
Verifier: did not produce any of the five changes. Only product of this item: this file. No product file was left modified (every revert was uncommitted and restored with `git checkout HEAD -- <file>`; `git status` clean after each).

## Base

- Base SHA (`origin/development`, branch `ecs-x-prodv`): `2afeddb62a59371a4a38c335f4b0939ebe080e27`.
- All five commits are ancestors of the base (`git merge-base --is-ancestor`, exit 0 for each): `4a143eb83ce74aa23d3f0b3674dd4f71251713e3`, `6ea64894684ac0739988a2ccb270f16d1852e820`, `933af5845136e66bea78d75792fa414bea0e0beb`, `8120018b3ebc5061268a23d5e2c8064ee7f7d925`, `b1d6fa20bc58b0793ecbb205c5204951f5c9093f`.
- Invented DSN used in every scratch: `postgresql://dummy_user:dummy-pw-9f3a1c@...` (no real value in this file, in arguments or in logs).
- Scratch files (not committed, `.tmp/` is ignored): `.tmp/ecs-x-prodv/test_scratch_posture.py`, `test_scratch_uvicorn_drain.py`, `dsn_child_check.py`.

## Summary

| Subject | Result |
| --- | --- |
| 1. 4a143eb83 (PR 1709) DSN through the environment | ACCEPTED WITH FINDINGS |
| 2. 6ea648946 + 933af5845 + 8120018b3 (PR 1708, 1715, 1717) posture | ACCEPTED WITH FINDINGS |
| 3. b1d6fa20b (PR 1725) LKW sync worker in hosted shutdown | ACCEPTED WITH FINDINGS |

Findings (rating: High / Medium / Low): DSN-1 Medium, DSN-2 Low, DSN-3 Low; POS-1 Medium, POS-2 Low, POS-3 Medium, POS-4 Low, POS-5 Low; LKW-1 Low, LKW-2 Medium (not verified depth), LKW-3 Low. No finding is a failure of a claimed correction; the claimed defects are closed at the points they name. The findings are other paths to the same class of defect.

---

## Subject 1 - 4a143eb83 (PR 1709), finding CF-DSN-IN-ARGV

### Defect (from `git show 4a143eb83^`)

Qualification harness callers (`wl_02`, `wl_03`, `wl_05`, `wl_07`, `p2_l3_l4`, `p4_physical_crash`, `p4_physical_restart`) started child workers with `"--dsn", dsn` in argv. A PostgreSQL DSN carries the password, so it was visible in the process list and in any exception or log that prints argv (for example `CalledProcessError`, `ps`, Windows process listing).

### Does the fix close it at the source

Yes for the named path. `tests/qualification/dist_scale_x/_worker_dsn.py` adds `worker_env(dsn)` (copy of the environment plus `INTERGRAX_POSTGRESQL_DSN`) and `require_worker_dsn()` (fail closed, names the variable, never a value). All six workers dropped `--dsn`; all callers pass `env=worker_env(dsn)`. `git grep -n -e '--dsn' -- '*.py'` now matches only the new test. A search of every `subprocess.Popen/run/check_*` that touches a DSN found no other argv carrier (`_p4_support.py:43` runs `docker info`, `lkw_docker_compose_discovery` has no DSN in argv). A child that fails with the DSN in its environment does not print it (see below).

### Other paths found

- DSN-1 (Medium): the DSN is still written to disk in clear text. `tests/qualification/dist_scale_x/p4_staged_persistence.py:62` (`StagedWriteHandle.dsn`) and `:218-219` (`handle_to_json` = `json.dumps(asdict(handle))`) serialise the field; `p4_crash_worker.py:41` and `p4_h_crash_recovery_worker.py:50` write that JSON to `state.json` under `.tmp/session/...`; `p4_h_crash_recovery_worker.py` recover mode reads the DSN back from that file. The password therefore lands in a file, which is the same exposure class (secret outside the process environment) the change set out to remove. Correction: drop `dsn` from the serialised handle (`handle_to_json`, line 219) and let `handle_from_json` (line 222-224) and the recover phase take it from `require_worker_dsn()`.
- DSN-2 (Low): `tests/qualification/dist_scale_x/_p2_support.py:29` keeps a literal default DSN with credentials (`P2_DEFAULT_PG_DSN`). It is a development default and pre-dates the change; it is a password constant in source. Correction: no default password; fail closed when the variable is unset.
- DSN-3 (Low): the guard test `test_no_worker_or_caller_passes_a_dsn_flag` (`test_dist_scale_x_worker_dsn_not_in_argv.py:84-92`) only recognises the literal `"--dsn"` and only scans `dist_scale_x/*.py`. A flag named `--database-url`/`--password`, an f-string argv element or another directory would not be caught. Correction: also assert on the Popen argv of every spawn helper (done for P2/P4 in the other tests) and extend the AST check to flag any `Constant` starting with `postgresql://` or an f-string carrying a `dsn` name inside a Popen list.

### Tests (named individually)

- `uv run pytest tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py -q` -> exit 0, 10 passed (6.7 s).
- Red: reverted the 13 non-test files of the commit to `4a143eb83^` (uncommitted, `git checkout 4a143eb83^ -- <files>`), same file -> exit 1, 9 failed 1 passed. Assertions: `assert '--dsn' not in [..., '--dsn', 'postgresql://dummy_user:...']` (P2 and P4 spawn tests), `Failed: p2_multiprocess_worker.py:89 still uses a --dsn argument` (AST test), `assert 'INTERGRAX_POSTGRESQL_DSN' in '2'` for the six fail-closed worker tests. Restored with `git checkout HEAD -- <files>`; tree clean. The tests carry.

### Attempts to break it

- Child fails and prints its output: `dsn_child_check.py` ran `p2_multiprocess_worker` and `p4_restart_worker` with an invented DSN pointing at `127.0.0.1:1`. Both exited 1; password and DSN not in stdout or stderr (3337 and 1072 characters inspected by substring). Exit 0 for the check script.
- Missing variable: covered by the committed fail-closed tests; the message names the variable only.
- Not tested: a child that prints `os.environ` itself (it would print the DSN; unavoidable for any environment transport, and the harness code does not do it).

### Regressions

Qualification harness only; no product module imports `_worker_dsn`. `worker_env` copies the whole parent environment, so a parent that already holds the variable passes it on (same as before for `resolve_pg_dsn`). `wl_06` (celery) copies `os.environ` and does not use the DSN. No behaviour change outside `tests/qualification/dist_scale_x`.

### Result: ACCEPTED WITH FINDINGS (DSN-1 Medium, DSN-2 Low, DSN-3 Low)

---

## Subject 2 - 6ea648946, 933af5845, 8120018b3 (PR 1708, 1715, 1717), finding CF-NEXUSLOOP-POSTURE

### Defect (from `git show 6ea648946^`)

`NexusLoop` built `TaskPlanner()` and `RetryEngine(...)` without its `production_mode`, while its own `AgentRouter` got it. Planner selection (`find_by_capability`, `list_agent_ids`) and retry-target selection (`_select_alternate...`) ignored lifecycle routability, so a production loop could plan onto, or retry onto, an agent its router refuses, passing over a routable one. The LLM plan builder and bridge hard-coded `list_routable_agent_ids(production_mode=False)`. `GraphExecutor` built its default retry engine and its `set_retry_policy` engine without posture. PR 1715: `HandoffCoordinator` selected `to_agent_id` / `to_capability` targets without posture and `GraphExecutor` built it without the router posture. PR 1717: the planner built from `HostOrchestrationPlanningSpec` (`resolve_task_planner`) had no posture, because the spec carried none.

### Does the fix close it at the source

For the named construction sites, yes:

- `nexus_loop.py:415-423`: planner and retry engine get `production_mode`; `graph_executor.py:263-272` derive retry and handoff posture from `self._router.production_mode`; `set_retry_policy` (`graph_executor.py:325`) keeps the retry posture. The posture reaches `NexusLoop` -> `GraphExecutor`, because the loop passes its own router and retry engine.
- `task_planner.py`: capability match, default agent choice and `_agent_for_capability` fallback filter by routability when the planner is a production planner. `nexus_llm_plan_builder.py` and `nexus_plan_bridge.py` now use `fallback.production_mode`.
- `coordinator.py`: explicit target rejected when not routable in production (`HandoffValidationError`), capability match filtered by posture.
- Host: `HostOrchestrationPlanningSpec.production_mode` is required (no default), set from `env.execution_mode is ExecutionMode.STRICT` (`host_orchestration_environment_resolution.py:93`). The signal equals the one that feeds the loop (`host_orchestration_environment_spec_builder.py:224`), so no contradiction arises inside the host path. `resolve_task_planner` passes it. The worker host path (`worker_host_task_execution_composition.py`) passes no planner and takes the `NexusLoop` default, which is now posture-aware.

### Other paths found

- POS-1 (Medium): classifier is still posture-blind. `intergrax/runtime/nexus/task_classifier.py:77, 83, 94` call `registry.find_by_capability(capability)` without `production_mode`; built without posture at `nexus_loop.py:414` and `host_orchestration_planner_classifier_wiring.py:209`. Scratch `test_classifier_is_posture_blind` (passes, so the behaviour is demonstrated): with only a DEVELOPMENT agent registered, `find_by_capability` returns it in lab mode and `[]` with `production_mode=True`, yet `ClassifyingTaskClassifier(registry).classify` returns `capability_routed`. In production a task whose only candidate the router will refuse is classified as routable/multi-agent from non-routable agents. The router still refuses at execution, so this is a wrong classification, not an unguarded run. Correction: give `TaskClassifier`/`ClassifyingTaskClassifier` a `production_mode` argument, pass it at the two construction sites, and use `find_by_capability(..., production_mode=...)` at the three lines.
- POS-2 (Low): `plan_validator.py:22` validates plan `agent_id` against `registry.list_agent_ids()`, so an LLM plan naming a non-routable agent passes validation in production (the prompt now lists only routable ids; a model that ignores the prompt is not stopped here). Correction: validate against `list_routable_agent_ids(production_mode=...)` when the planner is a production planner.
- POS-3 (Medium): contradictory posture is accepted silently. Scratch `test_contradictory_retry_vs_router_not_rejected` (passes): `GraphExecutor(reg, router=AgentRouter(reg, production_mode=True), retry_engine=RetryEngine(reg))` leaves router True, retry False, handoff True, with no error. In `NexusLoop`, an explicit `planner=`, `retry_engine=` or `classifier=` replaces the posture-aware default (`nexus_loop.py:414-423`: `x or Default(...)`) and nothing checks that the caller's object has the loop posture. The defect class (a collaborator built without the posture) is still reachable by any caller that supplies its own. Correction: when `production_mode` is true, reject (or wrap) an explicit planner/retry engine/classifier/handoff coordinator whose `production_mode` is not true, in `NexusLoop.__init__` and `GraphExecutor.__init__`.
- POS-4 (Low): `graph_executor.py:325` reads `self._retry_engine.production_mode`; any injected retry engine that is not a `RetryEngine` subclass raises `AttributeError` in `set_retry_policy` (scratch `test_duck_retry_engine_without_property`, passes). Correction: `getattr(self._retry_engine, "production_mode", self._router.production_mode)` or require the property in the engine protocol.
- POS-5 (Low): a production `TaskPlanner` with no routable agent returns a step with `agent_id=None` (scratch `test_prod_planner_no_routable_returns_none_agent`, passes). How the engine treats a `None` step was not traced. Correction: raise a planning error in production instead of emitting an agent-less step, or prove the downstream refusal with a test.
- `GraphExecutor` with no router keeps `AgentRouter(registry, production_mode=False)` (`graph_executor.py:261`); retry and handoff follow it, so the default stays lab. That is consistent, not a finding.

### Tests (named individually)

- `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py`: exit 0, 12 passed.
- `tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py`: exit 0, 8 passed.
- `tests/unit/applications/test_ecs_x_posture_host_planner.py`: exit 0, 7 passed.
- `tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py` (changed by 1708): exit 0, 6 passed.
- Red, PR 1717: reverted `host_orchestration_planner_classifier_wiring.py` and `host_orchestration_environment_resolution.py` to `8120018b3^` -> 7 failed, all `TypeError: HostOrchestrationPlanningSpec.__init__() missing 1 required positional argument: 'production_mode'` (the contract/field is part of the test). Behavioural red: `sed` mutation `production_mode=spec.production_mode` -> `False` in `resolve_task_planner` -> `AssertionError: assert 'ecsx_host_dev_agent' == 'ecsx_host_prod_agent'`, `assert False is True` (planner posture), 4 of 7 failing. Restored.
- Red, PR 1715: reverted `coordinator.py` to `933af5845^` -> 7 failed, 1 passed (`AttributeError: ... no attribute 'production_mode'`, `TypeError ... unexpected keyword argument`). Behavioural red: mutation (`find_by_capability(... production_mode=False)`, production check off) -> `assert 'ecsx_h_dev' == 'ecsx_h_prod'`, `assert True is False` (non-routable accepted), `DID NOT RAISE HandoffValidationError`, 3 failed. Restored.
- Red, PR 1708: reverted `graph_executor.py`, `nexus_loop.py`, `planning/`, `retry_engine.py` to `6ea648946^` (both test files run together) -> failures include `assert 'ecsx_dev_agent' == 'ecsx_prod_agent'`, `assert 'ecsx_dev_agent' not in [...]` (retry picks the refused agent), `assert {False} == {True}` (the probe sees the planner built without posture), `TypeError: TaskPlanner.__init__() got an unexpected keyword argument 'production_mode'`. Restored; `git status` clean after each step.
- The tests carry the three corrections, with the caveat that PR 1715 and 1717 revert to a signature error under a whole-file revert; the mutation runs show the behavioural assertions too.

### Attempts to break it

Missing posture (`TaskPlanner()`, `RetryEngine(reg)`, `HandoffCoordinator(reg)`): lab behaviour, unchanged. Contradictory posture: POS-3. `set_retry_policy` twice keeps posture (scratch `test_set_retry_policy_keeps_posture`, passes). Planner with only non-routable agents: POS-5. A production planner given an explicit non-routable `agent_id` in the task context was not shown to be filtered (my scratch printed a routable id; I did not confirm which field the planner reads, so I make no claim).

### Regressions

Non-production and posture-less callers: defaults are `production_mode=False` and the lab paths are `registry.find_by_capability(capability, production_mode=False)` and `list_agent_ids()`, the same calls as before. `_agent_for_capability` changed from `staticmethod` to instance method; the only callers are inside `TaskPlanner` (`git grep`). `HostOrchestrationPlanningSpec` gained a required field without default: the only in-tree constructor is `host_orchestration_environment_resolution.py:80` (plus the test); an out-of-tree constructor would break, which is intended by the test `test_planning_spec_cannot_be_built_without_the_posture`. `nexus_llm_plan_builder`/`nexus_plan_bridge` now read `fallback.production_mode`, so a non-`TaskPlanner` fallback object without the attribute would fail; the type is `TaskPlanner`.

### Result: ACCEPTED WITH FINDINGS (POS-1 Medium, POS-3 Medium, POS-2/4/5 Low)

---

## Subject 3 - b1d6fa20b (PR 1725), residual A-07 of ECS-S5-13

### Defect (from `git show b1d6fa20b^`)

The LKW host mounts `ManagedWorkspaceSyncRuntime` with a `DocumentStoreTaskWorker` thread (started in the app lifespan, `workspace_routes.py:951`), but `app.state.queue_active_work_sources` was not set, and `run_local_workspace_hosted_application` passed no `active_work_controller_factory`. The hosted shutdown executor (`intergrax/hosting/shutdown.py`: stop intake, drain, cancel, flush) therefore saw zero active work: a claimed sync task could be abandoned when the server stopped, and nothing closed intake first. (dispute_sim and legal had this since #1360.)

### Does the fix close it at the source

Yes for the hosted foreground path. `workspace_routes.py:742` registers `(sync_runtime.worker,)` when the mount owns the runtime; `runtime.py` calls `on_app_built(app)` right after the app is built (also on a restart); `foreground.py` captures the app and passes `active_work_controller_factory=lambda: DeferredAppActiveWorkController(lambda: built.get("app"))`, which resolves the sources at call time. `DocumentStoreTaskWorker` implements `stop_intake`, `in_flight_count`, `wait_idle`; the intake check and the claim slot are taken under one lock (`colocated_worker.py:_drain_if_open`), so a claim cannot start after `stop_intake` returns.

### Other paths found

- LKW-1 (Low): registration is inside `if sync_runtime is None:` (`workspace_routes.py:733-742`). A caller that injects `sync_runtime` (only `model_runtime_proof/runtime.py:259-283` in-tree; not the hosted path `host/factory.py:324`) gets `lkw_managed_workspace_sync_runtime` set (line 1047) but no active-work source. Correction: set `queue_active_work_sources` for the injected runtime as well, or document that an injected runtime is owned by its caller and register it there.
- LKW-2 (Medium, depth not verified): other owned workers. The optional Slack companion (`slack_companion/companion.py:629-640`, wired at `host/factory.py:496-500` when `slack_companion_enabled`) is started and stopped by the app lifespan only; it is not an active-work source, so a hosted shutdown does not drain it. The artifact retention schedule (`host/artifact_retention.py:158`) belongs to the separate background worker process (`background_worker_main.py`), not to the hosted API process. I did not trace what the companion does with in-flight Slack events at shutdown. Correction: either register the companion as a source or record in `ECS-S5-13/EVIDENCE.md` that it is out of the drain and why.
- LKW-3 (Low, pre-existing, not introduced by 1725): `active_work_count()` over-reports by one while a task runs (observed 2 for one running job). `colocated_worker.py:319` adds a claim slot (`_in_flight += 1`) in `_drain_if_open` that is held for the whole `drain_once`, and `:186` adds `len(claimed)` again. Shutdown correctness is unaffected (idle means zero), but `active_work_before/after` in the shutdown record is inflated. Correction: count the claim slot only until `claim_pending` returns, or document it.
- Cancellation is cooperative by design (`background_tasks/active_work.py` header): a handler that ignores cancel keeps the count above zero and the shutdown is recorded forced. Not a defect; see the real-server result below.

### Tests (named individually)

- `applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py`: exit 0, 4 passed (3.1 s).
- `applications/local_workspace_application/tests/hosting/test_hosted_foreground.py` (changed by 1725): exit 0, 8 passed (16 s).
- Red: reverted `hosting/foreground.py`, `hosting/profile.py`, `hosting/runtime.py`, `serving/workspace_routes.py` to `b1d6fa20b^` -> exit 1, 2 failed 2 passed: `KeyError: 'queue_active_work_sources'` / `AttributeError: 'State' object has no attribute 'queue_active_work_sources'` (registration) and `assert False where False = callable(None)` (no controller factory handed to `run_hosted_application`). Mutation of the registration line only (`app.state.queue_active_work_sources = ...` -> `pass`) -> 1 failed, 3 passed (the registration test). Restored; tree clean.
- Gap: the two drain tests that exercise stop/drain/cancel use a `SimpleNamespace` app, and the foreground test replaces both `build_local_workspace_hosted_profile` and `run_hosted_application` with fakes. Nothing in the committed tests runs a real server or the hosted engine.

### Real uvicorn shutdown (scratch, feasible, run)

Feasible without Docker or external services: a real `uvicorn.Server` on `127.0.0.1` (free port), the real `mount_managed_workspace_routes` app with its own lifespan, in-memory document store, and the real `DeferredAppActiveWorkController` resolving the sources from the real `app.state`. `.tmp/ecs-x-prodv/test_scratch_uvicorn_drain.py`, command `python scripts/hooks/igx_bounded.py run --name ecs-x-prodv2 --limit 300 -- uv run pytest ...` -> exit 0, 2 passed (17.5 s). Observed:

- Graceful: a claimed task runs; `stop_intake` called twice; a job enqueued during the drain stays PENDING over several poll intervals; `wait_for_idle` returns after the handler is released; the first task is SUCCEEDED; `cancel_active_work` called twice without error; `should_exit` stops the server and the lifespan ends the worker thread (`worker thread ended`).
- Worker ignores cancel (handler held 6 s): after `cancel_active_work` the count stays above zero and the task stays RUNNING (forced shutdown, as designed); after `should_exit` the server thread ended after 5.7 s once the handler returned, the worker thread not alive. The server exit is bounded by the worker's `stop(timeout 10 s)` in the lifespan.

Limit: this drives the controller by hand in the order of `HostedApplicationShutdownExecutor`; it does not run `run_hosted_application` with the real hosted engine, the strict `ProductionProcessComposition` or the LKW hosted profile. That path is not verified (see below).

### Regressions

`on_app_built` defaults to `None` on the profile, factory and runtime; the controller factory is only passed by `run_local_workspace_hosted_application`. Non-hosted LKW (`host/factory.py` used directly, the background worker process) is unchanged; the extra `app.state` attribute is inert there. The hosted foreground now closes intake and waits for claimed sync tasks before the server stops, which adds shutdown time bounded by the shutdown policy. The diff also reformats imports and edits `ECS-S5-13/EVIDENCE.md`; I did not verify the V2-2/V2-9 record fixes or the `vendor_knowledge` disposition text.

### Result: ACCEPTED WITH FINDINGS (LKW-2 Medium, LKW-1 Low, LKW-3 Low)

---

## Commands and exit codes (all from the verifier worktree)

| Command (abridged) | Exit |
| --- | --- |
| `git fetch origin development`; `git switch -C ecs-x-prodv origin/development` | 0 |
| `git merge-base --is-ancestor <sha> HEAD` x5 | 0 each |
| `uv run pytest ...test_dist_scale_x_worker_dsn_not_in_argv.py` (green) | 0 (10 passed) |
| same after reverting 13 files to `4a143eb83^` | 1 (9 failed, 1 passed) |
| four posture test files, one command each (green) | 0 each (12, 8, 7, 6 passed) |
| posture red runs (3 reverts, 2 mutations) | 1 each, restored |
| `test_hosted_sync_runtime_drain.py`, `test_hosted_foreground.py` (green) | 0 (4, 8 passed) |
| drain test after reverting 4 files / after mutation | 1 (2 failed) / 1 (1 failed) |
| scratch `test_scratch_posture.py` | 0 (6 passed, behaviours printed above) |
| scratch `test_scratch_uvicorn_drain.py` via `igx_bounded` | 0 (2 passed) |
| scratch `dsn_child_check.py` via `igx_bounded` | 0 |

## Not verified

- The full hosted path of PR 1725 (`run_hosted_application` with the real engine, a strict `ProductionProcessComposition` and the LKW hosted profile) under a real server; only the real uvicorn server with the registered worker and the real controller was run.
- The Slack companion shutdown behaviour (LKW-2) and what happens to a production planner step with `agent_id=None` downstream (POS-5).
- The `ECS-S5-13/EVIDENCE.md` record edits of PR 1725 (V2-1 disposition, V2-2, V2-9) and the `vendor_knowledge` "no production caller" claim.
- Live PostgreSQL runs of the qualification workers (no database available; the DSN tests use fakes and a refused loopback port).
- Whether a production `TaskPlanner` filters a task-supplied `agent_id`.
- No broad suites were run (Operator-mode and CI); only the named files above, once when green, plus the red runs.
