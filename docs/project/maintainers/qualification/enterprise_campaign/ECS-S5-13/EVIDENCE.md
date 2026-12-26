# ECS-S5-13 - EQO-W2-12 verification (record-2 residua)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-13). Evidence V-RUN, V-DSP. ECS-S5-01: nothing is REUSED, tests re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-12): "merge or exact blocker each". Residua (from `EQO_W2_TRAIN_VERIFICATION.md` row W2-12): F-1, B3, B4, F-4, F-5.

## Per-residuum result

All commits are ancestors of `origin/development` (exit 0).

| Residuum | Commit(s) | Test | Disposition |
|---|---|---|---|
| F-4 (T-IGX-043-N, NT-FC1-26 case 2) | `3e7bb5773`, `08efdc7d6`, `6b2273c10` | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | merged, tested |
| B3 (OTLP composition) | `ea1e7407d`, `ecf45eb76`, `1de7e69ea` | `test_fc2_otlp_composition_fail_closed.py` (ECS-S5-08 run, 151 passed), `test_ec_v3_w02_otlp_fail_closed.py` | merged, tested |
| B4 (sandbox composition) | same | `test_fc2_sandbox_composition_fail_closed.py` (ECS-S5-08 run), `test_ec_v3_w02_sandbox_fail_closed.py` | merged, tested |
| F-5 Parts A/B (T-IGX-051-N) | `fb5b472e6`, `48d8c3117` | `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py`, `tests/unit/applications/test_ac4_phase9_production_composition_e2e.py` | merged, tested |
| F-1 Part D (EX-D1-07, durable projection CAS) | `171e7110d`, `7ff094a24` | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` (ECS-S5-10 run, 23 passed) | merged, tested |
| F-1 recovery residuals WL-K1-A-05..07 | none found on `development` | none | exact blocker below |
| F-5 strict-root supply residuals WL-K1-C-03..04 | none beyond 051-B amendment A1 (see ECS-S5-12) | none | exact blocker below |

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py tests/unit/applications/test_ac4_phase9_production_composition_e2e.py tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q` |
| Exit | 0 |
| Counts | 60 passed, 0 failed, 0 skipped (11.2 s) |

## Exact blockers

The WBS marks W2-12 as `WAIT_FOR_OPERATOR|D`. The merged slices above are verified; the two open residual code batches (WL-K1-A-05..07 for F-1, WL-K1-C-03..04 for F-5) have no commit on `development` and need a ticket and an Operator or owner decision to write them; this instance takes no such decision. Inputs missing: an approved ticket for each batch.

## Dispositions

Routed findings: none (`-`).

## Result

Partly met: five of seven residua merged and tested; two residua carry the exact blockers above.

## Correction 2026-12-12 (ECS-S5-13-RES)

Supersedes the two "none" rows of the residuum table, "Exact blockers" and "Result" above; earlier text is kept as recorded. "An approved ticket for each batch" was not a valid blocker: the Operator's order authorises the work and tickets are reference only.

| Residuum | State | Evidence |
|---|---|---|
| A-05 (Q-RC-01) | delivered earlier | `58e35789d` (#1359); `list_uncertain` / `resolve_uncertain` in the SQLite and PostgreSQL stores; reconciler composed in `runtime/long_running/wiring.py` only when `execution_terminal` is given; `test_ec_e2_scheduler_residuals.py` passed for SQLite, PostgreSQL contract test skipped ("qual infra unavailable"). A product host passing `execution_terminal` was not verified beyond `harness_host_auxiliary_wiring.py:74`. |
| A-06 (Q-RC-04) | closed by this change | Six producer sites carry the caller identity (`2f24e3782`); every call in those files must pass `identity=`. The two system retention ticks have no caller identity and are listed per call site (`file::function`) with reasons in `NO_CALLER_IDENTITY_SITES`; `test_rw_rec_08_every_production_enqueue_site_is_classified` refuses any other production `TaskRequest(` call, including a second one in those two functions or files. |
| A-07 (Q-RC-03) | delivered for the dispute_sim and legal hosts (#1360); the LKW host and the `vendor_knowledge` composition settled by ECS-S5-13-A07 (V2-1) | Mechanism: `ActiveWorkSource` / `BackgroundActiveWorkController` (`intergrax/background_tasks/active_work.py`), `DeferredAppActiveWorkController` and `active_work_controller_for_sources` (`intergrax/applications/_shared/queue_active_work.py`), `InFlightExecutionAdapter` and `QueueIntakeClosedError` (`intergrax/fastapi_core/execution/adapters/in_flight_adapter.py`, moved there by #1706; the earlier citation `queue_active_work.py:91-125` is stale, V2-2), `hosted_asgi_serving.py:373-377`, `queue_worker_wiring.py`; test `test_queue_worker_active_work_wiring.py`. LKW workspaces `sync_runtime.py` (a real host): before the change no hosted controller was passed (`hosting/foreground.py`) and the app registered no source, so the hosted drain did nothing; only the app lifespan called `ManagedWorkspaceSyncRuntime.stop()` (`worker.stop()`: close intake, join up to 10 s, result ignored), after the server stop began, on the event loop. Now the owned sync worker (a `DocumentStoreTaskWorker`, already an `ActiveWorkSource`) is registered in `app.state.queue_active_work_sources` (`serving/workspace_routes.py`) and `run_local_workspace_hosted_application` passes a `DeferredAppActiveWorkController` (`hosting/foreground.py`, `profile.py`, `runtime.py` capture the built app); the executor runs stop intake, drain, cooperative cancel before the runtime stop. A task over the grace period stays counted (shutdown recorded as forced) and is recovered at next start by `recover_interrupted_running` and `_on_interrupted` (connected source: durable requeue; other: operation `FAILED`, `interrupted_by_host_restart`). Tests: `applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py` (the wiring cases fail without the change). `intergrax/runtime/vendor_knowledge/sync_runtime.py` (`build_vendor_knowledge_sync_runtime`): disposition no production caller, no wiring added; `git grep` finds only the package export (`vendor_knowledge/__init__.py`), tests and qualification fixtures. A host that composes it must register `runtime.worker` in `queue_active_work_sources` (note, not a claim). |
| C-03 (K1-C B3) | delivered | Strict-root refusals are covered per root (table below), so no extra composition test file was added. EX-D1-02, FRZ-SEC-06, EX-D6-02 and EX-D6-03 delivered earlier. |
| EX-D1-01 | closed by this change | Revision build, revision admission and the strict serving admission without an application composition re-verify the attestation material stored with each enabled installation (`test_sup_01e` to `test_sup_01h`: withdrawn or replaced publisher key and tampered signature refused). The strict serving path verifies against `publisher_keys` of the Operator trust file, a required entry; the file is re-read on each resolution, and the key values are an Operator input at deployment. Recorded limit: an installation that stores no material is not re-checked for it (`test_sup_01i`; RES-AB-5 of T-IGX-051-N, Q-AB-10 "install and upgrade only"); refusing it would stop installations admitted before enforcement. The idempotent install replay is also not re-verified (same residual). |
| F-D5-12 | closed by this change | `_resolve_observation` answers an absent and a foreign observation id with the same `OnlineEvaluationObservationUnavailableError` (`test_sup_13b_existence_oracle_closed[memory|file]`). |
| EX-D1-04 (read side) | verified, no change | `test_sup_03a_revoked_without_target_stops_serving` asserts that admission refuses after the serving stop. |
| D6-09, EX-D8-01 | delivered earlier | `plan_context_invocation.py` and `rag/service.py` fail closed; `queue_worker_wiring.py` composes `schedule_artifact_retention_sweep`. |
| EX-D1-03 | NOT_COMPOSED, dispositioned | `AFS_NOT_COMPOSED_REACHABILITY_RECORD.md`; composing it needs publisher keys and a revocation feed (K1-C E3). |

| Strict root | Refusal test |
|---|---|
| `ProductionLifecycleLauncher` | `test_sup_05e` (admission not composed), `test_sup_02b` (revoked digest) |
| `ReferenceProductionLifecycleLauncher` | `test_reference_launcher_trust_admission_enforced.py`, `test_sup_02c` |
| Strict serving launcher | `test_sup_02d` (lab trust), `test_sup_01g`, `test_sup_01h` (attestation), `test_gca_strict_serving_trust_admission.py` |
| `build_harness_host_runtime` security configuration | `test_rw_supply_host_strict_security_composition.py` |
| Environment wiring: plugin provenance, installed digest | `test_rw_supply_defense_plugin_provenance_required.py`, `test_rw_plg05_strict_composition_installed_digest.py` |

### Open blockers (Operator decisions not given)

| Decision | Rows | State and input needed |
|---|---|---|
| K1-C E4 (owner Operator) | EX-D6-01 / F-D6-02: "no product caller of `resolve_security_audit_trail_wiring`". D1-R017: "Only a lab in-memory trail"; wanted "Durable sink or stated host duty". | Open. A chosen durable audit backend with external anchor, or an accepted "stated host duty" text. |
| K1-C E5 (owner Operator) | D6-11: "tenant-less resource open". The open rule is `intergrax/runtime/security/tenant_scope.py:31-32` (`if resource is None: return True`): a resource without a tenant is allowed for any request tenant, whatever `allow_unscoped` is; `allow_unscoped` only governs the case where both sides are tenant-less. `defense_plugin.py:101` passes `allow_unscoped=True`, but flipping it does not close D6-11. | Open (the behaviour is unchanged by this record). The tenant-less rule; K1-C recommends deny unless explicitly declared global. |

### Test run

Offline, on the final code of this change: 269 passed (changed tests, direct tests of the touched modules, strict-root refusal files, admin service, package trust, attestation verification, emergency revocation, AC4 composition, strict serving wiring gate); `--extra vector-chroma`. The PostgreSQL contract test was not run.

### Result

A-05, A-06, C-03, EX-D1-01, F-D5-12 and EX-D1-04 are met within the limits stated above; A-07 is met for the dispute_sim, legal and LKW hosts; the `vendor_knowledge` composition has no production caller (disposition recorded above). Not met: E4 rows (EX-D6-01, D1-R017) and E5 row (D6-11).

## D6-11 and OPD-103, 2026-12-26 (ECS-S5-13-D6-11)

Made by the implementer. Not an independent review and not an acceptance. It supersedes the statement above that the
E5 row (D6-11) is open, within the limits below. Decisions: OPD-101, OPD-103.

- Revision: product and test changes `ff56e98fb30dbc7209654c7a1704db28ca4c6138`, `1eee6571bd` and `2b9088e2b6` on branch `ecs-s5-13-d6-11`
  (base `ec-integration` `ac8ff93c4b`).
- Rule: a request with a tenant on a resource without a tenant is denied unless the subject declares
  `resource_is_global` (typed, default false); a declaration on a tenant resource is denied.
- Inventory: `D6_11_TENANTLESS_FLOW_INVENTORY.md` (11 constructions; no legitimately global production flow;
  `llm_hook_context`, which has no production caller, stays denied).
- Producers outside the security modules that now supply the owner tenant: `uaep_executor.py`,
  `context_manager.py`.
- Red first, unchanged product, five test files: exit 1, "11 failed, 17 passed, 1 error" (the error is the import of
  the not yet existing `tenant_scope_denial_reason`). Failed: the adversarial matrix, both producer tests, seven task
  intake cases and the CTRL-X intake allow and deny test.
- OPD-103: `test_controller_without_owner_accounting_reserves_and_settles_through_the_default` passes (exit 0). With
  the default in `search_controller` replaced by `None` in a temporary local edit it fails (exit 1,
  `'failed' == 'completed'`); the edit was reverted and `search_controller.py` is unchanged.
- Graph context block (second change commit `1eee6571bd`): the graph path ignored the `BEFORE_CONTEXT_BUILD` and
  `AFTER_CONTEXT_BUILD` results, against `CONTEXT_ENGINEERING_extended_depth.md` ("BLOCK stops assembly"). It now
  applies the UAEP hook guard; the node ends failed with the reason, in the first build and in a revision rebuild.
  `_build_agent_context_core` does write the shared context (`ensure_shared_context`), so the BEFORE hook now runs
  ahead of it. `MODIFY` stays ignored on this path, as before. Red first on the unchanged product
  (`test_context_manager_hook_block.py`, `test_graph_executor_context_block.py`): exit 1, 5 failed, 4 passed. After the
  change: exit 0, 9 passed.
- Line pins (third change commit `2b9088e2b6`): the second commit moved three line-pinned wire calls of
  `context_manager.py` by two lines and `test_compat_x_rp4_pin_negatives.py` failed (4 failed, 218 passed in that run
  at `e4fbb6e62f`). The AFTER hook call was shortened; the pins and the pin file are unchanged.
- Runs at the final test commit `54eb56599a`, all exit 0:
  - security, hooks, application security and harness wiring, CTRL-X r1 to r3_r2, PDC-X `test_xd06_provider_boundary`,
    nexus loop security wiring, `tests/unit/agents/test_uaep_executor.py`: 319 passed;
  - `tests/unit/runtime/nexus/context`, `nexus/execution`, `test_graph_executor_*`, `test_ue_11e_*`,
    `test_decision_orchestration_recovery.py`: 311 passed;
  - the three `search_controller` test files, `test_compat_x_inventory_gates.py`,
    `test_compat_x_rp4_pin_negatives.py`, TRACE-X `test_trace_x_p4_*`: 222 passed;
  - `test_compat_x_deprecation_r5_p0_gates.py`, `test_compat_x_deprecation_r5_shim_reconciliation_pure.py`,
    `test_compat_x_pdc_x_p7_repin_delta.py`, `test_ec04_compat_exact_delta_negative_controls.py`: 80 passed;
  - `tests/qualification/roadmap_replay_x`, one run per file: 397 passed (`ECS-S2-01/REPIN_11.md`).
- Ledger rows and their runs: `ECS-S2-01/REPIN_11.md`.

Residual limits: a hook with neither tenant keeps each caller's old behaviour; the inventory is a static search. Not
run: the full suites, `tests/unit/runtime` outside the files named, PostgreSQL contract tests, CI.
