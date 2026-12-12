# AFS-W3-18 / AFS-W3-19 closure record (RW-TENANT)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W3-18, AFS-W3-19)

Base: `origin/development` 5eb10df00 (AFS-W3-08 merged, #1433). Legacy refs: T-AF2-RW-TENANT, T-IGX-051-A, T-IGX-078-D.

## Acceptance: "tenant negative tests red at prefix, green after"

| Clause | Evidence |
|---|---|
| T-IGX-051-A landed | #1191 (a7982d375), review PASS @ 73b62da4b930a19e408e153d8f1b5f68581b5dd7 (`governance/tickets/T-IGX-051-A.md`, recorded by c08c7a879). The ticket still reads `plan_approved` / "Product wave not closed"; this record does not edit it |
| FRZ-TEN-10 (NT-TEN-10-1/-2: missing or client-asserted tenant rejected, never `default`) | Run on this base: `uv run pytest -q` over `tests/unit/applications/` `test_serving_defaults_tenant_fail_closed`, `test_tenant_residuals_fail_closed`, `test_tenant_residuals_lab_scaffold_attestation`, `test_strict_task_routes_require_principal`, `test_checkpoint_introspection_tenant_fail_closed`, `test_rw_tenant_hosted_session_per_tenant`, `test_rw_tenant_online_evaluation_observation`, `test_rw_tenant_strict_unscoped_memory`, `test_ten_02_composed_host_tenant_isolation`, `test_wf_serving_tenant_fail_closed`, `test_wf_tenant_evaluation_fail_closed`, `test_research_run_request_missing_tenant_id_eqo_a4_027`: 115 passed. `uv run --extra mcp pytest -q tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py`: 5 passed (the default env lacks `fastmcp`; the extra is required). The serving schema fields are now required (`tenant_id: str = Field(min_length=1, pattern=r"\S")`) in the local workspace and attestation routers; the governed contractor and dispute sim schemas default to `None` and reject at the route. |
| Prefix red | See the section Red at prefix below. The earlier reference to `med1_red.log` (nodes 01h/01i) is not evidence for NT-TEN-10-1/-2 and is withdrawn. |
| TENANT-X gate (tenant SEC rows) | First run of `tests/qualification/tenant_x/test_tenant_x_*_fast.py`, `test_r4_call_site_scanner.py`, `test_tenant_x_final_r1_integrity.py`, `test_tenant_x_replay_carrier_reclassification.py`: 179 passed, **3 failed** (RED): the replay carrier delta gate found 875 class-field tenant carriers against the pin of 849 (26 unclassified, digest `d9e16401...`). |

## Defect repaired (RED then GREEN)

The 26 carriers are real tenant_id fields added after the 849 pin: 24 in `intergrax/runtime/adaptive/agent_design_search/` (ADAS), `AsyncTaskHandle` (`intergrax/applications/_shared/async_task_dispatch.py`, from #1191) and `RuntimeEventView` (`intergrax/runtime/events/transport_read.py`). Each is classified TENANT_SCOPED with a reason in `REPLAY_P7_ADDED_CLASSIFICATION`, the pin is raised to 875 and the ids digest re-pinned in `tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py`.

- RED: `test_real_data_has_no_violation`, `test_swap_with_unchanged_count_fails_through_the_digest`, `test_gate_helper_raises_on_a_wrong_digest` failed on the base.
- GREEN: the same three plus the `*_current_head.py` TENANT-X files and `test_tenant_x_final_r1_r1_integrity.py`: 50 passed.
- The swap-with-unchanged-count test remains the guard that a silent carrier swap changes the digest.

## Evidence per tenant SEC row (all at this base)

| Row | Evidence |
|---|---|
| FRZ-TEN-02 | `test_ten_02_composed_host_tenant_isolation.py` and the emitter gate `test_t01_runtime_event_tenant_propagation_emitters.py` (115 + 103 passed above) |
| FRZ-TEN-04, -05, -06 | `test_rw_tenant_strict_unscoped_memory.py`, `test_rw_tenant_hosted_session_per_tenant.py`; TENANT-X gate files (50 passed after the re-pin). No separate credential live behaviour is claimed (FRZ-TEN-06) |
| FRZ-TEN-07 | `test_event_id_persistence_semantics.py`, `test_rw_tenant_online_evaluation_observation.py`, `RuntimeEventView` classified |
| FRZ-TEN-01, -03, -08, -09 | covered only through the TENANT-X gate files and `test_nt_ten_red_first_probes.py` (3 passed); no dedicated negative test was run for them in this item |
| FRZ-TEN-10 | NT-TEN-10-1/-2/-3 and NT-WF-A07 below |

## Red at prefix (re-run in a detached worktree at the commit before each fix; HEAD test file copied in)

| Row | Test | Prefix commit | Result at prefix | Result at HEAD |
|---|---|---|---|---|
| NT-TEN-10-1 | `tests/unit/applications/test_nt_ten_red_first_probes.py::test_nt_ten_10_missing_or_invalid_tenant_must_not_silently_become_global_scope` (`uv run --extra mcp`) | be53ccff4 (parent of 62b0228f5) | FAILED: OnlineEvaluationObservation must declare tenant_id | passed (the file: 3 passed) |
| NT-TEN-10-1 (serving) | `test_serving_defaults_tenant_fail_closed.py` | c7a674189 (parent of 3278568fd, #1017) | FAILED: attestation, dispute sim and governed contractor runs without tenant (missing, empty, whitespace) not rejected | passed (in the 115) |
| NT-TEN-10-2 (client-asserted) | `test_rw_tenant_mcp_client_asserted_tenant.py` | 871b5ae95 (parent of 3379fb244) | collection error: `McpIdentityCompositionError` does not exist (red by absent guard, not an assertion) | 5 passed |
| NT-WF-A07 (LKW run route, missing tenant) | `tests/unit/applications/test_wf_serving_tenant_fail_closed.py` | 2675decd5 (parent of 44f5573f4) | FAILED: 3 assertions got HTTP 500 instead of a tenant rejection; the rest ImportError (`build_lkw_tenant_authority` absent) | 8 passed |
| NT-TEN-10-3 (AST detector) | new `tests/unit/architecture/test_nt_ten_10_3_default_tenant_detector.py` | the first detector version (a99cbc904) | seed with seven pattern kinds (including `.get("tenant_id") or "default"` and `(... or "").strip() or "default"`) (field default, `Field(default="default")` and `Field("default")`, argument default, keyword default, `or "default"`, conditional `"default" if x is None else x`, `.get("tenant_id", "default")`): the earlier detector fails the seed and the live-tree test (RED) | 4 passed |
| NT-TEN-10 (tool inputs) | new `tests/unit/tools/providers/test_tool_input_tenant_required.py`: 12 input models x missing, `""`, `"   "` (36 rejection cases) plus 12 acceptance cases | `origin/development` contracts (5eb10df00) | 36 failed (default tenant accepted), 12 passed | with `min_length=1` only (a65365a47): 12 failed (the blank case); with `pattern=r"\S"`: 48 passed |

NT-TEN-10-3 on the live tree (`intergrax/`, `agents/`, `applications/`, no tests) first found 12 hits in the three tool contracts (vector_store 4, notify 6, cloud_platform 2) plus the router and qualifier conditional fallbacks that the first detector missed. Product fixes: `tenant_id` is now a required, non-empty field (`Field(min_length=1, pattern=r"\S")`, so a blank value is rejected too) in those 12 tool input models, and `vector_store_health` passes the caller tenant on. Targeted tests of the touched tools (cloud_platform, notify, vector_store, t9/t10 catalog, scheduled notification binding) were updated to pass an explicit tenant and pass. The remaining 7 findings in 6 files are an allowlist keyed by path, kind and exact count, with a reason each and a test that a new default in a listed file fails the gate: `agent_platform_admin_routes.py` (local-dev bypass), `request_identity_spine.py` (2, only when `tenant_required` is False), `routing_profile.py`, `video_smart_loader.py`, `runtime/interactions/router.py` (unbound intake: the tenant may come from the verified payload; a fail-closed change needs adapter work, a trial rejection broke the signed Teams intake test), `agents/model_routing_qualifier/steps/model_routing_job.py`. FRZ-TEN-10 is therefore closed for serving schemas and tool input contracts, and open (allowlisted) for those six files.

## AFS-W3-19 per row (T-IGX-078-D, FRZ-TEN-02 / FRZ-TEN-07)

| Row | Test | Prefix commit | Result at prefix | Result at HEAD |
|---|---|---|---|---|
| FRZ-TEN-02 | `test_t01_runtime_event_tenant_propagation_emitters.py` | a0598ba3e (parent of 960205aaa) | FAILED: the gate still lists the missing emitter `intergrax/agents/uaep.py` | passed |
| FRZ-TEN-07 | `tests/unit/runtime/events/test_event_id_persistence_semantics.py` | 5fe00c793 (parent of 6d1670b23) | collection error: `EVENT_ID_OWNERSHIP_SCHEMA_V1` does not exist (red by absent contract, not an assertion) | passed |

The mixed NT-TEN-07 probe `test_nt_ten_07_mcp_client_asserted_tenant_identity_must_fail_closed` already passed at be53ccff4, so it is not a red for TEN-07. All commands used a throwaway detached worktree, removed afterwards. Both TEN-07 and NT-TEN-10-2 reds are by absent symbol; a behavioural red for them was not reproduced.

- Plan Verification command (`uv run pytest -q tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py tests/unit/scripts/test_check_runtime_event_tenant_propagation.py tests/unit/runtime/events/test_event_id_persistence_semantics.py tests/unit/runtime/kernel/test_step_kernel.py`): 103 passed, including `test_nt_t01_a4_006_seeded_emitter_without_tenant_is_reported`.
- Independent review: `governance/tickets/T-IGX-078-D.md` records `Review: PASS @ 6897ec8a1e55ffdbe6f24ca76dfff03694c722c8` (reviewer session cli_7225a3da-68e8-4b7a-a752-45e5f74d0687, #1333). Predecessor T-IGX-051-A is landed (above).
- Per-row RED/GREEN: the seeded-emitter negative node is the RED case of the gate; its GREEN is the run above. The event tenant carrier `RuntimeEventView` is classified in the TENANT-X gate by this change.

## AFS-W3-19 re-verification on the integrated branch (development 13923c024)

The emitter gate listed only two files, while 25 other source files build `RuntimeEvent`. Scanning them found 7 constructions without `tenant_id`: 1 in `RuntimeExecutionContext` (tool request and outcome events) and 6 in `context_skill_recording.py` (skill and context assembly events). Both are now stamped (request identity tenant; the active recorder tenant, or the assembly metadata tenant for the trim event) and both files are in `EMITTER_FILES`, so the gate covers them.

| Row | Test | Result at 13923c024 | Result with the change |
|---|---|---|---|
| FRZ-TEN-02 | `tests/unit/runtime/events/test_afs_w3_19_boundary_event_tenant.py` (tool boundary events, skill boundary event) | 2 failed, 1 passed (tenant `None`) | 3 passed |
| FRZ-TEN-02 | `test_t01_runtime_event_tenant_propagation_emitters.py`, `test_check_runtime_event_tenant_propagation.py` | passed | passed (gate now covers the two files) |
| FRZ-TEN-07 | `test_event_id_persistence_semantics.py`, `test_afs_w3_18_principal_tenant_behaviour.py` | passed | passed |

Run: the targeted files above plus `test_context_skill_recording.py`, `test_invoke_tool_runtime_events.py`, `test_step_kernel.py`, `test_trace_1b_identity.py` and the `ue_9b` gates: 162 passed. Residual: an event built with no request identity and no active recorder tenant stays `tenant_id=None` (not defaulted).

## Residuals

- The ticket lifecycle state line of T-IGX-078-D still reads `plan_approved`; this record does not edit it.
- FRZ-TEN-10 allowlisted residuals (six files) are open.
- Behavioural (non-import) reds for NT-TEN-10-2 and TEN-07 are open.
- Broad tenant suites were not run (test budget); only the targeted files above.
