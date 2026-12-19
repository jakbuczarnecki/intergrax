# AHS-W4-01: experience identity, lifecycle events and hook dispatch

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W4-01; contract C-PROD; evidence V-PROD). Sources: roadmap 7.4 and 7.5, section 1.2 stages, AHI-ADAS-50.x, RC-1.

This record issues no qualification, certification or acceptance verdict. Scope is LAB only: XP-03 and W7D-7 consent is LAB-only, so nothing here is a production claim. Memory publication stays with AHS-W4-02; the production controller wiring stays with AHS-W2-06.

## Binding

- Base: `origin/development` at `1fc8d5dff`. No strategy file, specification, governance, workflow or goal-engine file changed.
- Product code: `intergrax/runtime/adaptive/agent_design_search/events.py` (extended), `hooks.py` (extended), `experience_record.py` (new), `stage_lifecycle.py` (new, thin adapter).
- Tests: `tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py`, `tests/unit/runtime/adaptive/agent_design_search/test_events.py` (updated), `test_hooks.py` (unchanged, still green).
- Tier boundary: `intergrax/` imports only `intergrax/` modules.

## Reuse (no second event system, no second dispatcher)

- Events: the section 1.2 stages are added to the existing `AgentDesignEventType` catalogue as `agent_design.stage.<stage>.started|completed|stopped` (16 stages, 48 members). `AgentDesignEvent` gains two bounded fields, `references` (short identifiers, at most 64) and `reason_code` (`[a-z0-9_.-]{1,64}`); it still has no payload field (`extra=forbid`). `event_id` is typed `EventId` and checked with `validate_event_id`. The stage events are search-level (candidate optional).
- Bus: `RuntimeBusStageEventSink` is a thin adapter; it publishes the `AgentDesignEvent` through `RuntimeEventBus.record` as a `DOMAIN_SIGNAL` of kind `platform.adaptive.<event type>`. The 48 `agent_design.stage.*` members extend the section 17 catalogue (roadmap 7.5); the architecture document `ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` sections 16.1 and 17 are outside this task's edit authority and are not edited: the amendment is a tracked note for its owner. The execution phase is mapped per stage (`STAGE_PHASE`). The platform kind catalogue is unchanged.
- Hooks: the existing `AgentDesignHookDispatcher` is extended, not replaced. New points `on_stage` (`AgentDesignStageHook`) and `review_stage` (`AgentDesignReviewHook`) are optional: the existing points are dispatched only to hooks that implement them, so a hook with only the stage or review point passes `search_started`, `should_stop` and the rest; a legacy hook missing an existing point still fails closed. Hooks passed to the dispatcher are mandatory; `advisory_hooks` are recorded but never stop a stage.
- `AdasStageRunner` only orchestrates: started event, dispatcher stage point, work, dispatcher review, completed or stopped event. It owns no event or hook model.
- Identity: `AdasExperienceReference.experience_id` (sha256 over canonical JSON of scope, search, candidate, lineage, configuration and evidence digests) is the record identity.

## Identity model (RM 7.4)

`AdasExperienceRecord` wraps the reference with the retained fields not in it: strategy, applicable conditions, failure modes, provenance references, freshness (`fresh_until`), confidence, limitations, retention days and deletion requirement. All are references or short codes; wrong input types raise `ExperienceRecordError`; `grants_execution_permission` is always false. `experience_id` is deterministic for the same source, differs across tenants and workspaces, and ignores the mutable retention metadata.

## Fail-closed behaviour

- A mandatory stage hook that faults, rejects or answers wrongly stops the stage (verdict `STOP`); the work never runs and a `stopped` event with a bounded reason code is emitted. A stage declared mandatory without a mandatory hook stops with `mandatory_hook_missing`. Exception text is never recorded.
- Review: approve, reject or defer. Only an approval of a passed gate proceeds; on a failed gate the stage is rejected with `override_cannot_bypass_gate`. Reject, defer, a fault, a garbage answer, or a missing reviewer on a review stage stops the stage. Review runs after the mandatory hooks and cannot skip them.
- Reason codes: an invalid code never raises a raw validation error. The `stopped` event is still emitted with the safe code `invalid_reason_code`, then `AdasStageEventError` is raised. A failed emission, or an invalid reference, raises `AdasStageEventError` before the work starts.

## The 16 stages in a real LAB search

The witness `test_every_stage_of_a_real_lab_search_emits_its_event_with_references_only` pins the 16 stages as an explicit list and drives the real W1 `AgentDesignSearchController` with test-owned ports (LAB root port, in-memory archive, LAB evaluator). The stage-event context comes from the search under test (tenant, workspace, objective, task class, the run id pinned through the controller's uuid source, and the candidate id once a candidate exists; the event model has no workspace field). Test-owned taps run the real component calls as stages: baseline resolution and candidate validation (static gate), baseline and experimental execution (root port, async), candidate proposal (strategy), evaluation and selection (evaluator). After the run, evidence archival, experience qualification (`derive_experience_reference` over the sealed bundle) run on the real artifacts and the `AdasExperienceRecord` is built from them. Nine stages complete.

Seven stages are not completed (six are not performed by the W1 LAB search; publication writes nothing) and are emitted as `started` then `stopped` with an explicit bounded reason, never as a PASS: experience retrieval (`lab_retrieval_not_wired`, AHS-W4-03), experience publication (`lab_no_memory_write`: nothing is written to Memory, AHS-W4-02), diagnosis (`lab_diagnosis_not_in_w1`), composition and composite re-evaluation (`lab_not_in_w1_search`, W2 search), promotion and verification and rollback (`lab_no_promotion`). Every event is checked to carry exactly the `AgentDesignEvent` fields, tenant, baseline agent, task class and reference identifiers without spaces.

## Acceptance witnesses

| Clause | Tests |
|---|---|
| Every stage emits its event, references only | `test_every_stage_of_a_real_lab_search_emits_its_event_with_references_only`; `test_stage_events_use_the_existing_catalogue_and_carry_references_only`; `test_each_stage_maps_to_three_catalogue_members_and_a_phase`; `test_work_output_must_be_references_not_payloads`; `test_invalid_input_reference_fails_closed_before_work`; `test_event_type_is_the_section_17_set_plus_the_section_1_2_stage_events` and `test_event_references_and_reason_code_are_bounded` in `test_events.py` |
| Failing mandatory hook stops the stage, fail-closed | `test_failing_mandatory_hook_stops_the_stage_and_work_never_runs`; `test_mandatory_hook_rejection_and_bad_answer_stop`; `test_missing_mandatory_hook_stops_only_the_mandatory_stage`; `test_emission_failure_fails_closed_before_work`; `test_invalid_reason_still_emits_stopped_with_a_safe_code_and_raises_the_domain_error`; negative: `test_advisory_hook_fault_is_recorded_but_does_not_stop`, `test_existing_hooks_without_stage_points_are_unaffected` |
| Identity deterministic, differs across tenants | `test_identity_is_deterministic_for_the_same_source`; `test_identity_differs_across_tenants_and_workspaces`; `test_identity_is_tied_to_search_candidate_and_evidence`; `test_identity_ignores_mutable_retention_metadata`; `test_record_never_grants_permission`; `test_record_rejects_invalid_section_7_4_fields`; `test_record_wrong_types_raise_the_domain_error` (the `ExperienceRecordError` wrong-type paths). Dropping `tenant_id` from the hash fails the tenant case. |
| Override cannot bypass gates | `test_review_approval_cannot_bypass_a_failed_gate`; `test_review_cannot_skip_mandatory_hooks`; `test_review_reject_defer_fault_and_garbage_stop_a_passing_gate`; `test_review_stage_without_a_reviewer_fails_closed` |
| Hook receives a copy; stage-only hooks do not break existing points | `test_hook_receives_a_copy_of_the_context_and_the_references`; `test_stage_only_hook_does_not_break_the_existing_dispatcher_points`; `test_legacy_hook_missing_an_existing_point_still_fails_closed` |

## Limits

Not wired into the production controller (AHS-W2-06) and no Memory publication (AHS-W4-02). No statuses change by this record.
