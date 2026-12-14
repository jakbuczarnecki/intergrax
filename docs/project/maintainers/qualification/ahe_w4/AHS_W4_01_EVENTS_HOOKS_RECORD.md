# AHS-W4-01: experience identity, lifecycle events and hook dispatch

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W4-01; contract C-PROD; evidence V-PROD). Sources: roadmap 7.4 and 7.5, section 1.2 stages, AHI-ADAS-50.x.

This record issues no qualification, certification or acceptance verdict. Scope is LAB only: XP-03 and W7D-7 consent is LAB-only, so nothing here is a production claim. Memory publication stays with AHS-W4-02.

## Binding

- Base: `origin/development` at `1fc8d5dff`. New files only; no strategy file, specification, governance, workflow or goal-engine file changed.
- Product code: `intergrax/runtime/adaptive/agent_design_search/experience_record.py`, `intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py`.
- Tests: `tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py` (34 tests, one pytest run, passed).
- Tier boundary: `intergrax/` imports only `intergrax/` modules.

## Reuse

- Event bus: `RuntimeEventBus.record` carries every stage event as a `RuntimeEvent` of type `DOMAIN_SIGNAL`, kind `platform.adaptive.agent_design.stage.<stage>.<status>`. No new event system and no change to the platform kind catalogue.
- Hooks: the stage runner reuses `AgentDesignHookRejection` (short reason code only) and `AgentDesignHookVerdict` from `hooks.py`. The existing `AgentDesignHookDispatcher` is unchanged.
- Identity: `AdasExperienceReference.experience_id` (sha256 over canonical JSON of scope, search, candidate, lineage, configuration and evidence digests) is the record identity.

## Identity model (RM 7.4)

`AdasExperienceRecord` wraps the reference with the retained fields not in it: strategy, applicable conditions, failure modes, provenance references, freshness (`fresh_until`), confidence, limitations, retention days and deletion requirement. All are references or short codes; `confidence` is a float in [0, 1]; `grants_execution_permission` is always false. `experience_id` is deterministic for the same source search, candidate and evidence, differs across tenants and workspaces, and ignores the mutable retention metadata.

## Event catalogue

`AdasStage` has one member per stage of section 1.2 (baseline resolution through verification and rollback, 16 stages). Each stage emits `started`, then `completed` or `stopped`. An event carries stage, status, event id, timestamp, scope (tenant, workspace, objective, search run, optional candidate, baseline agent, task class, correlation, trace, actor), reference ids and an optional reason code. It has no payload field (`extra=forbid`); references must match a short identifier pattern, so free text is refused. A sink failure raises `AdasStageEventError` and the stage work does not start.

## Hook dispatch

Mandatory hooks run before the stage work. A fault, a rejection, a non-proceed verdict, an unsupported answer or a missing mandatory hook (for a stage declared mandatory) stops the stage; the work never runs and a `stopped` event with a reason code is emitted. Exception text is never recorded. An optional hook fault is recorded and does not stop the stage. Work that fails, or returns non-reference outputs, stops the stage.

## Operator override and human review

A review hook returns approve, reject or defer. Approve only matters when the gate passed; on a failed gate the stage is rejected with `override_cannot_bypass_gate` and `override_ignored` is set. Reject, defer, a review fault or a missing review hook on a review stage stop the stage. Review runs after the mandatory hooks and cannot skip them.

## Acceptance witnesses

| Clause | Tests |
|---|---|
| Every stage emits its event, references only | `test_every_stage_of_a_lab_search_emits_events_on_the_runtime_bus`; `test_event_has_no_payload_field_and_requires_references_only`; `test_stage_events_carry_input_and_output_references`; `test_work_output_must_be_references_not_payloads`; `test_event_scope_carries_baseline_agent_and_task_class` |
| Failing mandatory hook stops the stage, fail-closed | `test_failing_mandatory_hook_stops_the_stage_and_work_never_runs`; `test_mandatory_hook_rejection_and_non_proceed_verdicts_stop`; `test_mandatory_hook_with_unsupported_answer_stops`; `test_missing_mandatory_hook_stops_the_stage`; `test_emission_failure_fails_closed_before_work`; negative: `test_optional_hook_fault_is_recorded_but_does_not_stop` |
| Identity deterministic, differs across tenants | `test_identity_is_deterministic_for_the_same_source`; `test_identity_differs_across_tenants_and_workspaces`; `test_identity_is_tied_to_search_candidate_and_evidence`; `test_record_rejects_invalid_section_7_4_fields` |
| Override cannot bypass gates | `test_review_approval_cannot_bypass_a_failed_gate`; `test_review_cannot_skip_mandatory_hooks`; `test_review_reject_defer_and_fault_stop_a_passing_gate`; `test_review_stage_without_a_review_hook_fails_closed` |

## Limits

Not wired into the production controller path (AHS-W2-06 owns that), and no Memory publication (AHS-W4-02). No statuses change by this record.
