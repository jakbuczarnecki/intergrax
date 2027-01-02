# AHS-W6-06 - ADAS-90 hardening matrix

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`
(numbering of the 90.x table; details in the ADAS plan satellite).

This record claims no PASS and no AHI-ADAS-90 obligation as closed or accepted.

The named tests passed at `153aab398c`, which differs from `a2badba478` by two qualification documents only: 272 tests
of the `agent_design_search` unit folder (the `test_ahs_w6_06_*`, W5-01, W2-01 static gate, search controller and
W4-04 wiring and feedback files) and 185 of `tests/unit/memory` (W6-05 grants, W4-05 quality, SQLite trusted experience
store). Red-green evidence per package: [`AHE_RED_GREEN_RECORD.md`](../AHE_RED_GREEN_RECORD.md).

Rows 90.5, 90.6 and 90.8, the shadow and data authorisation rows, the lifecycle row, D-4 and D-5 describe the
joined code at `40d60032c6` (`ahe-r2-join`); everything else is as of `153aab398c` and was not re-assessed. Export has
red commits (`16a50ed8bd`, `1e5c9b55c2`); the other AHS-W6-06 tests have none. Runs behind the updated rows: the
`test_ahs_w6_06_*` files passed at `617f6205a9`; the root execution port and full lifecycle files at `40d60032c6`;
the shadow and model-call reservation files ran later, at the qualification SHA
`8fb79b51f5`, inside R2 evidence u1 (ADAS unit folder, 1787 tests, 0 failures, 0 errors, 0 skipped, digest
`12e239cf81329c40`; [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](../AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md), finding N-5).

## States

- **evidence**: the named tests passed, within the stated limit.
- **deferral**: the part named is not met; reason and owner are in "Recorded deferrals".

Paths: `A` = `intergrax/runtime/adaptive/agent_design_search`,
`T` = `tests/unit/runtime/adaptive/agent_design_search`.

## Matrix

| Id | Obligation | Implementing code | Test | State |
|----|------------|-------------------|------|-------|
| 90.1 | Retention policy enforcement | Memory `ExperienceRetentionPolicy` and `compact` (`intergrax/memory`); `A/archive.py` (`AdasRetentionPolicy`, `plan_archive_removal`), `compact` in both archive backends, which requires the compaction authorization (`A/data_authorization.py`); `A/data_lifecycle.py` (`AdasDataLifecycleService.compact`: archive first, then stage records, search budgets, W2 store, trial journal, usage journal and the selection reports of the removed runs); `A/selection_report.py` (`purge_scope(only_search_run_ids=)`); `A/data_lifecycle_composition.py` (`compose_lab_adas_data_lifecycle`, explicit policy, no default period) | existing Memory experience tests; `T/test_ahs_w6_06_archive_retention.py`, `T/test_ahs_w6_06_data_lifecycle.py` | evidence: `test_compaction_removes_only_due_candidates_under_a_known_policy`, `test_compaction_removes_only_expired_runs_and_an_unknown_rule_keeps_the_data`, `test_retention_per_objective_compaction_and_legal_hold`. LAB composition only; deferral D-1. |
| 90.2 | PII/secret scanning | `A/secret_rule.py`, `A/static_gate.py`, `A/archive.py` (`require_secret_free`, both backends), `intergrax/memory/experience_quality.py` (`redact_request`), `A/evidence_export.py` (`redact_for_export`) | `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_search_controller.py` | evidence: `test_archive_never_stores_a_seeded_secret`, `test_seeded_secret_is_redacted_from_published_experience`, `test_export_redacts_secrets_and_pii_but_keeps_digests`, `test_sensitive_content_is_redacted_before_publication`. Credential formats on write; deferral D-2. |
| 90.3 | Legal hold | Memory `place_legal_hold` / `release_legal_hold` (need the administer grant, `intergrax/memory/trusted_experience_service.py`); ADAS `AdasDataLifecycleService.place_legal_hold` / `release_legal_hold` (control-plane decision, audited); the store pair on both archive backends (`A/archive.py`, `A/sqlite_archive.py`), which requires the authorization of that decision for that candidate | `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_ahs_w6_06_data_lifecycle.py` | evidence: `test_legal_hold_blocks_expiry_and_purge_until_released`, `test_purge_and_hold_survive_a_restart`, `test_a_held_run_stays_whole_until_released`, `test_a_refused_caller_changes_nothing`. A hold covers the candidate, its ancestors and their search runs. |
| 90.4 | Tenant deletion / purge | Memory `delete`, `purge_scope`, `compact` (administer grant); `AdasDataLifecycleService.purge` over archive, stage records, search budgets, W2 store, trial journal, usage journal and selection reports (`A/data_lifecycle.py`), each requiring the authorization of the decision (`A/data_authorization.py`), composed for the LAB by `A/data_lifecycle_composition.py` | existing Memory experience tests; `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w6_06_data_lifecycle.py`, `T/test_ahs_w6_06_archive_retention.py` | evidence: `test_purge_removes_one_scope_from_every_store_and_leaves_a_foreign_one`, `test_a_repeat_after_a_crash_between_stores_finishes_the_job`, `test_a_purge_keeps_the_candidate_of_an_unfinished_promotion`. LAB composition only; records of other owners are kept (see "Tenant purge coverage"); deferral D-1. |
| 90.5 | Cross-tenant isolation tests | archive, W2 store, budget store, stage records, run reports, trial journal, usage journal, experience port; experience retrieval and quality need a grant in the tenant and workspace (`intergrax/memory/trusted_experience_service.py`); the LAB composition names its callers explicitly (`A/lab_experience_composition.py`) | `T/test_ahs_w6_06_isolation.py` (`test_experience_retrieval_needs_a_grant`), `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w4_04_composed_wiring.py`, `T/test_ahs_w4_04_feedback.py` | evidence: `test_ahs_w6_06_isolation.py` (`test_archive_port_refuses_foreign_scope` and the store, report, journal and export cases, `test_experience_retrieval_needs_a_grant`), `test_a_grant_covers_only_its_tenant_and_workspace`; at the root execution port `tests/unit/runtime/task/test_root_execution_port.py` (`test_a_request_of_another_tenant_than_the_bound_governance_identity_is_refused`, `tenant_mismatch`; the check applies when a governance identity is bound). A refused recall is recorded as `experience_read_not_authorized`. `SelectionReport` rows without a workspace are served to none. |
| 90.6 | Budget exhaustion tests | `A/search_envelope.py`, `A/search_budget_store.py`, `A/experiment_budget.py` | `T/test_ahs_w5_01_budget_enforcement.py`, `T/test_ahs_w5_01_durable_report.py` | evidence: `test_batch_that_exceeds_the_token_envelope_dispatches_nothing_and_keeps_its_slots`, `test_fifth_arm_is_refused_when_the_envelope_is_fully_charged`, `test_unknown_accounting_blocks_admission_instead_of_reading_as_zero`. Assessor and comparator calls are reserved before dispatch on the W2 path (`A/model_call_accounting.py`, `T/test_ahs_w5_01_model_call_reservation.py`, `T/test_w2_model_call_accounting.py`). **Limit**: aggregate admission is atomic only within one owner instance, not across processes. |
| 90.7 | Static gate bypass tests | `A/static_gate.py` | `T/test_ahs_w2_01_static_gate.py`, `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py` | evidence: `test_seeded_violation_is_rejected_with_structured_reason`, `test_violating_candidate_is_archived_and_never_dispatched`, `test_adversarial_candidate_is_rejected_by_the_static_gate`, `test_hostile_strategy_cannot_get_a_candidate_dispatched`, `test_unparsable_string_is_not_treated_as_safe`. |
| 90.8 | Evidence export | `A/evidence_export.py` (`export_search_evidence`): tenant and workspace scoped, redacted, digest bound, reads existing stores, with a budget section; caller `W2DesignSearchController.export_evidence` (`A/w2_search.py`), released only through `AdasDataOperationAuthorizer` (control-plane decision and audit, `A/data_lifecycle.py`); LAB composition `compose_lab_w2_search_controller(control_plane=, events=)` | `T/test_ahs_w6_06_isolation.py`, `T/test_ahs_w6_06_adversarial.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_ahs_w6_06_export_authorisation.py`, `T/test_ahs_w6_06_composed_export.py` | evidence: `test_evidence_export_is_scoped_and_digest_bound`, `test_export_of_an_archived_secret_does_not_carry_it`, `test_export_states_the_budget_section`. An export without a composed authorizer is refused. No operator surface calls the export; experience usage is not exported; the digest is not a signature; deferral D-6. |
| 90.9 | Security review checklist | checklist below | - | deferral D-7: the checklist below is written; no independent security review of it is recorded. |

## Archive retention rules

- `envelope.retention_policy` (and a bundle's `retention_policy`, when set) names a rule; `AdasRetentionPolicy`
  gives it the longest time a candidate's evidence is kept after its last write (snapshot, bundle or deployment
  state).
- A candidate expires only when every name is known, every schema version is known, every time is timezone aware,
  no deployment is shadow, canary or promoted, and no hold covers it. Anything else is kept.
- A candidate with a pending promotion operation or an activation without a recorded verification is kept
  (`A/data_lifecycle.py`, read from the promotion journal).
- Ancestors of a kept candidate are kept. `risk_class` is not considered.
- Removed candidate identities are tombstoned and cannot be written again.

## Tenant purge coverage

`AdasDataLifecycleService.purge` changes the archive first and then the stage records, search budgets
(`adas_search_budgets` and allocations, economic evaluations and reports), W2 store, trial journal, experience
usage journal and both selection report kinds. A failed store is named, the rest still run, and a repeat finishes
the job. Code `A/data_lifecycle.py`, test `T/test_ahs_w6_06_data_lifecycle.py`.

Kept, as records of another owner or as an audit record:

- budget accounting (`adas_budget_scopes`, `adas_budget_executions`, execution aggregate accounting);
- Memory trusted experience (purged through `purge_scope` of the Memory contracts, by an administer grant);
- promotion operation journal, activation verifications and agent registrations: the audit record of promotion
  and activation, which a compaction or a purge keeps;
- Governance approvals.

A promotion operation that never completes keeps its candidate: there is no cancel. A run that starts while a
store is being purged is not locked out.

## Promotion and activation

| Obligation | Implementing code | Test | State |
|------------|-------------------|------|-------|
| Complete audit record of promotion and activation | `A/promotion_bridge.py` (`AgentCandidatePromotionBridge`: one stage event per transition through `AdasStageEventSink`), `A/promotion_journal.py` (operation journal and activation verifications keyed by tenant and workspace; kept by compaction and purge), `A/promotion_composition.py` (`compose_lab_adas_promotion`, durable stores, LAB only) | `T/test_ahs_w6_01_single_promotion_path.py` to `T/test_ahs_w6_05_verification.py`, `T/test_ahs_w6_05_promotion_composition.py`, `T/test_w6_promotion.py` | evidence: the named files passed at `153aab398c` (see the red-green record). **Gap** (deferral D-1): no host calls `compose_lab_adas_promotion`, so no production path records it. |
| Promotion ports: isolation and authorization | `intergrax/runtime/adaptive/promotion_authority.py` (`AhiCandidatePromotionAuthority`: the only owner of candidate transitions, activation, canary withdrawal and restore; re-checks stage evidence and the durable Governance stage approval bound to the whole submission, self-approval refused); the bridge's control-plane authorization and tenant resolver | `tests/unit/runtime/adaptive/test_ahs_w6_candidate_authority.py`, `tests/unit/runtime/adaptive/test_ahs_w6_workspace_operations.py`, `T/test_ahs_w6_06_host_wiring.py` | evidence: the named files passed at `153aab398c`. **Gap** (deferral D-1): no repository composition root supplies `stage_approvals` to the host, so the host canary path stays closed. |
| Restart verification of activations | `A/promotion_journal.py` (`unverified_activations`, `pending_operations`), `A/promotion_composition.py` (`resume_verifications`, under the recorded authority) | `T/test_ahs_w6_05_promotion_composition.py` (`test_a_restart_verifies_recorded_activations_under_the_same_authority`), `T/test_ahs_w6_05_verification.py` | evidence: the named tests passed at `153aab398c`. The configuration is judged on the workspace's non-shadow signals since activation against those before it (`verify_activation`); too few stay pending, never a pass. **Limits** (deferral D-8): signals carry no profile version; failed Nexus tasks emit no signal; no host calls it after a restart. |
| Experience, promotion, verification and rollback across the packages | the LAB compositions above with `A/lab_experience_composition.py` | `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w2_06_full_lifecycle.py` (`test_published_experience_reaches_a_second_search_whose_winner_is_promoted_and_rolled_back`) | evidence: the named file passed at `40d60032c6`. LAB only, on the production-registered Execution port; only the model adapter under the plan agents is a double. |
| Shadow execution of an approved candidate (B-3) | `A/promotion_shadow.py` (`AdasShadowExecution`, LAB tenants only), `intergrax/runtime/execution/external_effect_scope.py`, `intergrax/runtime/nexus/tools/invoker.py` | `T/test_ahs_w6_03_shadow_execution.py` | implemented by `fff0af6f3a`. **Limit**: shadow sees effects only at `RuntimeToolInvoker`; an engine that does not declare that route leaves the count unknown, which passes no gate. |
| Authorisation of ADAS data operations (M-5) | `A/data_lifecycle.py` (`AdasDataLifecycleService`, `AdasDataOperationAuthorizer`), `A/data_authorization.py` (`AdasDataAuthorization`: issued by the authorizer alone, bound to action, tenant, workspace and candidate, ends with the operation) | `T/test_ahs_w6_06_data_authorisation.py`, `T/test_ahs_w6_06_lab_host_data_authorisation.py` | evidence: every destructive store operation refuses without the issued value and changes nothing, on every backend (`test_a_store_refuses_without_the_matching_issued_value`); only the service calls them and only the authorizer module issues the value (static name scan). It guards against in-process misuse and wiring mistakes, not hostile code in the same process. LAB composition only; D-1. |

## Recorded deferrals

Owners are the specification tasks that have to take each item. They are proposed by this record; the AHE-G5
acceptance authority (AHS-W6-07) confirms or reassigns them.

| Id | Not met | Reason | Owner |
|----|---------|--------|-------|
| D-1 | No host composes the promotion or data lifecycle services; nothing schedules `compact`; no default retention limits (M-5) | only LAB compositions are delivered; limits are an operator decision | AHS-W8-04 (composition), Operator (limits) |
| D-2 | The archive write check detects credential formats, not PII; earlier records are not rescanned (m-5) | only export and experience publication redact | AHS-W6-06 follow-up, before real tenant data |
| D-3 | Closed: hold, release, compaction and purge on the archive and run-record stores require the authorization issued for the control-plane decision (M-5; `A/data_authorization.py`, AHS-W6-06). Reads and writes take no caller, as before; hostile code in the same process, or a consumer composing its own authorizer, is not stopped | - | - |
| D-4 | Closed: the root execution port refuses another tenant than the bound governance identity (m-3; `461024901e`, `dd9e1ae540`) | - | - |
| D-5 | Closed: model-backed assessment is reserved and accounted on the W2 search path (B-1; `c89d656551`, `826ad5ca81`); cross-process admission is not guaranteed | - | - |
| D-6 | No operator surface for evidence export; experience usage not exported | the controller holds no usage journal | AHS-W8-01 |
| D-7 | Independent security review of the 90.9 checklist | not performed or not recorded | AHS-W6-07 |
| D-8 | Activation verification limits (no profile version in signals, no signal for failed tasks, no restart caller) | signal contract and host wiring are outside W6-05 | AHS-W8-04 |

## Security review checklist (90.9)

For the reviewer; no box is checked by this record.

- [ ] Policy bypass: strategy and candidate cannot reference policy internals or hooks outside the gate
      (`T/test_ahs_w2_01_static_gate.py`, adversarial test); poisoned experience is quarantined at publication.
- [ ] Tool access: undeclared or unmanaged tool access is rejected before dispatch.
- [ ] Secrets: gate, experience publication, archive write and export reject or redact (90.2).
- [ ] Network: undeclared endpoints are rejected by the static gate.
- [ ] Tenant isolation: every port refuses another tenant and workspace (90.5).
- [ ] Experience access: publish, read and administer are separate grants; every retrieve, quality and
      contradiction call names its caller; a missing grant is refused and stated; no default identity
      (`tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w4_04_composed_wiring.py`).
- [ ] Data lifecycle: hold, release, compaction and purge need a control-plane decision and are audited;
      the destructive store methods below the service refuse without the value of that decision (90.3, 90.4).
