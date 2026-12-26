# AHS-W6-06 - ADAS-90 hardening matrix

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`
(numbering of the 90.x table; details in the ADAS plan satellite).

This record claims no PASS. The AHS-W6-06 tests were written and not run.

## States

- **untested**: implemented, not yet tested as part of this item.
- **gap**: the obligation is not met.
- **deferral proposed**: not met; a later package or owner should take it, reason given.

Paths: `A` = `intergrax/runtime/adaptive/agent_design_search`,
`T` = `tests/unit/runtime/adaptive/agent_design_search`.

## Matrix

| Id | Obligation | Implementing code | Test | State |
|----|------------|-------------------|------|-------|
| 90.1 | Retention policy enforcement | Memory `ExperienceRetentionPolicy` and `compact` (`intergrax/memory`); `A/archive.py` (`AdasRetentionPolicy`, `plan_archive_removal`), `compact` in both archive backends; `A/data_lifecycle.py` (`AdasDataLifecycleService.compact`: archive first, then stage records, search budgets, W2 store, trial journal, usage journal and the selection reports of the removed runs); `A/selection_report.py` (`purge_scope(only_search_run_ids=)`); `A/data_lifecycle_composition.py` (`compose_lab_adas_data_lifecycle`, explicit policy, no default period) | existing Memory experience tests; `T/test_ahs_w6_06_archive_retention.py`, `T/test_ahs_w6_06_data_lifecycle.py` | Written, not run. No host composes the service and nothing schedules `compact`; the operator supplies the limits. |
| 90.2 | PII/secret scanning | `A/secret_rule.py`, `A/static_gate.py`, `A/archive.py` (`require_secret_free`, both backends), `intergrax/memory/experience_quality.py` (`redact_request`), `A/evidence_export.py` (`redact_for_export`) | `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_search_controller.py` | Untested. Snapshot, deployment state and sealed bundle writes refuse a secret and name the location only; a candidate whose record would carry one is rejected without being archived. The write check covers credential formats, not PII; records written earlier are not rescanned (export redacts them). |
| 90.3 | Legal hold | Memory `place_legal_hold` / `release_legal_hold` (need the administer grant, `intergrax/memory/trusted_experience_service.py`); ADAS `AdasDataLifecycleService.place_legal_hold` / `release_legal_hold` (control-plane decision, audited); the store pair on both archive backends (`A/archive.py`, `A/sqlite_archive.py`) | `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_ahs_w6_06_data_lifecycle.py` | Written, not run. A hold covers the candidate, its ancestors and their search runs. **Limit**: the archive store methods stay callable without authorization; the authorization is in the service. |
| 90.4 | Tenant deletion / purge | Memory `delete`, `purge_scope`, `compact` (administer grant); `AdasDataLifecycleService.purge` over archive, stage records, search budgets, W2 store, trial journal, usage journal and selection reports (`A/data_lifecycle.py`), composed for the LAB by `A/data_lifecycle_composition.py` | existing Memory experience tests; `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w6_06_data_lifecycle.py`, `T/test_ahs_w6_06_archive_retention.py` | Written, not run. Held, running, actively deployed and unfinished-promotion candidates are kept. Records of other owners are not deleted and the report names them (see "Tenant purge coverage"). No host composes the service. |
| 90.5 | Cross-tenant isolation tests | archive, W2 store, budget store, stage records, run reports, trial journal, usage journal, experience port; experience retrieval and quality need a grant in the tenant and workspace (`intergrax/memory/trusted_experience_service.py`); the LAB composition names its callers explicitly (`A/lab_experience_composition.py`) | `T/test_ahs_w6_06_isolation.py` (`test_experience_retrieval_needs_a_grant`), `tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w4_04_composed_wiring.py`, `T/test_ahs_w4_04_feedback.py` | Written, not run. A refused recall is recorded as `experience_read_not_authorized` in the usage record, not as an empty history. `SelectionReport` rows written before have no workspace and are served to none. |
| 90.6 | Budget exhaustion tests | `A/search_envelope.py`, `A/search_budget_store.py`, `A/experiment_budget.py` | `T/test_ahs_w5_01_budget_enforcement.py`, `T/test_ahs_w5_01_durable_report.py` | Existing tests of AHS-W5-01; not re-run for this item. |
| 90.7 | Static gate bypass tests | `A/static_gate.py` | `T/test_ahs_w2_01_static_gate.py`, `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py` | Untested. |
| 90.8 | Evidence export | `A/evidence_export.py` (`export_search_evidence`): tenant and workspace scoped, redacted, digest bound, reads existing stores, with a budget section; caller `W2DesignSearchController.export_evidence` (`A/w2_search.py`) | `T/test_ahs_w6_06_isolation.py`, `T/test_ahs_w6_06_adversarial.py`, `T/test_ahs_w6_06_archive_retention.py` | Untested, the controller method included. Without a budget store the section says it was not exported. No operator surface calls the controller method; experience usage is not exported through it (the controller holds no usage journal). The digest detects alteration, it is not a signature. |
| 90.9 | Security review checklist | checklist below | - | Written; the independent review itself is not performed. |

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
the job. Code `A/data_lifecycle.py`, test `T/test_ahs_w6_06_data_lifecycle.py` (written, not run).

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
| Complete audit record of promotion and activation | `A/promotion_bridge.py` (`AgentCandidatePromotionBridge`: one stage event per transition through `AdasStageEventSink`), `A/promotion_journal.py` (operation journal and activation verifications keyed by tenant and workspace; kept by compaction and purge), `A/promotion_composition.py` (`compose_lab_adas_promotion`, durable stores, LAB only) | `T/test_ahs_w6_01_single_promotion_path.py` to `T/test_ahs_w6_05_verification.py`, `T/test_ahs_w6_05_promotion_composition.py`, `T/test_w6_promotion.py` | Written, not run. **Gap**: no host calls `compose_lab_adas_promotion`, so no production path records it. |
| Promotion ports: isolation and authorization | `intergrax/runtime/adaptive/promotion_authority.py` (`AhiCandidatePromotionAuthority`: the only owner of candidate transitions, activation, canary withdrawal and restore; re-checks stage evidence and the durable Governance stage approval bound to the whole submission, self-approval refused); the bridge's control-plane authorization and tenant resolver | `tests/unit/runtime/adaptive/test_ahs_w6_candidate_authority.py`, `tests/unit/runtime/adaptive/test_ahs_w6_workspace_operations.py`, `T/test_ahs_w6_06_host_wiring.py` | Untested. **Gap**: no repository composition root supplies `stage_approvals` to the host, so the host canary path stays closed. |
| Restart verification of activations | `A/promotion_journal.py` (`unverified_activations`, `pending_operations`), `A/promotion_composition.py` (`resume_verifications`, under the recorded authority) | `T/test_ahs_w6_05_promotion_composition.py` (`test_a_restart_verifies_recorded_activations_under_the_same_authority`), `T/test_ahs_w6_05_verification.py` | Written, not run. The activated configuration is judged on the workspace's non-shadow signals since activation against those before it (`intergrax/runtime/adaptive/verification_loop.py`, `verify_activation`); too few signals stay pending and unrecorded, and at the window end are reported as insufficient evidence, never a pass. **Limits**: signals carry no profile version, so a later activation's signals are not told apart; failed Nexus tasks emit no signal. No host calls it after a restart. |
| Experience, promotion, verification and rollback across the packages | the LAB compositions above with `A/lab_experience_composition.py` | `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w2_06_full_lifecycle.py` (`test_published_experience_reaches_a_second_search_whose_winner_is_promoted_and_rolled_back`) | Written, not run. LAB only. |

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
      (`tests/unit/memory/test_ahs_w6_05_experience_grants.py`, `T/test_ahs_w4_04_composed_wiring.py`;
      written, not run).
- [ ] Data lifecycle: hold, release, compaction and purge need a control-plane decision and are audited;
      the store methods below the service take none (90.3, 90.4).
