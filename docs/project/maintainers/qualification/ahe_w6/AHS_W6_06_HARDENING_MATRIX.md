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
| 90.1 | Retention policy enforcement | Memory `ExperienceRetentionPolicy` and `compact` (`intergrax/memory`); `A/archive.py` (`AdasRetentionPolicy`, `plan_archive_removal`), `compact` in both archive backends | existing Memory experience tests; `T/test_ahs_w6_06_archive_retention.py` | Memory experience and ADAS archive: untested. The archive has no configured limits and no scheduled caller of `compact`; other ADAS stores have no expiry. |
| 90.2 | PII/secret scanning | `A/secret_rule.py`, `A/static_gate.py`, `A/archive.py` (`require_secret_free`, both backends), `intergrax/memory/experience_quality.py` (`redact_request`), `A/evidence_export.py` (`redact_for_export`) | `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py`, `T/test_ahs_w6_06_archive_retention.py`, `T/test_search_controller.py` | Untested. Snapshot, deployment state and sealed bundle writes refuse a secret and name the location only; a candidate whose record would carry one is rejected without being archived. The write check covers credential formats, not PII; records written earlier are not rescanned (export redacts them). |
| 90.3 | Legal hold | Memory `place_legal_hold` / `release_legal_hold`; the same pair on both ADAS archive backends (`A/archive.py`, `A/sqlite_archive.py`) | existing Memory experience tests; `T/test_ahs_w6_06_archive_retention.py` | Memory experience and ADAS archive: untested; a hold covers the candidate and its ancestors and blocks expiry and purge. **Gap**: holds of the archive, like the Memory quarantine, delete, hold and purge operations, take no caller authorization (`MemoryAuthorizationPolicy` in `intergrax/memory/contracts/memory_security_governance.py` has no workspace and no grant, so it cannot express it); budget, stage, W2 and journal stores have no hold. |
| 90.4 | Tenant deletion / purge | Memory `delete`, `purge_scope`, `compact`; ADAS archive `purge_scope` (both backends, tombstoned identities); `purge_scope` of both selection report stores | existing Memory experience tests; `T/test_ahs_w6_06_archive_retention.py` | SQLite experience store leftover quality rows: corrected in 74a093945c, untested. ADAS archive and reports: untested. **Gap**: the stores listed under "Tenant purge coverage" are not purged, and no surface orchestrates a tenant purge. |
| 90.5 | Cross-tenant isolation tests | archive, W2 store, budget store, stage records, run reports, trial journal, usage journal, experience port | `T/test_ahs_w6_06_isolation.py` | Untested. `SelectionReport` and its stores are keyed by tenant and workspace; rows written before have no workspace and are served to none. **Gap**: experience retrieval has no read grant; any principal of the tenant can recall (strict xfail expectation). |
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
- Ancestors of a kept candidate are kept. `risk_class` is not considered.
- Removed candidate identities are tombstoned and cannot be written again.

## Tenant purge coverage

The archive's `purge_scope` removes candidate snapshots, sealed bundles and deployment states; the selection
report stores' `purge_scope` removes both report kinds and takes the archive's `held_search_run_ids`. A complete
tenant purge must also cover, none of which is done here (outside the files of this item):

- search budget store (`A/search_budget_store.py`);
- stage records (`A/stage_records.py`);
- W2 search store (`A/w2_store.py`);
- trial journal (`A/sqlite_trial_journal.py`) and experience usage journal (`A/experience_usage.py`);
- Memory experience (`purge_scope` of the Memory contracts).

## Promotion and activation

| Obligation | Implementing code | Test | State |
|------------|-------------------|------|-------|
| Complete audit record of promotion and activation | `A/promotion_bridge.py` (`AgentCandidatePromotionBridge`: one stage event per transition through `AdasStageEventSink`), `A/promotion_journal.py` (operation journal keyed by tenant and workspace) | `T/test_ahs_w6_01_single_promotion_path.py` to `T/test_ahs_w6_05_verification.py`, `T/test_w6_promotion.py` | Untested. **Gap**: no repository composition root builds the bridge, so no production path records it; the journal has no listing, so restart verification needs the recorded operation id. |
| Promotion ports: isolation and authorization | `intergrax/runtime/adaptive/promotion_authority.py` (`AhiCandidatePromotionAuthority`: the only owner of candidate transitions, activation, canary withdrawal and restore; re-checks stage evidence and the durable Governance stage approval bound to the whole submission, self-approval refused); the bridge's control-plane authorization and tenant resolver | `tests/unit/runtime/adaptive/test_ahs_w6_candidate_authority.py`, `tests/unit/runtime/adaptive/test_ahs_w6_workspace_operations.py`, `T/test_ahs_w6_06_host_wiring.py` | Untested. **Gap**: no repository composition root supplies `stage_approvals` to the host, so the host canary path stays closed. |

## Security review checklist (90.9)

For the reviewer; no box is checked by this record.

- [ ] Policy bypass: strategy and candidate cannot reference policy internals or hooks outside the gate
      (`T/test_ahs_w2_01_static_gate.py`, adversarial test); poisoned experience is quarantined at publication.
- [ ] Tool access: undeclared or unmanaged tool access is rejected before dispatch.
- [ ] Secrets: gate, experience publication, archive write and export reject or redact (90.2).
- [ ] Network: undeclared endpoints are rejected by the static gate.
- [ ] Tenant isolation: every port refuses another tenant and workspace; an experience read grant is open (90.5); experience delete, hold and purge take no
      caller authorization (90.3).
