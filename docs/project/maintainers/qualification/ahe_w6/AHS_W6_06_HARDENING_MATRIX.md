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
| 90.1 | Retention policy enforcement | Memory `ExperienceRetentionPolicy` and `compact` (`intergrax/memory`) | existing Memory experience tests | Memory experience: untested. ADAS archive: **gap** - `retention_policy` is declared on the envelope and enforced nowhere (`A/archive.py`). |
| 90.2 | PII/secret scanning | `A/secret_rule.py`, `A/static_gate.py`, `intergrax/memory/experience_quality.py` (`redact_request`), `A/evidence_export.py` (`redact_for_export`) | `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py` | Gate, experience publication, export: untested. Archive write and bundle seal: **gap** - no scan, so a rejected record can persist a secret (strict xfail in the adversarial test). |
| 90.3 | Legal hold | Memory `place_legal_hold` / `release_legal_hold` | existing Memory experience tests | Memory experience: untested. ADAS archive and stores: **gap** - no hold. **Gap**: Memory trusted-experience quarantine, delete, hold, release and purge take no caller authorization. `MemoryAuthorizationPolicy` (`intergrax/memory/contracts/memory_security_governance.py`) cannot express it: its default compares the tenant (and the user for a USER scope) and has no workspace and no grant, so the port is unchanged. |
| 90.4 | Tenant deletion / purge | Memory `delete`, `purge_scope`, `compact` | existing Memory experience tests | SQLite experience store leftover quality rows: corrected in 74a093945c, untested. ADAS archive and stores: **gap** - no tombstone, no purge. |
| 90.5 | Cross-tenant isolation tests | archive, W2 store, budget store, stage records, run reports, trial journal, usage journal, experience port | `T/test_ahs_w6_06_isolation.py`, `T/test_ahs_w6_06_host_wiring.py` | Untested. **Gap**: `SelectionReport.get` is keyed by tenant only, not workspace. **Gap**: experience retrieval has no read grant; any principal of the tenant can recall, and the existing Memory authorization policy cannot express one (90.3). Both are strict xfail expectations. |
| 90.6 | Budget exhaustion tests | `A/search_envelope.py`, `A/search_budget_store.py`, `A/experiment_budget.py` | `T/test_ahs_w5_01_budget_enforcement.py`, `T/test_ahs_w5_01_durable_report.py` | Existing tests of AHS-W5-01; not re-run for this item. |
| 90.7 | Static gate bypass tests | `A/static_gate.py` | `T/test_ahs_w2_01_static_gate.py`, `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py` | Untested. |
| 90.8 | Evidence export | `A/evidence_export.py` (`export_search_evidence`): tenant and workspace scoped, redacted, digest bound, reads existing stores | `T/test_ahs_w6_06_isolation.py`, `T/test_ahs_w6_06_adversarial.py` | Untested. **Gap**: no composition or operator surface calls it; the budget report is not part of the export (its store needs an accounting port). The digest detects alteration, it is not a signature. |
| 90.9 | Security review checklist | checklist below | - | Written; the independent review itself is not performed. |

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
- [ ] Secrets: gate, experience publication and export reject or redact; archive write does not scan (open, 90.2).
- [ ] Network: undeclared endpoints are rejected by the static gate.
- [ ] Tenant isolation: every port refuses another tenant and workspace; workspace binding of
      `SelectionReport` and an experience read grant are open (90.5); experience delete, hold and purge take no
      caller authorization (90.3).
