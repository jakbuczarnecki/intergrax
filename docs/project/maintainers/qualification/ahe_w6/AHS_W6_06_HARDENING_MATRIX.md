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
| 90.3 | Legal hold | Memory `place_legal_hold` / `release_legal_hold` | existing Memory experience tests | Memory experience: untested. ADAS archive and stores: **gap** - no hold. Memory quarantine, delete, hold and purge take no caller authorization. |
| 90.4 | Tenant deletion / purge | Memory `delete`, `purge_scope`, `compact` | existing Memory experience tests | SQLite experience store leftover quality rows: **correction in progress on ahe-b-experience**, not closed. ADAS archive and stores: **gap** - no tombstone, no purge. |
| 90.5 | Cross-tenant isolation tests | archive, W2 store, budget store, stage records, run reports, trial journal, usage journal, experience port | `T/test_ahs_w6_06_isolation.py` | Untested. **Gap**: `SelectionReport.get` is keyed by tenant only, not workspace. **Gap**: experience retrieval has no read grant; any principal of the tenant can recall. Both are strict xfail expectations. |
| 90.6 | Budget exhaustion tests | `A/search_envelope.py`, `A/search_budget_store.py`, `A/experiment_budget.py` | `T/test_ahs_w5_01_budget_enforcement.py`, `T/test_ahs_w5_01_durable_report.py` | Existing tests of AHS-W5-01; not re-run for this item. |
| 90.7 | Static gate bypass tests | `A/static_gate.py` | `T/test_ahs_w2_01_static_gate.py`, `T/test_ahs_w6_06_static_gate_secrets.py`, `T/test_ahs_w6_06_adversarial.py` | Untested. |
| 90.8 | Evidence export | `A/evidence_export.py` (`export_search_evidence`): tenant and workspace scoped, redacted, digest bound, reads existing stores | `T/test_ahs_w6_06_isolation.py`, `T/test_ahs_w6_06_adversarial.py` | Untested. **Gap**: no composition or operator surface calls it; the budget report is not part of the export (its store needs an accounting port). The digest detects alteration, it is not a signature. |
| 90.9 | Security review checklist | checklist below | - | Written; the independent review itself is not performed. |

## Promotion and activation

| Obligation | State |
|------------|-------|
| Complete audit record of promotion and activation | pending package C |
| Promotion ports: isolation and authorization | pending package C |

## Security review checklist (90.9)

For the reviewer; no box is checked by this record.

- [ ] Policy bypass: strategy and candidate cannot reference policy internals or hooks outside the gate
      (`T/test_ahs_w2_01_static_gate.py`, adversarial test); poisoned experience is quarantined at publication.
- [ ] Tool access: undeclared or unmanaged tool access is rejected before dispatch.
- [ ] Secrets: gate, experience publication and export reject or redact; archive write does not scan (open, 90.2).
- [ ] Network: undeclared endpoints are rejected by the static gate.
- [ ] Tenant isolation: every port refuses another tenant and workspace; workspace binding of
      `SelectionReport` and an experience read grant are open (90.5).
