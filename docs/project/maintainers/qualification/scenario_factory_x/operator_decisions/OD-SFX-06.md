# OD-SFX-06 - Acceptance of ADR-SFX-001..006

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-06 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **DECIDED - OPERATOR CHAT ANSWER, 2026-12-13** |
| **Provenance** | The Operator's chat answer of 2026-12-13 to the [entry decision package](../SFX_ENTRY_DECISION_PACKAGE.md) (section 2, group A): "accept as recommended". Recorded by an agent session as an English rendering. The package (section 1) sets this answer as the form of the decision. No agent wrote an `Approved:` line and no delegation record applies. |
| **Text answered** | Package at merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6` (pull request #1898), blob `de69d96e846c4fc5c9215d5d156aa22a4136aebc` |

## Question

Are ADR-SFX-001..006 accepted, and how are their open questions settled?

## Decision

All six ADRs are **Accepted as amended**, that is, with their sections "Amendment 2026-12-13", which the [independent review record](../SFX_ADR_001_006_INDEPENDENT_REVIEW_RECORD.md) (section 5) covers. Where an amendment and older text differ, the amendment governs.

| ADR | Accepted revision (blob) |
|---|---|
| [ADR-SFX-001](../../../../technical/adr/entries/2026-11-12/ADR-SFX-001.md) | `9c6fcefb5d391ba43f224e27725a2e26a97bbfc9` |
| [ADR-SFX-002](../../../../technical/adr/entries/2026-11-12/ADR-SFX-002.md) | `29706ca28230a507535d5d1e8d8a28af3af4a3ef` |
| [ADR-SFX-003](../../../../technical/adr/entries/2026-11-12/ADR-SFX-003.md) | `439db501065f828b66b9805b029dca40b33efaaa` |
| [ADR-SFX-004](../../../../technical/adr/entries/2026-11-12/ADR-SFX-004.md) | `7f4db004e4bcd926187072fd3db22e76a67ae4b9` |
| [ADR-SFX-005](../../../../technical/adr/entries/2026-11-12/ADR-SFX-005.md) | `a64879be7fac8d4a5501a66e51a168a18f18acb9` |
| [ADR-SFX-006](../../../../technical/adr/entries/2026-11-12/ADR-SFX-006.md) | `e96347ac5f7eaeafe0d6919c69aa27bd1348bad3` |

The change that adds this record edits the ADR files only to show the new status and to point here.

## Open questions settled

| Question | Answer |
|---|---|
| C-ECAP-01 (OD-ECAP-16) | ECAP section 16 does not apply to SFX as a Tier-2 product module under Option B; no ECAP revision. The per-wave duties stay |
| C-OD-02 ("Scenario Registry" in OD-SFX-01) | A catalog metadata sidecar (ADR-SFX-005), not a new registry |
| ME-1 (class of a new `applications/` host after the freeze) | Class A by definition; each wave's actual diff is still classified. Independent audit is mandatory for waves that touch authentication, persistence or security gates |
| ME-2 (own ADR for the JavaScript toolchain) | No; ADR-SFX-003 covers it |
| ME-3 (Phase K precondition) | Not needed; the Tier-3 host branch applies |
| OQ-002-1 | Scaffold output path `applications/<slug>_scenario_application/`; no Tier-0 change |
| OQ-002-2 | Extend the conformance check through a `scripts/` entry point |
| OQ-002-3 | SFX-computed `generated_tree_digest`, equal to a non-empty distribution checksum |
| OQ-002-4 | Log artifact revisions in the lifecycle stream |
| OQ-002-5 | Report FAILED with `failure.code = sfx.job.retry_budget_exhausted` until a dead-letter state exists |
| OQ-002-6 | In-repository RFC 8785 implementation, cross-checked in tests |
| Catalog layout (ADR-SFX-005 leaves it to ADR-SFX-002, which does not settle it) | Confirm: one workspace-scoped "SFX catalog" `WorkItem` |
| SFX-computed digest in place of an empty package checksum (ADR-SFX-005) | No; an entry with an empty checksum stays rejected. The OQ-002-3 digest does not change this |
| UX-Q-04 (offline files into the shared store) | An import operation on the API and MCP doors that validates and canonicalizes again; the CLI never writes shared stores |
| UX-Q-05 (change after approval) | Any change of the blueprint digest invalidates the approval |

## What this does not do

- Changes no ECAP text. The C-ECAP-01 answer settles OD-ECAP-16 for SFX only; the per-wave duties stay.
- Accepts no ADR of another programme, in particular not ADR-SEF-001.
- Opens no gate, changes no architecture and authorizes no SFX implementation.
