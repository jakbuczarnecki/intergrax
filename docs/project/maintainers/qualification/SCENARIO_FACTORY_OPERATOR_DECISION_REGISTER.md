# SCENARIO-FACTORY-X Operator decision register (CANDIDATE)

**Status: CANDIDATE. Not accepted. Authorizes nothing. Signs nothing and changes no decision text.**

**Authority switch rule:** This SFX roadmap set is a CANDIDATE and is not accepted. [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) (R1 with the section 18 R2 overlay) remains the only normative SFX master plan until this set has passed the required qualification and the Operator has explicitly accepted it. The acceptance record must, in the same change, mark the master plan as superseded, so that two normative master plans never exist. Until then, where the two differ, the master plan governs.

Entry point: [roadmap](SCENARIO_FACTORY_ROADMAP.md). Status basis: audit baseline `266357417e253c1b3cb39a5b1175ef8b152dbba7`, actual base `2562ca78c` (#1046 and #1048 reconciled; documentation only, no recorded gate or SFX status changed). The decision records in [`operator_decisions/`](scenario_factory_x/operator_decisions/) are the source; this table is an index.

## 1. Signed decisions

Each record carries `Approved:` written by an operator-designated signing session under a delegation record, not by the Operator in person. The record states this provenance.

| ID | Subject |
|---|---|
| [OD-SFX-01](scenario_factory_x/operator_decisions/OD-SFX-01.md) | Placement and stage registration |
| [OD-SFX-02](scenario_factory_x/operator_decisions/OD-SFX-02.md) | Studio web stack |
| [OD-SFX-03](scenario_factory_x/operator_decisions/OD-SFX-03.md) | IDE toolkit model (CLI, skills, MCP) |
| [OD-SFX-04](scenario_factory_x/operator_decisions/OD-SFX-04.md) | Pre-freeze scope |
| [OD-SFX-15](scenario_factory_x/operator_decisions/OD-SFX-15.md) | Pre-freeze sequencing; stop before SFX-P5 |
| [OD-SFX-16](scenario_factory_x/operator_decisions/OD-SFX-16.md) | Execution arrangements: adapters may ship with `agent-env/`, delegate signing route, independent sub-sessions |
| [OD-SFX-R2-CANONICAL-ADOPTION](scenario_factory_x/operator_decisions/OD-SFX-R2-CANONICAL-ADOPTION.md) (also OD-SFX-R2-02) | R2 as versioned overlay; assisted REF-1 first; HO-2 binding; autonomous driver deferred; no implementation authorization |

## 2. Recorded Operator instructions (not signed)

| ID | Subject |
|---|---|
| [OD-SFX-21](scenario_factory_x/operator_decisions/OD-SFX-21.md) | Human pilot removed from pre-freeze documentation closure only; SFX-P12-05 and OD-SFX-07 unchanged |
| [OD-SFX-R2-GOV-01](scenario_factory_x/operator_decisions/OD-SFX-R2-GOV-01.md) | Accept F-GOV-01 scoped, with the governance finding kept |
| R8 in [T-IGX-079-F](../../../../governance/tickets/T-IGX-079-F.md) (2026-12-04) | As SFX owner: SFX-P5+ needs the GATE-SFX-ENTRY predicates and `GATE-INTELLIGENCE-CONSUME`; R1/R2 unchanged. Formal adoption is not executed (SC-10) |
| R10, R11 in [T-IGX-079-F](../../../../governance/tickets/T-IGX-079-F.md) (2026-12-04) | II-FIND-11 reconciliation contract (a `T-IGX-070-C` change only by a separate authorized batch); II-FIND-12 SCENARIO-READINESS-X is a required, not the only, predecessor |

## 3. Open decisions

| ID | Subject | Blocks | Recommendation recorded in source |
|---|---|---|---|
| OD-SFX-05 | Node toolchain, lockfile and npm audit policy for the web client | GATE-SFX-ENTRY; P5-06, P10-04 | Node LTS, npm, committed lockfile as an enumerated IIAC row |
| OD-SFX-06 | Accept ADR-SFX-001..006 and their open questions | GATE-SFX-ENTRY | Accept after independent review and the checks named in the gap analysis |
| OD-SFX-09 | IIAC scope and per-wave re-bind | GATE-SFX-ENTRY; every wave from W3 | Per-wave re-bind |
| OD-SFX-14 | SAST and dependency tools in the PR pipeline | GATE-SFX-ENTRY; P9-03, P10-04 | SFX-scoped jobs first |
| OD-SFX-07 | Time-to-scenario, usability and G-1..G-5 targets | P12 acceptance (P6-01 acceptance, P12-04, P12-05); decided by the operator at P3 exit | Set from the round-0 baseline (round 0 is `NOT_RUN`) |
| OD-SFX-08 | Inclusion of REF-2 and REF-3 | P12 scope (P12-02, P12-03); decided by the operator at P2 exit | Include both with the C-RDY-01 guard |
| OD-SFX-10 | One-way edge SFX to SEF-X; SFX as SEF intake consumer | GATE-SEF-CONSUME; P8-03 | Sign now as a one-way edge |
| OD-SFX-11 | SFX stage closure | P13-04 | At W8 after P13-03 |
| OD-SFX-12 (optional) | Pull P4-B01/B02 before the freeze | nothing | Keep in W3 (see PROP-SFX-IDE-01) |
| OD-SFX-13 | Owner of per-scenario production admission | Production admission only; not an entry condition | Agent Runtime Governance |
| OD-SFX-R2-01 (PROPOSED ID) | Bounded autonomy envelope model | `BOUNDED_AUTONOMOUS` | Adopt with the SEF package |
| OD-SFX-R2-03 (PROPOSED ID) | REF-1 as first commercial slice | roadmap priority | Yes |
| OD-SFX-R2-04 (PROPOSED ID) | Internal sandbox demo before GATE-SFX-FULL | W5 milestone | Allow with `NOT PRODUCTION` label |
| OD-SEF-R2 (SEF owner) | Delegated derived intents under a grant | R2-W4-07, R2-W5-03, transitively R2-W8 (SC-04) | none by SFX |
| OD-SEF-04 (SEF owner) | Engineering FSM to ticket binding (SEF plan); R2 documents also use the ID for delegation semantics (SC-07) | GATE-SEF-CONSUME | none by SFX |
| OD-SEF-07 or new (SEF owner) | Register SFX as intake consumer (C-SEF-01) | GATE-SEF-CONSUME | none by SFX |
| OD-ECAP-16 (C-ECAP-01) | ECAP section 16 applicability to a Tier-2 product module | R2-W8-03 | Reviewed with ADR-SFX-001; no record found (SC-08) |

## 4. Proposed decisions

| ID | Subject | Recommendation recorded in source | Affects |
|---|---|---|---|
| OD-SFX-17 | Which doors may record approvals and human submits; API-key MCP identity | Every door only with a human-attributable principal | CON-13, before W3 |
| OD-SFX-18 | Self-approval; dossier export as human decision | Forbid self-approval; human dossier decision | Contracts before W3 |
| OD-SFX-19 | Document upload in v1 and allowed data classes | Synthetic only | P10-05, P9-05 |
| OD-SFX-20 | Handover of platform-owned findings | Record now with the owners | Platform scope |
| PROP-SFX-IDE-01 (new in this set) | Deliver toolkit v1 as isolated product component, CLI, MCP or explicitly invoked extension; P4-B01/B02 not needed by default | Accept. Consequence: deviates from the OD-SFX-03 wording and MP §10 and §15.1, touches OD-SFX-16 answer (2); possible ADR-SFX-004 amendment | P4-B01, P4-B02, P10-08 |
| PROP-SFX-ROADMAP-01 (new in this set) | Accept this roadmap set and supersede the master plan | Only after independent qualification; resolve SC-01..SC-10 first or accept them explicitly | Normative source |

## 5. Other items needing an owner action

| Item | State |
|---|---|
| `SFX_PRE_IMPLEMENTATION_READY` and its SHA | Not granted |
| GEN set restricted custody before SFX-P12-04 | Open; the seal is integrity only |
| IDE toolkit v0 Operator walkthrough | Open (only a simulated dry run exists) |
| Capability inventory re-pin at `FREEZE_CERTIFICATION_SHA` | Open; GATE-SFX-ENTRY condition |
| Proposed R2 ADR amendments | Not accepted |
| Formal adoption of `GATE-INTELLIGENCE-CONSUME` for SFX-P5+ | Open. Confirmed by sources: owner acceptance R8 and approval of the II-W0-06 plan. Not confirmed: execution of the adoption (IX-R02), amendment of the SFX master plan or capability pair, cross-program graph validation, independent review, G6, closure, or any gate record ([reconciliation](intelligence_x/INTELLIGENCE_X_SOURCE_RECONCILIATION.md)). The remaining step is that adoption, under its own authority; until then it is a pending note, not a roadmap gate (roadmap section 3.4) |
| II-FIND-11 and II-FIND-12 edits | Contract and wording accepted; not executed |
| Source binding of the SFX master plan | II-W0-06 records the exact blob `41650185…`; any edit of that file needs the binding to be re-recorded by its owner |

The [wave 6 entry decision packet](scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md) is decision preparation material; it signs nothing.
