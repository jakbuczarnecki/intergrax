# Scenario Factory - delivery plan (multi-layer feature)

**SFX source of truth (accepted roadmap set):** [`SCENARIO_FACTORY_ROADMAP.md`](../../maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md) is the single entry point to SFX product scope and its companion registers. **Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](../../maintainers/qualification/scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

**Stage status pointer:** decided by the roadmap row `SCENARIO-FACTORY-X`; pre-freeze documentation closeout `SFX_PRE_FREEZE_DOCS_CLOSED` (PR #507 merge `7d1d89415eb234531b6f6592160c1bcbd236b859`), product implementation not started.
**Architecture pair:** [architecture/SCENARIO_FACTORY.md](../architecture/SCENARIO_FACTORY.md)
**SSOT:** the [SFX roadmap set](../../maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md) (active once `development` contains the finalization change that adds the acceptance record)
**Master plan:** [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) (R1, operator-approved 2026-11-12; approval scope W0–W2), superseded as a plan from then; "SSOT" citations below point to it and are historical.
**Campaign dossier (historical WBS, gaps, SHA ladder, traceability snapshots):** [`SFX_INDEX.md`](../../maintainers/qualification/scenario_factory_x/SFX_INDEX.md)
**Workstream documents (on demand):** `../../maintainers/qualification/scenario_factory_x/` - research, inventory, design drafts, UX, IDE walkthrough (created by T-IGX-037-B..E; kept in the dossier, outside the PDC closed-world doc scan, per operator amendment 2026-11-12)

Do not duplicate the WBS here - edit the dossier files only.

## Current state

- **Stage:** `SCENARIO-FACTORY-X` - `PLANNED / MANDATORY / POST-ARCH-FREEZE PRIORITY`; production delta = 0.
- **Pre-freeze campaign SFX-P0..P4:** documentation closeout recorded as `SFX_PRE_FREEZE_DOCS_CLOSED` (PR #507, merge `7d1d89415eb234531b6f6592160c1bcbd236b859`); per-phase state and open items are owned by [`SFX_INDEX.md`](../../maintainers/qualification/scenario_factory_x/SFX_INDEX.md).
- **W3+ (amended 2026-12-26, [OD-SFX-22](../../maintainers/qualification/scenario_factory_x/operator_decisions/OD-SFX-22.md)):** implementation on an isolated branch is allowed once PF-4 (GEN custody) is settled; publication on `development`, activation and final acceptance need `ARCH-FREEZE` = CLOSED and the external gates. Execution order: [delivery specification](../../maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md). The "Blocked" states and the critical path below order acceptance, not implementation.
- Tickets T-IGX-037-A..E are `plan_approved` (delegate, [`DELEGATION-SFX-PRE-FREEZE`](../../maintainers/qualification/scenario_factory_x/operator_decisions/DELEGATION-SFX-PRE-FREEZE.md)).
- ADR-SFX-001..006: published as `Proposed` (PR #486, merge `9a1dee280`); **Accepted** as amended on 2026-12-13 ([OD-SFX-06](../../maintainers/qualification/scenario_factory_x/operator_decisions/OD-SFX-06.md)).

## Waves

| Wave | Phases / units | Scope | Gate to start | Ticket | Status |
|---|---|---|---|---|---|
| W0 | SFX-P0-01..03 | Roadmap registration A1–A10, SSOT plan, capability pair, dossier skeleton, OD records | - | [T-IGX-037-A](../../../../governance/tickets/T-IGX-037-A.md) | Published (PR #482, `0140bc6b5`) |
| W1 | SFX-P1-01..03 | Competitive evidence matrix, IDE/MCP facts, capability inventory re-pin | W0 | [T-IGX-037-B](../../../../governance/tickets/T-IGX-037-B.md) | Published (PR #486, `9a1dee280`) |
| W1 | SFX-P2-01..02 | ADR-SFX-001..006 Proposed, contract schema drafts, canonicalization and metrics specs, gap analysis | P1 | [T-IGX-037-C](../../../../governance/tickets/T-IGX-037-C.md) | Published (PR #486, `9a1dee280`) |
| W2 | SFX-P3-01..02 | UX design, prototype Artifact, usability protocol + round 0, GEN set seal | P2-01 / P2-02 | [T-IGX-037-D](../../../../governance/tickets/T-IGX-037-D.md) | Published (PR #487, `c323dbd41`) |
| W2 | SFX-P4-A01..A02 | Proposal-only IDE toolkit v0 in `agent-env/` + regenerated adapters | P2-02 | [T-IGX-037-E](../../../../governance/tickets/T-IGX-037-E.md) | Published (PR #487, #493, #496, #498); walkthrough of the published texts recorded 2026-12-30 as `SIMULATED`, accepted with findings (PF-3, OD-SFX-26) |
| W3 | SFX-P4-B01..B02, SFX-P5-01..07 | Agent generation in `sync_agent_env.py`, role_registry entries; Tier-2 package, contracts, canonicalizer, persistence adapters, Tier-3 host, service + CLI v0 | GATE-SFX-ENTRY | TBD (post-freeze) | Blocked |
| W4 | SFX-P6-01..03, P7-01..04, P8-01..03 | Discovery, specification, session resume; resolver, blueprint/profile, integration setup, diff; engineering handoff (scaffold, jobs, agentic) | W3 (P8-03 also GATE-SEF-CONSUME) | TBD (post-freeze) | Blocked |
| W5 | SFX-P9-01..05, P10-01..08 | Test planner, self-escalation / supply-chain / isolation / adversarial gates; Studio API, MCP, parity suite, web, SPA hosting, IDE toolkit v1 | W4 | TBD (post-freeze) | Blocked |
| W6 | SFX-P11-01..04 | Run reporter, ROI model, catalog sidecar, admission dossier export | W5 | TBD (post-freeze) | Blocked |
| W7 | SFX-P12-01..06 | REF-1..3 in both modes, GEN set reveal and run, usability rounds 1–3, performance | W6 + GATE-SEF-CONSUME | TBD (post-freeze) | Blocked |
| W8 | SFX-P13-01..04 | Evidence + SHA ladder, ENT-AUDIT CHANGED-SINCE, IIAC product certification, operator closure OD-SFX-11 | W7 + GATE-SFX-FULL | TBD (post-freeze) | Blocked |

One consolidated binding record at the qualification SHA covers and names every post-freeze reporting wave (**REBIND-Wn**: ECAP A1–A8 delta audit, D1–D6 classification, IIAC ACT-N11 audited re-bind, independent reviewer session); later changes, including wave W8, are added as a supplement ([OD-SFX-22](../../maintainers/qualification/scenario_factory_x/operator_decisions/OD-SFX-22.md)).


## Integrax Intelligence dependency (architecture ratified; consumer adoption pending)

Architecture hub: [`INTEGRAX_INTELLIGENCE.md`](../architecture/INTEGRAX_INTELLIGENCE.md). Program `INTELLIGENCE-X` architecture and Master Roadmap are **ratified under OD-INTELLIGENCE-01**; consumption, activation, publication and final acceptance of SFX-P5+ remain gated by ARCH-FREEZE, Enterprise Campaign acceptance, and future runtime qualification; implementation on an isolated branch is not, but starts only after PF-4, GEN custody (OD-SFX-22). An additional scoped **`GATE-INTELLIGENCE-CONSUME`** entry condition for SFX-P5+ is **PROPOSED** pending amendment of the approved `SFX-MASTER-PLAN.md` digest (DEFERRED_PENDING_AUTHORITY). SFX-P0..P4 preparatory waves and existing gates remain unchanged.

## Gates

| Gate | Opens | Conditions (SSOT) |
|---|---|---|
| **GATE-SFX-ENTRY** | W3+ | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted (OD-SFX-06); OD-SFX-05/09/14 signed; inventory re-pinned at `FREEZE_CERTIFICATION_SHA`; GEN set sealed (§10); PF-3 and PF-4 settled ([roadmap definition](../../maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md), which governs) |
| **GATE-SEF-CONSUME** | SFX-P8-03; agentic runs in W7 | ADR-SEF-001 Accepted; OD-SEF-04 resolved; CON-N-01..05 and CON-E-01/02/04/05 implemented; SEF GATE-SEF-FULL passed; SEF scoped B6 (T-P12-003) on consumed mechanisms; OD-SFX-10 signed; SFX registered as SEF intake consumer (§3.3) |
| **GATE-SFX-FULL** | SFX closure (W8) | REF-1..3 and the GEN set verified end to end in `AGENTIC_ENGINEERING` mode on Accepted and certified SEF-X mechanisms; HO-1..7 green; network restriction on agentic engineering (C-SEF-02) (§3.1, §11) |

Critical path: ARCH-FREEZE → GATE-SFX-ENTRY → W3 → W4 → W5 → W6 → max(W6, GATE-SEF-CONSUME) → W7 → W8. SEF-X and SCENARIO-READINESS-X do not depend on SFX; SFX is not a predecessor of SCENARIO-GATE.

## Ticket map

| Ticket | Units | Worktree / branch |
|---|---|---|
| [T-IGX-037-A](../../../../governance/tickets/T-IGX-037-A.md) | SFX-P0-01..03 | `sfx-p0` / `sfx-p0-registration` |
| [T-IGX-037-B](../../../../governance/tickets/T-IGX-037-B.md) | SFX-P1-01..03 | `sfx-w1-research` (stacked on `sfx-p0-registration`) |
| [T-IGX-037-C](../../../../governance/tickets/T-IGX-037-C.md) | SFX-P2-01..02 | `sfx-w1-arch` (stacked) |
| [T-IGX-037-D](../../../../governance/tickets/T-IGX-037-D.md) | SFX-P3-01..02 | `sfx-w2-ux` (stacked) |
| [T-IGX-037-E](../../../../governance/tickets/T-IGX-037-E.md) | SFX-P4-A01..A02 | `sfx-w2-ide` (stacked) |
| TBD (post-freeze) | SFX-P4-B01..SFX-P13-04 | per wave, after GATE-SFX-ENTRY |

## Domain plan dependencies (rows added when implementation begins)

SFX adds no rows to domain plans before W3. Post-freeze waves are expected to cite or add rows in: [`COLLABORATIVE_WORK.md`](../../maintainers/plans/COLLABORATIVE_WORK.md) (artifact, decision-binding and work-item reuse; CW requalification), [`APPLICATION_HOSTING.md`](../../maintainers/plans/APPLICATION_HOSTING.md) (Tier-3 Studio host, SPA mount), [`CAPABILITY_CATALOG_AND_DISCOVERY.md`](../../maintainers/plans/CAPABILITY_CATALOG_AND_DISCOVERY.md) (resolver), [`AGENT_DISTRIBUTION.md`](../../maintainers/plans/AGENT_DISTRIBUTION.md) (catalog sidecar pattern), [`INTEGRATIONS.md`](../../maintainers/plans/INTEGRATIONS.md) (integration setup), and the SEF-X track ([`ASF-SEF-MASTER-PLAN.md`](../../../../governance/tickets/plans/ASF-SEF-MASTER-PLAN.md)) for GATE-SEF-CONSUME.

## Open decisions

OD-SFX-07, 08, 11, 12, 13 and R2-01 are open; OD-SFX-05, 06, 09, 10 and 14 were decided on 2026-12-13 ([decision register](../../maintainers/qualification/SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), section 2.3). OD-SFX-13 gates scenario admission only, not SFX closure. Conflicts C-SEF-01..04, C-RDY-01, C-AF-01, C-IIAC-01 and C-ECAP-01 (settled for SFX by OD-SFX-06) are tracked in [`SFX_GAP_REGISTER.md`](../../maintainers/qualification/scenario_factory_x/SFX_GAP_REGISTER.md); C-OD-01 is resolved by OD-SFX-16.
