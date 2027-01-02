# SCENARIO-FACTORY-X — campaign index

**SFX source of truth (accepted roadmap set):** [`SCENARIO_FACTORY_ROADMAP.md`](../SCENARIO_FACTORY_ROADMAP.md) is the single entry point to SFX product scope and its companion registers. **Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](../scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

**Stage ID:** `SCENARIO-FACTORY-X` (SFX) — Enterprise Scenario Factory
**Roadmap status:** `PLANNED / MANDATORY / POST-ARCH-FREEZE PRIORITY`
**Master plan:** [`SFX-MASTER-PLAN.md`](../../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) — Revision R1, operator-approved 2026-11-12; approval scope W0–W2; superseded as a plan from the activation above
**Product vision and implementation handoff (documentation-only):** [SFX_IMPLEMENTATION_HANDOFF.md](./SFX_IMPLEMENTATION_HANDOFF.md) — implementation-facing navigation map for R1 + adopted R2; **not** `PRE_IMPLEMENTATION_READY` or implementation authorization
**Original R2 strategic blueprint (archived input, not canonical):** [INTEGRAX_SFX_R2_STRATEGIC_BLUEPRINT_2026-11-23.md](./r2/research/INTEGRAX_SFX_R2_STRATEGIC_BLUEPRINT_2026-11-23.md) — the historical 2026-11-23 proposal, with adopted semantics governed by master plan §18
**Base pin:** `eadb1c2116feb0a2090b234a36fd4182bd6ace8d` (`origin/development`)
**Sequencing:** OD-SFX-15 — pre-freeze SFX-P0..P4 open; **STOP before SFX-P5**; target `PRE_IMPLEMENTATION_READY` *(historical sequencing text. Later fact: the pre-freeze documentation closeout is recorded as `SFX_PRE_FREEZE_DOCS_CLOSED` in the status table of this index; `SFX_PRE_IMPLEMENTATION_READY` is not granted. The stop is amended by [OD-SFX-22](./operator_decisions/OD-SFX-22.md) for isolated implementation.)*
**Closeout campaign:** [`T-IGX-037-F`](../../../../../governance/tickets/T-IGX-037-F.md) — documentation reconciliation before ARCH-FREEZE; target status `SFX_PRE_FREEZE_DOCS_CLOSED` (not `SFX_PRE_IMPLEMENTATION_READY`)
**R2 amendment package (historical — DOCUMENTATION_PREPARED):** [SFX_R2_AMENDMENT_DOSSIER.md](./SFX_R2_AMENDMENT_DOSSIER.md) · [T-IGX-070-A](../../../../../governance/tickets/T-IGX-070-A.md) — pre-canonical R2 design artifacts; **not** binding R1 replacement<br>
**R2 publication:** PR #756–#757 **MERGED** @ `7ddd53266d32ce47f059456e110e414b92248453` — [SFX_R2_CORRECTIVE_DOSSIER.md](./SFX_R2_CORRECTIVE_DOSSIER.md) · [SFX_R2_PUBLICATION_HANDOFF.md](./SFX_R2_PUBLICATION_HANDOFF.md)<br>
**R2 ARCHITECTURE APPROVED:** G2 plan @ `f33501780a62ae82a718834b6521adc856ec9bfb` · G3 operator adoption @ `81c51263ea672e0f4d886dd0dc85bcf646849108` · [`T-IGX-070-C`](../../../../../governance/tickets/T-IGX-070-C.md) · [`OD-SFX-R2-CANONICAL-ADOPTION.md`](./operator_decisions/OD-SFX-R2-CANONICAL-ADOPTION.md) · master plan [**§18**](../../../../../governance/tickets/plans/SFX-MASTER-PLAN.md#18-r2-architectural-overlay-mission--autonomy--business-evaluation)<br>
**SFX IMPLEMENTATION:** `IMPLEMENTATION_AUTHORIZED` = isolated branch only; PF-4 was settled on 2026-12-27 by [OD-SFX-23](./operator_decisions/OD-SFX-23.md) ([OD-SFX-22](./operator_decisions/OD-SFX-22.md)); consumption, activation, publication and final acceptance: NO — conditions of ARCH-FREEZE and GATE-SFX-ENTRY unchanged<br>
**Tickets:** [`T-IGX-037-A`](../../../../../governance/tickets/T-IGX-037-A.md) · [`T-IGX-037-B`](../../../../../governance/tickets/T-IGX-037-B.md) · [`T-IGX-037-C`](../../../../../governance/tickets/T-IGX-037-C.md) · [`T-IGX-037-D`](../../../../../governance/tickets/T-IGX-037-D.md) · [`T-IGX-037-E`](../../../../../governance/tickets/T-IGX-037-E.md) · [`T-IGX-070-A`](../../../../../governance/tickets/T-IGX-070-A.md)

## Authority map (one SSOT per concern)

Historical map of the dossier. From activation, what binds is fixed only by the [source register](../SCENARIO_FACTORY_SOURCE_REGISTER.md).

| Concern | SSOT artifact |
| --- | --- |
| Programme sequence and stage status | [`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`](../../plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md) §3, §3.0.7b, §5 |
| Campaign scope, architecture, gates (binding) | [`SFX-MASTER-PLAN.md`](../../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) |
| Campaign WBS and units (with tickets) | [`SFX_WBS.md`](./SFX_WBS.md) |
| Gaps SFX-GAP-* and conflicts register | [`SFX_GAP_REGISTER.md`](./SFX_GAP_REGISTER.md) |
| Requirements REQ-SFX-001..054 | [`SFX_REQUIREMENTS_TRACEABILITY.json`](./SFX_REQUIREMENTS_TRACEABILITY.json) |
| SHA ladder | [`SFX_SHA_LADDER.md`](./SFX_SHA_LADDER.md) |
| Entry readiness, external dependencies, PF-3 and PF-4 checklists (2026-12-13) | [`SFX_ENTRY_READINESS.md`](./SFX_ENTRY_READINESS.md) |
| Open Operator decisions, one package (proposals only) | [`SFX_ENTRY_DECISION_PACKAGE.md`](./SFX_ENTRY_DECISION_PACKAGE.md) |
| Conditional execution mandate and start instruction (not in force) | [`SFX_CONDITIONAL_EXECUTION_MANDATE.md`](./SFX_CONDITIONAL_EXECUTION_MANDATE.md) |
| Usability round 0 kit, SFX-U38 | [`SFX_USABILITY_ROUND_0_KIT.md`](./SFX_USABILITY_ROUND_0_KIT.md) |
| Usability round 0 report, SFX-U38 (`SIMULATED`, 2026-12-29) | [`SFX_USABILITY_ROUND_0_REPORT.md`](./SFX_USABILITY_ROUND_0_REPORT.md) |
| Operator decisions | [`operator_decisions/`](./operator_decisions/) |
| Drafts of open Operator decisions (unsigned) | [`decision_drafts/`](./decision_drafts/README.md) |
| Operations runbook (incident, recovery, customer data requests) | [`operations/SFX_OPERATIONS_RUNBOOK.md`](./operations/SFX_OPERATIONS_RUNBOOK.md) |
| Installation and operation guide of the LAB host | [`operations/SFX_INSTALLATION_GUIDE.md`](./operations/SFX_INSTALLATION_GUIDE.md) |
| Rehearsals of the runbook (SIMULATED) | [`operations/rehearsals/`](./operations/rehearsals/) |
| Measurement of the reconciliation rules (SIMULATED) | [`SFX_R2_RECONCILIATION_MEASUREMENT.md`](./SFX_R2_RECONCILIATION_MEASUREMENT.md) |
| Report and record templates | [`report_templates/`](./report_templates/README.md) |
| Capability pair (hub pointers) | [`architecture/SCENARIO_FACTORY.md`](../../../capabilities/architecture/SCENARIO_FACTORY.md) · [`plan/SCENARIO_FACTORY.md`](../../../capabilities/plan/SCENARIO_FACTORY.md) |
| Research, inventory, design, UX, IDE walkthrough (W1–W2) | `docs/project/maintainers/qualification/scenario_factory_x/` (_created by T-IGX-037-B..E_) |
| ADR-SFX-001..006 | `docs/project/technical/adr/entries/<date>/ADR-SFX-00N.md` (_T-IGX-037-C; Accepted as amended, OD-SFX-06_) |
| SEF-X dependency (GATE-SEF-CONSUME) | [`ASF-SEF-MASTER-PLAN.md`](../../../../../governance/tickets/plans/ASF-SEF-MASTER-PLAN.md) |

## Operator decision records

Records are written under [`operator_decisions/`](./operator_decisions/). The implementer does not sign; each record holds its own signature status (`PENDING SIGNATURE` until signed by the operator or a commissioned delegate).

| Record | Subject |
| --- | --- |
| [`OD-SFX-01.md`](./operator_decisions/OD-SFX-01.md) | Placement and stage registration (first product priority after ARCH-FREEZE; SFX consumes SEF-X and READINESS-X) |
| [`OD-SFX-02.md`](./operator_decisions/OD-SFX-02.md) | Studio stack: React + TypeScript + Vite SPA in the Tier-3 host, FastAPI backend on `fastapi_core` |
| [`OD-SFX-03.md`](./operator_decisions/OD-SFX-03.md) | IDE model: one factory core; CLI offline + agent-env skills/rules/agents; optional MCP live mode |
| [`OD-SFX-04.md`](./operator_decisions/OD-SFX-04.md) | Pre-freeze scope: docs, roadmap, research, design, IDE toolkit v0 in agent-env only |
| [`OD-SFX-15.md`](./operator_decisions/OD-SFX-15.md) | Pre-freeze sequencing: SFX-P0..P4 now; STOP before SFX-P5; target `PRE_IMPLEMENTATION_READY` |
| [`OD-SFX-16.md`](./operator_decisions/OD-SFX-16.md) | C-OD-01 resolution (adapters ship with agent-env); delegated ticket approvals; sub-session independence |
| [`OD-SFX-21.md`](./operator_decisions/OD-SFX-21.md) | Pre-freeze closure scope: human usability pilot (round 0, TTFS with people) removed from the documentation closure. Recorded, not signed. Takes number 21 because OD-SFX-17..20 are PROPOSED in `SFX_GAP_ANALYSIS.md` |
| [`OD-SFX-22.md`](./operator_decisions/OD-SFX-22.md) | Forward delivery flow, meaning of the external gates, consolidated re-bind. Recorded, not signed |
| [`OD-SFX-23.md`](./operator_decisions/OD-SFX-23.md) | Replacement of the lost GEN set (`SFX-GEN-SEAL-02`) and simplified custody; settles PF-4 |
| [`OD-SFX-24.md`](./operator_decisions/OD-SFX-24.md) | Atomic create in the platform file storage and the approval grant of a LAB Studio host. Recorded, not signed; SFX integration branch only until publication |
| [`OD-SFX-25.md`](./operator_decisions/OD-SFX-25.md) | Microsoft Defender as the malware scanner of Scenario Studio. Recorded, not signed; SFX integration branch only until publication |
| [`OD-SFX-26.md`](./operator_decisions/OD-SFX-26.md) | Independent sessions play the roles of external people (usability rounds, PF-3 walkthrough); results labelled `SIMULATED`. Recorded, not signed |
| [`OD-SFX-27.md`](./operator_decisions/OD-SFX-27.md) | Two answers of the platform MCP boundary accepted as a deviation from PC-2 and PC-4. Recorded, not signed; SFX integration branch only until publication |
| [`OD-SFX-28.md`](./operator_decisions/OD-SFX-28.md) | The door is an input of the operation for PC-4; records keep it. Recorded, not signed; SFX integration branch only until publication |
| [`OD-SFX-29.md`](./operator_decisions/OD-SFX-29.md) | Capability inventory pin (revision 3) and PF-3 result confirmed for GATE-SFX-ENTRY |
| [`OD-SFX-30.md`](./operator_decisions/OD-SFX-30.md) | Scope rules for Release 2. Recorded, not signed; starts no Release 2 work |
| [`OD-SFX-31.md`](./operator_decisions/OD-SFX-31.md) | Supplement to the roadmap: isolation, language model, factory-only rule, benchmark, interface components. Recorded, not signed; the merge by the Operator confirms the rendering |
| [`OD-SFX-32.md`](./operator_decisions/OD-SFX-32.md) | Platform sandbox without outgoing traffic (e2b, synthetic data), and the start of Release 2. Recorded, not signed |

The Operator decided OD-SFX-05, 06, 09, 10, 14, 17..20, R2-03 and R2-04 on 2026-12-13 (records below). OD-SFX-07, 08, 11, 12, 13 and R2-01 stay open; their recommendations are in [`SFX_ENTRY_DECISION_PACKAGE.md`](./SFX_ENTRY_DECISION_PACKAGE.md).

| Record of 2026-12-13 | Decision |
| --- | --- |
| [`OD-SFX-05.md`](./operator_decisions/OD-SFX-05.md) | Node LTS and `npm`; committed lockfile as an enumerated IIAC neutral row; path-filtered web workflow |
| [`OD-SFX-06.md`](./operator_decisions/OD-SFX-06.md) | ADR-SFX-001..006 Accepted as amended, with the answers to their open questions (this includes C-ECAP-01 / OD-ECAP-16 for SFX) |
| [`OD-SFX-09.md`](./operator_decisions/OD-SFX-09.md) | Re-bind after every reporting wave (ECAP A1-A8, D1-D6, ACT-N11); rhythm amended by OD-SFX-22: one consolidated record |
| [`OD-SFX-14.md`](./operator_decisions/OD-SFX-14.md) | SFX-scoped SAST and dependency jobs first; global gates unchanged |
| [`OD-SFX-10.md`](./operator_decisions/OD-SFX-10.md) | One-way edge SFX to SEF-X; SFX as named intake consumer; human submission stays |
| [`OD-SFX-17.md`](./operator_decisions/OD-SFX-17.md) | Any door may record approvals, only with a human-attributable principal; API-key callers at L0 and L1 |
| [`OD-SFX-18.md`](./operator_decisions/OD-SFX-18.md) | Self-approval forbidden on gated transitions; separate human decision for dossier export |
| [`OD-SFX-19.md`](./operator_decisions/OD-SFX-19.md) | Synthetic documents only in version 1 |
| [`OD-SFX-20.md`](./operator_decisions/OD-SFX-20.md) | Platform findings handed over to their owners; the record is the handover |
| [`OD-SFX-R2-03.md`](./operator_decisions/OD-SFX-R2-03.md) | REF-1 is the first commercial slice |
| [`OD-SFX-R2-04.md`](./operator_decisions/OD-SFX-R2-04.md) | Internal demonstration before GATE-SFX-FULL allowed, labelled `NOT PRODUCTION` |

**Delegation records:**

- [`DELEGATION-SFX-PRE-FREEZE.md`](./operator_decisions/DELEGATION-SFX-PRE-FREEZE.md): a dedicated delegate session may write the `Approved:` lines of T-IGX-037-A..E only. It signed them in commit `250d3aeeb`. This record does not delegate:
  - OD signatures;
  - ADR acceptance;
  - IIAC activation;
  - FRZ promotion;
  - merges;
  - GATE-SFX-ENTRY;
  - any SFX-P5+ ticket.
- [`DELEGATION-SFX-OD-SIGNING.md`](./operator_decisions/DELEGATION-SFX-OD-SIGNING.md): a separate dedicated signing session may sign OD-SFX-01..04, 15 and 16 only. It signed them in commit `4758c4051`.

## Phase status

| Phase | Wave | Scope | Ticket | Status |
| --- | --- | --- | --- | --- |
| P0 | W0 | Roadmap registration A1–A10, SSOT plan, capability pair, dossier skeleton, OD records | T-IGX-037-A | **Published** — PR #482, merge `0140bc6b5`. W0 review `REVIEW_PASS_WITH_FINDINGS`. `roadmap_replay_x` shows the 5 earlier group C failures (`PDC_REG_DIAGNOSIS`) |
| P1 | W1 | Competitive evidence matrix, IDE/MCP facts, capability inventory re-pin | T-IGX-037-B | **Published** — PR #486, merge `9a1dee280` (shared with P2) |
| P2 | W1 | ADR-SFX-001..006 (Proposed), contract schema drafts, canonicalization, metrics, gap analysis | T-IGX-037-C | **Published** — PR #486, merge `9a1dee280`. ADR-SFX-001..006 Accepted as amended on 2026-12-13 (OD-SFX-06); 17 JSON schemas |
| P3 | W2 | UX design, prototype, usability protocol, GEN set seal (human round 0 removed from the pre-freeze closure by OD-SFX-21) | T-IGX-037-D | **Published** — PR #487, merge `c323dbd41`; corrections PR #493 and #500. Usability protocol: every result field `NOT_RUN`. GEN seal states integrity, not confidentiality |
| P4 | W2 / W3 | P4-A01/A02 proposal-only IDE toolkit v0 (W2); P4-B01/B02 generator + role registry (W3) | T-IGX-037-E (A01/A02); TBD (post-freeze) for B01/B02 | A: **Published** — PR #487 plus corrections PR #493, #496 (`3f7cb7ea1`) and #498 (`c7a3ba858`); dry run `DRY_RUN_COMPLETE_WITH_FINDINGS`; PF-3 walkthrough of the published texts [recorded](./SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30) on 2026-12-30 as `SIMULATED`, accepted with findings; B: **Blocked** (GATE-SFX-ENTRY) |
| GATE-SFX-ENTRY | — | ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted; OD-SFX-05/09/14 signed; inventory re-pinned; GEN set sealed; PF-3 and PF-4 settled ([roadmap definition](../SCENARIO_FACTORY_ROADMAP.md), which governs) | — | **Not met** |
| P5 | W3 | Tier-2 package, contracts, canonicalizer, persistence adapters, Tier-3 host, service + CLI v0 | TBD (post-freeze) | **Blocked** (ARCH-FREEZE, GATE-SFX-ENTRY) |
| P6 | W4 | Discovery agent, spec author + validator, session resume | TBD (post-freeze) | **Blocked** |
| P7 | W4 | Resolver, blueprint/profile composer, integration setup, semantic diff | TBD (post-freeze) | **Blocked** |
| P8 | W4 | Engineering handoff: scaffold adapter, job lifecycle, agentic adapter | TBD (post-freeze) | **Blocked** (P8-03 also GATE-SEF-CONSUME) |
| P9 | W5 | Test planner, self-escalation, supply-chain, isolation and adversarial gates | TBD (post-freeze) | **Blocked** |
| P10 | W5 | Studio API, MCP surface, parity suite, web, SPA hosting, IDE toolkit v1 | TBD (post-freeze) | **Blocked** |
| P11 | W6 | Run reporter, ROI model, catalog sidecar, admission dossier export | TBD (post-freeze) | **Blocked** |
| P12 | W7 | REF-1..3 both modes, GEN set reveal, usability rounds 1–3, performance | TBD (post-freeze) | **Blocked** (also GATE-SEF-CONSUME) |
| P13 | W8 | Evidence + SHA ladder, ENT-AUDIT CHANGED-SINCE, IIAC product certification, operator closure | TBD (post-freeze) | **Blocked** (GATE-SFX-FULL) |

## Closeout campaign status (T-IGX-037-F)

| Status | State |
| --- | --- |
| `SFX_PRE_FREEZE_DOCS_CLOSED` | **Reached on the merge of the pin PR that carries this line.** Closeout PR #507 merged as `7d1d89415eb234531b6f6592160c1bcbd236b859` (head `cb51ed02153957bd0331995bb5182b326e3449f3`, CI 6 pass, 0 fail). Independent review: text audit and three image rounds, final verdict `PASS_WITH_FINDINGS`, no open BLOCKER or HIGH. SHA ladder rungs P0, P1, P2, P3, P4 and `GEN_SEAL_SHA` are pinned in [`SFX_SHA_LADDER.md`](./SFX_SHA_LADDER.md). This pin PR cannot record its own merge SHA. Closure line: `SFX_PRE_FREEZE_DOCS_CLOSED — INDEPENDENTLY REVIEWED — PUBLIC DOCUMENTATION PUBLISHED — STOP BEFORE ARCH-FREEZE`. |
| `SFX_PRE_IMPLEMENTATION_READY` | **Not granted.** A separate, later operator decision. `PRE_IMPLEMENTATION_READY_SHA` stays `_unset_`. |

Open on the ready path, outside the closeout: GEN content confidentiality before `SFX-P12-04`, the five known `roadmap_replay_x` group C failures and ARCH-FREEZE. ADR acceptance (OD-SFX-06) and OD-SFX-05/09/14 were decided on 2026-12-13.

## Terminal state (target — not claimed)

Pre-freeze: `ROADMAP REGISTERED → RESEARCH CITED → ADRs PROPOSED → UX + GEN SEAL → IDE TOOLKIT v0 → PRE_IMPLEMENTATION_READY`.

Stage: `GATE-SFX-ENTRY → W3..W7 (one consolidated REBIND record naming every wave) → GATE-SFX-FULL → INDEPENDENT AUDIT → IIAC PRODUCT CERTIFICATION → SCENARIO-FACTORY-X — CLOSED — INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION) — PUBLISHED`.

SFX closure certifies the factory only. It admits no generated scenario to production; admission happens outside SFX (OD-SFX-13 owner, SCENARIO-GATE, PROD-Q).
Corrective: [T-IGX-070-B](../../../../../governance/tickets/T-IGX-070-B.md).
