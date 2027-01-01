# SCENARIO-FACTORY-X progress register

**Status: ACCEPTED. Active once `development` contains the finalization change that adds OD-SFX-ROADMAP-ACCEPTANCE.md (the follow-up to PR #1057), on `development` and every ref cut from it; a candidate for activation until then. Authorizes no work.**

**Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

Entry point: [roadmap](SCENARIO_FACTORY_ROADMAP.md). Facts: audit baseline `266357417e253c1b3cb39a5b1175ef8b152dbba7`, actual base `2562ca78c` (#1046 and #1048 reconciled; documentation only, no recorded gate or SFX status changed). Later integration head `78e10d66a`: the commits after the base touch no SFX source. Merge SHAs are those recorded in [`SFX_INDEX.md`](scenario_factory_x/SFX_INDEX.md) and the [SHA ladder](scenario_factory_x/SFX_SHA_LADDER.md); they were not re-qualified here. Qualified roadmap candidate `a30e14cf48b4bbca170c370f4284348c0b0eb864`; `development` head at the finalization follow-up `5617c23b5c46314d407fd979c3f405a22a0b084a` ([acceptance record](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). "From merge" below means from the time `development` contains the finalization change that adds the acceptance record.

## 1. Programme flags

| Flag | Value |
|---|---|
| `CANONICAL_ROADMAP` | ACCEPTED |
| `SSOT` | ACTIVE (from merge) |
| `ROADMAP_PUBLICATION` | PUBLISHED (from merge); publication is not delivered runtime |
| `PRODUCT_IMPLEMENTATION` | NOT STARTED |
| `EXECUTION_MANDATE` | No mandate artifact exists. The Operator's start order of 2026-12-26 ([OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md)) covers implementation on an isolated branch; the [conditional record](scenario_factory_x/SFX_CONDITIONAL_EXECUTION_MANDATE.md) of 2026-12-13 is amended by it |
| `SCENARIO-FACTORY-X` | NOT CLOSED |
| `SFX_PRE_FREEZE_DOCS_CLOSED` (documentation status) | Reached (PR #507, `7d1d89415eb234531b6f6592160c1bcbd236b859`) |
| `SFX_PRE_IMPLEMENTATION_READY` | Not granted; `PRE_IMPLEMENTATION_READY_SHA` unset |
| `IMPLEMENTATION_AUTHORIZED` | Isolated branch only (OD-SFX-22; PF-4 settled by OD-SFX-23); real gated consumption, activation, publication on `development` and final acceptance: NO |
| ARCH-FREEZE | CLOSED, published 2027-01-01 with declared residuals ([closure](arch_freeze_program/w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md)); `FREEZE_CERTIFICATION_SHA` = `af686cd497310f2133eae49caac86428a2a77546` |
| GATE-SFX-ENTRY | Met: 9 of 9 conditions on 2027-01-01; the inventory pin and PF-3 confirmed by [OD-SFX-29](scenario_factory_x/operator_decisions/OD-SFX-29.md) ([evaluation](scenario_factory_x/SFX_GATE_ENTRY_EVALUATION.md)) |
| GATE-SEF-CONSUME | Not met (ADR-SEF-001 Proposed) |
| GATE-SFX-FULL | Not met |
| SFX product code | None: `agents/scenario_factory/` and `applications/scenario_studio_application/` do not exist |
| ADR-SFX-001..006 | Accepted as amended on 2026-12-13 ([OD-SFX-06](scenario_factory_x/operator_decisions/OD-SFX-06.md)) |
| OD-SFX-05, 09, 14 | Decided on 2026-12-13 ([decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md), section 2.3) |

**Entry conditions PF-3 and PF-4 of GATE-SFX-ENTRY (F-04):** PF-3 (walkthrough of IDE Toolkit v0 on the REF-1 problem text, with the recorded result) SETTLED on 2026-12-30 by the fourth walkthrough, of the published toolkit v0, done by independent sessions as `SIMULATED` under [OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md) and accepted with findings ([record](scenario_factory_x/SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30)); PF-4 (GEN set under restricted access, custody outside agent workspaces, integrity re-confirmed, record updated by an entitled owner) SETTLED on 2026-12-27 by [OD-SFX-23](scenario_factory_x/operator_decisions/OD-SFX-23.md) with a new set (`SFX-GEN-SEAL-02`); access is restricted by a rule, not by a technical barrier. The recorded GEN digest shows integrity only. PF-4 no longer holds back the start of factory code (OD-SFX-22).

**Evidence notes for SFS-W0-02, -03, -05, -06** (they change no status and open no gate): [inventory re-pin](scenario_factory_x/SFX_CAPABILITY_INVENTORY_REPIN_RECORD.md), [blank GEN custody form](scenario_factory_x/SFX_GEN_CUSTODY_RECORD_FORM.md) (not used; PF-4 was settled by OD-SFX-23), [ADR acceptance](scenario_factory_x/SFX_ADR_ACCEPTANCE_EVIDENCE.md), [entry decisions](scenario_factory_x/SFX_ENTRY_DECISIONS_EVIDENCE.md).

**Adopted dependency (gate not reached):** `GATE-INTELLIGENCE-CONSUME` for historical SFX-P5+ work is an external gate of the 37 units that carry GATE-SFX-ENTRY since the adoption of 2026-12-13 (`OD-II-W0-06-ADOPTION-01`; T-IGX-079-F R8; II-W0-06 / IX-R02). II-FIND-11 was reconciled in its own batch (AM-12, PR #1887, merge `55eff1a9`); the independent G6 audit of II-W0-06 was accepted as CONDITIONAL PASS under OD-II-W0-06-G6-CLOSURE-01 ([roadmap section 3.4](SCENARIO_FACTORY_ROADMAP.md), SC-10 `CLOSED_ON_ADOPTION`).

## 2. Reporting waves

"Published" means documents are on `development`. It is not delivered runtime functionality. Waves are a reporting grouping only; blockers belong to units ([roadmap section 4](SCENARIO_FACTORY_ROADMAP.md#4-canonical-product-graph)). A gate named under "Open" blocks real consumption, activation, publication and final acceptance, not implementation on the isolated branch (OD-SFX-22).

| Wave | Historical units | Documentation | Runtime / product | Open |
|---|---|---|---|---|
| W0 | P0-01..03 | Published (PR #482, `0140bc6b5`) | none | Five known `roadmap_replay_x` group C failures recorded by the dossier |
| W1 | P1-01..03, P2-01..02 | Published (PR #486, `9a1dee280`); 17 contract designs; 6 ADRs, Accepted as amended on 2026-12-13 | none | none |
| W2 | P3-01..02, P4-A01..02 | Published (PR #487, `c323dbd41`; corrections #493, #496, #498, #500) | IDE toolkit v0 texts only (proposal-only, L1) | PF-3 settled by walkthrough 4 (2026-12-30, `SIMULATED`, separate scorer) on the published texts: accepted with findings, 0 Critical, one new Major (PF3-F36), corrected on the SFX integration branch and not re-checked. Walkthrough 3 (2026-12-30, `SIMULATED`, separate scorer), on corrected texts of the SFX integration branch: accepted with findings; all four earlier Major findings are resolved, one new Major (PF3-F26) is corrected in the texts and not re-checked; usability round 0 run 2026-12-29 as `SIMULATED`, re-test of the same day closed both Critical findings on the prototype, recorded the time-to-scenario proxy baseline and found one new Critical (UXF-RT-01), closed on the prototype in a second re-test; Major findings stay open for the product (SFX-U38; [round 0 report](scenario_factory_x/SFX_USABILITY_ROUND_0_REPORT.md)) |
| R2 overlay | MP §18, R2 documents, 6 proposed schemas | Published (PR #756, #757) | none | Row-level status still PROPOSED (SC-02) |
| W3 | P4-B01..02, P5-01..07, R2-W3-01..05 | planned | not started | BLOCKED: GATE-SFX-ENTRY (P4-B01..02 superseded by D1) |
| W4 | P6, P7, P8, R2-W4-01..08 | planned | not started | BLOCKED: GATE-SFX-ENTRY; additionally GATE-SEF-CONSUME for SFX-U13 and U22, OD-SEF-R2 for SFX-U22 |
| W5 | P9, P10, R2-W5-01..07 | planned | not started | BLOCKED: GATE-SFX-ENTRY; OD-SEF-R2 for SFX-U23 |
| W6 | P11, R2-W6-01..05 | planned | not started | BLOCKED: GATE-SFX-ENTRY and unit inputs |
| W7 | P12, R2-W7-01..07 | planned | not started | BLOCKED: GATE-SFX-ENTRY, GATE-SEF-CONSUME and unit inputs; OD-SFX-07/08 |
| W8 | P13, R2-W8-01..05 | planned | not started | BLOCKED: unit inputs of SFX-U36 and U37; OD-SFX-11 |

This table and the milestones describe `development`. On the isolated branch `sfx-integration` (OD-SFX-22), state of 2026-12-30: tasks SFS-W1-01..06, SFS-W2-02..11, SFS-W3-01..04 and SFS-W4-01..06 of the [delivery specification](../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md) are IMPLEMENTED, PENDING VERIFICATION. Their code and tests are written; pytest, qualification and publication have not taken place, so no task is accepted and no gate is met by them.

## 3. Milestones

| Milestone | Units | State |
|---|---|---|
| M1 Core Product Foundation | SFX-U01..U06 | Not started |
| M2 REF-1 ASSISTED SANDBOX POC | SFX-U19 | Not started |
| M3 REF-1 BOUNDED AUTONOMOUS POC | SFX-U25 | Not started; not activatable |
| M4 Full Qualification | SFX-U36 | Not started |
| M5 SCENARIO-FACTORY-X CLOSED | SFX-U37 | Not started |

On `development` all 38 canonical units are not started. `DOCUMENTATION_HANDOFF_PREPARED` is a documentary state: the handoff document is published ([`SFX_IMPLEMENTATION_HANDOFF.md`](scenario_factory_x/SFX_IMPLEMENTATION_HANDOFF.md)).

## 4. Findings kept on record

| Finding | State |
|---|---|
| LA-SFX-01 (control of an existing remote branch only partly covered) | OPEN; owner: Layer A ([roadmap section 12.1](SCENARIO_FACTORY_ROADMAP.md#121-req-sfx-053-coverage-in-layer-a)) |
| LA-SFX-02 (no clear coverage of the upstream-invariance check) | OPEN; owner: Layer A |
| LA-SFX-03 (historical Operator-only merge differs from today's guarded merge) | OPEN; owner: Layer A |
| `F-GOV-01` | `OPERATOR_ACCEPTED_WITH_FINDING` ([record](scenario_factory_x/operator_decisions/OD-SFX-R2-GOV-01.md), not signed) |
| `G6_GOVERNANCE_VERDICT` | `NONCOMPLIANT` |
| F-R1-01, F-ATTR-01 | Open, LOW |
| T-IGX-070-A, T-IGX-070-C ticket lifecycle | `plan_pending` in the ticket files |
| II-FIND-11 (T-IGX-070-C digest mismatch `5b15f41e…` vs `7c039ad2…`) | Reconciliation contract accepted (R10); executed 2026-12-13 as AM-12 (PR #1887, merge `55eff1a9`); signed OD-SFX-R2 preserved |
| II-FIND-12 ("sole mandatory predecessor" of SCENARIO-GATE in the [wave 6 packet](scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md)) | Wording "required, not only" accepted (R11); applied as AM-09 on 2026-12-13 (`OD-II-W0-06-ADOPTION-01`) |

## 5. Maintenance rule

This register records observed state only. A change of state needs a source record (merge SHA, signed decision, qualification evidence). Updating it grants nothing.
