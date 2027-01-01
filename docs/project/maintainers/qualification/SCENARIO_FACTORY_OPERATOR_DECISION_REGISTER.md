# SCENARIO-FACTORY-X Operator decision register

**Status: ACCEPTED. Active once `development` contains the finalization change that adds OD-SFX-ROADMAP-ACCEPTANCE.md (the follow-up to PR #1057), on `development` and every ref cut from it; a candidate for activation until then. Authorizes no work. Signs nothing and changes no signed decision text.**

**Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

Entry point: [roadmap](SCENARIO_FACTORY_ROADMAP.md). Status basis: audit baseline `266357417e253c1b3cb39a5b1175ef8b152dbba7`, actual base `2562ca78c` (#1046 and #1048 reconciled; documentation only, no recorded gate or SFX status changed). Later integration head `78e10d66a`: the commits after the base touch no SFX source. The decision records in [`operator_decisions/`](scenario_factory_x/operator_decisions/) are the source; this table is an index.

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
| [OD-SFX-22](scenario_factory_x/operator_decisions/OD-SFX-22.md) (2026-12-26) | Forward delivery flow; the external gates block real consumption, activation, publication and final acceptance, not isolated implementation, which waits only for PF-4 (GEN custody) and, for Studio web code, round 0; one consolidated re-bind (amends the rhythm of OD-SFX-09) |
| [OD-SFX-23](scenario_factory_x/operator_decisions/OD-SFX-23.md) (2026-12-27) | The lost GEN set is replaced by a newly written one (`SFX-GEN-SEAL-02`); custody in the parent directory of the project with a read prohibition and no technical barrier; settles PF-4 |
| [OD-SFX-24](scenario_factory_x/operator_decisions/OD-SFX-24.md) (2026-12-27) | SFX adds `put_if_absent` to the platform filesystem object storage; a local administrator command grants a named person the right to approve, without the runtime policy layer; OD-SFX-17 and OD-SFX-18 unchanged |
| [OD-SFX-25](scenario_factory_x/operator_decisions/OD-SFX-25.md) (2026-12-29) | The Studio host may scan uploaded sources with the Microsoft Defender of its machine; anything not explicitly clean stays quarantined; OD-SFX-19 unchanged |
| [OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md) (2026-12-29) | Independent sessions play the roles of external people (usability rounds, PF-3 walkthrough, outside checks); results are labelled `SIMULATED`; signatures and human approvals inside the product are not covered |
| [OD-SFX-27](scenario_factory_x/operator_decisions/OD-SFX-27.md) (2026-12-31) | On the composed MCP door the platform answers `MCP_PRINCIPAL_REQUIRED` and `MCP_RESULT_BOUND_EXCEEDED` are accepted as a deviation from PC-2 and PC-4; no other difference between the doors is accepted |
| [OD-SFX-28](scenario_factory_x/operator_decisions/OD-SFX-28.md) (2027-01-01) | Records keep the door they were made through; the door is an input of the operation for PC-4, and between two doors only the door members and the digests that follow from them differ |
| [OD-SFX-29](scenario_factory_x/operator_decisions/OD-SFX-29.md) (2027-01-01) | The capability inventory pin (revision 3) and the PF-3 result are confirmed for GATE-SFX-ENTRY |
| [OD-SFX-30](scenario_factory_x/operator_decisions/OD-SFX-30.md) (2027-01-01) | Release 2: a specification of its own, the scenarios to regenerate, the rule for known limitations and the name of the state without customer confirmation; starts no Release 2 work |
| [OD-SFX-31](scenario_factory_x/operator_decisions/OD-SFX-31.md) (2027-01-01) | Isolated execution of generated code and a live language model block the acceptance of Release 1; model configuration, interface languages, scheduled diagnosis and the opportunity portfolio belong to Release 2; new business scenarios come only from the factory; the delivery economics benchmark and the interface component rule are mandatory |
| [OD-SFX-32](scenario_factory_x/operator_decisions/OD-SFX-32.md) (2027-01-01) | The platform sandbox provider e2b enforces and attests a denial of outgoing traffic, in a pull request of its own; synthetic data only in Release 1; Release 2 starts with the tasks whose technical dependencies are met |
| [OD-SFX-R2-GOV-01](scenario_factory_x/operator_decisions/OD-SFX-R2-GOV-01.md) | Accept F-GOV-01 scoped, with the governance finding kept |
| R8 in [T-IGX-079-F](../../../../governance/tickets/T-IGX-079-F.md) (2026-12-04) | As SFX owner: SFX-P5+ needs the GATE-SFX-ENTRY predicates and `GATE-INTELLIGENCE-CONSUME`; R1/R2 unchanged. Formal adoption executed on 2026-12-13 under `OD-II-W0-06-ADOPTION-01` (SC-10 `CLOSED_ON_ADOPTION`). Amended by OD-SFX-22 (2026-12-26) for implementation on an isolated branch only |
| [OD-SFX-ROADMAP-ACCEPTANCE](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md) (2026-12-07) | Acceptance of the roadmap set, D1-D5, F-01..F-04 and the source-of-truth cut-over (section 2.2) |
| R10, R11 in [T-IGX-079-F](../../../../governance/tickets/T-IGX-079-F.md) (2026-12-04) | II-FIND-11 reconciliation contract (a `T-IGX-070-C` change only by a separate authorized batch); II-FIND-12 SCENARIO-READINESS-X is a required, not the only, predecessor |

### 2.1 Decisions D1-D5 (later scoped supersession)

Provenance of every row: Operator chat order FINAL CANONICAL ROADMAP CORRECTION - PR #1057, 2026-12-07. They are recorded chat decisions, not signed records. Each supersedes earlier text only inside its scope. They accept no ADR, sign nothing and authorize no implementation. They were approved again with the acceptance order of section 2.2.

| ID | Decision | Scoped effect on earlier sources |
|---|---|---|
| D1 | The IDE toolkit is an isolated SFX product component: canonical `sfx` CLI, MCP, a product extension installed and invoked explicitly, and the shared SFX service layer, with the same contracts, authorization and artifacts as the Studio. REQ-SFX-026 stays in full. No default change to the shared Execution Environment (`sync_agent_env.py`, `role_registry.yaml`, `agent-env/`, `.claude/`, `.cursor/`, `.codex/`). SFX-P4-B01/B02 are superseded for this requirement, kept with provenance and not marked implemented | OD-SFX-03 (the `agent-env/` offline front door wording), OD-SFX-16 answer (2) (adapters through the shared environment), OD-SFX-12 (no remaining subject for this requirement), MP §10 and §15.1 for these items; ADR-SFX-004 needs an amendment before acceptance |
| D2 | One canonical, acyclic product graph of outcome units with stable IDs, typed dependencies and no artificial whole-wave dependencies; historical R1 and R2 IDs are traceability only | MP §10, §11, §18.5 unit graphs and the R2 WBS DAG, in the target model |
| D3 | Two REF-1 scopes: REF1-ASSISTED-POC (two-way matching suffices) and REF1-FULL-BUSINESS-QUALIFICATION (three-way matching mandatory) | MP §12 and the R2 REF/GEN plan on the match scope (SC-11) |
| D4 | Assisted first, bounded autonomous next; modes `MANUAL`, `ASSISTED`, `BOUNDED_AUTONOMOUS`; SFX milestones M1-M5; autonomy is required for full qualification | The two-mode unit R2-W7-01 |
| D5 | The canonical set is the future single source of truth under a closed source register and cut-over contract. D5 alone activated nothing; the activation follows from the acceptance of section 2.2 and takes effect once `development` contains the finalization change that adds the acceptance record | The master plan is superseded as a plan from then ([source register](SCENARIO_FACTORY_SOURCE_REGISTER.md)) |

### 2.2 Roadmap acceptance and F-01..F-04

Provenance of every row: Operator chat order "SCENARIO-FACTORY-X final roadmap acceptance, publication and SSOT cut-over", 2026-12-07, as recorded by an agent in [OD-SFX-ROADMAP-ACCEPTANCE](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md); no signature block. The order accepts the qualification result (PASS WITH FINDINGS) of candidate `a30e14cf48b4bbca170c370f4284348c0b0eb864`, approves D1-D5, the product architecture, the graph (38 units, 129 edges) and M1-M5, and activates the source of truth on publication. It authorizes no execution mandate and no product implementation, and accepts no ADR.

| ID | Decision | Scoped effect |
|---|---|---|
| F-01 | SFX-U19 and M2 measure and report the actual extraction accuracy on the reference set (value, data source, truth set, method, traceability); the OD-SFX-07 target is mandatory in SFX-U29. No target is set; OD-SFX-07 stays open | SFX-U19, M2; MP §12 on the assisted POC |
| F-02 | SFX-U19 and M2 require REF1-O-01..08 all `PASS` (8/8) with sources and evidence; no other verdict counts as a pass | SFX-U19, M2 |
| F-03 | REQ-SFX-053 is kept for traceability and is not an active functional product requirement; publication safeguards belong to Layer A; gaps LA-SFX-01..03 open. Removes no repository safeguard, governance rule or required check | MP §15.3 becomes `HISTORICAL` |
| F-04 | PF-3 and PF-4 must be settled before GATE-SFX-ENTRY can be formally reached; PF-3 settled by a `SIMULATED` walkthrough under OD-SFX-26, PF-4 settled by OD-SFX-23 | GATE-SFX-ENTRY |

### 2.3 Entry decisions of 2026-12-13

Provenance of every row: the Operator's chat answer of 2026-12-13 to the [entry decision package](scenario_factory_x/SFX_ENTRY_DECISION_PACKAGE.md) (merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6`): groups A and B, OD-SFX-R2-03 and OD-SFX-R2-04 accepted as recommended. Each record was written by an agent from that answer, in the form that section 1 of the package sets; none carries an agent-written `Approved:` line. Section 1 of the package makes this chat answer the signature of these rows, so the heading "not signed" of section 2 does not apply to them. The answer decides no other row of the package: F-3 was decided separately under `OD-II-W0-06-G6-CLOSURE-01`; the rest stay open. These decisions open no gate and authorize no implementation. Where older text of the SFX set still calls one of them open, or ADR-SFX-001..006 Proposed, this section is newer.

| ID | Decision | Bears on |
|---|---|---|
| [OD-SFX-05](scenario_factory_x/operator_decisions/OD-SFX-05.md) | Node LTS and `npm`; committed lockfile as an enumerated IIAC neutral row; path-filtered web workflow; options and consequence confirmed 2026-12-26 | Decision part of GATE-SFX-ENTRY; SFX-U03, SFX-U17 |
| [OD-SFX-06](scenario_factory_x/operator_decisions/OD-SFX-06.md) | ADR-SFX-001..006 Accepted as amended, with the answers to their open questions (this includes C-ECAP-01 / OD-ECAP-16 for SFX) | Decision part of GATE-SFX-ENTRY; SFX-U36 |
| [OD-SFX-09](scenario_factory_x/operator_decisions/OD-SFX-09.md) | Re-bind after every reporting wave (ECAP A1-A8, D1-D6, ACT-N11); rhythm amended by OD-SFX-22; options and consequence confirmed 2026-12-26 | Decision part of GATE-SFX-ENTRY; every post-freeze wave; SFX-U36 |
| [OD-SFX-14](scenario_factory_x/operator_decisions/OD-SFX-14.md) | SFX-scoped SAST and dependency jobs first; global gates unchanged; options and consequence confirmed 2026-12-26 | Decision part of GATE-SFX-ENTRY; SFX-U10, SFX-U17 |
| [OD-SFX-10](scenario_factory_x/operator_decisions/OD-SFX-10.md) | One-way edge SFX to SEF-X; SFX as named intake consumer; human submission stays | GATE-SEF-CONSUME (this condition only); SFX-U13 |
| [OD-SFX-17](scenario_factory_x/operator_decisions/OD-SFX-17.md) | Any door may record approvals, only with a human-attributable principal; API-key callers at L0 and L1 | SFX-U01 contracts; SFX-U06, U13, U14 |
| [OD-SFX-18](scenario_factory_x/operator_decisions/OD-SFX-18.md) | Self-approval forbidden on gated transitions; separate human decision for dossier export | SFX-U01 contracts; SFX-U06, U27 |
| [OD-SFX-19](scenario_factory_x/operator_decisions/OD-SFX-19.md) | Synthetic documents only in version 1 | SFX-U04, U15 |
| [OD-SFX-20](scenario_factory_x/operator_decisions/OD-SFX-20.md) | Platform findings handed over to their owners; the record is the handover | Platform scope |
| [OD-SFX-R2-03](scenario_factory_x/operator_decisions/OD-SFX-R2-03.md) | REF-1 is the first commercial slice | Roadmap priority |
| [OD-SFX-R2-04](scenario_factory_x/operator_decisions/OD-SFX-R2-04.md) | Internal demonstration before GATE-SFX-FULL allowed, labelled `NOT PRODUCTION` | Demonstration use of SFX-U18 |

## 3. Open decisions

| ID | Subject | Blocks | Recommendation recorded in source |
|---|---|---|---|
| OD-SFX-07 | Time-to-scenario, usability and G-1..G-5 targets | Acceptance of SFX-U05, U29, U30, U31, U32, U33; for the source timing: decided by the Operator at the exit of the UX phase | Takes the round-0 baseline of SFX-U38 as input (round 0 run 2026-12-29, `SIMULATED`, with a time-to-scenario value marked `PROXY`; [round 0 report](scenario_factory_x/SFX_USABILITY_ROUND_0_REPORT.md)); no target is set here. The decision also states which targets bind rounds played by sessions; proposal in [OD-SFX-26](scenario_factory_x/operator_decisions/OD-SFX-26.md), point 3 |
| OD-SFX-08 | Inclusion of REF-2 and REF-3 | SFX-U30, SFX-U31; source timing: decided by the Operator at the exit of the design phase | Include both with the C-RDY-01 guard |
| OD-SFX-11 | SFX stage closure | SFX-U37 | After the certification of SFX-U36 |
| OD-SFX-12 (optional) | Pull SFX-P4-B01/B02 before the freeze | nothing; after D1 these items are not required, so the question has no subject for REQ-SFX-026. Not signed, kept | Source: keep in W3 (before D1) |
| OD-SFX-13 | Owner of per-scenario production admission | Production admission only; not an entry condition | Agent Runtime Governance |
| OD-SFX-R2-01 (PROPOSED ID) | Bounded autonomy envelope model | SFX-U21, U22, U23, U25 (`BOUNDED_AUTONOMOUS`) | Adopt with the SEF package |
| OD-SEF-R2 (SEF owner) | Delegated derived intents under a grant | SFX-U22, U23, U25; therefore SFX-U36 (D4) | none by SFX |
| OD-SEF-04 (SEF owner) | Engineering FSM to ticket binding (SEF plan); R2 documents also use the ID for delegation semantics (SC-07) | GATE-SEF-CONSUME | none by SFX |
| OD-SEF-07 or new (SEF owner) | Register SFX as intake consumer (C-SEF-01) | GATE-SEF-CONSUME | none by SFX |

## 4. Proposed decisions

| ID | Subject | Recommendation recorded in source | Affects |
|---|---|---|---|
| PROP-SFX-IDE-01 | Isolated product IDE toolkit | Decided by D1 (section 2.1); no longer open | SFX-U28 |
| PROP-SFX-ROADMAP-01 | Accept this roadmap set and supersede the master plan | Decided by the acceptance order (section 2.2); no longer open. Of the retained contradictions, SC-07 stays open; SC-08 has its missing record since 2026-12-13 (OD-SFX-06, for SFX); SC-10 is `CLOSED_ON_ADOPTION` under `OD-II-W0-06-ADOPTION-01` | Normative source |

## 5. Other items needing an owner action

| Item | State |
|---|---|
| `SFX_PRE_IMPLEMENTATION_READY` and its SHA | Not granted |
| PF-4: GEN set restricted access, custody outside agent workspaces, integrity re-confirmed and record updated by an entitled owner | SETTLED on 2026-12-27 by [OD-SFX-23](scenario_factory_x/operator_decisions/OD-SFX-23.md) with `SFX-GEN-SEAL-02`: custody by a read prohibition, without a technical barrier. The digest is integrity only and is recomputed before the SFX-U32 reveal |
| PF-3: IDE toolkit v0 walkthrough on the REF-1 problem text by an independent session in the role of the Operator (OD-SFX-26), with the recorded result | SETTLED on 2026-12-30 by the fourth walkthrough, of the published toolkit v0: accepted with findings by a separate scorer, no Critical finding open. Done by independent sessions as `SIMULATED` (OD-SFX-26), no action of the Operator. The two walkthroughs of 2026-12-29 did not meet OD-SFX-26. The third, of 2026-12-30, did, and was accepted with findings by a separate scorer, but it ran on corrected texts of the SFX integration branch and not on the published toolkit v0 ([record](scenario_factory_x/SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md#pf-3-walkthrough-4-simulated-2026-12-30)) |
| Capability inventory re-pin at `FREEZE_CERTIFICATION_SHA` | Open; GATE-SFX-ENTRY condition |
| Proposed R2 ADR amendments | Accepted as taken into the ADR sections "Amendment 2026-12-13" (OD-SFX-06) |
| Formal adoption of `GATE-INTELLIGENCE-CONSUME` for historical SFX-P5+ work | Adopted on 2026-12-13 under `OD-II-W0-06-ADOPTION-01` (IX-R02; owner acceptance R8; amendments applied to this roadmap; graph re-check recorded in [`II-W0-06_OPERATOR_ADOPTION_DECISION.md`](intelligence_x/w0/II-W0-06_OPERATOR_ADOPTION_DECISION.md)). Independent audit `009a5784` (PR #1899); G6 accepted and II-W0-06 closed under `OD-II-W0-06-G6-CLOSURE-01` (2026-12-13). Not confirmed: any gate record ([reconciliation](intelligence_x/INTELLIGENCE_X_SOURCE_RECONCILIATION.md)); the gate is not reached (roadmap section 3.4) |
| II-FIND-11 and II-FIND-12 edits | Contract and wording accepted; II-FIND-12 applied (AM-09); II-FIND-11 applied (AM-12, PR #1887, merge `55eff1a9`) |
| Source binding of the SFX master plan | II-W0-06 records the exact blob `41650185…`; any edit of that file needs the binding to be re-recorded by its owner |

The [wave 6 entry decision packet](scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md) is decision preparation material; it signs nothing.
