# SCENARIO-FACTORY-X source register and cut-over contract

**Status: ACCEPTED. Active once `development` contains the finalization change that adds OD-SFX-ROADMAP-ACCEPTANCE.md (the follow-up to PR #1057), on `development` and every ref cut from it; a candidate for activation until then. Authorizes no work.**

**Authority switch rule:** The Operator accepted this SFX roadmap set ([acceptance record](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md)). The acceptance takes effect once `development` contains the finalization change that adds the acceptance record (the follow-up to pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the normative plan, also on a feature branch that already carries this text. From then on the set is the single source of truth for SFX, on `development` and on every ref cut from it, and [`SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) is superseded as a plan, binding only in the annex ranges of the source register. At no time are two plans normative.

Entry point: [roadmap](SCENARIO_FACTORY_ROADMAP.md). This register is a separate document so that the 95-row historical disposition and the source list do not bury the product graph.

## 1. Target model and rules

Decision D5 ([decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md)) makes this set the single source of truth (accepted; active once `development` contains the finalization change that adds the acceptance record):

| Document | Single subject |
|---|---|
| [Roadmap](SCENARIO_FACTORY_ROADMAP.md) | Product scope, outcome units, dependencies, milestones |
| [Requirement trace](SCENARIO_FACTORY_REQUIREMENT_TRACE.md) | Requirements, criteria, evidence |
| [Progress register](SCENARIO_FACTORY_PROGRESS_REGISTER.md) | Observed state only; never a source of requirements |
| [Operator decision register](SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) | Decisions and provenance |

None of them grants execution authority.

**Classes** (they apply from activation, that is once `development` contains the finalization change that adds the acceptance record; until then the master plan governs):

| Class | Meaning |
|---|---|
| `CANONICAL` | Defines the product |
| `NORMATIVE_ANNEX` | Binds only in the stated section or ID range, only for detail the canonical set cites, never as a plan |
| `HISTORICAL` | Record of how the product definition evolved; binds nothing |
| `EVIDENCE_ONLY` | Supports a claim; binds nothing |
| `PROPOSED` | Design or amendment awaiting acceptance or adoption by its owner; binds nothing |
| `SUPERSEDED` | Replaced by the named canonical content |

**Precedence** (lower number wins): 1 recorded Operator decisions including D1-D5, each with its provenance and signature status and within its scope, a later scoped decision superseding an earlier one only in that scope; 2 roadmap; 3 requirement trace; 4 normative annexes. `HISTORICAL`, `EVIDENCE_ONLY`, `PROPOSED` and `SUPERSEDED` sources have no precedence. The register is closed: a source that is not listed has no normative force for SFX. Adding or reclassifying a source is a change of this document under the same acceptance as the set.

**Procedural exclusion for every annex:** ticket names, role names, writer and test-run rules, branch, push and merge procedure, session organization and tool-specific wording are never binding through an annex. No procedural content is retained through any annex; MP §15.3 is `HISTORICAL` traceability material for REQ-SFX-053 (F-03).

## 2. Closed source register

Columns: path; binding section or ID range; function; class; precedence; relation to the single source of truth; procedural exclusions; decision status; source-binding update needed at cut-over (owner codes of section 2.3). `MP` = [`governance/tickets/plans/SFX-MASTER-PLAN.md`](../../../../governance/tickets/plans/SFX-MASTER-PLAN.md). `X/` = [`scenario_factory_x/`](scenario_factory_x/SFX_INDEX.md).

### 2.1 Sources

| Path | Binding section / ID range | Function | Class | Precedence | Relation to SSOT | Procedural exclusions | Decision status | Binding update |
|---|---|---|---|---|---|---|---|---|
| `SCENARIO_FACTORY_ROADMAP.md` | all | Scope, graph, milestones | CANONICAL | 2 | is SSOT | none contained | accepted | none |
| `SCENARIO_FACTORY_REQUIREMENT_TRACE.md` | all (72 requirements, 23 contract rows, 6 ADR rows) | Requirements, criteria, evidence | CANONICAL | 3 | is SSOT | REQ-SFX-053 marked procedural | accepted | none |
| `SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md` | all | Decisions and provenance | CANONICAL | 1 for the decisions it records | is SSOT | none | accepted index; decision records stay in `X/operator_decisions/` | none |
| `SCENARIO_FACTORY_PROGRESS_REGISTER.md` | observed state only | State | CANONICAL | none for requirements | is SSOT for state | none | accepted | none |
| `SCENARIO_FACTORY_SOURCE_REGISTER.md` | all | Source classes, cut-over, disposition | CANONICAL | 2 | is SSOT | none | accepted | none |
| MP §3.1-§3.4 | §3.1-§3.4 | Engineering modes, handoff, SEF consumption | NORMATIVE_ANNEX | 4 | detail of roadmap §2.3, §3.2 | merge and session wording | approved R1 plan | L1 |
| MP §7.3-§7.10 | §7.3-§7.10 | Ownership, contracts, lifecycle, parity, persistence | NORMATIVE_ANNEX | 4 | detail of roadmap §1, §2 | ticket and role wording | approved R1 plan | L1 |
| MP §8 | §8, except the "one IDE skill" and `/sfx-session` wording (D1) | UX and generalization detail | NORMATIVE_ANNEX | 4 | detail of roadmap §8.2, §8.3 | role wording | approved R1 plan | L1 |
| MP §12 | §12 | Reference objectives, datasets, KPIs, acceptance | NORMATIVE_ANNEX | 4 | detail of roadmap §6; three-way match applies to SFX-U29, the assisted POC scope is D3 | test-run wording | approved, scoped by D3, F-01, F-02 | L1 |
| MP §13, §14 | §13, §14 | Security invariants, certification and admission | NORMATIVE_ANNEX | 4 | detail of roadmap §1.3, §8.1 | none | approved R1 plan | L1 |
| MP §15.3 | none | Historical safe publication checks: traceability material for REQ-SFX-053 (historical scope and expected safeguards) | HISTORICAL | none | carried as trace; publication belongs to Layer A (F-03); gaps LA-SFX-01..03 open | all | approved R1 plan; reclassified by F-03 | L1, L5 |
| MP §18.1-§18.4 | §18.1-§18.4 | Adopted R2 overlay | NORMATIVE_ANNEX | 4 | detail of roadmap §1, §2, §7 | ticket wording | OD-SFX-R2-CANONICAL-ADOPTION | L1 |
| MP §9 | none | Requirement table | SUPERSEDED | none | replaced by the requirement trace | all | approved R1 plan | L1 |
| MP §10, §11, §18.5 | none (gate summary and SHA rungs are carried by roadmap §3.2, §11 and the SHA ladder) | Unit graphs and waves | SUPERSEDED | none | replaced by roadmap §3-§5 and by D1 for P4-B and P10-08 | all | approved R1 plan | L1, L2 |
| MP §1, §4-§6, §18.7 | none | Findings, research, inventory | EVIDENCE_ONLY | none | support | all | record | none |
| MP frontmatter, §2, §7.1-§7.2, §7.11, §15.1-§15.2, §16, §17, §18.6, closing verification and status | none (open items are in the decision register) | Options, open items, history | HISTORICAL | none | carried | all | record | L1 |
| `X/r2/SFX_R2_AUTONOMOUS_MISSION_SPEC.md` | SFX-INV-R2-01..03, modes, grant and STOP rules | Mission behaviour | NORMATIVE_ANNEX | 4 | detail of roadmap §1.2, §7 | none | named normative behaviour by MP §18.2 despite its PROPOSED header | none |
| `X/r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md` | stage table | Authorization, owner and gate per stage | NORMATIVE_ANNEX | 4 | detail of roadmap §1.1 | tool wording | named by MP §18.2 despite its PROPOSED header | none |
| `X/r2/SFX_R2_REF_GEN_EVALUATION_PLAN.md` | REF1-O-01..08 input and verification definitions | Oracle definitions | NORMATIVE_ANNEX | 4 | detail of roadmap §6; scope per D3 | run procedure | MP §18.5; scoped by D3 | none |
| `X/r2/SFX_R2_SECURITY_ADVERSARIAL_QUALIFICATION.md` | T-R2-01..08 and the GATE-SFX-FULL suite rule | Adversarial threats | NORMATIVE_ANNEX | 4 | detail of roadmap §8.1 | none | not named by the adoption; binds by the acceptance of this set | none |
| `X/r2/SFX_R2_UX_MISSION_EXTENSION.md`, `X/SFX_UX_DESIGN.md`, `X/SFX_USABILITY_PROTOCOL.md` | screen, flow and round definitions | UX detail | NORMATIVE_ANNEX | 4 | detail of roadmap §8.3 | recruitment procedure | design, scoped by OD-SFX-21 | none |
| `X/r2/SFX_R2_COMMERCIALIZATION_ROADMAP.md` | §5 | Self-service boundary (REQ-R2-018) | NORMATIVE_ANNEX | 4 | detail of roadmap §10 | none | documented only | none |
| `X/SFX_SHA_LADDER.md` | rung list | Evidence ancestry | NORMATIVE_ANNEX | 4 | detail of roadmap §11 | publication procedure | record | none |
| `X/operator_decisions/OD-SFX-*.md`, `OD-SFX-R2-*.md` | each recorded answer | Operator decisions | NORMATIVE_ANNEX | 1, scoped-superseded where D1-D5 say so | recorded in the decision register | none | `APPROVED`: OD-SFX-01..04, 15, 16, OD-SFX-R2-CANONICAL-ADOPTION; recorded, not signed: OD-SFX-21, OD-SFX-R2-GOV-01, OD-SFX-ROADMAP-ACCEPTANCE; signed and historical records are never edited | none |
| `X/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md` | all | Acceptance of this set, F-01..F-04, supersession of MP, effective moment | NORMATIVE_ANNEX | 1 | records the cut-over | none | recorded Operator chat order, not signed | L1 |
| [`governance/tickets/T-IGX-079-F.md`](../../../../governance/tickets/T-IGX-079-F.md) | R8, R10, R11 | SFX owner acceptances: additive `GATE-INTELLIGENCE-CONSUME` rule for SFX-P5+, II-FIND-11 contract, II-FIND-12 wording | PROPOSED | none (content adopted 2026-12-13; class and precedence not reclassified here) | roadmap §3.4, SC-10 | ticket and plan procedure | accepted 2026-12-04; adopted 2026-12-13 under `OD-II-W0-06-ADOPTION-01` | L2 |
| `X/operator_decisions/DELEGATION-SFX-*.md` | none | Delegation provenance | EVIDENCE_ONLY | none | provenance | all | record | none |
| `X/r2/SFX_R2_WBS_DAG_AMENDMENT.md` | none | R2 unit graph | SUPERSEDED | none | replaced by roadmap §4 | all | was PROPOSED | none |
| `X/r2/SFX_R2_IMPLEMENTATION_READINESS_MATRIX.md`, `SFX_R2_TARGET_PRODUCT_ARCHITECTURE.md`, `SFX_R2_OPERATOR_DECISION_REGISTER.md`; `X/SFX_R2_AMENDMENT_DOSSIER.md`, `SFX_R2_CORRECTIVE_DOSSIER.md`, `SFX_R2_PUBLICATION_HANDOFF.md`; `X/proposals/SFX-MASTER-PLAN-R2-AMENDMENT-PROPOSAL.md` | none | R2 preparation records | HISTORICAL | none | carried where adopted | all | record | none |
| `X/r2/SFX_R2_CONTRACT_CATALOG.md`, `SFX_R2_SEF_CROSS_PROGRAM_AMENDMENT.md`; `X/proposals/SFX_R2_ADR_AMENDMENTS_PROPOSED.md`; `X/design/schemas/` (23 files); `X/design/SFX_CANONICALIZATION.md`, `SFX_METRICS.md`; `X/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | none | Designs and proposals | PROPOSED | none | listed in the trace as designs | all | unaccepted | none |
| ADR-SFX-001..006 | Accepted as amended, 2026-12-13 | Architecture decisions | ACCEPTED | none | trace §6 | none | OD-SFX-06 | L4 |
| `X/SFX_GEN_SET_SEAL.md`, `SFX_CAPABILITY_INVENTORY.md`, `SFX_CAPABILITY_INVENTORY.json`, `SFX_COMPETITIVE_EVIDENCE_MATRIX.md`, `SFX_GAP_ANALYSIS.md`, `SFX_GAP_REGISTER.md`, `SFX_IDE_TOOLING_FACTS.md`, `SFX_IDE_TOOLKIT_V0_WALKTHROUGH.md`, `SFX_ADR_001_006_INDEPENDENT_REVIEW_RECORD.md`; `X/research_lanes/`; `X/r2/research/`, `SFX_R2_DELTA_REUSE_MATRIX.md`, `SFX_R2_INDEPENDENT_AUDIT_MATRIX.md` | none | Evidence | EVIDENCE_ONLY | none | support | all | record | none |
| `X/SFX_WBS.md`, `SFX_INDEX.md`, `SFX_IMPLEMENTATION_HANDOFF.md`; capability pair `docs/project/capabilities/*/SCENARIO_FACTORY.md` | none | Navigation and earlier work breakdown | HISTORICAL | none | point to the roadmap | all | record | L3 |
| `X/SFX_REQUIREMENTS_TRACEABILITY.json`, `X/proposals/SFX_REQUIREMENTS_TRACEABILITY_R2_PROPOSAL.json` | none | Machine-readable snapshots of the R1 and R2 requirement rows | HISTORICAL | none | the requirement trace is canonical; no repository tooling reads them and they are not updated | all | record | none |
| `agent-env/plans/sfx/*` | none | Execution notes | HISTORICAL | none | no product content | all | record | L5 |

### 2.2 Blob and commit bindings

| Object | Value | Role |
|---|---|---|
| MP blob at this change | `41650185164180480763dd58dad20da3a9c71624` | Equals the digest bound by II-W0-06; unchanged here |
| R1 requirement JSON blob | `990cdb5cc0a5920f48f0060680af6ad8381de143` | Snapshot, base `eadb1c21` |
| R2 requirement JSON blob | `177b6fa6982d9ddda0312e2a7d7694ee55f321f2` | Snapshot, base `b4146cbf` |
| `SFX_WBS.md` blob | `3295cf49462415c3488e7597f7a78dd1e1f799b6` | Historical; value before the cut-over header note, which is the only later change |
| R2 WBS DAG blob | `69e8c86c97af70caf3cc5fecbb14baf179a4433f` | Superseded in the target model |
| R2 adoption | PR #756 merge `67b127f3b`; PR #757 head `e2b2a2b7`, merge `7ddd53266` | Historical binding of the adoption |
| SFX SHA ladder | BASE `eadb1c21`, P0 `0140bc6b5`, P1/P2 `9a1dee280`, P3/P4 `c323dbd41`, GEN seal `49438d633` | Kept |
| Candidate set | audit baseline `266357417`, base `2562ca78c`, integration head `78e10d66a`; qualified candidate `a30e14cf48b4bbca170c370f4284348c0b0eb864` (tree `e53155b228ad47870d0306f4082bde5fec36aa15`); PR #1057 merge `be5f4150b23daaa8c08172dad100a355ca59859b`; `development` head at the finalization follow-up `5617c23b5c46314d407fd979c3f405a22a0b084a` | Apart from the PR #1057 merge itself, the `development` commits after the base touch no SFX source |

II-FIND-11 (the T-IGX-070-C digest `5b15f41e` against `7c039ad2`) is not affected by this set; it was reconciled separately on 2026-12-13 (AM-12, PR #1887, merge `55eff1a9`).

### 2.3 Cut-over contract

**Preconditions:** independent qualification of this set, and an explicit Operator acceptance record. Both exist: the qualification (`PASS WITH FINDINGS`) of candidate `a30e14cf48b4bbca170c370f4284348c0b0eb864` and [OD-SFX-ROADMAP-ACCEPTANCE](scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md). The cut-over takes effect once `development` contains the finalization change that adds the acceptance record; until then nothing changes.

**Operation (one change):** the acceptance record names this set as the SFX source of truth, names the master plan as superseded and lists the annex rows of section 2.1. The supersession is recorded **in that record, outside the master plan**, so the master plan bytes and blob stay unchanged and the existing digest binding remains verifiable. A banner inside the master plan would change the blob and would need a re-record of the II-W0-06 binding by the INTELLIGENCE-X owner under a separate authorization. At no time are two plans normative.

**Source bindings that need an update** (L1 and L3 are made by this change; L2, L4 and L5 are not, and each needs its owner and, outside the SFX documentation, a separate authorization):

| Code | Binding | Update | Owner | Separate authorization |
|---|---|---|---|---|
| L1 | MP as normative plan | Acceptance record states supersession and annex ranges | Operator | The acceptance itself |
| L2 | II-W0-05 (line 66), II-W0-06 (lines 74 and 1112, the SFX dependency overlay target of IX-R02), `PLAN_T-IGX-079-E.md` (line 137), `INTELLIGENCE-X-MASTER-PLAN.md` (SFX R1 scope statements), `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (MP references) | Re-point to the roadmap | INTELLIGENCE-X owner for the first four; platform roadmap owner for the last | Yes, from that owner |
| L3 | Capability pair, `capabilities/README.md`, `SFX_INDEX.md`, handoff, `SFX_WBS.md` header | Name the set as current | SFX documentation owner | The acceptance record may include it |
| L4 | ADR-SFX-001, 003, 004, 005, 006 references; ADR-SFX-004 content (D1) | Amend before acceptance | ADR owners | OD-SFX-06 route |
| L5 | `agent-env/plans/sfx/*`, `agent-env/plans/intelligence_x/IX_W0_W2.md`; Layer A findings LA-SFX-01..03 (historical MP §15.3 checks) | Re-point; record or close the findings | Execution Environment owner | Yes |

## 3. Historical unit disposition (58 R1 and 37 R2)

Dispositions: `SUCCESSOR` (one unit carries it alone), `CONSOLIDATED` (merged with other historical units into one unit), `SPLIT` (carried by several units), `DELIVERED_DOCUMENTATION` (published documentation; no runtime; anything still open is carried by the named unit), `SUPERSEDED_BY_D1` (no longer required in this form; not implemented). Acceptance and evidence of a unit with a successor are restated in the successor under its ID. A disposition marks nothing as implemented.

| Historical ID | Disposition | Canonical successor | Reporting wave | Note |
|---|---|---|---|---|
| SFX-P0-01 | DELIVERED_DOCUMENTATION | none | W0 | Registration, plan and OD-SFX-01..04 records. Acceptance (recorded approval by operator or delegate) met by publication; records stay evidence |
| SFX-P0-02 | DELIVERED_DOCUMENTATION | none | W0 | Roadmap amendments A1-A10. Acceptance (no new failures against `eadb1c21`) belongs to the published amendment; known replay failures stay open in the progress register |
| SFX-P0-03 | DELIVERED_DOCUMENTATION | none | W0 | Plan, capability pair and dossier skeleton. Acceptance (links valid) met at publication |
| SFX-P1-01 | DELIVERED_DOCUMENTATION | none | W1 | Competitive evidence matrix. Acceptance (100% cited or UNKNOWN) met by the published matrix |
| SFX-P1-02 | DELIVERED_DOCUMENTATION | none | W1 | IDE and MCP client facts. Acceptance (resolves GAP-07/ME) met by the published facts |
| SFX-P1-03 | DELIVERED_DOCUMENTATION | none | W1 | Inventory re-pin. Acceptance (every capability classified) met; the re-pin at `FREEZE_CERTIFICATION_SHA` is a GATE-SFX-ENTRY condition |
| SFX-P2-01 | DELIVERED_DOCUMENTATION | none | W1 | ADR drafts and independent review published; ADR acceptance is OD-SFX-06, a GATE-SFX-ENTRY condition |
| SFX-P2-02 | DELIVERED_DOCUMENTATION | SFX-U01 | W1 | Schema drafts, canonicalization and metric definitions published as drafts, not accepted |
| SFX-P3-01 | DELIVERED_DOCUMENTATION | SFX-U38 | W2 | UX design published; round 0 run 2026-12-29 as `SIMULATED` ([round 0 report](scenario_factory_x/SFX_USABILITY_ROUND_0_REPORT.md)); the time-to-scenario baseline was recorded as `PROXY` in the re-test; no Critical finding is open on the prototype after the second re-test; open Major findings are carried to SFS-W4-02 |
| SFX-P3-02 | DELIVERED_DOCUMENTATION | SFX-U32 | W2 | GEN set sealed before W3; the seal proves integrity only; reveal and run carried |
| SFX-P4-A01 | DELIVERED_DOCUMENTATION | SFX-U28 | W2 | Toolkit v0 published (proposal-only, L1): declarative guidance from discovery to test plan, `--check` clean; the walkthrough of the published texts is open (PF-3); corrected texts were walked through on 2026-12-30 as `SIMULATED` |
| SFX-P4-A02 | DELIVERED_DOCUMENTATION | SFX-U28 | W2 | Persona briefs published; not a runtime capability |
| SFX-P4-B01 | SUPERSEDED_BY_D1 | SFX-U28 | W3 | Original scope: extend the shared environment generator to produce IDE agent definitions (`--check` clean). Not implemented, not required; the product need is served by the isolated toolkit |
| SFX-P4-B02 | SUPERSEDED_BY_D1 | SFX-U28 | W3 | Original scope: register those IDE agents in the shared role registry (7 roles unchanged). Not implemented, not required; the product need is served by the isolated toolkit |
| SFX-P5-01 | CONSOLIDATED | SFX-U01 | W3 | - |
| SFX-P5-02 | CONSOLIDATED | SFX-U01 | W3 | - |
| SFX-P5-03 | CONSOLIDATED | SFX-U01 | W3 | - |
| SFX-P5-04 | CONSOLIDATED | SFX-U01 | W3 | - |
| SFX-P5-05 | CONSOLIDATED | SFX-U02 | W3 | - |
| SFX-P5-06 | CONSOLIDATED | SFX-U03 | W3 | - |
| SFX-P5-07 | CONSOLIDATED | SFX-U03 | W3 | - |
| SFX-P6-01 | CONSOLIDATED | SFX-U05 | W4 | - |
| SFX-P6-02 | CONSOLIDATED | SFX-U05 | W4 | - |
| SFX-P6-03 | SPLIT | SFX-U02, SFX-U14 | W4 | Resume mechanism and door verification |
| SFX-P7-01 | CONSOLIDATED | SFX-U06 | W4 | - |
| SFX-P7-02 | CONSOLIDATED | SFX-U06 | W4 | - |
| SFX-P7-03 | CONSOLIDATED | SFX-U06 | W4 | - |
| SFX-P7-04 | CONSOLIDATED | SFX-U06 | W4 | - |
| SFX-P8-01 | CONSOLIDATED | SFX-U08 | W4 | - |
| SFX-P8-02 | SUCCESSOR | SFX-U09 | W4 | - |
| SFX-P8-03 | CONSOLIDATED | SFX-U13 | W4 | - |
| SFX-P9-01 | SPLIT | SFX-U07, SFX-U11, SFX-U12 | W5 | Planner, runner and evaluation |
| SFX-P9-02 | CONSOLIDATED | SFX-U10 | W5 | - |
| SFX-P9-03 | SPLIT | SFX-U10, SFX-U17 | W5 | Generated packages and web client |
| SFX-P9-04 | SPLIT | SFX-U10, SFX-U13 | W5 | Scaffold side separated from agentic side (SC-06) |
| SFX-P9-05 | CONSOLIDATED | SFX-U15 | W5 | - |
| SFX-P10-01 | CONSOLIDATED | SFX-U14 | W5 | - |
| SFX-P10-02 | CONSOLIDATED | SFX-U14 | W5 | - |
| SFX-P10-03 | SUCCESSOR | SFX-U16 | W5 | - |
| SFX-P10-04 | CONSOLIDATED | SFX-U17 | W5 | - |
| SFX-P10-05 | CONSOLIDATED | SFX-U17 | W5 | - |
| SFX-P10-06 | CONSOLIDATED | SFX-U17 | W5 | - |
| SFX-P10-07 | CONSOLIDATED | SFX-U17 | W5 | - |
| SFX-P10-08 | CONSOLIDATED | SFX-U28 | W5 | Dependency on SFX-P4-B01 removed by D1 |
| SFX-P11-01 | CONSOLIDATED | SFX-U18 | W6 | - |
| SFX-P11-02 | CONSOLIDATED | SFX-U26 | W6 | - |
| SFX-P11-03 | CONSOLIDATED | SFX-U27 | W6 | - |
| SFX-P11-04 | CONSOLIDATED | SFX-U27 | W6 | - |
| SFX-P12-01 | SPLIT | SFX-U19, SFX-U29 | W7 | Split by D3: assisted POC and full business qualification |
| SFX-P12-02 | CONSOLIDATED | SFX-U30 | W7 | - |
| SFX-P12-03 | CONSOLIDATED | SFX-U31 | W7 | - |
| SFX-P12-04 | CONSOLIDATED | SFX-U32 | W7 | - |
| SFX-P12-05 | CONSOLIDATED | SFX-U33 | W7 | - |
| SFX-P12-06 | CONSOLIDATED | SFX-U34 | W7 | - |
| SFX-P13-01 | CONSOLIDATED | SFX-U37 | W8 | - |
| SFX-P13-02 | CONSOLIDATED | SFX-U36 | W8 | - |
| SFX-P13-03 | CONSOLIDATED | SFX-U36 | W8 | - |
| SFX-P13-04 | CONSOLIDATED | SFX-U37 | W8 | - |
| R2-W3-01 | SPLIT | SFX-U01, SFX-U05 | W3 | Contract fields and blocking validation |
| R2-W3-02 | SUCCESSOR | SFX-U04 | W3 | - |
| R2-W3-03 | CONSOLIDATED | SFX-U21 | W3 | - |
| R2-W3-04 | CONSOLIDATED | SFX-U02 | W3 | - |
| R2-W3-05 | SPLIT | SFX-U03, SFX-U21 | W3 | Traceability mapping only, never node identity (SC-09) |
| R2-W4-01 | CONSOLIDATED | SFX-U05 | W4 | - |
| R2-W4-02 | CONSOLIDATED | SFX-U07 | W4 | - |
| R2-W4-03 | CONSOLIDATED | SFX-U06 | W4 | - |
| R2-W4-04 | CONSOLIDATED | SFX-U08 | W4 | - |
| R2-W4-05 | CONSOLIDATED | SFX-U20 | W4 | - |
| R2-W4-06 | CONSOLIDATED | SFX-U13 | W4 | - |
| R2-W4-07 | CONSOLIDATED | SFX-U22 | W4 | - |
| R2-W4-08 | CONSOLIDATED | SFX-U13 | W4 | - |
| R2-W5-01 | CONSOLIDATED | SFX-U12 | W5 | - |
| R2-W5-02 | CONSOLIDATED | SFX-U20 | W5 | - |
| R2-W5-03 | CONSOLIDATED | SFX-U23 | W5 | - |
| R2-W5-04 | CONSOLIDATED | SFX-U24 | W5 | - |
| R2-W5-05 | CONSOLIDATED | SFX-U17 | W5 | - |
| R2-W5-06 | SPLIT | SFX-U15, SFX-U23 | W5 | Assisted hardening separated from grant and driver hardening (SC-04) |
| R2-W5-07 | CONSOLIDATED | SFX-U24 | W5 | - |
| R2-W6-01 | CONSOLIDATED | SFX-U20 | W6 | - |
| R2-W6-02 | CONSOLIDATED | SFX-U26 | W6 | - |
| R2-W6-03 | CONSOLIDATED | SFX-U18 | W6 | - |
| R2-W6-04 | CONSOLIDATED | SFX-U18 | W6 | - |
| R2-W6-05 | CONSOLIDATED | SFX-U26 | W6 | - |
| R2-W7-01 | SPLIT | SFX-U19, SFX-U25 | W7 | Split by D4: assisted and bounded modes are separate units |
| R2-W7-02 | CONSOLIDATED | SFX-U30 | W7 | - |
| R2-W7-03 | CONSOLIDATED | SFX-U31 | W7 | - |
| R2-W7-04 | CONSOLIDATED | SFX-U32 | W7 | - |
| R2-W7-05 | CONSOLIDATED | SFX-U33 | W7 | - |
| R2-W7-06 | SUCCESSOR | SFX-U35 | W7 | - |
| R2-W7-07 | CONSOLIDATED | SFX-U34 | W7 | - |
| R2-W8-01 | CONSOLIDATED | SFX-U36 | W8 | - |
| R2-W8-02 | SPLIT | SFX-U22, SFX-U36 | W8 | Grant-side evidence and certification evidence |
| R2-W8-03 | CONSOLIDATED | SFX-U36 | W8 | - |
| R2-W8-04 | CONSOLIDATED | SFX-U37 | W8 | - |
| R2-W8-05 | CONSOLIDATED | SFX-U26 | W8 | - |
