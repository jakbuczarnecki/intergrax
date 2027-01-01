# SCENARIO-FACTORY-X Release 2 – Delivery Specification (PROPOSED)

> **Status: PROPOSED until the Operator merges it.** After the merge it is the scope of Release 2. No task starts before the Release 1 milestones it names under **Depends**, and Release 1 goes first.
> **Input:** `SCENARIO_FACTORY_PRODUCTION_ROADMAP_PROPOSAL.md` of 2026-12-31 (commercialization session). **Release 1:** [`SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`](SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md), whose scope and milestone M5 stay as they are.
> **Placement (OD-P-06):** a separate specification that depends on Release 1 milestones. Decided by the Operator on 2027-01-01, OD-SFX-30 (recorded, not signed). Scope supplement: [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md). Section 3.3 states which decisions are open.

---

## Part I – Frame

### 1.1 Purpose

Release 1 ends with a qualified factory that proves scenarios in a sandbox on synthetic data. Release 2 takes the same factory to real customers: it works on customer data, connects to customer systems, proves value, runs an admitted scenario in a customer process, and can itself be installed and operated. It also generates the scenarios this project has already started, and joins the scenarios of one customer into one system.

The document defines outcomes, contracts, dependencies and evidence. It is state-free. The task template, contract classes (`C-*`), verification classes (`V-*`), execution contract (1.8a) and forward flow (1.8b) of Release 1 apply unchanged and are not repeated.

### 1.2 Goal

> **SCENARIO-FACTORY-X Release 2 = CLOSED.** From a known solution, a problem or only a goal, the factory finds what costs money on the customer's own data, says what is worth doing (also when that is nothing), builds and proves it, brings it through the admission authority into a real process, measures the realized value, and does the next delivery of the same family with less work. It generates the existing scenarios of the project without hand-written code, and each new scenario of a customer joins the ones already there. The product is installed and operated by people who did not build it, qualified at one SHA by a party that did not implement it, and closed by the Operator.

Three scenario types run on the one execution engine: **diagnostic** and **measuring** (both read only) and **solving**.

### 1.3 Production readiness

| ID | Condition | Stage |
|---|---|---|
| PR-1 | Release 1 is closed (M5) | Release 1 |
| PR-2 | Customer data is processed only in a class that permits it, with a processing record, retention and proven deletion; zero cross-tenant reads | S7 |
| PR-3 | A diagnostic scenario yields findings on real customer data; every amount traces to source records | S8 |
| PR-4 | Every integration of a production scenario has a PROD-Q record; writes need human approval, are idempotent and compensated or reversible | S9 |
| PR-5 | For at least one scenario a value estimate and a realized value report exist, both signed on the customer side | S10 |
| PR-6 | At least one scenario is admitted by the admission owner and runs in a customer process with monitoring, kill switch and tested rollback | S11 |
| PR-7 | A second scenario of the family reuses family assets; the reuse ratio is measured | S12 |
| PR-8 | The mandatory benchmark of delivery economics against the conventional process supported by coding agents is recorded, whatever its result | S14 |
| PR-9 | Security review, operational readiness review and recovery test pass | S14 |
| PR-10 | Every statement to a customer carries its proof level; the factory issues no price, SLA or ROI commitment | all |
| PR-11 | The eight mandatory scenarios are generated end to end by the factory and compared with their frozen criteria; the 13 described scenarios are taken over | S15 |
| PR-12 | Two scenarios of one customer work together, the second on a result of the first | S16 |
| PR-13 | The released product runs in the environment of a customer | S13 |

### 1.4 Registers

Release 2 uses the registers of Release 1 (section 1.4 there). Decisions of section 3.3 enter the decision register before a task that names them is accepted.

### 1.5 Exclusions

| ID | Exclusion |
|---|---|
| XP-1 | A process-mining or other second analytics engine; diagnosis is a scenario type |
| XP-2 | A digital twin of the whole company; the model covers the examined area |
| XP-3 | A connector catalog built in advance; providers arrive with scenarios (SFP-S9-08) |
| XP-4 | A second runtime, registry, approval mechanism or admission authority |
| XP-5 | Self-service for end customers and a public launch (X-3 of Release 1) |
| XP-6 | An autonomous write path; every write in `PILOT` is approved by a person, wider autonomy is a later decision under H10 |
| XP-7 | Product work of SCENARIO-READINESS-X, SCENARIO-GATE and PROD-Q; they are consumed |
| XP-8 | Mechanisms of an autonomous organization (mandates, units, self-reorganization); they belong to `AUTONOMOUS_ORGANIZATION_ROADMAP.md`. S16 delivers scenarios that are ready to be used by it, and no separate programme is opened (OD-SFX-31). Scheduled diagnosis and the portfolio (SFP-S8-09) propose, a person decides |

### 1.6 Invariants

H1–H10, H12–H14, H16 and H17 of Release 1 hold unchanged. H11 and H15 hold with the changes proposed below, which take effect only with the decisions named. Added:

| ID | Invariant |
|---|---|
| HP-1 | Customer data never enters `LAB`, a repository, a catalog asset or a test fixture. Outside `LAB` it is processed only under a valid processing record (OD-P-01, OD-P-02). |
| HP-2 | No proof level is reported above its evidence: technical, business, value estimate, realized value. |
| HP-3 | The factory issues no price, SLA or ROI commitment. |
| HP-4 | SFX consumes an admission decision and never issues, widens or renews one (OD-P-04, OD-SFX-13). |
| HP-5 | Every write to a customer system is an approved `ActionProposal`. |
| HP-6 | Results of simulated participants, customers or evaluators never satisfy a condition that requires a real customer, real customer data or a signature. |
| HP-7 | The factory never holds a credential of a customer; it holds a reference, and the owner enters the value outside the factory. |
| HP-8 | A run that generates an existing scenario has no access to its hand-built version or to the expected results beyond the frozen criteria. It may use approved components, templates, existing integrations and recorded decisions of a person. A scenario finished by hand and then registered does not count as generated. |
| HP-9 | A link between scenarios carries a result, never an approval, a right or a credential. |
| HP-10 | Every new business scenario is generated, registered, tested and developed by Scenario Factory (H17 of Release 1, [OD-SFX-31](../qualification/scenario_factory_x/operator_decisions/OD-SFX-31.md)). Implementation by hand and templates made by hand do not replace it; a missing ability is added to the factory. |

Changes against Release 1: H11 and X-9 (customer data, only in the new classes: OD-P-01); H15 (`NOT PRODUCTION` is dropped only for an admitted scenario: OD-P-04); X-1 (consumption of the admission decision: OD-P-04). Release 1 itself keeps its text.

### 1.7 Milestones

| Milestone | Definition | Decided by | Task |
|---|---|---|---|
| M6 | First independently reproduced diagnosis on real customer data | verifier who is not the author | SFP-S8-07 |
| M7 | First value estimate from a back-test, signed on the customer side | independent evaluation, customer | SFP-S10-02 |
| M8 | First admitted scenario in `PILOT` | admission owner | SFP-S11-03 |
| M9 | First signed realized value report, after one full cycle of the customer process | customer | SFP-S10-05 |
| M11 | First existing scenario generated by the factory, judged against frozen criteria (needs no customer) | verifier who is not the author | SFP-S15-04 |
| M12 | Two linked scenarios at one customer, on synthetic data | verifier who is not the author | SFP-S16-05 |
| M10 | GATE-SFX-PROD: the product is ready for production | independent certifier | SFP-S14-05 |

The number of a milestone is a name, not an order. A milestone is a recorded result. It holds back only the tasks whose **Depends** names its task.

### 1.8 Definitions

#### 1.8.1 Semantic owners added to Release 1

| Semantic | Owner | Role of SFX |
|---|---|---|
| Customer data plane: classes, processing record, retention, deletion | platform owner, to be named (OD-P-03) | consumer; holds references |
| Live qualification of an integration | PROD-Q | consumer |
| Production admission | SCENARIO-GATE, owner by OD-SFX-13 | consumer |
| Secrets and connections | platform secrets store | consumer; holds references |
| Missing platform capability | capability acquisition and SEF-X | writes the need, builds nothing in parallel |
| Diagnosis, comparison, value, family assets | SFX (`agents/scenario_factory`) | owner |

#### 1.8.2 Environment classes

| Class | Data | Effects | Authority | Permitted by |
|---|---|---|---|---|
| `LAB` | synthetic only, unchanged | none | L2 sandbox | Release 1 |
| `CUSTOMER_SANDBOX` | customer data under a processing record | none outside | L2 | OD-P-01 |
| `SHADOW` | live customer data, read only | none | L2 | OD-P-01 |
| `PILOT` | live customer data | each write approved by a person, within the admitted limits | L3, granted by the admission owner | admission decision, OD-P-05 |
| `PRODUCTION` | live customer data | within the admitted limits | L3, granted by the admission owner | admission decision, OD-P-05 |

States after `ADMISSION_DOSSIER_READY` are projections of decisions and records of others: `ADMISSION_SUBMITTED`, `ADMITTED`, `PILOT`, `IN_PRODUCTION`, `SUSPENDED`, `RETIRED`.

#### 1.8.3 Contracts added

| ID | Contract | Task |
|---|---|---|
| CON-P-01 | `CustomerDataProcessingRecord` | SFP-S7-02 |
| CON-P-02 | `FamilyDomainModel` | SFP-S7-05 |
| CON-P-03 | `SemanticMapping` | SFP-S7-05 |
| CON-P-04 | `DataQualityProfile` | SFP-S7-06 |
| CON-P-05 | `DiagnosticFinding` | SFP-S8-02 |
| CON-P-06 | `RootCauseRecord` | SFP-S8-04 |
| CON-P-07 | `OpportunityAssessment` | SFP-S8-05 |
| CON-P-08 | `SolutionStrategyComparison` | SFP-S8-06 |
| CON-P-09 | `SystemInventory` | SFP-S9-01 |
| CON-P-10 | `IntegrationQualificationRef` | SFP-S9-02 |
| CON-P-11 | `ActionProposal` | SFP-S9-05 |
| CON-P-12 | `ValueEstimate` | SFP-S10-02 |
| CON-P-13 | `ShadowRunReport` | SFP-S10-03 |
| CON-P-14 | `RealizedValueReport` | SFP-S10-05 |
| CON-P-15 | `AdmissionDecisionRef` | SFP-S11-01 |
| CON-P-16 | `DeploymentRecord` | SFP-S11-02 |
| CON-P-17 | `ProductionEvaluationRecord` | SFP-S11-04 |
| CON-P-18 | `FamilyAssetEntry` | SFP-S12-01 |
| CON-P-19 | `DeliveryComparisonRecord` | SFP-S14-01 |
| CON-P-20 | `RegenerationComparisonRecord` | SFP-S15-03 |
| CON-P-21 | `CustomerScenarioRegister` | SFP-S16-01 |
| CON-P-22 | `ScenarioLinkDeclaration` | SFP-S16-02 |
| CON-P-23 | `CustomerDomainModel` | SFP-S16-03 |
| CON-P-24 | `OpportunityPortfolio` | SFP-S8-09 |

Every contract is canonical, versioned and bound to tenant, scenario and digest like those of Release 1. None carries customer content where a reference is enough.

#### 1.8.4 Integration ladder

Files, then a read-only connection, then writes through approval. A scenario climbs only as far as its value needs.

### 1.9 Differences from the proposal

| Point | Treatment here |
|---|---|
| 54 tasks | all kept with their IDs; `SFP` is a family of its own, so a reference to Release 1 is written `scenario-factory/SFS-…` |
| Production hosting of the **factory itself** | the proposal covers the operation of generated scenarios only; SFP-S13-05 is **added** and needs the acceptance of the Operator with this document |
| SCENARIO-READINESS-X | added as a dependency of S11 |
| MCP client | the platform has it only in tests and evidence scripts; SFP-S9-04 starts with a decision |
| OD-P-08 (comparison arm in SFS-W5-06) | settled by OD-SFX-31: the benchmark is mandatory and carried by SFP-S14-01; SFS-W5-06 stays unchanged |
| SFP-S8-09, SFP-S13-09 | not in the proposal; **added** by OD-SFX-31, because no task carried them |
| S15, S16, SFP-S13-06..08 | not in the proposal; **added** from the clarified goal (section 1.10) and need the acceptance of the Operator with this document |
| M5 before M10 | SFP-S14-05 depends on SFS-W6-01; no earlier Release 2 task waits for M5 |
| Order | development on synthetic data does not wait for a customer; only the tasks marked `customer` in section 3.2 do |
| Customer input of a `synthetic` task | a `customer` task named after `soft:` is implementation order only; unlike in section 1.8 of Release 1 the acceptance does not wait for it. It is met on a controlled system, in a test tenant or with a test decision, which every record marks as such and which no environment with customer data accepts. The same check on the real system or decision belongs to the acceptance of the `customer` task |

### 1.10 Goal clarified on 2027-01-01

The Operator stated the goal of the product in the commercialization session; the list of OD-SFX-30 and the supplement OD-SFX-31 confirm the scope that follows from it. It is read as five points:

| ID | Point | Carried by |
|---|---|---|
| GC-1 | The whole process, from finding a problem to a first production solution that is developed in small steps | Release 1, S8, S10, S11, SFP-S15-06 |
| GC-2 | The product runs in the environment of a customer | SFP-S13-05, SFP-S13-07, SFP-S13-08, OD-P-05 |
| GC-3 | The first version generates, from beginning to end and not by hand, the scenarios the project has already started, and leads each of them | S15 |
| GC-4 | Scenarios of one customer join into one business system, on the way to an autonomous organization | S16 |
| GC-5 | One full application to configure, analyse, test, visualise and connect | Release 1 Studio, S13, SFP-S13-06, SFP-S16-06 |

**What exists in the repository** (read on 2027-01-01; the signed list is the result of SFP-S15-01):

| Group | Scenarios | Proposal |
|---|---|---|
| Packages with code in `platform_proofs/scenarios/` | `enterprise_payment_uncertainty_recovery`, `verified_product_identification`, `ai_incident_investigation`, `indirect_prompt_injection` | generate all; the last one is a security proof more than a business scenario |
| Host applications with a business process in `applications/` | `dispute_sim_application`, `governed_contractor_application`, `legal_application`, `research_application` | generate all |
| Packages that hold a description only | the other 13 packages in `platform_proofs/scenarios/`, among them `vendor_payment_fraud`, `payment_exception_recovery`, `mission_driven_strategic_market_entry` | take over into the factory (SFP-S15-02) and lead one by one; most descriptions are still incomplete, so they do not hold back closure |
| Portfolio entries without a package | the remaining entries of the two frozen portfolios | not part of Release 2 |
| Products and tools | `local_workspace_application`, `intergrax_assistant_application`, `lab_application`, `poc_template_application`, `attestation_demo` | leave out: they are not business scenarios |

A review of this goal by an advisor of the Operator (2027-01-01, passed on by the same session) is worked into the acceptance criteria of the tasks above; it is a review, not a decision.

The generated version never overwrites the hand-built one. Whether it replaces it is a later decision of the Operator. The two portfolios and the state of the packages stay with their owners.

---

## Part II – Stages and tasks

Fields as in section 1.11 of Release 1, with two differences: **Extends** names what is reused, and **Data** is `synthetic` when a task can be accepted on synthetic data, `customer` when it needs a real customer.

### 2.0 Overview

| Stage | Name | Tasks | Outcome |
|---|---|---|---|
| S7 | Customer data plane | 8 | customer data can be received, understood and removed under control |
| S8 | Data-grounded diagnosis and solution strategy | 9 | the factory shows where money is lost and what is worth doing about it |
| S9 | Integration with customer systems | 8 | the factory reaches the systems the customer already has, without owning their credentials |
| S10 | Value proof | 6 | the customer sees an amount it accepts, first estimated, then measured |
| S11 | Production path | 9 | a scenario leaves the sandbox through the admission authority and is operated |
| S12 | Families, catalog and continuous improvement | 5 | the second delivery in a family is measurably cheaper than the first |
| S13 | Doors, delivery workflow and the installed product | 9 | one delivery engineer can run the whole path on an installed factory |
| S15 | Generation of the existing scenarios | 6 | the factory generates, from description to running result, the scenarios this project has already started |
| S16 | Scenarios of one customer as one system | 6 | each new scenario joins the ones the customer already has |
| S14 | Production qualification and closure | 6 | the whole product is qualified at one SHA and closed |

Total: 72 tasks in 10 stages.

### Stage S7 – Customer data plane

**Entry:** M1 of Release 1 accepted; OD-P-01, OD-P-02 and OD-P-03 signed before the tasks that name them are accepted.

**Exit:** a customer export is ingested, mapped, profiled and deleted with proof in `CUSTOMER_SANDBOX`.

#### SFP-S7-01 Environment class `CUSTOMER_SANDBOX` and its runtime profile
- **Extends:** SFS-W1-06 (L2 profile composer); platform scenario runtime profiles
- **Data:** synthetic
- **Goal:** a class exists in which customer data may be processed without any effect outside
- **Scope:** profile composition; egress allowlist per tenant; refusal of customer data in `LAB`; `SHADOW` as the live read-only variant of the same profile
- **Requirements:** RP-01
- **Contracts:** C-PROD; H3, H4, H11; OD-P-01, OD-P-03
- **Depends:** scenario-factory/SFS-W1-01; scenario-factory/SFS-W1-03; scenario-factory/SFS-W1-06 (OD-P-01; OD-P-03)
- **Results:** profiles `CUSTOMER_SANDBOX` and `SHADOW`; class recorded in every run
- **Acceptance:** the profile composes; egress outside the tenant allowlist is denied in a negative test; `LAB` still refuses customer data
- **Evidence:** V-PROD; V-GATE (negative egress and class tests)

#### SFP-S7-02 Processing record, retention and deletion
- **Extends:** SFS-W1-02, SFS-W1-04; evidence plane
- **Data:** synthetic
- **Goal:** customer data enters and leaves under a recorded right
- **Scope:** `CustomerDataProcessingRecord` (CON-P-01) with legal basis, scope, retention and sub-processors; expiry; deletion on request; proof without content
- **Requirements:** RP-02
- **Contracts:** C-PROD, C-XP; H2, H11; OD-P-02, OD-P-03
- **Depends:** scenario-factory/SFS-W1-02; scenario-factory/SFS-W1-04; SFP-S7-01 (OD-P-02; OD-P-03)
- **Results:** record, retention job, deletion proof
- **Acceptance:** intake without a valid record is refused; after expiry or a request no readable copy remains in any store, index, log or backup in scope, and the proof verifies
- **Evidence:** V-PROD; V-XP (owner of the data plane)

#### SFP-S7-03 File intake for customer exports
- **Extends:** SFS-W1-04; document parsers of the integration catalog
- **Data:** synthetic
- **Goal:** exports of common business systems can be read
- **Scope:** CSV, XLSX, PDF and structured invoice XML; provenance per record; size and structure limits; malware and secret screening of SFS-W1-04
- **Requirements:** RP-03
- **Contracts:** C-PROD; H2, H11
- **Depends:** scenario-factory/SFS-W1-04; soft: SFP-S7-02
- **Evidence inputs:** product input SFP-S7-02
- **Results:** normalised records with a pointer to file, sheet, page or element
- **Acceptance:** each format is ingested with a pointer per record; malformed and oversized files are refused with the place of the fault; totals of the import equal totals of the source
- **Evidence:** V-PROD (valid, malformed, oversized and hostile samples)

#### SFP-S7-04 Data classification and masking
- **Extends:** SFS-W1-04, SFS-W2-10 (`intake`, `safety`)
- **Data:** synthetic
- **Goal:** a model never sees personal data it may not see
- **Scope:** field classification; masking before every model call, log and report; permission only through the processing record
- **Requirements:** RP-04
- **Contracts:** C-PROD; H11; OD-P-02
- **Depends:** SFP-S7-02; soft: SFP-S7-03 (OD-P-02)
- **Evidence inputs:** product input SFP-S7-03
- **Results:** classification in the intake record; masking at the one model call boundary
- **Acceptance:** the leak test finds no unmasked personal field in model inputs, logs and reports; detection quality on a labelled set is reported, not assumed complete; an unclassified field is treated as personal
- **Evidence:** V-PROD; V-GATE (leak test)

#### SFP-S7-05 Family domain model and semantic mapping
- **Extends:** SFS-W1-01, SFS-W1-05 (`contracts`, `specification`)
- **Data:** synthetic
- **Goal:** customer fields have a business meaning the factory can rely on
- **Scope:** `FamilyDomainModel` (CON-P-02), `SemanticMapping` (CON-P-03); proposal by the factory; approval by a person; drift detection
- **Requirements:** RP-05
- **Contracts:** C-PROD; H2, H10; approvals through `ScenarioApprovalRef`
- **Depends:** scenario-factory/SFS-W1-01; soft: SFP-S7-03
- **Evidence inputs:** product input SFP-S7-03
- **Results:** versioned model and mapping
- **Acceptance:** no unapproved mapping is used; a changed column, type or unit of the source stops the run with the difference; an older version stays readable
- **Evidence:** V-PROD; schema drift check

#### SFP-S7-06 Data quality profile
- **Extends:** SFS-W1-04 (`intake`)
- **Data:** synthetic
- **Goal:** nobody diagnoses on data that cannot carry a diagnosis
- **Scope:** `DataQualityProfile` (CON-P-04): completeness, duplicates, key joinability, period coverage; declared thresholds
- **Requirements:** RP-06
- **Contracts:** C-PROD; H5, H13
- **Depends:** soft: SFP-S7-03, SFP-S7-05
- **Evidence inputs:** product inputs SFP-S7-03, SFP-S7-05
- **Results:** profile bound to the data set digest
- **Acceptance:** a profile below the declared threshold blocks diagnosis with a reason; a value that was not measured is reported as not measured
- **Evidence:** V-PROD

#### SFP-S7-07 Structure-preserving synthetic replica
- **Extends:** SFS-W2-02 (`intake`, `testplan`)
- **Data:** synthetic
- **Goal:** work can continue and be compared without customer data
- **Scope:** generator from schema and distributions; disclosure check; use in `LAB` and in SFP-S14-01
- **Requirements:** RP-07
- **Contracts:** C-PROD; H11, H12
- **Depends:** SFP-S7-04; soft: SFP-S7-06
- **Evidence inputs:** product input SFP-S7-06
- **Results:** replica with a generation record
- **Acceptance:** schema and declared distributions are kept within the stated tolerance; no source value and no rare combination of the source occurs in the replica
- **Evidence:** V-PROD; V-GATE (disclosure check)

#### SFP-S7-08 Tenant isolation qualification for customer data
- **Extends:** SFS-W2-10, SFS-W5-02, SFS-W5-03 (negative suites)
- **Data:** synthetic
- **Goal:** one customer never sees the data of another
- **Scope:** crossover tests over intake, storage, search, model context, logs, reports and deletion in the new classes
- **Requirements:** RP-08
- **Contracts:** C-GATE; H11
- **Depends:** SFP-S7-01, SFP-S7-02; soft: SFP-S7-03..SFP-S7-07
- **Evidence inputs:** product inputs SFP-S7-03..SFP-S7-07
- **Results:** isolation suite and report
- **Acceptance:** zero cross-tenant reads; a seeded violation is caught by the suite
- **Evidence:** V-GATE

### Stage S8 – Data-grounded diagnosis and solution strategy

**Entry:** M2 of Release 1 accepted for SFP-S8-07; the other tasks follow their own **Depends**.

**Exit:** M6: a diagnostic scenario yields independently reproduced findings on real customer data.

#### SFP-S8-01 Diagnostic scenario type
- **Extends:** SFS-W1-06, SFS-W2-02, SFS-W2-06
- **Data:** synthetic
- **Goal:** a scenario can examine without changing anything
- **Scope:** type in specification, blueprint and test plan; read-only policy; execution through `execute_scenario_task`
- **Requirements:** RP-09
- **Contracts:** C-PROD; H2, H3, H4
- **Depends:** SFP-S7-01; soft: SFP-S7-05, SFP-S7-06
- **Evidence inputs:** product inputs SFP-S7-05, SFP-S7-06
- **Results:** scenario type `diagnostic`
- **Acceptance:** a diagnostic scenario runs through the canonical runtime; every write attempt is refused by policy, not by the scenario
- **Evidence:** V-PROD; V-GATE (refused write)

#### SFP-S8-02 Findings with evidence
- **Extends:** SFS-W1-05, SFS-W2-11 (`discovery`, `reporting`)
- **Data:** synthetic
- **Goal:** every stated loss can be checked by the customer
- **Scope:** `DiagnosticFinding` (CON-P-05): amount, currency, record references, fact or hypothesis, confidence, owner
- **Requirements:** RP-10, RP-16
- **Contracts:** C-PROD; H6, H13
- **Depends:** SFP-S8-01; soft: SFP-S7-03
- **Evidence inputs:** product input SFP-S7-03
- **Results:** finding records and their report
- **Acceptance:** each amount is recomputed from the referenced records; a finding without evidence is a hypothesis and carries no amount; the same loss is counted once
- **Evidence:** V-PROD

#### SFP-S8-03 Rule packs of the Reconciliation family
- **Extends:** SFS-W2-02 (REF-1 oracles)
- **Data:** synthetic
- **Goal:** known kinds of loss are found by rules, not by guesses
- **Scope:** invoice to order; time entry to contract to invoice line; tolerances, currencies, periods, corrections
- **Requirements:** RP-11
- **Contracts:** C-PROD; H12
- **Depends:** SFP-S8-02; soft: SFP-S7-05
- **Evidence inputs:** product input SFP-S7-05
- **Results:** versioned rule pack with a labelled set
- **Acceptance:** one rule pack serves both cases; precision and recall are measured on a labelled set its author did not label
- **Evidence:** V-PROD; measurement record

#### SFP-S8-04 Root-cause record
- **Extends:** SFS-W1-05 (`discovery`)
- **Data:** synthetic
- **Goal:** a cause is not confused with a symptom
- **Scope:** `RootCauseRecord` (CON-P-06); supporting and contradicting evidence; open questions to people
- **Requirements:** RP-12
- **Contracts:** C-PROD; H6
- **Depends:** soft: SFP-S8-02
- **Evidence inputs:** product input SFP-S8-02
- **Results:** root-cause records linked to findings
- **Acceptance:** every hypothesis lists both kinds of evidence or states that none was found; none is shown as fact without a confirming source
- **Evidence:** V-PROD

#### SFP-S8-05 Opportunity assessment
- **Extends:** SFS-W4-04 (`value`)
- **Data:** synthetic
- **Goal:** effort goes where it pays, or nowhere
- **Scope:** `OpportunityAssessment` (CON-P-07): value, cost, effort, risk, priority; no build
- **Requirements:** RP-13, RP-16
- **Contracts:** C-PROD; H14, H15
- **Depends:** soft: SFP-S8-02, SFP-S8-04
- **Evidence inputs:** product inputs SFP-S8-02, SFP-S8-04
- **Results:** ranked assessment
- **Acceptance:** criteria and weights are recorded before the ranking; a missing input widens the interval and never becomes zero; no build is reported as a result
- **Evidence:** V-PROD

#### SFP-S8-06 Solution strategy comparison
- **Extends:** SFS-W1-06, SFS-W3-01 (`resolution`, `candidates`)
- **Data:** synthetic
- **Goal:** technology is a result of the analysis
- **Scope:** `SolutionStrategyComparison` (CON-P-08) over process change, configuration, rules, API integration, classic software, retrieval, agent, hybrid, no build
- **Requirements:** RP-14
- **Contracts:** C-PROD; H10, H14
- **Depends:** soft: SFP-S8-05
- **Evidence inputs:** product input SFP-S8-05
- **Results:** comparison and the human decision bound to it
- **Acceptance:** at least two solution classes are compared on predeclared criteria; no blueprint exists without the decision of a person who did not write the comparison
- **Evidence:** V-PROD

#### SFP-S8-07 Independent evaluation of a diagnosis
- **Extends:** SFS-W2-07
- **Data:** customer
- **Goal:** a diagnosis on real customer data is confirmed by someone else
- **Scope:** verifier role; reproduction from the same data; verdict set of SFS-W2-07
- **Requirements:** RP-15
- **Contracts:** C-AUD, C-RUN; H6, H7; customer with a processing agreement
- **Depends:** scenario-factory/SFS-W2-12; SFP-S7-02..SFP-S7-06; SFP-S7-08; SFP-S8-02; SFP-S8-03; soft: SFP-S8-04 (OD-P-01; OD-P-02; OD-P-05 for the place of processing; customer E-1)
- **Evidence inputs:** product input SFP-S8-04
- **Results:** evaluation report; milestone M6
- **Acceptance:** a verifier who is not the author reproduces the findings of one diagnostic scenario from the same real customer data; differences are listed with amounts
- **Evidence:** V-AUD; V-RUN

#### SFP-S8-08 Proposal package
- **Extends:** SFS-W2-11, SFS-W4-04 (`reporting`)
- **Data:** synthetic
- **Goal:** the customer receives one readable basis for a decision
- **Scope:** findings, assessment, alternatives, evaluation plan, proof level per statement
- **Requirements:** RP-16
- **Contracts:** C-PROD; H15; OD-P-07
- **Depends:** soft: SFP-S8-02, SFP-S8-05, SFP-S8-06, SFP-S10-06 (OD-P-07)
- **Evidence inputs:** product inputs SFP-S8-02, SFP-S8-05, SFP-S8-06, SFP-S10-06
- **Results:** exportable package
- **Acceptance:** every statement carries its proof level; a price, SLA or ROI commitment in the package is refused
- **Evidence:** V-PROD

#### SFP-S8-09 Scheduled and event-driven diagnosis, and the opportunity portfolio
- **Extends:** schedules and recurrence of the platform (`runtime/long_running`); SFP-S8-01, SFP-S8-05
- **Data:** synthetic
- **Goal:** the factory keeps looking for what is worth improving after the first answer
- **Scope:** approved diagnostic scenarios run on a schedule or on a declared event through the scheduler of the platform; `OpportunityPortfolio` (CON-P-24): every opportunity with its finding, assessment, state, decision and history; repeated findings are joined, not counted twice; limits on cost and frequency; stop by a person
- **Requirements:** RP-56
- **Contracts:** C-PROD; H2, H3, H5, H10, H11
- **Depends:** SFP-S8-01, SFP-S8-02, SFP-S8-05; soft: SFP-S7-08
- **Evidence inputs:** product input SFP-S7-08
- **Results:** schedule and event trigger of a diagnostic scenario; portfolio of one customer
- **Acceptance:** only an approved version of a diagnostic scenario can be scheduled, and a changed version needs a new approval; a run started by a schedule or an event is read only and keeps the limits of a run started by a person; the same event delivered twice starts one run; a seeded new loss appears in the portfolio as a new opportunity and an unchanged one does not appear again; no opportunity starts a build without the decision of a person; the portfolio can be rebuilt from the records
- **Evidence:** V-PROD; V-GATE (foreign tenant, refused write, repeated event)

### Stage S9 – Integration with customer systems

**Entry:** M1 accepted; SFP-S9-05 after W3 of Release 1.

**Exit:** a read-only connection to at least one real customer system is qualified, and the write path passes its suite in a test tenant.

#### SFP-S9-01 System inventory and capability match
- **Extends:** SFS-W1-06 (resolver, gap classes)
- **Data:** synthetic
- **Goal:** it is known what the customer has and what is missing
- **Scope:** `SystemInventory` (CON-P-09): systems, data, operations, matched providers, gaps
- **Requirements:** RP-17
- **Contracts:** C-PROD; H2
- **Depends:** scenario-factory/SFS-W1-06
- **Results:** inventory bound to the scenario
- **Acceptance:** each system is matched to a catalog provider or has a gap with its class and a way to close it; nothing is matched by name alone
- **Evidence:** V-PROD

#### SFP-S9-02 Live verification of catalog providers
- **Extends:** PROD-Q; integration catalog
- **Data:** customer
- **Goal:** a provider works on a real account before a scenario relies on it
- **Scope:** `IntegrationQualificationRef` (CON-P-10); consumption of the PROD-Q record; refusal of unverified providers
- **Requirements:** RP-18
- **Contracts:** C-XP; H2; PROD-Q owner
- **Depends:** soft: SFP-S9-01 (PROD-Q operating, E-3; real account, E-1)
- **Evidence inputs:** product input SFP-S9-01
- **Results:** reference per provider and version
- **Acceptance:** a provider without a valid PROD-Q record cannot enter a `SHADOW`, `PILOT` or `PRODUCTION` blueprint; a changed provider version invalidates the record; a provider built under SFP-S9-07 passes the same check
- **Evidence:** V-XP

#### SFP-S9-03 Read-only connection
- **Extends:** SFS-W1-06 (`IntegrationSetupPlan`); secrets store; HTTP client allowlist
- **Data:** customer
- **Goal:** live data can be read without the factory holding a credential
- **Scope:** connection by secret reference; allowlist; scope probe; rate limits; revocation
- **Requirements:** RP-19
- **Contracts:** C-PROD; H11; credentials are entered by their owner outside the factory
- **Depends:** SFP-S7-01; soft: SFP-S9-01, SFP-S9-02 (OD-P-01)
- **Evidence inputs:** product inputs SFP-S9-01, SFP-S9-02
- **Results:** qualified connection
- **Acceptance:** the scope is proven by a refused write; no credential occurs in records, logs or errors; a revoked credential stops the run with its cause; the failure suite of SFP-S9-06 passes on this connection
- **Evidence:** V-PROD; V-XP on one real system

#### SFP-S9-04 Consumption of automation platforms and MCP servers of the customer
- **Extends:** capability catalog; capability qualification
- **Data:** synthetic
- **Goal:** existing automation of the customer is used instead of rebuilt
- **Scope:** decision record on MCP client support, which the platform has only in tests and evidence scripts today; admission as any provider
- **Requirements:** RP-18, RP-22
- **Contracts:** C-DEC, C-XP; H2, H3; platform owner
- **Depends:** soft: SFP-S9-01 (platform owner, E-5)
- **Evidence inputs:** product input SFP-S9-01
- **Results:** decision record; where supported, one admitted server
- **Acceptance:** the decision is recorded with options; where supported, a server passes the same qualification as any provider and its tools pass the same policy; otherwise the gap is reported as unsupported
- **Evidence:** V-DEC; V-XP where supported

#### SFP-S9-05 Governed write path
- **Extends:** SFS-W3-02, SFS-W3-04 (`execution`, `autonomy`); policy engine
- **Data:** synthetic
- **Goal:** nothing is written at a customer that a person did not approve
- **Scope:** `ActionProposal` (CON-P-11); dry run; approval per action; idempotency key; compensation or rollback; unknown outcome
- **Requirements:** RP-20
- **Contracts:** C-PROD; H4, H5, H10
- **Depends:** scenario-factory/SFS-W3-02; scenario-factory/SFS-W3-04; soft: SFP-S9-01
- **Evidence inputs:** product input SFP-S9-01
- **Results:** write path in a test tenant
- **Acceptance:** no write happens without the approval of exactly that proposal; a retry creates no duplicate; an unknown outcome is checked before any repeat; compensation is tested
- **Evidence:** V-PROD; V-GATE (bypass attempts)

#### SFP-S9-06 Integration failure suite
- **Extends:** SFS-W5-02 (REF-2)
- **Data:** synthetic
- **Goal:** a failing system does not become a wrong result
- **Scope:** timeout, error storm, unknown outcome, duplicate, schema change, API change, partial page, expired credential
- **Requirements:** RP-21
- **Contracts:** C-GATE; H5
- **Depends:** SFP-S9-05; soft: SFP-S9-03
- **Evidence inputs:** product input SFP-S9-03
- **Results:** suite run per qualified integration
- **Acceptance:** each failure is detected and handled as declared on every integration qualified at that time, at least one of them on a controlled system with read and write; a seeded silent loss is caught
- **Evidence:** V-GATE

#### SFP-S9-07 Closing a missing capability
- **Extends:** SFS-W2-08 (`engineering`); capability acquisition
- **Data:** synthetic
- **Goal:** a missing provider can be obtained in an orderly way
- **Scope:** specification by the factory; build through the engineering handoff; qualification before use
- **Requirements:** RP-22
- **Contracts:** C-PROD, C-XP; H2, H7, H8; SEF-X
- **Depends:** SFP-S9-01; scenario-factory/SFS-W2-01; soft: SFP-S9-02
- **Evidence inputs:** product input SFP-S9-02
- **Results:** one worked example
- **Acceptance:** one missing provider is specified, built through the handoff, qualified on a controlled system and only then used
- **Evidence:** V-XP

#### SFP-S9-08 Providers for missing categories, on demand
- **Extends:** integration catalog
- **Data:** customer
- **Goal:** connectors follow scenarios
- **Scope:** accounting or ERP, invoicing, time tracking, only for a system named in an accepted scenario
- **Requirements:** RP-22
- **Contracts:** C-XP; H2; catalog owner
- **Depends:** SFP-S9-07 (customer system named, E-1)
- **Results:** the providers the first production scenario needs
- **Acceptance:** every added provider names the accepted scenario that needs it and has its qualification record; none is added in advance
- **Evidence:** V-XP

### Stage S10 – Value proof

**Entry:** M2 accepted; customer data only after SFP-S7-01, SFP-S7-02 and SFP-S7-08.

**Exit:** M7: a value estimate from a back-test on real customer data, independently evaluated and signed on the customer side; M9: a signed realized value report.

#### SFP-S10-01 Back-test harness
- **Extends:** SFS-W2-02, SFS-W2-07 (`evaluation`, `testplan`)
- **Data:** synthetic
- **Goal:** a solution is tried on the past before it touches the present
- **Scope:** read-only replay of history; point-in-time view of the data; pinned SHA and data digest
- **Requirements:** RP-23
- **Contracts:** C-PROD; H13
- **Depends:** SFP-S8-01; soft: SFP-S7-06
- **Evidence inputs:** product input SFP-S7-06
- **Results:** back-test runs and records
- **Acceptance:** a repeated run at the same SHA and data gives the same result; data later than the replayed moment is not visible to the scenario
- **Evidence:** V-PROD

#### SFP-S10-02 Value estimate from a back-test
- **Extends:** SFS-W4-04 (`value`)
- **Data:** customer
- **Goal:** the customer signs an amount it can check
- **Scope:** `ValueEstimate` (CON-P-12): confirmed and unconfirmed findings, false positives, assumptions, interval
- **Requirements:** RP-24, RP-16
- **Contracts:** C-RUN, C-AUD; H6, H7, H15
- **Depends:** SFP-S8-07, SFP-S10-01, SFP-S10-06 (customer signature, E-1)
- **Results:** signed estimate; milestone M7
- **Acceptance:** the estimate on real customer data is independently evaluated and signed on the customer side; a potential amount is never labelled recovered
- **Evidence:** V-RUN; V-AUD; signature record

#### SFP-S10-03 Shadow run
- **Extends:** SFS-W2-06, SFS-W3-04 (`execution`, `mission`)
- **Data:** customer
- **Goal:** the scenario is compared with people on live cases
- **Scope:** `ShadowRunReport` (CON-P-13); review queue; agreement per case; zero effects
- **Requirements:** RP-25
- **Contracts:** C-PROD, C-RUN; H4, H11
- **Depends:** SFP-S7-08, SFP-S9-03, SFP-S10-01 (OD-P-01; customer process, E-1)
- **Results:** shadow run report
- **Acceptance:** no effect leaves the run; every live case of the period is compared or listed as not compared with a reason; a new version is compared with the running one in the same way
- **Evidence:** V-PROD; V-RUN

#### SFP-S10-04 Measurement plan and measuring scenario type
- **Extends:** SFS-W1-06, SFS-W2-02 (`testplan`, `blueprint`)
- **Data:** synthetic
- **Goal:** success is defined before it is claimed
- **Scope:** metric, baseline, period, source; read-only type `measuring`
- **Requirements:** RP-26, RP-09
- **Contracts:** C-PROD; H3, H13
- **Depends:** SFP-S8-01
- **Results:** plan contract and scenario type
- **Acceptance:** no launch without an approved plan; a later change is a recorded decision and both versions stay visible in the report
- **Evidence:** V-PROD

#### SFP-S10-05 Realized value report
- **Extends:** SFS-W4-04 (`value`, `reporting`)
- **Data:** customer
- **Goal:** the customer signs what it really gained
- **Scope:** `RealizedValueReport` (CON-P-14): value net of implementation, operation, licence and human costs; deviation from the estimate
- **Requirements:** RP-27, RP-16
- **Contracts:** C-RUN; H6, H15
- **Depends:** SFP-S10-02, SFP-S10-04, SFP-S11-03, SFP-S11-07 (one full cycle of the customer process, E-1)
- **Results:** signed report; milestone M9
- **Acceptance:** value follows the approved plan over one full cycle of the customer process, is net of all named costs and is signed on the customer side; a negative result is reported the same way
- **Evidence:** V-RUN; signature record

#### SFP-S10-06 Proof level validator
- **Extends:** SFS-W2-05, SFS-W2-11 (`safety`, `reporting`)
- **Data:** synthetic
- **Goal:** no statement claims more than its evidence
- **Scope:** levels technical, business, value estimate, realized value; check in every report and package
- **Requirements:** RP-16
- **Contracts:** C-GATE; H6, H15
- **Depends:** scenario-factory/SFS-W2-11
- **Results:** validator in every export path
- **Acceptance:** a report that states a level without its evidence is refused; an export path that bypasses the validator fails a test
- **Evidence:** V-GATE

### Stage S11 – Production path

**Entry:** M4 of Release 1 accepted for SFP-S11-01; no production composition before OD-P-05.

**Exit:** M8: one admitted scenario runs in `PILOT` in a real customer process.

#### SFP-S11-01 Admission submission and consumption of the decision
- **Extends:** SFS-W4-05 (dossier)
- **Data:** customer
- **Goal:** someone authorised decides on production and the factory obeys
- **Scope:** submission of the dossier; `AdmissionDecisionRef` (CON-P-15); projection states `ADMISSION_SUBMITTED`, `ADMITTED`, `SUSPENDED`, `RETIRED`
- **Requirements:** RP-28
- **Contracts:** C-XP; H2, H4, H14; OD-SFX-13, OD-P-04
- **Depends:** scenario-factory/SFS-W5-08; SFP-S10-02 (SCENARIO-READINESS-X and SCENARIO-GATE operating, E-2; OD-SFX-13; OD-P-04)
- **Results:** recorded admission decision with its scope
- **Acceptance:** SFX records the decision with issuer, scope and expiry and issues none itself; without a valid decision no state after `ADMISSION_DOSSIER_READY` is reachable; the real decision, and no test decision, composes the version it names
- **Evidence:** V-XP; V-GATE (forged and expired decision)

#### SFP-S11-02 Deployment record and production runtime composition
- **Extends:** `build_scenario_production_runtime` of the platform
- **Data:** synthetic
- **Goal:** it is always known what runs where
- **Scope:** `DeploymentRecord` (CON-P-16); composition for one tenant; rollback target; what starts the scenario: schedule, event or person
- **Requirements:** RP-29
- **Contracts:** C-PROD; H2, H3; OD-P-05
- **Depends:** SFP-S7-01; soft: SFP-S11-01 (OD-P-05 before any production composition)
- **Evidence inputs:** product input SFP-S11-01
- **Results:** deployment record and composed runtime in a test tenant
- **Acceptance:** only the version named by a valid admission decision, by digest, is composed, here with a test decision in a test tenant, and a test decision is refused for every other tenant and environment; the record names the rollback target and the target starts; each of the three ways to start is exercised and a missed or double start is detected
- **Evidence:** V-PROD

#### SFP-S11-03 Pilot mode
- **Extends:** SFS-W3-02 (`autonomy`); policy engine
- **Data:** customer
- **Goal:** the first live use is narrow and supervised
- **Scope:** approval per action; limits on amount, number, object and time; widening only by a new decision
- **Requirements:** RP-30
- **Contracts:** C-RUN; H4, H5, H10; L3 granted only by the admission owner
- **Depends:** SFP-S9-02, SFP-S9-03, SFP-S9-06, SFP-S10-03, SFP-S11-01, SFP-S11-02, SFP-S11-04, SFP-S11-05, SFP-S11-09; soft: SFP-S9-08 (OD-P-05; customer process, E-1)
- **Evidence inputs:** product input SFP-S9-08, only when the scenario needs a new provider
- **Results:** one admitted scenario in `PILOT`; milestone M8
- **Acceptance:** one scenario runs in a real customer process; every write has its own approval; an action outside the scope is refused and recorded
- **Evidence:** V-RUN; V-GATE (out of scope)

#### SFP-S11-04 Monitoring and production evaluation
- **Extends:** evidence plane; SFS-W2-07 (`evaluation`)
- **Data:** synthetic
- **Goal:** a running scenario that gets worse is noticed
- **Scope:** `ProductionEvaluationRecord` (CON-P-17); technical and business indicators; independent evaluation on samples; alerts
- **Requirements:** RP-31
- **Contracts:** C-PROD; H2, H7, H13
- **Depends:** SFP-S11-02
- **Results:** indicators, sampling, alerts
- **Acceptance:** a seeded degradation raises an alert within the declared time; missing indicators raise an alert as well; the evaluator is not the author
- **Evidence:** V-PROD; V-GATE

#### SFP-S11-05 Kill switch, rollback and incident handling
- **Extends:** platform runtime; SFS-W3-04 stop rules
- **Data:** synthetic
- **Goal:** a person can stop a scenario at once
- **Scope:** suspension; rollback; work in progress at the moment of the stop; incident record
- **Requirements:** RP-32
- **Contracts:** C-PROD, C-XP; H5
- **Depends:** SFP-S9-05, SFP-S11-02
- **Results:** suspension and rollback, exercised
- **Acceptance:** suspension takes effect within the declared time and no write starts after it; a write in progress ends in a known state; rollback is exercised and incidents keep their evidence
- **Evidence:** V-PROD; rehearsal record

#### SFP-S11-06 Change management
- **Extends:** SFS-W1-06, SFS-W3-01 (`blueprint`, `candidates`)
- **Data:** synthetic
- **Goal:** a better version replaces the running one without surprise
- **Scope:** qualification of the new version; comparison with the champion in `SHADOW`; new admission; switch and return
- **Requirements:** RP-33
- **Contracts:** C-PROD; H10, H13
- **Depends:** SFP-S11-02; soft: SFP-S10-03, SFP-S11-01
- **Evidence inputs:** product inputs SFP-S10-03, SFP-S11-01
- **Results:** version change procedure in code
- **Acceptance:** the running version stays until the new one is admitted; a new version without its own admission cannot start; shown in a test tenant with test decisions
- **Evidence:** V-PROD; V-GATE

#### SFP-S11-07 Usage and cost metering per scenario
- **Extends:** capability metering; evidence plane
- **Data:** synthetic
- **Goal:** the cost side of the value is known
- **Scope:** cost per run by tenant and scenario; model, provider and human time; reconciliation with provider bills
- **Requirements:** RP-34
- **Contracts:** C-PROD; H2, H13
- **Depends:** SFP-S11-02
- **Results:** cost records per run
- **Acceptance:** the sum over scenarios equals the metered total of the tenant; a cost that is not known is shown as unknown, never as zero
- **Evidence:** V-PROD

#### SFP-S11-08 Customer audit export
- **Extends:** SFS-W2-11, SFS-W4-05 (`reporting`, `dossier`)
- **Data:** synthetic
- **Goal:** the customer can check everything done in its name
- **Scope:** decisions, approvals, actions, evidence of one tenant; digests; period
- **Requirements:** RP-35
- **Contracts:** C-PROD; H11, H13
- **Depends:** SFP-S11-02; soft: SFP-S9-05
- **Evidence inputs:** product input SFP-S9-05
- **Results:** export in an open format
- **Acceptance:** every executed write of the period is in the export with its approval; nothing of another tenant is; the digests verify outside the factory
- **Evidence:** V-PROD

#### SFP-S11-09 Operations runbook and support process
- **Extends:** documentation
- **Data:** synthetic
- **Goal:** someone answers when the scenario fails at night
- **Scope:** on-call, escalation, recovery, data requests, customer contacts
- **Requirements:** RP-36
- **Contracts:** C-DOC, C-RUN
- **Depends:** SFP-S11-04, SFP-S11-05; soft: SFP-S7-02
- **Evidence inputs:** product input SFP-S7-02
- **Results:** runbook and rehearsal record
- **Acceptance:** one incident, one recovery and one data deletion request are rehearsed from the text alone by a person or session that did not write it
- **Evidence:** V-DOC; V-RUN

### Stage S12 – Families, catalog and continuous improvement

**Entry:** M4 accepted; SFP-S12-04 after M8.

**Exit:** a second scenario of the Reconciliation family is instantiated from the catalog and its reuse ratio is recorded.

#### SFP-S12-01 Family assets in the catalog
- **Extends:** SFS-W4-05 (`catalog`); ADR-SFX-005
- **Data:** synthetic
- **Goal:** knowledge from one delivery helps the next
- **Scope:** `FamilyAssetEntry` (CON-P-18) for mappings, rule packs, evaluation sets, integration patterns; provenance; check for customer data
- **Requirements:** RP-37
- **Contracts:** C-PROD; H2, H11, H12; the catalog holds metadata only
- **Depends:** scenario-factory/SFS-W4-05; soft: SFP-S7-05, SFP-S8-03
- **Evidence inputs:** product inputs SFP-S7-05, SFP-S8-03
- **Results:** versioned family assets
- **Acceptance:** an asset with customer data or without provenance is refused; an asset of one customer is offered to another only after a recorded right to do so
- **Evidence:** V-PROD

#### SFP-S12-02 Reconciliation family
- **Extends:** SFS-W5-01 (REF-1); SFP-S8-03
- **Data:** synthetic
- **Goal:** two scenarios really share something
- **Scope:** shared domain model and rule pack of REF-1 and one commercial scenario
- **Requirements:** RP-37
- **Contracts:** C-PROD; OD-P-09
- **Depends:** SFP-S8-03, SFP-S12-01 (OD-P-09)
- **Results:** family definition
- **Acceptance:** both scenarios run on the same versions of the model and the rule pack; the shared part is measured
- **Evidence:** V-PROD; measurement record

#### SFP-S12-03 Instantiation from a family
- **Extends:** SFS-W4-05 (clone), SFS-W1-05
- **Data:** synthetic
- **Goal:** a second scenario starts from what exists
- **Scope:** start from family assets; reuse ratio G-1; what had to be changed
- **Requirements:** RP-37
- **Contracts:** C-PROD; H13
- **Depends:** SFP-S12-02
- **Results:** second scenario of the family and its reuse ratio
- **Acceptance:** a second scenario is instantiated from the catalog and its reuse ratio is recorded with the method of counting
- **Evidence:** V-PROD; V-RUN

#### SFP-S12-04 Improvement from production signals
- **Extends:** SFS-W3-01, SFS-W3-04 (`candidates`, `mission`)
- **Data:** customer
- **Goal:** a running scenario improves on evidence
- **Scope:** production evaluation opens a hypothesis; challenger in `SHADOW`; change through SFP-S11-06
- **Requirements:** RP-38
- **Contracts:** C-PROD; H5, H10
- **Depends:** SFP-S11-03, SFP-S11-06
- **Results:** one improvement cycle
- **Acceptance:** one production evaluation opens a hypothesis and the challenger is compared with the champion in `SHADOW`; nothing is replaced automatically
- **Evidence:** V-PROD; V-RUN

#### SFP-S12-05 Second family, on demand
- **Extends:** as needed
- **Data:** customer
- **Goal:** a new family is opened by demand, not by plan
- **Scope:** decision whether an accepted scenario does not fit Reconciliation
- **Requirements:** RP-37
- **Contracts:** C-DEC
- **Depends:** SFP-S12-02
- **Results:** decision record
- **Acceptance:** a record states that an accepted scenario opened a second family, or that none did until the qualification SHA; the second answer does not block closure
- **Evidence:** V-DEC

### Stage S13 – Doors, delivery workflow and the installed product

**Entry:** doors follow the operations of each stage; SFP-S13-05 after M4.

**Exit:** SFP-S13-01..09 accepted.

#### SFP-S13-01 Service layer, CLI, API, MCP and Studio doors for the new operations
- **Extends:** SFS-W1-03, SFS-W2-09, SFS-W4-01, SFS-W4-02
- **Data:** synthetic
- **Goal:** everything new is reachable through the existing doors
- **Scope:** one schema set and one service layer; doors follow each stage; PC-1..PC-6
- **Requirements:** RP-39
- **Contracts:** C-PROD, C-GATE; H1, H9
- **Depends:** scenario-factory/SFS-W4-01; scenario-factory/SFS-W4-02; soft: SFP-S7-01..SFP-S7-06, SFP-S8-01..SFP-S8-06, SFP-S8-08, SFP-S8-09, SFP-S9-01, SFP-S9-03, SFP-S9-05, SFP-S10-01, SFP-S10-04, SFP-S11-01, SFP-S11-02, SFP-S11-05..SFP-S11-08, SFP-S12-01, SFP-S13-06, SFP-S13-08, SFP-S15-02, SFP-S16-01..SFP-S16-04
- **Evidence inputs:** product inputs: every ID after soft
- **Results:** doors and parity suite
- **Acceptance:** PC-1..PC-6 hold for every new operation implemented by an accepted task or by a task marked `customer`, the latter on a controlled system or with a test decision, with the differences accepted by the Operator for Release 1 and no others
- **Evidence:** V-GATE

#### SFP-S13-02 Delivery workflow from first contact to realized value
- **Extends:** SFS-W3-04, SFS-W4-03 (`mission`, `reporting`)
- **Data:** synthetic
- **Goal:** one delivery engineer sees the next step
- **Scope:** guided path; stage timers; intervention counters G-2 and G-5; interface languages for the whole Studio, screens of Release 1 included
- **Requirements:** RP-40, RP-58
- **Contracts:** C-PROD; H2, H5
- **Depends:** soft: SFP-S13-01, SFP-S13-06
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S13-06
- **Results:** guided path in the Studio
- **Acceptance:** the path is walkable from first contact to the realized value report; each waiting step names who must act; timers and counters come from records, not from input by hand; the whole Studio can be used in Polish and in English, the language is chosen by the person, and a test refuses a visible text that is not in the language catalog; records and digests do not depend on the language
- **Evidence:** V-PROD; browser walk

#### SFP-S13-03 Customer review and approval views
- **Extends:** SFS-W4-02 (Studio)
- **Data:** synthetic
- **Goal:** the customer decides in its own view
- **Scope:** mappings, findings, actions and reports of its own tenant; roles of the customer side
- **Requirements:** RP-40, RP-08
- **Contracts:** C-PROD; H9, H10, H11
- **Depends:** SFP-S7-08; soft: SFP-S13-01, SFP-S13-06
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S13-06
- **Results:** customer views
- **Acceptance:** a customer user sees and decides only in its own tenant; an approval binds the exact version that was shown; an author cannot approve its own work
- **Evidence:** V-PROD; V-GATE (foreign tenant)

#### SFP-S13-04 Usability qualification of the extended path
- **Extends:** SFS-W5-05
- **Data:** synthetic
- **Goal:** people can really use it
- **Scope:** rounds on the product; targets through OD-SFX-07
- **Requirements:** RP-41
- **Contracts:** C-RUN; H14; OD-SFX-07, OD-SFX-26
- **Depends:** SFP-S13-02, SFP-S13-03 (OD-SFX-07)
- **Results:** round reports
- **Acceptance:** the signed targets are met; the whole standard process, from the description of a customer to a monitored scenario, is done in the application: no person runs a script, edits a configuration file, writes a command for a coding agent or works in the repository; every exception is a finding; results of independent sessions are labelled SIMULATED and never reported as results of people
- **Evidence:** V-RUN

#### SFP-S13-05 Installable and operated factory
- **Extends:** SFS-W1-03 (host), SFS-W4-02 (SPA hosting), SFS-W1-02 (records)
- **Data:** synthetic
- **Goal:** the factory itself can be started, kept running and restored by someone who did not build it
- **Scope:** installation from a release; configuration check at start; identity and roles of the operator; health; upgrade with migration of records; backup and restore; removal
- **Requirements:** RP-45, RP-36
- **Contracts:** C-PROD, C-RUN; H2, H11; OD-P-05
- **Depends:** scenario-factory/SFS-W5-08; soft: SFP-S13-01, SFP-S11-09 (OD-P-05)
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S11-09
- **Results:** release package, installation and upgrade guide, restore record
- **Acceptance:** a person or session that did not build the factory installs it on a clean machine from the guide alone, runs one scenario, upgrades it without losing a record and restores it from a backup; a wrong configuration refuses to start and names the cause
- **Evidence:** V-RUN; V-DOC

#### SFP-S13-06 Interface design of the new screens
- **Extends:** round 0 of Release 1 (prototype before build); SFS-W4-02
- **Data:** synthetic
- **Goal:** the application is designed as one product, not as a set of forms
- **Scope:** one information layout for the whole application (organization, discovery, processes, opportunities, design, engineering, integrations, evaluation, deployment, scenario map), tried out as a layout and not built as ten separate products; prototype of the screens for the organization of a customer (context, processes, systems), its processes with bottlenecks and dependencies as a picture, the ranking of opportunities by value, cost and risk (CON-P-07), data mapping, findings, strategy comparison, connections, value, monitoring, regenerated scenarios and the customer map; what each screen must show as a picture and what as a table; states for empty, waiting, refused and failed
- **Requirements:** RP-46
- **Contracts:** C-RUN; H9, H14
- **Depends:** scenario-factory/SFS-W4-02
- **Results:** prototype, list of required views, round record
- **Acceptance:** a round on the prototype with new participants has no open critical finding; each new screen names the question it answers and its visual form; the design names the shared components each screen is composed of, under the canonical interface rule `agent-env/rules/intergrax-ui-components.md`, and every text is taken from the language catalog; SFP-S13-01..SFP-S13-03 are built from it
- **Evidence:** V-RUN; V-DOC

#### SFP-S13-07 Factory in the environment of a customer
- **Extends:** SFP-S13-05
- **Data:** customer
- **Goal:** the product runs where the customer needs it
- **Scope:** installation in the environment the customer names: its identity provider, network limits, storage, model access, backup; no change of product code
- **Requirements:** RP-47
- **Contracts:** C-RUN; H11; OD-P-05, OD-P-02
- **Depends:** SFP-S13-05, SFP-S13-08 (OD-P-05; OD-P-02; customer E-1)
- **Results:** installation record of one customer
- **Acceptance:** one customer environment runs the released package, a person of the customer signs in through its own identity provider and one scenario goes from description to result there; every difference from the guide is recorded and the guide corrected
- **Evidence:** V-RUN

#### SFP-S13-08 Setting up and removing a customer
- **Extends:** SFS-W1-02 (records); SFP-S7-02
- **Data:** synthetic
- **Goal:** a customer is opened and closed as one operation, not by hand
- **Scope:** tenant, roles, retention and limits at the start; export, deletion and proof at the end; one host serves one tenant unless the platform owner decides otherwise
- **Requirements:** RP-48, RP-02
- **Contracts:** C-PROD; H2, H11
- **Depends:** SFP-S7-02, SFP-S7-08; soft: SFP-S11-07
- **Evidence inputs:** product input SFP-S11-07
- **Results:** operations to open and close a customer
- **Acceptance:** a customer opened by the operation can work without any manual step; after closing, nothing of the customer can be read and the proof of deletion names what was removed; a repeated call changes nothing
- **Evidence:** V-PROD; V-GATE (foreign tenant)

#### SFP-S13-09 Language model configuration in the Studio
- **Extends:** `llm_adapters` (catalog, routing, cost governance) and the resolver of the platform; SFS-W1-05
- **Data:** synthetic
- **Goal:** a person decides which models the factory uses, without editing a file
- **Scope:** providers and models of the platform catalog, local models included; model per purpose, order of replacement, limits of cost and use; the key only as a reference (HP-7); connection test; effective configuration; history of changes; which data class may reach which provider
- **Requirements:** RP-57
- **Contracts:** C-PROD; H2, H5, H9, H11, H14, HP-7
- **Depends:** scenario-factory/SFS-W1-05; scenario-factory/SFS-W4-01; scenario-factory/SFS-W4-02; soft: SFP-S13-01, SFP-S13-06
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S13-06
- **Results:** model configuration screens and operations
- **Acceptance:** a person with the right role adds a provider, tests it, assigns a model to a purpose and sees it used in the next run, in the Studio alone; a run record names provider, model and configuration version; a wrong or unreachable model is refused with its cause and never replaced silently; no key is shown, stored or logged; a provider that is not allowed for a data class is refused; the configuration is that of the platform, not a second one
- **Evidence:** V-PROD; V-GATE (secret, foreign tenant); browser walk

### Stage S15 – Generation of the existing scenarios

**Entry:** M1 of Release 1 accepted; M2, SFS-W4-05 and GATE-SEF-CONSUME before SFP-S15-04; no customer needed.

**Exit:** M11, and every scenario of the signed list generated without hand-written code.

#### SFP-S15-01 List of the existing scenarios
- **Extends:** `platform_proofs/scenarios/`, `applications/`, `ENTERPRISE_E2E_SCENARIO_CATALOG.md`, `AUTONOMOUS_ORGANIZATION_SCENARIO_PORTFOLIO.md`
- **Data:** synthetic
- **Goal:** it is decided which scenarios of the project the factory must generate
- **Scope:** one row for each package and host: source of its description, state, what is missing, business scenario or platform proof or tool; proposal in section 1.10
- **Requirements:** RP-49, RP-59
- **Contracts:** C-DEC; OD-P-10, OD-SFX-31; HP-10
- **Depends:** scenario-factory/SFS-W1-04 (OD-P-10)
- **Results:** signed list with order
- **Acceptance:** every scenario package and every host application of the repository is on the list, either included or left out with a reason; the eight scenarios of section 1.10 are on it as mandatory (OD-SFX-31); the Operator has signed it; a repository check refuses a new business scenario that has no record in the factory (HP-10); the portfolios and the state of the packages are not changed
- **Evidence:** V-DEC; V-DOC

#### SFP-S15-02 Taking over an existing scenario description
- **Extends:** SFS-W1-04, SFS-W1-05 (`intake`, discovery)
- **Data:** synthetic
- **Goal:** a started scenario continues in the factory instead of starting again
- **Scope:** intake of an existing specification or product description; what is not stated becomes a question; capability match of what the scenario needs; code is never an input
- **Requirements:** RP-49, RP-50
- **Contracts:** C-PROD; H2, H6
- **Depends:** scenario-factory/SFS-W1-04; scenario-factory/SFS-W1-05; scenario-factory/SFS-W1-06; SFP-S15-01; soft: SFP-S9-01
- **Evidence inputs:** product input SFP-S9-01
- **Results:** scenario records of the listed scenarios
- **Acceptance:** every scenario on the list has a record in the factory with its open questions and its missing capabilities; no statement in a record lacks a source or a person who gave it; source code of the hand-built version is refused as input
- **Evidence:** V-PROD

#### SFP-S15-03 Expected results and comparison fixed before generation
- **Extends:** SFS-W2-07; SFP-S14-01 (method)
- **Data:** synthetic
- **Goal:** the result is judged against something fixed earlier and by someone else
- **Scope:** `RegenerationComparisonRecord` (CON-P-20): acceptance criteria, synthetic data and measures frozen per scenario; time, cost and interventions of the generation are always recorded, and compared with the hand-built version only where its time and cost were recorded; the generating run has no access to the hand-built version
- **Requirements:** RP-50
- **Contracts:** C-RUN, C-AUD; H6, H7, H13, HP-8
- **Depends:** SFP-S15-01, SFP-S15-02
- **Results:** frozen criteria per scenario
- **Acceptance:** the criteria are bound by digest before the first generating run and written by a party that neither builds nor generates the scenario; an attempt of the run to read the hand-built version is refused and recorded
- **Evidence:** V-AUD; V-GATE

#### SFP-S15-04 First regenerated scenario
- **Extends:** SFS-W2-12; SFS-W4-05
- **Data:** synthetic
- **Goal:** the factory produces a scenario the project already knows, from description to running result
- **Scope:** one scenario of the list in `AGENTIC_ENGINEERING`; design, generation, integrations chosen, configured and tested by the factory in a controlled environment, tests, sandbox, technical and business evaluation, at least one improvement, dossier; comparison with the hand-built version where one exists
- **Requirements:** RP-50
- **Contracts:** C-RUN, C-AUD; H3, H6, H7; SEF-X
- **Depends:** scenario-factory/SFS-W2-12; scenario-factory/SFS-W4-05; scenario-factory/SFS-W2-01; SFP-S15-03; soft: SFP-S9-01
- **Evidence inputs:** product input SFP-S9-01
- **Results:** running scenario, dossier, comparison record; milestone M11
- **Acceptance:** the scenario meets its frozen criteria without a line of hand-written code; every change was made by the factory, and a missing ability was added to the factory and the generation repeated; the integrations it needs were configured through the factory; differences from the hand-built version are listed, also where the factory is worse; the scenario stops at `ADMISSION_DOSSIER_READY`
- **Evidence:** V-RUN; V-AUD

#### SFP-S15-05 The remaining scenarios of the list
- **Extends:** SFP-S15-04
- **Data:** synthetic
- **Goal:** the factory works for scenarios of different kinds, not for one
- **Scope:** each listed scenario led on its own; a defect of the factory is repaired in the factory, never in the generated scenario
- **Requirements:** RP-50
- **Contracts:** C-RUN, C-AUD; H3, H6, H7; SEF-X; OD-P-10
- **Depends:** SFP-S15-04; soft: SFP-S9-07
- **Evidence inputs:** product input SFP-S9-07
- **Results:** one dossier and comparison record per scenario
- **Acceptance:** each of the eight mandatory scenarios meets its frozen criteria without hand-written code; the 13 described scenarios are taken over (SFP-S15-02) and their full implementation is not a condition here; only a new decision of the Operator changes the list; one scenario that is stuck does not hold back the others
- **Evidence:** V-RUN; V-AUD

#### SFP-S15-06 Leading each scenario further
- **Extends:** SFS-W3-01, SFS-W3-04 (`candidates`, `mission`); SFS-W4-02
- **Data:** synthetic
- **Goal:** every scenario has a next step and can be developed in small steps
- **Scope:** list of all scenarios with state, next step, versions and who must act; a new version of a finished scenario through the factory; a described scenario can wait without blocking anything
- **Requirements:** RP-51, RP-59
- **Contracts:** C-PROD; H2, H5, H10, HP-10
- **Depends:** SFP-S15-02, SFP-S15-04; soft: SFP-S13-01, SFP-S13-06
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S13-06
- **Results:** scenario list in the Studio and one second version
- **Acceptance:** each listed scenario shows its state and next step from records; one regenerated scenario receives a new requirement and gets a second version through the factory; a change made by hand to a generated scenario is detected and refused as a version (HP-10); the technical and business evaluation is repeated for it, the earlier criteria still hold or their change is decided by a person, and both versions stay comparable
- **Evidence:** V-PROD; browser walk

### Stage S16 – Scenarios of one customer as one system

**Entry:** SFS-W4-05 of Release 1 and SFP-S7-08; no customer needed.

**Exit:** M12: two linked scenarios at one customer run on synthetic data.

#### SFP-S16-01 Register of the scenarios of one customer
- **Extends:** SFS-W4-05 (`catalog`); SFP-S11-02
- **Data:** synthetic
- **Goal:** it is known what a customer already has
- **Scope:** `CustomerScenarioRegister` (CON-P-21): scenario, version, state, owner at the customer, what it produces and what it needs, and the approved integrations of the customer that it uses; built from existing records, not a second source of truth
- **Requirements:** RP-52, RP-08
- **Contracts:** C-PROD; H2, H11
- **Depends:** scenario-factory/SFS-W4-05; SFP-S7-08; soft: SFP-S11-02
- **Evidence inputs:** product input SFP-S11-02
- **Results:** register of one customer
- **Acceptance:** the register can be rebuilt from the records and gives the same content; it never shows a scenario of another customer; a retired scenario stays visible as retired; a second scenario reuses an approved integration without qualifying it again for the same use, but with its own scope and its own approval
- **Evidence:** V-PROD; V-GATE (foreign tenant)

#### SFP-S16-02 Declared links between scenarios
- **Extends:** SFS-W1-06 (`blueprint`)
- **Data:** synthetic
- **Goal:** a new scenario says how it joins what already works
- **Scope:** `ScenarioLinkDeclaration` (CON-P-22): versioned inputs, outputs and events: what it uses from which scenario, what it offers, and the meaning; proposals from the register; a person confirms
- **Requirements:** RP-53
- **Contracts:** C-PROD; H10, H13
- **Depends:** SFP-S16-01
- **Results:** link declaration as part of the blueprint
- **Acceptance:** a blueprint for a customer with other scenarios is refused until it declares its links or states that there are none; a change that breaks a link names every dependent scenario before it is accepted; a circle of links is refused
- **Evidence:** V-PROD

#### SFP-S16-03 Shared domain model of one customer
- **Extends:** SFP-S7-05
- **Data:** synthetic
- **Goal:** the same word means the same thing in every scenario of a customer
- **Scope:** `CustomerDomainModel` (CON-P-23): terms and keys shared by the scenarios of one customer, grown scenario by scenario; only the areas the scenarios cover (XP-2)
- **Requirements:** RP-53
- **Contracts:** C-PROD; H10, H13
- **Depends:** SFP-S7-05, SFP-S16-01
- **Results:** versioned model of one customer
- **Acceptance:** two scenarios of one customer use one definition of a shared object; a conflict of meaning is shown and decided by a person, never merged silently; nothing enters the model without a scenario that needs it
- **Evidence:** V-PROD

#### SFP-S16-04 Passing a result from one scenario to another
- **Extends:** events, storage and execution engine of the platform
- **Data:** synthetic
- **Goal:** scenarios work together without a second runtime
- **Scope:** hand-over of a versioned result through existing platform mechanisms; origin, tenant and proof level travel with it; late, missing, repeated and withdrawn results
- **Requirements:** RP-54, RP-20
- **Contracts:** C-PROD; H2, H3, H4, H11, HP-9
- **Depends:** SFP-S16-02, SFP-S16-03; soft: SFP-S11-02, SFP-S9-06
- **Evidence inputs:** product inputs SFP-S11-02, SFP-S9-06
- **Results:** result hand-over
- **Acceptance:** a repeated result has no second effect; a missing or withdrawn result stops the dependent step and says why; an approval given in one scenario never counts in another; a result of another tenant is refused
- **Evidence:** V-PROD; V-GATE

#### SFP-S16-05 Two linked scenarios at one customer
- **Extends:** SFP-S12-02, SFP-S15-05
- **Data:** synthetic
- **Goal:** the connection is proven, not described
- **Scope:** two scenarios of one customer, for example REF-1 of Release 1 and a regenerated one; the second uses a result of the first; change, failure and suspension of the first
- **Requirements:** RP-54
- **Contracts:** C-RUN, C-AUD; H6, H7
- **Depends:** SFP-S16-04; SFP-S15-04
- **Results:** run record of two linked scenarios; milestone M12
- **Acceptance:** the second scenario reaches its business result from a result the first one produced, with no manual transfer; its value traces back through both to source records; suspending the first leaves the second in a safe, explained state
- **Evidence:** V-RUN; V-AUD

#### SFP-S16-06 Customer map and the next step
- **Extends:** SFS-W4-02 (Studio); SFP-S8-05
- **Data:** synthetic
- **Goal:** the customer sees one growing organization, not separate tools
- **Scope:** map of scenarios, links and results in the Studio; needs found by diagnosis and not covered by any scenario; a repeated diagnosis after the effect of a delivery has been measured; proposal of the next scenario with its links, taken from the opportunity portfolio
- **Requirements:** RP-55
- **Contracts:** C-PROD; H9, H10
- **Depends:** SFP-S16-01, SFP-S16-02, SFP-S8-05, SFP-S8-09; soft: SFP-S13-01, SFP-S13-06, SFP-S13-03, SFP-S10-04
- **Evidence inputs:** product inputs SFP-S13-01, SFP-S13-06, SFP-S13-03, SFP-S10-04
- **Results:** map view and next step proposal
- **Acceptance:** the map is drawn from the register and the links and matches them; after a measured effect the diagnosis runs again on the newer data and is compared with the earlier one, and finding nothing new is a valid result; every proposed next scenario names the finding behind it and the links it would have; the choice is made by a person
- **Evidence:** V-PROD; browser walk

### Stage S14 – Production qualification and closure

**Entry:** M9 reached for SFP-S14-02; closure after M5 of Release 1.

**Exit:** M10: GATE-SFX-PROD passed and the closure decision signed.

#### SFP-S14-01 Controlled delivery comparison
- **Extends:** SFS-W5-06
- **Data:** synthetic
- **Goal:** it is known whether the factory is worth using
- **Scope:** `DeliveryComparisonRecord` (CON-P-19); same problem, data and frozen acceptance criteria; arm A is the conventional implementation process supported by coding agents, arm B the factory; time, cost of models and work, interventions of people, defects and cost of the next change
- **Requirements:** RP-42
- **Contracts:** C-RUN, C-AUD; H7, H13
- **Depends:** SFP-S7-07, SFP-S8-06, SFP-S10-01, SFP-S13-02
- **Results:** comparison record
- **Acceptance:** the problems, their number, the repetitions, the coding agent and the measures are fixed before the first run; neither arm has access to artifacts of the other; an independent verifier judges both; the result is recorded even if there is no advantage
- **Evidence:** V-RUN; V-AUD

#### SFP-S14-02 Production reference scenario
- **Extends:** SFS-W5-01; stages S7-S11
- **Data:** customer
- **Goal:** one scenario has gone the whole way
- **Scope:** one Reconciliation scenario from customer data to realized value
- **Requirements:** RP-44
- **Contracts:** C-RUN; OD-P-09
- **Depends:** SFP-S10-05, SFP-S12-02 (OD-P-09)
- **Results:** complete chain of records
- **Acceptance:** every contract of section 1.8.3 that applies is present for one scenario and the chain is verifiable by digest from intake to realized value
- **Evidence:** V-RUN

#### SFP-S14-03 Security review
- **Extends:** SFS-W2-10; security architecture of the platform
- **Data:** synthetic
- **Goal:** the new surfaces withstand an attacker
- **Scope:** threat model and tests of the data plane, connections, write path, customer views and tenant isolation
- **Requirements:** RP-43
- **Contracts:** C-AUD; H7, H11
- **Depends:** SFP-S7-08, SFP-S9-05, SFP-S9-06, SFP-S11-05, SFP-S13-01, SFP-S13-03, SFP-S16-04
- **Results:** threat matrix and report
- **Acceptance:** zero open high findings; each mitigation names a test that fails without it
- **Evidence:** V-AUD; V-GATE

#### SFP-S14-04 Operational readiness and recovery
- **Extends:** SFP-S11-09, SFP-S13-05
- **Data:** synthetic
- **Goal:** recovery is proven, not described
- **Scope:** recovery of the factory, of a running scenario and of customer data; deletion
- **Requirements:** RP-43, RP-36
- **Contracts:** C-RUN
- **Depends:** SFP-S7-02, SFP-S11-09, SFP-S13-05
- **Results:** readiness report
- **Acceptance:** recovery within the declared time and data loss limits and deletion including backups are exercised at the qualification SHA
- **Evidence:** V-RUN

#### SFP-S14-05 GATE-SFX-PROD and independent certification
- **Extends:** SFS-W5-08
- **Data:** customer
- **Goal:** someone independent states that the product is ready
- **Scope:** evaluation of PR-1..PR-13 at one qualification SHA
- **Requirements:** RP-44
- **Contracts:** C-GATE, C-AUD; H7, H13
- **Depends:** scenario-factory/SFS-W6-01; S7; S8; S9; S10; S11; S12; S13; S15; S16; SFP-S14-01..SFP-S14-04
- **Results:** gate record and certificate; milestone M10
- **Acceptance:** PR-1..PR-13 hold at the qualification SHA; the certifier took no part in the implementation; no mandatory finding is open
- **Evidence:** V-GATE; V-AUD

#### SFP-S14-06 Closure
- **Extends:** SFS-W6-01
- **Data:** none
- **Goal:** the release ends by decision
- **Scope:** evidence publication; SHA ladder; closure decision
- **Requirements:** RP-44
- **Contracts:** C-DEC; H14; Operator
- **Depends:** SFP-S14-05
- **Results:** signed closure
- **Acceptance:** the Operator has signed the closure and it names what was not proven
- **Evidence:** V-DEC


---

## Part III – Dependencies

### 3.1 Order of work

1. First, without a customer: S15. Its first three tasks need M1 of Release 1; generation needs M2 and the engineering handoff to SEF-X (E-4), and gives the earliest visible proof that the factory works (M11).
2. Beside it, from M1 of Release 1, as each task's **Depends** allows: SFP-S13-06, S7, the synthetic part of S8, S9, S10, S11 and S12, the doors of S13, and S16 (M12).
3. With the first customer: SFP-S8-07 (M6), SFP-S9-02, SFP-S9-03, SFP-S10-02 (M7), SFP-S10-03, SFP-S13-07.
4. With an operating admission authority: SFP-S11-01, SFP-S11-03 (M8), then one full cycle of the customer process, SFP-S10-05 (M9).
5. Qualification and closure: S14 (M10).

### 3.2 What needs a customer

| Data | Tasks | IDs |
|---|---|---|
| synthetic | 57 | SFP-S7-01, SFP-S7-02, SFP-S7-03, SFP-S7-04, SFP-S7-05, SFP-S7-06, SFP-S7-07, SFP-S7-08, SFP-S8-01, SFP-S8-02, SFP-S8-03, SFP-S8-04, SFP-S8-05, SFP-S8-06, SFP-S8-08, SFP-S8-09, SFP-S9-01, SFP-S9-04, SFP-S9-05, SFP-S9-06, SFP-S9-07, SFP-S10-01, SFP-S10-04, SFP-S10-06, SFP-S11-02, SFP-S11-04, SFP-S11-05, SFP-S11-06, SFP-S11-07, SFP-S11-08, SFP-S11-09, SFP-S12-01, SFP-S12-02, SFP-S12-03, SFP-S13-01, SFP-S13-02, SFP-S13-03, SFP-S13-04, SFP-S13-05, SFP-S13-06, SFP-S13-08, SFP-S13-09, SFP-S15-01, SFP-S15-02, SFP-S15-03, SFP-S15-04, SFP-S15-05, SFP-S15-06, SFP-S16-01, SFP-S16-02, SFP-S16-03, SFP-S16-04, SFP-S16-05, SFP-S16-06, SFP-S14-01, SFP-S14-03, SFP-S14-04 |
| customer | 14 | SFP-S8-07, SFP-S9-02, SFP-S9-03, SFP-S9-08, SFP-S10-02, SFP-S10-03, SFP-S10-05, SFP-S11-01, SFP-S11-03, SFP-S12-04, SFP-S12-05, SFP-S13-07, SFP-S14-02, SFP-S14-05 |
| none | 1 | SFP-S14-06 |

### 3.3 Operator decisions

| ID | Decision | Recommendation | Needed by | State |
|---|---|---|---|---|
| OD-P-01 | Customer data in a new environment class | allow, in `CUSTOMER_SANDBOX` and `SHADOW` only | SFP-S7-01 | open |
| OD-P-02 | Data processing terms, residency, retention, sub-processors including model providers | needed before the first customer file | SFP-S7-02, SFP-S7-04, SFP-S8-07 | open |
| OD-P-03 | Owner of the customer data plane | a platform owner, not SFX | SFP-S7-01, SFP-S7-02 | open |
| OD-P-04 | SFX consumes admission decisions and shows the states after them | allow as a projection | SFP-S11-01 | open |
| OD-P-05 | Production configuration and hosting model; lifting the environment freeze for it | decide where customer data is processed before the first customer file, the rest before S11; qualified separately | SFP-S8-07, SFP-S11-02, SFP-S11-03, SFP-S13-05, SFP-S13-07 | open |
| OD-P-06 | Placement of Release 2 | separate specification | this document | decided 2027-01-01, OD-SFX-30 |
| OD-P-07 | Who states price, SLA and ROI to a customer | the Operator, in the commercial agreement | SFP-S8-08 | open |
| OD-P-08 | Comparison arm in SFS-W5-06 | none; SFP-S14-01 carries the mandatory benchmark | none here | decided 2027-01-01, OD-SFX-31 |
| OD-P-09 | First production reference scenario | a Reconciliation scenario | SFP-S12-02, SFP-S14-02 | open |
| OD-P-10 | Which existing scenarios the factory must generate, and in what order | the eight of section 1.10 (four packages with code, four host applications), payment recovery first; the 13 descriptions are taken over and led one by one | SFP-S15-01, SFP-S15-05 | decided 2027-01-01, OD-SFX-30 and OD-SFX-31 |
| OD-P-11 | Findings that cannot occur in the delivered configuration | record them as known limitations with the condition that reopens them, instead of holding back acceptance; never for security, tenant isolation or customer data | none here | decided 2027-01-01, OD-SFX-30 |
| OD-P-12 | Name of the state in which everything that needs no customer is finished | `TECHNICALLY COMPLETE, CUSTOMER VALUE NOT CONFIRMED`, as described in Part IV; it is a reported state, not closure | none; reported after SFP-S14-04 | decided 2027-01-01, OD-SFX-30 |
| OD-SFX-13 | Owner of scenario admission | sign before M8 | SFP-S11-01 | open |
| OD-SFX-07 | Usability targets | Release 1 decision | SFP-S13-04 | open |

### 3.4 External dependencies

| ID | Dependency | Owner | Blocks | Known state |
|---|---|---|---|---|
| E-1 | A customer with a processing agreement, a real process, accounts and signatures | commercial track | every task marked `customer` | none named |
| E-2 | SCENARIO-READINESS-X and SCENARIO-GATE operating | platform programme | SFP-S11-01 and everything after it | stages of the main roadmap without a specification of their own |
| E-3 | PROD-Q operating | platform programme | SFP-S9-02, SFP-S11-03 | as E-2 |
| E-4 | SEF-X accepted for consumption (GATE-SEF-CONSUME) | SEF-X | SFP-S9-07, SFP-S9-08, SFP-S15-04, SFP-S15-05, SFP-S16-05 | open in Release 1 |
| E-5 | MCP client in the platform | platform owner | the supported branch of SFP-S9-04 | not in product code |
| E-6 | Customer data plane | owner by OD-P-03 | SFP-S7-01, SFP-S7-02 | no owner |

An unmet external dependency stops only the tasks that name it.

### 3.5 Measures

| Measure | Source |
|---|---|
| Time from first contact to findings, estimate, pilot and realized value | SFP-S13-02 |
| Manual interventions per stage (G-2) | SFP-S13-02 |
| Reuse ratio (G-1) | SFP-S12-03 |
| Precision and recall of findings | SFP-S8-03; the threshold is agreed with the customer before the back-test |
| Estimate against realized value | SFP-S10-05 |
| Cost per scenario | SFP-S11-07 |
| Time, cost, interventions and defects against the conventional process supported by coding agents | SFP-S14-01 |
| New opportunities found by scheduled diagnosis, and how many of them a person accepted | SFP-S8-09 |
| Existing scenarios generated without hand-written code, out of those listed | SFP-S15-05 |
| Interventions of a person per generated scenario | SFP-S15-04, SFP-S15-05 |

No target value is set here; targets are decisions of the Operator.

---

## Part IV – Final acceptance

Release 2 is CLOSED when all of the following hold:

1. all 72 tasks are accepted, or withdrawn by a signed decision;
2. PR-1..PR-13 hold at the qualification SHA (SFP-S14-05);
3. M6–M9 rest on a real customer, real customer data and real signatures (HP-6);
4. no mandatory finding is open;
5. the closure decision of the Operator is signed and names what was not proven (SFP-S14-06).

Not a reason to lower a condition: a missing customer, an admission authority that does not operate yet, or a missing decision. In that case Release 2 stays open and reports what is delivered on synthetic data under that name.

**Without a customer (OD-P-12, decided by OD-SFX-30).** When every task that section 3.2 does not list as needing a customer is accepted at one SHA, except SFP-S14-05 and SFP-S14-06, and a party that did not implement them confirms it, the product may be reported as `TECHNICALLY COMPLETE, CUSTOMER VALUE NOT CONFIRMED`. The report names the synthetic data and the controlled environments it rests on and lists the customer tasks that are open. It never supports a statement about realized value or readiness at a customer.

---

## Appendix A – Requirements

59 requirements; every one is carried by at least one task.

| ID | Requirement | Source | Tasks |
|---|---|---|---|
| RP-01 | Customer data is processed only in an environment class that permits it; `LAB` stays closed to it | G1, PR-2 | SFP-S7-01 |
| RP-02 | No customer file is taken in without a processing record; retention and deletion leave a verifiable proof | G1, PR-2 | SFP-S7-02, SFP-S13-08 |
| RP-03 | Customer exports are ingested with provenance per record | G2 | SFP-S7-03 |
| RP-04 | Personal data is classified and masked before any model call unless the processing record permits it | G1, PR-2 | SFP-S7-04 |
| RP-05 | Customer fields are mapped onto a family domain model by a versioned, human-approved mapping; a changed layout is detected | G2 | SFP-S7-05 |
| RP-06 | Data quality is profiled and can block diagnosis | G2 | SFP-S7-06 |
| RP-07 | A synthetic replica without source values can stand in for customer data | G1, G9 | SFP-S7-07 |
| RP-08 | Zero cross-tenant reads in every environment class | G1, PR-2 | SFP-S7-08, SFP-S13-03, SFP-S16-01 |
| RP-09 | Diagnostic and measuring scenarios are ordinary scenarios on the one execution engine and only read | G3, H3 | SFP-S8-01, SFP-S10-04 |
| RP-10 | Every amount in a finding traces to source records; a hypothesis carries no amount | G3, PR-3 | SFP-S8-02 |
| RP-11 | Rule packs of a family are measured for precision and recall on a labelled set | G3, G8 | SFP-S8-03 |
| RP-12 | Root causes are recorded with supporting and contradicting evidence | G3 | SFP-S8-04 |
| RP-13 | Opportunities are ranked on predeclared criteria; no build is a valid result | G4 | SFP-S8-05 |
| RP-14 | Solution classes are compared before one blueprint is chosen, and a person chooses | G4, H10 | SFP-S8-06 |
| RP-15 | A diagnosis is reproduced by a verifier who is not its author | G3, H7, PR-3 | SFP-S8-07 |
| RP-16 | Every statement to a customer carries its proof level; the factory states no price, SLA or ROI commitment | PR-10, H15 | SFP-S8-02, SFP-S8-05, SFP-S8-08, SFP-S10-02, SFP-S10-05, SFP-S10-06 |
| RP-17 | Customer systems are inventoried and matched to catalog providers; every gap has a class | G5 | SFP-S9-01 |
| RP-18 | An integration is used on live data only with a PROD-Q record | G5, PR-4 | SFP-S9-02, SFP-S9-04 |
| RP-19 | Connections use secret references only and their scope is proven read-only | G5, H11 | SFP-S9-03 |
| RP-20 | Every write is proposed, dry-run, approved by a person, idempotent and compensated or reversible | G5, PR-4 | SFP-S9-05, SFP-S16-04 |
| RP-21 | Integration failures and unknown outcomes are detected and handled | G5, PR-4 | SFP-S9-06 |
| RP-22 | A missing capability is closed through the existing acquisition path and only when a scenario needs it | G5 | SFP-S9-04, SFP-S9-07, SFP-S9-08 |
| RP-23 | A scenario can be replayed on customer history reproducibly and read-only | G6, PR-5 | SFP-S10-01 |
| RP-24 | A value estimate states false positives, assumptions and an interval, and is never labelled recovered | G6, PR-5 | SFP-S10-02 |
| RP-25 | A scenario can run beside the live process without effect and is compared with it per case | G6 | SFP-S10-03 |
| RP-26 | Metric, baseline, period and source of a measurement are fixed before launch | G6, PR-5 | SFP-S10-04 |
| RP-27 | Realized value is net of all costs and signed on the customer side | G6, PR-5 | SFP-S10-05 |
| RP-28 | The admission decision is consumed as a reference and never issued by SFX | G7, PR-6, H2, H4 | SFP-S11-01 |
| RP-29 | Every deployment names version, tenant, class, profile and rollback target | G7, PR-6 | SFP-S11-02 |
| RP-30 | A pilot stays inside its admitted scope; widening needs a new decision | G7, PR-6, H10 | SFP-S11-03 |
| RP-31 | A running scenario is monitored and periodically evaluated by an independent party | G7, PR-6 | SFP-S11-04 |
| RP-32 | Suspension and rollback work within a declared time and incidents keep evidence | G7, PR-6 | SFP-S11-05 |
| RP-33 | A new version is compared with the running one and admitted before it replaces it | G7 | SFP-S11-06 |
| RP-34 | Cost is attributed to tenant and scenario | G7, PR-5 | SFP-S11-07 |
| RP-35 | The customer can export the decisions, approvals, actions and evidence of its tenant | G7 | SFP-S11-08 |
| RP-36 | Operation, escalation, recovery and data requests are described and rehearsed | G7, PR-9 | SFP-S11-09, SFP-S13-05, SFP-S14-04 |
| RP-37 | Family assets are reusable, carry provenance and no customer data; the reuse ratio is measured | G8, PR-7 | SFP-S12-01, SFP-S12-02, SFP-S12-03, SFP-S12-05 |
| RP-38 | Production signals open improvement hypotheses | G8 | SFP-S12-04 |
| RP-39 | All doors share one schema set, one service layer and one authorization path | H9 | SFP-S13-01 |
| RP-40 | The path from first contact to realized value is guided, timed and reviewable by the customer | G6, G8 | SFP-S13-02, SFP-S13-03 |
| RP-41 | The extended path is usable, measured against signed targets | H14 | SFP-S13-04 |
| RP-42 | Delivery with the factory is compared with delivery without it and the result is recorded whatever it is | G9, PR-8 | SFP-S14-01 |
| RP-43 | Security, recovery and deletion of the customer data plane and the write path are qualified | PR-9 | SFP-S14-03, SFP-S14-04 |
| RP-44 | The product is certified at one SHA by a party that did not implement it, and closed by the Operator | PR-1..PR-13 | SFP-S14-02, SFP-S14-05, SFP-S14-06 |
| RP-45 | The factory itself can be installed, upgraded, backed up and restored by someone who did not build it | ADDED, section 1.9 | SFP-S13-05 |
| RP-46 | The new screens are designed and tried out before they are built, and say what is shown as a picture | GC-5 | SFP-S13-06 |
| RP-47 | The product runs in the environment of a customer | GC-2, PR-13 | SFP-S13-07 |
| RP-48 | A customer is opened and removed as one operation with proof | GC-2 | SFP-S13-08 |
| RP-49 | Every scenario the project has started is known to the factory and is either generated or left out by a decision | GC-3, PR-11 | SFP-S15-01, SFP-S15-02 |
| RP-50 | The listed scenarios are generated end to end by the factory, without hand-written code and without access to the hand-built version | GC-3, PR-11, H7 | SFP-S15-02, SFP-S15-03, SFP-S15-04, SFP-S15-05 |
| RP-51 | Each scenario can be led and developed further on its own | GC-1, GC-3 | SFP-S15-06 |
| RP-52 | The scenarios of one customer are registered with what each produces and needs | GC-4, PR-12 | SFP-S16-01 |
| RP-53 | A new scenario declares its links and uses the terms the customer already has | GC-4, PR-12 | SFP-S16-02, SFP-S16-03 |
| RP-54 | One scenario uses the result of another safely and traceably, without a second runtime | GC-4, PR-12, H3 | SFP-S16-04, SFP-S16-05 |
| RP-55 | The customer sees its scenarios as one system and what is worth adding next | GC-4, GC-5 | SFP-S16-06 |
| RP-56 | Approved diagnostic scenarios run on a schedule and on events, and new opportunities are kept in one portfolio | OD-SFX-31 (3) | SFP-S8-09 |
| RP-57 | The language models of the factory are configured in the Studio | OD-SFX-31 (2) | SFP-S13-09 |
| RP-58 | The interface can be used in more than one language | OD-SFX-31 (2) | SFP-S13-02 |
| RP-59 | New business scenarios come only from the factory | OD-SFX-31 (5) | SFP-S15-01, SFP-S15-06 |


## Appendix B – Risks

| Risk | Control |
|---|---|
| No customer with consent | synthetic work continues; E-1 has an owner and dates outside this document |
| SCENARIO-GATE and PROD-Q do not operate | their state is confirmed before S11 is scheduled |
| An estimate is reported as realized value | SFP-S10-06, HP-2 |
| Incident with customer data | S7 before the first file, OD-P-02, SFP-S14-03 |
| No advantage over delivery without the factory | SFP-S14-01 records it either way |
| The factory cannot express a listed scenario | SFP-S15-02 shows the missing capability before generation; the factory is repaired, or the Operator takes the scenario off the list |
| The generated scenario copies the hand-built one | HP-8, SFP-S15-03 |
| S16 grows into a platform of its own | XP-2, XP-8; only existing platform mechanisms (SFP-S16-04) |
| Growth of scope | section 1.5; every stage exit is a result a customer can see |
