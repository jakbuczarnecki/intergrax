# Scenario Studio, Release 2: screen design (SFP-S13-06)

Prototype: [`prototype/index.html`](prototype/index.html) (one file, no network, no build, Polish and English, synthetic data).
Round with participants: [`ROUND.md`](ROUND.md). The round has not been run; this design is not accepted yet.

## One layout for the whole application

| Region | Content |
| --- | --- |
| Top bar | product, customer, identity, language, sign out |
| Synthetic note | shown on every screen of the prototype |
| Left navigation | ten areas, thirteen screens |
| Main column | title, the question the screen answers, then one picture or table that answers it, then detail and actions |
| Right rail | the next step and who it waits for; who may act on this screen |

Below 1100 px the three columns stack. The look (tokens, chips, banners, buttons, tables) is the Studio's.

Rules used on every screen:

- A picture is used where position, order, dependency or trend carries the answer. A table is used where the person compares exact values or acts on a row. Every picture has its values as text too (labels, accessible names or a table).
- A control the person may not use stays visible and answers a press with the reason and who can.
- Estimates say they are estimates and show a range. A value that was not measured says "not measured".
- No internal codes are shown to the person.

## States of every screen

| State | Meaning | Form |
| --- | --- | --- |
| Filled | data is present | the screen content |
| Empty | nothing exists yet | what is missing and the one action that creates it |
| Waiting | a person or a run must finish first | what runs or who is awaited |
| Refused | the system will not do it | the reason in plain words and how to get past it |
| Failed | something broke | what did not happen, what stayed unchanged, how to retry |

The role selector and the screen-state selector in the prototype exist only for the round. The product takes the role from sign-in and the state from the server.

## Views

| # | Area | View | Builder task (door: SFP-S13-01) |
| --- | --- | --- | --- |
| 1 | Organization | Company and systems | SFP-S13-02, with SFP-S9-01 |
| 2 | Discovery | Files and their quality | SFP-S7-03, SFP-S7-06 |
| 3 | Discovery | Meaning of fields | SFP-S7-05, approval in SFP-S13-03 |
| 4 | Discovery | Findings and causes | SFP-S8-02, SFP-S8-04, review in SFP-S13-03 |
| 5 | Processes | Processes and bottlenecks | SFP-S13-02 |
| 6 | Opportunities | Ranking of opportunities | SFP-S8-05, SFP-S8-09 |
| 7 | Opportunities | How to solve it | SFP-S8-06 |
| 8 | Design | Solution design | SFP-S13-03 (the design itself exists from Release 1) |
| 9 | Engineering | Scenarios from the factory | SFP-S15-03, SFP-S15-06 |
| 10 | Integrations | Connections and approvals | SFP-S9-01, SFP-S9-03, SFP-S9-05 |
| 11 | Evaluation | Result and value | SFP-S10-01, SFP-S10-02, SFP-S10-05, SFP-S10-06 |
| 12 | Deployment | Operation and monitoring | SFP-S11-02, SFP-S11-04, SFP-S11-05, SFP-S11-07 |
| 13 | Scenario map | Customer map | SFP-S16-01, SFP-S16-02, SFP-S16-06 |

Screens that the named tasks do not build themselves reach the Studio through SFP-S13-02 (guided path) and SFP-S13-03 (customer review).

## Components

Existing, in `applications/scenario_studio_application/web/src/components`: `Button`, `Banner`, `Table`, `DescriptionList` and `Term`, `StatusChip`, `Disclosure`, `Dialog`, `TextArea`, `SelectField`, `FileField`, `ErrorPanel`, `states` (`EmptyState`, `LoadingState`), `Digest`.

Existing, in `src/screens/shared`: `parts` (`ScreenFrame`, `Load`, `ActionFeedback`, `NotAvailable`, `VersionLine`), `record` (`Fields`, `OpenRecord`, `EvidenceLinks`), `statements` (`Source`, `OriginMark`), `approvals`, `Notices`, `StaleInput`, `ScenarioState` (`StepStatusChip`).

New (none of them exists today):

| Name | Layer | What it is | First used by |
| --- | --- | --- | --- |
| `AppLayout`, `SideNav` | base | the three regions and the area navigation | all screens |
| `NextStepPanel` | domain | next step, who it waits for, who may act | all screens |
| `StateView` | base | waiting and refused, next to `states` and `ErrorPanel` | all screens |
| `ActionGate` | base | button that stays visible, with the reason for a refusal beside it | 2, 3, 7, 8, 10, 12, 13 |
| `LanguageSwitch` and language catalogue | base | texts apart from logic (SFP-S13-02) | all screens |
| `Figure` | base | titled picture with legend and text alternative | 2, 5, 6, 8, 10, 11, 12, 13 |
| `ThresholdBars` | base | bars with a limit line | 2 |
| `BarSeries` | base | values per period | 11 |
| `TrendLine` | base | series with an alert limit | 12 |
| `RangeBar` | base | low, likely and high of an estimate | 11 |
| `RangeScatter` | domain | value against cost with ranges and risk shapes | 6 |
| `FlowDiagram` | domain | steps, dependencies, highlighted step | 5, 8 |
| `AccessLadder` | domain | how far each connection reaches | 10 |
| `ScenarioGraph` | domain | scenarios of one customer and their links | 13 |
| `EstimateValue`, `ProofLevelChip` | domain | amount with range and estimate mark; proof level | 6, 7, 11 |
| `ReasonDialog` | base | `Dialog` that names what is decided, with a required `TextArea` where the record needs a reason | 2, 7, 8, 10, 12 |
| `SignedBy` | domain | who decided and when, next to every decision | 2, 3, 4, 7, 8, 10, 12 |

The pictures are inline SVG written by hand; no chart library is needed. Each new base or domain component needs its own test.

## Screens

Data is named as a contract (`CON-P-nn`) or an existing record under `agents/scenario_factory`. "No record yet" means no code for it was found on the base commit of this design.

### 1. Company and systems

- **Question:** What do we know about the company and which of its systems are involved?
- **Form:** description list (business, goal, limits) and a table of systems; each system is compared by owner, content and access level.
- **Data:** `DiscoveryRecord` (`contracts/intent.py`), `SystemInventory` (`resolution/inventory.py`, CON-P-09), CON-P-23 customer domain model (no record yet).
- **Who may act:** delivery engineer records; customer systems owner supplies system facts.
- **Components:** existing `ScreenFrame`, `DescriptionList`, `Table`, `StatusChip`; new `AppLayout`, `SideNav`, `NextStepPanel`, `StateView`.
- **Built by:** SFP-S13-02, SFP-S9-01.

### 2. Files and their quality

- **Question:** Is the data good enough to conclude anything from it?
- **Form:** banner with the verdict, table of files (exact counts, masking, verdict), bar picture of duplicate rows against the limit, which shows at once which file blocks.
- **Data:** `SourceIntakeManifest` (`intake/manifest.py`), `DataQualityProfile` (`intake/quality_contracts.py`, CON-P-04), CON-P-01 data processing record (no record yet).
- **Who may act:** delivery engineer adds files and starts the diagnosis.
- **Components:** existing `Banner`, `Table`, `StatusChip`, `FileField`, `Button`; new `Figure`, `ThresholdBars`, `ActionGate`.
- **Built by:** SFP-S7-03, SFP-S7-06.

### 3. Meaning of fields

- **Question:** Do we read the customer's columns the way the customer means them?
- **Form:** table (column, masked or sample value, meaning, confidence); approval is of the whole version.
- **Data:** `SemanticMapping` and `FieldMapping` (`specification/semantic_mapping.py`, CON-P-03), `FamilyDomainModel` (CON-P-02).
- **Who may act:** engineer proposes; the customer's finance lead approves; the author cannot.
- **Components:** existing `Banner`, `Table`, `StatusChip`, `approvals`; new `ActionGate`.
- **Built by:** SFP-S7-05, SFP-S13-03.

### 4. Findings and causes

- **Question:** Where does the company lose money, and how do we know?
- **Form:** table of findings (amount, fact or hypothesis, basis), sample records on demand, then the cause as for, against and open question. A table because amounts and evidence are compared.
- **Data:** CON-P-05 diagnostic finding and CON-P-06 root-cause record (no records yet; `safety/results.py::Finding` is a different thing).
- **Who may act:** everyone in the customer's tenant reads; the independent reviewer confirms. The prototype has no confirm control; SFP-S13-03 places it.
- **Components:** existing `Table`, `Disclosure`, `DescriptionList`, `EvidenceLinks`, `OriginMark`.
- **Built by:** SFP-S8-02, SFP-S8-04.

### 5. Processes and bottlenecks

- **Question:** Where does work wait longest and what does each step depend on?
- **Form:** flow picture with case counts and waiting days, dependencies on systems, the bottleneck marked by text and shape; a table of the same values on demand.
- **Data:** CON-P-23 for steps and systems. **Gap:** no contract in the list carries per-step case counts and waiting time; it has to be decided before this screen is built.
- **Who may act:** read only.
- **Components:** existing `Disclosure`, `Table`; new `Figure`, `FlowDiagram`.
- **Built by:** SFP-S13-02.

### 6. Ranking of opportunities

- **Question:** What is worth doing first, and what should not be built?
- **Form:** picture of yearly value against one-off cost with ranges and risk shapes, to see the trade-off and the uncertainty; table with the exact values, effort, state and the choice. Weights recorded before the ranking are shown above.
- **Data:** CON-P-07 opportunity assessment, CON-P-24 opportunity portfolio (no records yet).
- **Who may act:** the customer's finance lead chooses; the schedule of repeated diagnosis can be stopped and resumed.
- **Components:** existing `Table`, `Button`; new `Figure`, `RangeScatter`, `EstimateValue`, `ActionGate`.
- **Built by:** SFP-S8-05, SFP-S8-09.

### 7. How to solve it

- **Question:** Which kind of solution should be chosen for this opportunity?
- **Form:** table of alternatives including "do not build" (goal, cost, time, upkeep, risk). A table because five attributes are compared exactly.
- **Data:** CON-P-08 solution strategy comparison (no record yet).
- **Who may act:** a person who did not write the comparison chooses, with a reason.
- **Components:** existing `Table`, `Banner`, `Dialog`, `TextArea`; new `ReasonDialog`, `ActionGate`.
- **Built by:** SFP-S8-06.

### 8. Solution design

- **Question:** What exactly will the solution do and what may it not do?
- **Form:** flow picture of one case with the human decision marked, derived from the way chosen on screen 7 (no choice: no design; a way that builds nothing: nothing to approve; a changed choice cancels the approval); what changed since the previous version; table of permissions (allowed, only after approval, never); the spending limit; approve or reject with a reason.
- **Data:** the Release 1 design and blueprint records; `IntegrationSetupPlan` (`contracts/design.py`).
- **Who may act:** the customer's finance lead approves or rejects the exact version; the author cannot.
- **Components:** existing `Banner`, `Table`, `StatusChip`, `VersionLine`, `Dialog`; new `Figure`, `FlowDiagram`, `ReasonDialog`, `ActionGate`.
- **Built by:** SFP-S13-03.

### 9. Scenarios from the factory

- **Question:** Which scenarios has the factory produced and where did it do worse than a person?
- **Form:** table of the scenarios with state and who moves next; table comparing the factory version with the hand-written one by criteria fixed before generation. Worse results are shown as plainly as better ones. This view is about the factory, not about one customer.
- **Data:** CON-P-20 regeneration comparison (no record yet), `ScenarioLifecycleRecord` and `ScenarioCatalogEntry` (`contracts/records.py`), `ScenarioAdmissionDossier` (`contracts/evidence.py`).
- **Who may act:** engineer orders and reads; the independent reviewer fixes the criteria.
- **Components:** existing `Table`, `StatusChip`, `StepStatusChip`.
- **Built by:** SFP-S15-03, SFP-S15-06.

### 10. Connections and approvals

- **Question:** What is connected, and should this change in the customer's system happen?
- **Form:** table of exact pending changes (change with the field before and after, dry run, how to undo, approve), because a person approves one row; the kinds of writes the systems owner agreed to; ladder picture of how far each connection reaches.
- **Data:** `SystemInventory` (CON-P-09), CON-P-10 integration qualification reference (no record yet), `ActionProposal` (`execution/action_records.py`, CON-P-11).
- **Who may act:** the systems owner enters access outside the factory; the finance lead approves changes, only after a dry run.
- **Components:** existing `Table`, `StatusChip`, `Button`; new `Figure`, `AccessLadder`, `ActionGate`.
- **Built by:** SFP-S9-01, SFP-S9-03, SFP-S9-05.

### 11. Result and value

- **Question:** Does the solution meet its goal and how much may it be worth?
- **Form:** table of four proof levels kept apart (works technically, meets the goal in a test, value estimate, realized value); range picture of the estimate net of upkeep; monthly bars of the back-test labelled as potential; assumptions as text.
- **Data:** `ScenarioValueReport` and `ValueEstimate` (`contracts/evidence.py`, CON-P-12), CON-P-13 shadow run report and CON-P-14 realized value report (no records yet), `SandboxRunRecord` (`execution/recorded.py`).
- **Who may act:** the independent reviewer evaluates; the customer confirms the estimate. The prototype has no confirm control.
- **Components:** existing `Table`, `StatusChip`; new `Figure`, `RangeBar`, `BarSeries`, `ProofLevelChip`.
- **Built by:** SFP-S10-01, SFP-S10-02, SFP-S10-05, SFP-S10-06.

### 12. Operation and monitoring

- **Question:** Does it still work as it should, and do we stop it?
- **Form:** alert banner; state, version, scope and cost as a description list (unknown cost shown as not measured); weekly line with the alert limit; stop with a reason, roll back, resume. A stop shows reason, person and time, blocks waiting writes on screen 10 and changes the state on screen 13.
- **Data:** CON-P-15 admission decision reference (read, never issued here), CON-P-16 deployment record, CON-P-17 production evaluation record (no records yet).
- **Who may act:** delivery engineer, finance lead and systems owner stop; the independent reviewer only reads. Who exactly may stop is for SFP-S11-05 to fix.
- **Components:** existing `Banner`, `DescriptionList`, `StatusChip`, `Dialog`, `TextArea`; new `Figure`, `TrendLine`, `ReasonDialog`, `ActionGate`.
- **Built by:** SFP-S11-02, SFP-S11-04, SFP-S11-05, SFP-S11-07.

### 13. Customer map

- **Question:** How do this customer's scenarios connect and what comes next?
- **Form:** graph of scenarios and the results they hand over, with "in use", "in preparation", "proposed" and "need without a scenario" told apart by text and line style; table of the same register; the next step as a choice.
- **Data:** CON-P-21 scenario register, CON-P-22 link declaration, CON-P-23 customer domain model (no records yet).
- **Who may act:** the customer chooses the next scenario.
- **Components:** existing `Table`, `StatusChip`, `Button`; new `Figure`, `ScenarioGraph`, `ActionGate`.
- **Built by:** SFP-S16-01, SFP-S16-02, SFP-S16-06.

## Not designed here

- Language model configuration (SFP-S13-09) and opening or closing a customer (SFP-S13-08): outside the scope list of SFP-S13-06.
- Sign-in, approval inbox, catalogue and help: they exist in the Studio and keep their place in the top bar. The prototype does not show them.
- The prototype changes no Studio code. Its texts sit in one dictionary; moving them into the product's language catalogue belongs to SFP-S13-02.
