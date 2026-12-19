# AHE-W7 decision package D1-D8 and W8 readiness

**Status: PREPARATION for Operator decisions. Not approved, nothing executed, no verdict, no acceptance.**
Observed at `development` `6bb173460`. Mandate M-004 grants no paid experiment, model-provider call or real W7
measurement; everything below is read from code and from the offline tooling with synthetic data. Protocol, sample
size, thresholds and cost remain reserved to the Operator and the certification authority (roadmap §14.2).

Tooling: [W7_PROTOCOL_PROPOSAL.md](W7_PROTOCOL_PROPOSAL.md), `scripts/qualification/ahe_w7/`, `scripts/qualification/ahe_w8/`.

## 1. Offline run (synthetic)

| Check | Result |
|---|---|
| `ahe_w7 estimate`, `dry-run`, `power` | Run; dry-run dossier `NOT_ISSUED`, evidence `synthetic`, 2 520 executions, 16 criteria `met` on synthetic data (proves the pipeline, measures nothing) |
| `ahe_w8 scenario` | Runs; advice carries `authorizes_execution: false`, `authorizes_promotion: false` |
| `tests/unit/qualification/test_ahe_w7_tooling.py`, `test_ahe_w8_tooling.py` | 27 passed (24 existing, 3 added) |

Defects found and fixed in this change (tooling only): the dossier printed an empty "Negative findings" section and
unlabeled, exponent-formatted caps (`5.04e+07`); it now prints `none recorded` and
`executions / tokens / spend: ...`. Added `power` command, `detection_power`, `required_tasks`. No product code changed.

## 2. Stale statements in the proposal (corrected there)

| Statement | State on `development` | Evidence |
|---|---|---|
| ADAS is "diagnosis-driven" | Proposal strategies are deterministic and rule-based, no model proposer | strategies.py:66, 114 |
| 4 candidates per search | W2 admits at most 3 candidates, 4 root executions, 2 parallel trials; rule-based strategy emits at most 2 singles | contracts.py:606-609; strategies.py:117 |
| "One candidate per search is what ADAS runs today" | Only the W1 controller; the W2 controller is integrated (PRs #1129, #1133), not qualified | AHE_EXECUTION_REGISTER.md:27 |
| Durable accounting is a missing prerequisite | A durable SQLite aggregate exists (PR #1116); price source and Execution authority still missing | sqlite_aggregate_accounting.py:76 |
| Enforcement during the run belongs wholly to others | ADAS admission refuses past known aggregate limits | experiment_budget.py:114-161 |
| Adaptive arm uses W3-W5 | Optional in the W1 controller only; the W2 controller does not use them | search_controller.py:272-277; register G-W345 |
| Design space implied by six task classes | Admitted surfaces: `merge_strategy` x `max_parallel_nodes` = 6 configurations | contracts.py:544-550 |
| (Register) "no ADAS hooks" | `AgentDesignHook` and dispatcher exist (PR #1180); register not updated | hooks.py:73 |

Not changed, still true: R-11 open, no blind random control, experience authority default-denies, no producer of
human intervention counts.

## 3. Dependency readiness

| Dependency | State | Owner | Evidence |
|---|---|---|---|
| R-11 root execution composition (G-SC) | **Not ready.** Only the protocol and a test-owned port; the harness port is a different (host task) interface | Execution | experiment_bridge.py:63-76; test_w1_gap_closure.py:52; harness_task_execution_port.py:56; register R-11 |
| Accounting | **Partly ready.** Durable aggregate and budget guard exist; monetary price source and Execution authority missing | Execution, cost governance | sqlite_aggregate_accounting.py:76; experiment_budget.py:114,161 |
| Budget-matched control | **Not ready.** No control strategy in ADAS; admitted space has 5 alternatives, so a budget-matched random control can exhaust it | ADAS | strategies.py (no random strategy); contracts.py:550 |
| Experience (W4) | **Partly ready.** Retrieval, counterexample filter and durable store exist; publication authority denies by default; failed publication only logged; W2 controller does not publish | Memory (authority), ADAS | experience_strategy.py:83,150; experience_contracts.py:128 |
| W3 selection / W5 stopping | **Partly ready.** Optional in the W1 controller; not in W2 | ADAS | search_controller.py:272-277 |
| Telemetry | **Partly ready.** Tokens and latency are optional and stay `unknown` when unmeasured; tool refuses missing, repeated or non-finite readings; tokens not re-derivable; human interventions have no producer | Execution, Evaluation | experiment_bridge.py:29-31; candidate_evaluator.py:199; register G-EV |
| Offline W7 tooling, dossier | **Ready** (synthetic only) | AHE | section 1 |
| Accepted W1/W2 capabilities under test | **Not ready** (PENDING_QUALIFICATION, acceptance NOT_RECORDED) | Operator, certification authority | register section 1 |

## 4. Power and cost

Power (paired, 95% two-sided, normal approximation, `ahe_w7 power`; discordance = share of tasks where two arms differ):

| True gain | Power at 60 tasks (d=0.2 / 0.3) | Tasks for 80% power (d=0.2 / 0.3) |
|---|---|---|
| 5 points | 14% / 11% | 628 / 942 |
| 10 points | 41% / 29% | 157 / 236 |
| 15 points | 74% / 56% | 70 / 105 |
| 20 points | 93% / 81% | 40 / 59 |

Cost basis (assumptions, not measurements): 20 000 tokens per root execution, +15% overhead, three blended prices
per million tokens. Three seeds, six classes, four arms.

| Option | Holdout | Candidates | Executions | Tokens | $1 | $5 | $15 |
|---|---|---|---|---|---|---|---|
| A | 60 | 4 (not admitted today) | 2 520 | 58 M | $58 | $290 | $869 |
| A3 | 60 | 3 | 2 160 | 50 M | $50 | $248 | $745 |
| C | 60 | 1 | 1 440 | 33 M | $33 | $166 | $497 |
| B3 | 180 | 3 | 3 600 | 83 M | $83 | $414 | $1 242 |
| E3 | 162 | 3 | 3 384 | 78 M | $78 | $389 | $1 167 |
| F3 | 300 | 3 | 5 040 | 116 M | $116 | $580 | $1 739 |

Search executions in the model count one execution per task; if R-11 dispatches a whole scenario set in one root
execution, the execution cap shrinks but tokens do not.

## 5. Decisions

Readiness: **R** ready to decide now, **C** conditional on a named dependency, **B** blocked.

| # | Options | Recommendation | Consequences | Cost | Readiness |
|---|---|---|---|---|---|
| D1 Arms, control, success rule | (a) four arms as proposed; (b) drop the control; (c) control = baseline rerun | (a), with the control defined as a uniform draw from admitted configurations at equal budget | (b) cannot separate adaptivity from spending; (c) tests variance only. A random control over 5 alternatives may be equivalent to exhaustive search, which weakens W7-03 | Control arm about 1/3 of search cost | C: needs a control strategy (ADAS) |
| D2 Sample size | A3, B3/E3, C, F3 | A3 as a smoke pilot (large effects only); E3 if a 10-point claim is wanted; C only if W7 starts before W2 qualification | Option A is not runnable (4 candidates not admitted). A3 resolves >= 16 points only; E3 about 10; no option here resolves 5 points (F3 about 7.5) | $50-$745 (A3), $78-$1 167 (E3), by price | R |
| D3 Thresholds | (a) as proposed; (b) relax gains to 15 points to match A3; (c) drop the experience criterion | (b) for A3, (a) for E3; drop or report the experience criterion as exploratory, and the per-class criterion as descriptive | At 60 tasks the 10- and 5-point criteria are unresolvable, so unchanged thresholds would mostly return `not_met` for lack of power | none | R |
| D4 Task classes, author, holdout custodian | six classes as proposed; fewer classes (3) with more tasks each | Fewer classes if the sample stays small (more tasks per class); custodian independent of the implementer in either case | Implementer-held holdout voids W7-05. Admitted surfaces may not move success on some classes; choose classes where merge strategy or width can matter | Authoring effort | R (people), C (class fit) |
| D5 Model, provider, cap | one integrated mid-price model; cap per option | Cap as the chosen option at $5 per million tokens plus 25% margin (A3: about $310; E3: about $490) | No paid call is authorized without it; a dearer model needs new caps | see section 4 | R |
| D6 Assign R-11 to Execution | assign now; or accept a test-owned port for a LAB-only pilot | Assign now; a test-owned port would make the pilot a tooling test, not a harness qualification | Without it W7 stays unexecutable | Execution effort, not estimated here | R (decision), B (delivery) |
| D7 Memory consent for LAB experience | consent LAB only; refuse | Consent, LAB only, revocable | Refusal drops the experience arm; W7-04 stays open. Consent alone is not enough: the W2 controller does not publish or recall experience yet | none | R (decision), B (wiring) |
| D8 Independent evaluator for AHE-G6 | name before freezing | Name now | Evidence cannot be accepted without one; the approval check records presence, not authorship | Evaluator time | R |

Order of dependence: D6 and D1 (control) block any run; D2, D3 and D5 together fix the frozen protocol; freeze
procedure is in the proposal, section 5. A single approval of D1-D5 does not authorize execution while R-11 is open.

## 6. W8 state and gap list

AHE-side artifacts (PR #1124): consumer contracts (`consumer_contracts.py:33-111`), scenario design advice
(`scenario_design.py`), II-W7 evidence map (`intelligence_evidence.py:147`), reference scenario and audit package
(`scripts/qualification/ahe_w8/`). All carry `closes_intelligence_packages: false` and grant nothing.

| Item | Finding | Owner |
|---|---|---|
| Intelligence II-W7-01..06 wiring | Register rows 105-110 still read "Pending W1 / Open"; no module under `intergrax/`, `agents/` or `applications/` outside the ADAS package imports the consumer contracts, evidence map or scenario design (anchored by a test) | Intergrax Intelligence |
| Scenario Factory | Only skills and agent prompts exist in the repository; no code consumes the scenario design advice | Scenario Factory |
| `W7EvidenceReference.measured` | Needs `evidence_class=measured` and an approved protocol; none exists, so II-W7-06 reports the gap `w7_measured_evidence_under_approved_protocol` | Operator (D1-D5), Execution (R-11) |
| Outcome signals, strategy patterns, retention, recommendations, governed durable adaptation (II-W7-01..05) | Map reports `missing` or `partial` for packages whose AHE evidence has no producer: W4 publication, promotion adapters, production Governance/Evaluation/Execution wiring | Memory, Governance, Evaluation, Execution |
| AHE-W8-05 independent audit | Audit package tooling exists; no independent auditor named | Operator (D8) |
| Register currency | Observed at `f0395e69`; hooks (PR #1180) and later work not reflected | AHE |

Added within M-004 scope: a test anchoring the "no consumer wired" finding, so a consumer owner who wires a contract
sees this list change. No consumer owner's work was taken over.
