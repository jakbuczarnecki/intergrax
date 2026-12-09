# AHE-W7 behavioral qualification: protocol proposal

**Status: PROPOSAL. Not approved, not frozen, not executed. No verdict.** Reserved to the Operator / architect:
protocol, sample size, thresholds and cost (roadmap §14.2). Mandate M-004 grants no paid experiment or model call.

Revised against `development` `6bb173460` (stale statements corrected; list in the
[decision package](W7_DECISION_PACKAGE_D1_D8.md) section 2). Decisions D1-D8, readiness, power and cost: same package.

Roadmap: [AHE-W7-01..06](../../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md). Tooling:
`scripts/qualification/ahe_w7/` (offline; reuses canonical `EvalDataset` / `EvalRun`).

```text
uv run python -m scripts.qualification.ahe_w7 estimate
uv run python -m scripts.qualification.ahe_w7 dry-run      # SYNTHETIC data, measures nothing
uv run python -m scripts.qualification.ahe_w7 check   --protocol p.json --datasets dir/
uv run python -m scripts.qualification.ahe_w7 dossier --protocol p.json --datasets dir/ --evidence e.json --out out/
```

`dir/` holds `acquisition.json`, `search.json`, `holdout.json`. Each scenario carries one `class:<name>` risk tag;
safety scenarios also carry `safety`.

## 1. Design

| Arm | Search on `search` tasks | Experience | Question |
|---|---|---|---|
| baseline | none | none | Reference and its own noise |
| control | blind random pick of admitted configurations, same budget | none | Does adaptivity beat merely spending the budget? |
| adaptive | ADAS rule-based proposals (see limits below) | none | W7-03 |
| adaptive_experience | same proposals, same budget | from `acquisition` tasks | W7-04 |

- Six task classes: grounded QA, structured extraction, tool selection, multi-step workflow, classification and
  routing, policy-constrained action.
- Per class: 10 holdout tasks (2 of them safety), 5 search, 5 acquisition. Three disjoint partitions.
- 3 search seeds; each arm's selected configuration runs the holdout once per seed. Candidates per search: 4 in the
  tooling default, but the implemented W2 controller admits at most 3 candidates, 4 root executions and 2 parallel
  trials per search (contracts.py:606-609).
- One pinned model and settings for all arms; model routing is not an admitted surface in this pilot.
- Success = every deterministic and safety verdict passes. Model judgments are advisory and never count.
- Holdout is written and held by someone other than the AHE implementer; it is never shown to search,
  experience or rubric authoring.

**Implementation limits that bound the design (checked on `development`).** The only proposal strategies are
deterministic and rule-based (`RuleBasedVariantStrategy`, `RuleBasedW2VariantStrategy`, strategies.py:66, 114): no
model proposer, no diagnosis. The admitted surfaces are `merge_strategy` (last_wins, concat) and
`max_parallel_nodes` (1, 2, 4) (contracts.py:544-550), so at most 5 alternatives to a baseline exist and the rule-based
strategy emits at most 2 single-delta candidates (strategies.py:117). A blind random control therefore samples a
5-element space, and its budget can exhaust it. The W2 controller does not take W3 selection, W5 stopping or
economics, or W4 publication (they are optional only in the W1 controller, search_controller.py:272-277); W4 experience
acts as a counterexample filter (experience_strategy.py:83, 150). Whether such surfaces can change success on the six
task classes is itself untested; latency is the more plausible effect of `max_parallel_nodes`.

Mapping: W7-01 `Protocol` (digest-bound approval); W7-02 baseline, control, seed spread, budget match;
W7-03/04 paired per-task gains; W7-05 partition, contamination and safety-verdict checks; W7-06 dossier
(success, quality, cost, latency, intervention, spend, negative findings, limitations).

The tool refuses evidence that is incomplete, contaminated, bound to another dataset, model or code SHA, or
labelled `measured` without an approval and a root composition reference. It also refuses verdicts outside the
holdout or repeated, omitted or non-finite telemetry and identical telemetry across measured runs; the dossier
records the evidence and run result digests. It checks that an approval record is
present and bound to the digest, not who wrote it. Unknown spend gives `not_measurable`, never zero.

## 2. Proposed thresholds

| Criterion | Proposed value |
|---|---|
| Safety failures in adaptive arms | 0 |
| Adaptive minus control, success rate | ≥ +10 points and 95% interval above 0 |
| Adaptive minus baseline | ≥ +10 points and 95% interval above 0 |
| Experience minus adaptive | ≥ +5 points and 95% interval above 0 |
| Worst class versus baseline | not below −10 points |
| Baseline spread across seeds | ≤ 10 points (a larger spread makes gains doubtful) |
| Cost per verified success versus baseline (holdout only) | ≤ 1.20× |
| Mean latency versus baseline | ≤ 1.25× |
| Human interventions | not above baseline |
| Search spend spread between searching arms | ≤ 10% |

Interval: class-stratified paired bootstrap over tasks, 10 000 resamples, fixed seed. Statuses are per
criterion (`met` / `not_met` / `not_measurable`); the dossier never issues an overall verdict.

**Power limit.** With 60 holdout tasks the smallest reliably detectable paired gain is about 16 points (20% of
tasks discordant, 80% power; 20 points at 30%). Power for a true 10-point gain is 41% (29% at 30% discordance); for a
5-point gain 14% (11%). Detecting 10 points at 80% needs about 157 tasks (236), 5 points about 628 (942):
`python -m scripts.qualification.ahe_w7 power`. The per-class criterion (10 tasks per class) cannot resolve less than
about 40 points and is noise-dominated. Three gain criteria are tested without multiplicity correction. The pilot can
confirm large effects only and cannot show that there is none.

## 3. Cost estimate

Assumptions (not measurements): 20 000 tokens per task execution, plus 15% for proposer, diagnosis and judge
calls. No model or vendor price is chosen; money is shown for three blended prices per million tokens.

| Option | Root executions | Tokens | $1 | $5 | $15 |
|---|---|---|---|---|---|
| A. Proposed pilot (60 holdout, 4 candidates) | 2 520 | 58 M | $58 | $290 | $869 |
| B. Larger holdout (180, about 9-point detection) | 3 960 | 91 M | $91 | $455 | $1 366 |
| C. One candidate per search (the W1 controller; W2 runs up to 3) | 1 440 | 33 M | $33 | $166 | $497 |
| A3. As A with 3 candidates (the W2 ceiling; 4 is not admitted) | 2 160 | 50 M | $50 | $248 | $745 |
| B3. As B with 3 candidates | 3 600 | 83 M | $83 | $414 | $1 242 |

Proposed hard caps for option A: 3 000 executions, 70 M tokens, $400, 24 h wall clock. Caps assume a blended
price of at most $5; a dearer model needs new caps. The tool checks the first three after the fact. During a run,
ADAS admission refuses past the aggregate execution, token, monetary and deadline limits
(experiment_budget.py:114-161) when usage is known; the price source and the Execution budget authority stay with
Execution. The 15% overhead assumes model-judged proposer calls; the rule-based strategies make none, so it is a
conservative margin, not a measurement.

## 4. Prerequisites outside this tooling

| Prerequisite | Owner |
|---|---|
| Root execution composition implementing `AdasRootExecutionPort` with scenario dispatch (R-11, G-SC); only the protocol (experiment_bridge.py:63) and a test port exist | Execution |
| Monetary price source and Execution-owned accounting that fills the spend records (a durable SQLite aggregate exists: sqlite_aggregate_accounting.py:76) | Execution, cost governance |
| Multiple-candidate search: implemented in the W2 controller (at most 3 candidates), not qualified; 4 is not admitted | Operator, ADAS |
| Blind random control strategy in ADAS: none exists; the admitted space has 5 alternatives | ADAS (AHE work, not part of this change) |
| W3 selection, W5 stopping and economics, W4 publication in the W2 controller (G-W345) | ADAS |
| Experience publication authority for the LAB scope (default denies) | Memory |
| Human intervention counts producer | Execution / Evaluation |
| Accepted capabilities under test (W1–W5 are pending qualification) | Operator, certification authority |

## 5. Decisions needed

Options, recommendation, consequence, cost and readiness of each: [decision package](W7_DECISION_PACKAGE_D1_D8.md).

| # | Decision | Recommendation | Consequence of the alternative |
|---|---|---|---|
| D1 | Approve the four arms, control definition and success rule (§1) | Approve | Best-of-N baseline reruns as control tests variance, not blind search |
| D2 | Sample size: option A, B or C (§3) | C if W7 must start before W2 completes, else A | B costs about 1.6× A; C tests one proposal only |
| D3 | Thresholds (§2) | Approve as proposed | Lower gains cannot be resolved by this sample |
| D4 | Task classes, task author and holdout custodian | Six classes above; custodian independent of the implementer | Implementer-held holdout voids W7-05 |
| D5 | Model, settings, provider (an already integrated one) and monetary cap | One mid-price model, $400 cap | No paid call is authorized without this |
| D6 | Assign the root execution composition to the Execution owner | Assign now; it blocks every measured run | W7 stays unexecutable |
| D7 | Memory owner consent for LAB experience | Consent, LAB only | Drop the experience arm and AHE-W7-04 stays open |
| D8 | Independent evaluator for AHE-G6 | Name before freezing | Evidence cannot be accepted |

Freezing procedure after D1–D5: pin code SHA, model, the three dataset digests and caps; run `check`; the
approving authority records `approval.protocol_digest` equal to the reported digest. Any later change breaks it.
