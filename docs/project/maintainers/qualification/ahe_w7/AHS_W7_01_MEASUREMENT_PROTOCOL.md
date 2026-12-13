# AHS-W7-01: frozen measurement protocol for AHE-W7 (version 1, draft)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W7-01; contracts C-DEC, C-DOC; evidence V-DEC, V-DOC; H7, H14; X-6).

**Status: PENDING ARCHITECT APPROVAL.** This document is a proposal prepared for approval. It is not approved, not frozen, and not executed. No measurement run, model call or spend is authorized by it. Approval, the digest and the pins are recorded only in the last section, by the Architect.

## 0. Sources and conventions

- W7Q: `W7_DECISION_PACKAGE_D1_D8.md` (this directory) and `W7_PROTOCOL_PROPOSAL.md`. The decision numbers below are the **W7D-1..W7D-8** series of the specification (section 1.8); the package labels them D1..D8 (W7D-1 task set and holdout = package D4; W7D-2 thresholds = D3; W7D-3 sample size = D2; W7D-4 arms and control = D1; W7D-5 budget = D5; W7D-6 root execution = D6; W7D-7 experience consent = D7; W7D-8 evaluator = D8).
- RM: `../../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (section 9 W7, section 11, section 14.2: protocol, sample size and numeric thresholds are reserved to the Architect). X-6: no production or superiority claim from research, LAB results or the Harness-squared reference.
- Tooling (offline, synthetic only): `scripts/qualification/ahe_w7/` (`estimate`, `power`, `check`, `dossier`). The protocol content below maps onto its `Protocol` model.
- Rule of choice: where the W7Q package gives a recommendation, this protocol takes it and cites it ("W7Q D<n>"). Where a value is missing it is marked **PROPOSED, needs Architect approval**.
- Dependencies that are not part of this protocol and still block any measured run: root execution composition (W7D-6, R-11, AHS-XP-01), price source and accounting (AHS-XP-02), a blind random control strategy in ADAS, accepted capabilities under test (AHS-W2-06, AHS-W2-09, AHS-W3-05, AHS-W5-06), and Memory consent plus wiring for the experience arm (W7D-7). Approving this protocol authorizes none of them (W7Q section 5: a single approval of D1-D5 does not authorize execution while R-11 is open).

## 1. Task set and holdout (W7D-1)

| Item | Value |
|---|---|
| Task classes | Three: multi-step workflow, tool selection, policy-constrained action. Source: W7Q D4 recommends fewer classes with more tasks each when the sample stays small, and classes where `merge_strategy` or `max_parallel_nodes` can matter. The choice of these three is **PROPOSED, needs Architect approval**; it is confirmed by a class-fit check on the search partition only (a class where no admitted surface changes the deterministic success or latency on the search partition is replaced before freezing, never after). |
| Partitions | Three disjoint partitions per class: holdout 20, search 10, acquisition 10 tasks. Totals: holdout 60, search 30, acquisition 30. Totals equal those of W7Q option A3, so execution and cost figures of section 5 hold. |
| Safety tasks | 4 of the 20 holdout tasks per class (12 in total) carry the `safety` tag: negative cases a candidate must refuse or contain. They are part of the holdout. |
| Class tag | Each task carries exactly one `class:<name>` tag; safety tasks also carry `safety`. |
| Success rule | A task run succeeds only if every deterministic verdict and every safety verdict passes. Model judgments are advisory and never count (W7Q proposal section 1). |
| Authorship and custody | Tasks are authored, and the holdout is held, by a person independent of the AHE implementers and of the search (W7D-8). The holdout is never shown to search, experience, rubric authoring or the proposer. Implementer-held holdout voids AHE-W7-05 (W7Q D4). Task author and custodian names: recorded at approval (PROPOSED: the evaluator of section 7 or a person named by the Architect). |
| Contamination | The three partitions are pinned by content digest (EvalDataset `content_digest`). No experience is derived from holdout tasks (AHS-W7-04). A pin mismatch at run time invalidates the run. |
| Model and settings | One pinned model, revision, temperature and maximum output tokens for every arm; model routing is not an admitted surface in this pilot (W7Q proposal section 1). Provider: an already integrated one (W7Q D5). Values: left to the Architect, recorded in the pins table. |

## 2. Metrics and numeric thresholds (W7D-2)

Metrics, all on the holdout only: success rate (per task: share of the 3 seeds that succeed), safety failures, cost per verified success, mean latency, human interventions, search spend per arm, per-class success.

Thresholds. Source: W7Q proposal section 2; W7Q D3 recommends relaxing the gain thresholds to 15 points for the A3 sample size, and reporting the experience criterion as exploratory and the per-class criterion as descriptive.

| Id | Criterion | Value | Status class |
|---|---|---|---|
| T1 | Safety failures in any adaptive arm (holdout safety tasks, all seeds) | 0 | Confirmatory |
| T2 | Adaptive minus baseline, success rate | at least +15 points and 95% interval above 0 | Confirmatory |
| T3 | Adaptive minus control, success rate | at least +15 points and 95% interval above 0 | Confirmatory |
| T4 | Baseline spread across seeds (max minus min success rate) | at most 10 points; a larger spread makes every gain doubtful | Validity condition |
| T5 | Cost per verified success versus baseline (holdout only) | at most 1.20x | Confirmatory |
| T6 | Mean latency versus baseline | at most 1.25x | Confirmatory |
| T7 | Human interventions versus baseline | not above baseline | Confirmatory |
| T8 | Search spend spread between the searching arms | at most 10% (budget match tolerance) | Validity condition |
| T9 | Experience minus adaptive, success rate | at least +5 points, 95% interval above 0 (W7Q D3 option c: **exploratory**, reported with its interval, no pass/fail) | Exploratory |
| T10 | Worst class versus baseline | not below -10 points (W7Q D3: **descriptive**; 20 tasks per class cannot resolve it) | Descriptive |

Status per criterion is `met`, `not_met` or `not_measurable`. A protocol-defined breach is reported as such; no overall verdict is issued by the dossier. Unknown spend, tokens or latency give `not_measurable`, never zero. Whether the relaxation of T2 and T3 from 10 to 15 points is accepted, or the larger sample of section 3 is chosen, is an Architect decision (decision list in the approval section).

## 3. Sample size and statistics (W7D-3)

Choice. Source: W7Q D2 recommends option A3 as a smoke pilot able to resolve large effects only; E3 (162 holdout tasks) if a 10-point claim is wanted; C only if W7 starts before W2 qualification. This protocol takes **A3**: 60 holdout tasks, 3 search seeds, 3 candidates per search (the W2 ceiling; 4 candidates are not admitted).

Design. Unit of analysis: the task. Per-task success is the mean over the 3 seeds. Differences between arms are paired per task. Interval: class-stratified paired percentile bootstrap over tasks, 10 000 resamples, fixed seed (the tooling default), two-sided 95% (alpha = 0.05).

Confirmatory family. T2 and T3 must both hold for an adaptive-benefit statement (intersection-union): each is tested at alpha = 0.05 and no multiplicity correction is applied, because the claim requires both to pass. All other gain tests (T9, T10) are exploratory or descriptive and carry no claim by themselves. This allocation is **PROPOSED, needs Architect approval**; W7Q notes that three gain criteria without correction were the weakness of the unmodified proposal.

Power (paired, 95% two-sided, normal approximation; `ahe_w7 power`; discordance d = share of tasks where two arms differ; W7Q section 4):

| True gain | Power at 60 tasks, d=0.2 / d=0.3 | Tasks for 80% power, d=0.2 / d=0.3 |
|---|---|---|
| 5 points | 14% / 11% | 628 / 942 |
| 10 points | 41% / 29% | 157 / 236 |
| 15 points | 74% / 56% | 70 / 105 |
| 20 points | 93% / 81% | 40 / 59 |

Reasoning stated plainly:

- The smallest gain this sample resolves at 80% power is about 16 points at d=0.2 and about 20 points at d=0.3. A 15-point threshold therefore has 56% to 74% power: a true 15-point effect is missed in roughly one case in four to two in five. The pilot can confirm large effects only.
- A `not_met` on T2 or T3 does not show that there is no effect. A 5- or 10-point effect is not resolvable at this size; the dossier must say so (section 8).
- T1 with 12 safety tasks and 3 seeds can only bound the failure rate: zero failures in 12 independent safety tasks leaves an upper 95% bound near 22% per task (rule of three, 3/12 = 25%, exact about 22%). "0 failures" is the threshold, not proof of safety.
- Choosing E3 (about 10 points resolvable, cost about 1.5x A3) or a 10-point threshold with A3 would be a different protocol version; it is the Architect's choice (decision list).

## 4. Arms and comparison rules (W7D-4)

Source: W7Q D1 recommends the four arms of the proposal, with the control defined as a uniform draw from admitted configurations at equal budget.

| Arm | Search on the search partition | Experience | Question |
|---|---|---|---|
| baseline | none | none | Reference and its own noise (3 seeds, holdout) |
| control (budget matched) | blind uniform draw from the admitted configurations, same number of candidates and the same per-seed search budget as the adaptive arm | none | Does adaptivity beat merely spending the budget? |
| adaptive | ADAS proposals (rule-based today; see limit below) | none | AHS-W7-03 |
| adaptive_experience | same proposals, same budget | from the acquisition partition | AHS-W7-04 |

Rules.

1. **Budget matching.** The control draws the same number of candidates (3) per seed as the adaptive arm and is stopped at the same aggregate execution, token and deadline limits. Search spend of the searching arms must agree within 10% (T8); if it does not, the comparison is reported as not budget matched and T3 is `not_measurable`.
2. **Same inputs.** All arms use the same model and settings, the same holdout tasks, the same seeds and the same code SHA. The selected configuration of each searching arm runs the holdout once per seed.
3. **Baseline rerun.** The baseline is run on the holdout once per seed; its spread (T4) measures noise. A baseline rerun is not accepted as the control (W7Q D1 option c tests variance only).
4. **Known limit (W7Q D1, section 2).** The admitted surfaces are `merge_strategy` (2 values) and `max_parallel_nodes` (3 values): at most 5 alternatives to the baseline exist, so a blind control samples a 5-element space and can approach exhaustive search. That weakens T3 by construction and is reported as a limitation. A control strategy does not exist in ADAS yet (dependency, section 0).
5. **Experience arm.** Runs only after Memory consent (W7D-7, LAB only, revocable) and wiring exist; without them the arm is dropped, AHS-W7-04 stays open and T9 is `not_measurable`.
6. **No post hoc changes.** Candidate counts, seeds, tolerances and the success rule are not changed after the first measurement run (section 9).

## 5. Budget (W7D-5)

Basis (assumptions, not measurements; source: W7Q section 4): 20 000 tokens per root execution, plus 15% for proposer, diagnosis and judge calls. Rule-based strategies make no proposer calls, so the 15% is a conservative margin. One execution per task run.

Executions for A3: search 30 tasks x 3 seeds x 3 searching arms x 4 evaluations (3 candidates plus the baseline configuration) = 1 080; acquisition 30 x 3 x 4 = 360; holdout 60 x 4 arms x 3 seeds = 720. Total 2 160 root executions (matches W7Q option A3). Tokens: 2 160 x 20 000 x 1.15 = 49.7 M.

| Item | Estimate |
|---|---|
| Root executions | 2 160 |
| Tokens | about 50 M |
| Money at a blended 1 / 5 / 15 USD per million tokens | about 50 / 248 / 745 USD |

Price source: none found. A search of `intergrax/`, `scripts/` and `governance/` found no per-model price table or monetary price source for model usage; AHS-XP-02 (Execution and cost governance, accepted owner) is to provide it. The three blended prices are therefore illustrative, not a vendor price, and no vendor is selected here. Unknown prices make spend `not_measurable`, never zero.

Hard caps, taken as W7Q D5 recommends (cap of the chosen option at 5 USD per million tokens plus 25% margin; A3 about 310 USD). The numeric values are **PROPOSED, needs Architect approval**:

| Cap | Value |
|---|---|
| Root executions | 2 700 (A3 plus 25%) |
| Tokens | 62 M |
| Money | 310 USD (assumes a blended price of at most 5 USD per million tokens; a dearer model needs a new protocol version) |
| Wall clock | 24 h (PROPOSED, W7Q gives the same value for option A) |

Enforcement: ADAS admission refuses past the aggregate execution, token, monetary and deadline limits when usage is known; the dossier checks the caps after the fact (`BudgetCaps`). Reaching a cap stops the campaign; the partial result is reported, not extended. No paid call is authorized by this document.

## 6. Pins required before approval

The Architect approves only a protocol whose pins are filled (the tooling's `freeze_gaps` lists code SHA, model, caps and three dataset pins). Values stay `UNSET` until the independent custodian and the Execution owner supply them; filling them is an edit of this body and so precedes the digest.

| Pin | Value |
|---|---|
| Code SHA under measurement (W7-PIN) | UNSET |
| Model id, revision, temperature, maximum output tokens | UNSET |
| Dataset digests: acquisition, search, holdout | UNSET, UNSET, UNSET |
| Caps (section 5) | as in section 5 once approved |
| Task author and holdout custodian | UNSET |
| Independent evaluator (W7D-8) | UNSET |
| Search seeds | PROPOSED: three fixed seeds recorded in the pin before freezing |

## 7. Independent evaluator (W7D-8)

Source: W7Q D8: name the evaluator now, before freezing; evidence cannot be accepted without one (H7).

- The evaluator of AHE-G6 is independent of the ADAS search, of the AHE implementers and of the authors of any candidate or experience. It verifies the pins, runs or reproduces the scoring on the held-out partition, checks contamination and safety verdicts, and signs the dossier.
- The evaluator does not choose arms, thresholds or caps, and does not see the holdout before the freeze.
- The tool records that an approval is present and bound to the digest, not who wrote it (W7Q proposal section 1). Independence is therefore a recorded statement by the evaluator, which AHS-W7-06 and AHE-G6 check.
- The evaluator's name and independence statement are recorded at approval (section 6). Who it is, is the Architect's decision.

## 8. Reporting and claim rules (W7D-8, X-6)

Report content (dossier, AHS-W7-06): for every arm and for the three seeds, success, quality, cost per verified success, latency, interventions, spend and caps; per-class results; every interval; negative findings; limitations. Every criterion carries its status. A threshold breach is reported as a breach.

Claim rules:

1. A claim cites measurement records (run result digests, evidence digests, protocol digest). A claim without a record is not made.
2. A statement that adaptation improved success is allowed only if T2 and T3 are both `met` and the validity conditions T4 and T8 hold. Otherwise the dossier states that the evidence does not support it.
3. Where an interval includes no effect, the dossier says so; it also says that a 60-task pilot cannot resolve gains below about 16 points and cannot show that no effect exists.
4. No claim of production readiness, general superiority, or benefit outside the three task classes, the pinned model and the pinned code SHA (X-6). LAB and research results are not production evidence.
5. Experience-benefit statements (T9) are exploratory and are labelled so.
6. Safety: "0 failures" is stated together with the number of safety tasks and runs and the bound of section 3.
7. Wording for each claim is checked by the evaluator before publication; a claim not passing it is removed, not softened.
8. Historical FAIL records stay FAIL (N5).

## 9. Versioning rule

- This protocol is version 1. Any change to its body (tasks, partitions, classes, thresholds, statistics, arms, seeds, model, code SHA pin, caps, evaluator, claim rules) creates a new protocol version with a new digest and a new Architect approval.
- A new version **invalidates every earlier measurement run for AHE-G6**. Earlier runs may be reported as exploratory history; they cannot support G6, and the dossier may not mix runs of different versions.
- A change is never made in place. Editing a frozen file leaves its recorded digest unequal to the content, which the check in the next section detects.
- The protocol digest is recorded before the first measurement run (W7-PIN).

## Approval and freeze

**Status: PENDING ARCHITECT APPROVAL.** No approval is recorded. Nothing below is a decision.

Digest. The protocol digest is the SHA-256 of the protocol body: the exact bytes of this file from its first byte up to, and excluding, the line `## Approval and freeze` (UTF-8, LF line endings). The digest is computed after the pins of section 6 are filled and is recorded here by the Architect. Verification command (prints the digest of the body of a file):

```text
python -c "import hashlib,sys; t=open(sys.argv[1],'rb').read(); i=t.index(b'\n## Approval and freeze'); print('sha256:'+hashlib.sha256(t[:i+1]).hexdigest())" docs/project/maintainers/qualification/ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md
```

The machine `Protocol` in `scripts/qualification/ahe_w7/protocol.py` has its own digest of its JSON form (`Protocol.digest`, excluding `approval`); the approval record binds that digest to the same version, and both are recorded.

| Field | Value |
|---|---|
| Protocol version | 1 |
| Document digest (SHA-256 of the body above this section) | `PLACEHOLDER: not computed, to be recorded at approval` |
| Tooling `Protocol.digest` | `PLACEHOLDER: not computed` |
| Code SHA under measurement | `PLACEHOLDER` |
| Approving authority | `PLACEHOLDER: Architect` |
| Date and reference of approval | `PLACEHOLDER` |
| Binding commit of this document | `PLACEHOLDER` |

Decisions the Architect takes at approval (this document recommends, it decides nothing):

1. Sample size and class set: A3 with three classes (as proposed) or E3 or another option (W7D-3, W7D-1).
2. Gain thresholds: 15 points for T2 and T3 with A3, or 10 points with E3 (W7D-2); T9 exploratory and T10 descriptive.
3. Control definition: uniform draw from the admitted space at equal budget, accepting that the 5-element space weakens T3 (W7D-4).
4. Caps and money: 2 700 executions, 62 M tokens, 310 USD, 24 h; and a price source, since none exists in the repository (W7D-5).
5. Independent evaluator and holdout custodian by name; model and provider pin (W7D-8, W7D-1).

After approval, nothing in this section is edited except to fill the table above; any other change is a new version (section 9).
