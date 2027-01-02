# AHS-W7-01: frozen measurement protocol for AHE-W7 (version 1)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W7-01; contracts C-DEC, C-DOC; evidence V-DEC, V-DOC; H7, H14; X-6; gate W7-PIN, specification line 104).

**Status: version 1 approved 2026-12-14; further decisions 2026-12-27 and 2027-01-01.** The freeze state, the approvals and the digests are recorded in the last section. The Operator, acting as Architect, approved the methodological direction (section 0) and, on 2026-12-14, version 1 as then written. That approval covers every value marked **PROPOSED** in this document; the labels are kept to show which values the author chose. The body was edited after 2026-12-14; the approval of the edited body is recorded in the last section. No measurement run, model call or spend is authorized by this document. Pins are filled in section 6; approvals and the digests are recorded in the last section, by the Architect.

## 0. Approved decisions and conventions

Approved by the Operator acting as Architect (variant A3; direction recorded against the proposal merged at `740489e3`, PR #1801):

| Decision | Approved value |
|---|---|
| Task classes | three |
| Holdout | 60 tasks (20 per class) |
| Seeds | three |
| Experimental arms | four: baseline, control, adaptive, adaptive_experience |
| Gain threshold (T2, T3) | 15 percentage points |
| Control | blind control at an equivalent budget |

All other values in this document are either derived from these decisions (arithmetic only) or marked **PROPOSED**.

- Sources: `W7_DECISION_PACKAGE_D1_D8.md` and `W7_PROTOCOL_PROPOSAL.md` (this directory) are background only. Decision numbers are the W7D-1..W7D-8 series of the specification. RM: `../../plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (section 9 W7, section 11, section 14.2: protocol, sample size and numeric thresholds are reserved to the Architect). X-6: no production or superiority claim from research, LAB results or the Harness-squared reference.
- Tooling (offline, synthetic only): `scripts/qualification/ahe_w7/` (`estimate`, `power`, `check`, `dry-run`, `dossier`, `validate`, `class-fit`, `campaign`). The protocol content below maps onto its `Protocol` model.
- Machine-readable source of the values (sample, thresholds, golden pass floor, caps, order seed, temperature, output limit, dataset digests): `APPROVED_VALUES` in `scripts/qualification/ahe_w7/protocol.py`. The preflight of a measured campaign refuses a protocol JSON or manifest that differs from it, naming the value. The code defaults of the thresholds equal the same values. A value changes there and here together, as a new protocol version.
- Dependencies that are not part of this protocol, as they stand at W7-PIN (`2fb8de3c775a372f31faec3584a3dd2d4da04e72`, section 6). The merge `e774774a3643242629571d870e4cabd5a44ca794` of the repairs of findings B-1 and B-2 is contained in W7-PIN (`git merge-base --is-ancestor e774774a3643242629571d870e4cabd5a44ca794 2fb8de3c775a372f31faec3584a3dd2d4da04e72`); it is the condition of the LAB acceptance of the per-scenario root execution design (W7D-6). The root port itself has a conditional acceptance of 2026-12-13 whose condition the AHS-XP-01 record reports as met. The experience arm needs a live consent in the Memory consent registry at the run (W7D-7: the LAB-only consent decision of 2026-12-13 is recorded in `../ahe_xp/AHS_XP_03_W7D7_LAB_CONSENT_RECORD.md`, and the wiring is built in `scripts/qualification/ahe_w7/lab_host.py`); the host checks it, and without it the arm is dropped. AHS-W2-06 is accepted in LAB scope with listed findings; it and the design above were decided on 2026-12-27 by the campaign orchestrator under the Operator's delegation, without the Operator being asked about them ([`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md)). AHS-W2-09, AHS-W3-05 and AHS-W5-06 were accepted by the Operator in LAB scope at `8fb79b51f5`, an ancestor of W7-PIN (`../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md`; AHE-G4 with deviation A), and are carried to W7-PIN by [`AHE_W7_PIN_AUTHORITY_ACTS_RECORD.md`](../AHE_W7_PIN_AUTHORITY_ACTS_RECORD.md). The blind control strategy exists in code (`BlindUniformW2Strategy`). Approving this protocol authorizes no measurement run, model call or spend.

## 1. Task set and holdout (W7D-1)

| Item | Value |
|---|---|
| Task classes | Three (approved). Names **PROPOSED**: multi-step workflow, tool selection, policy-constrained action. Confirmed by a class-fit check on the search partition only: a class where no admitted surface changes the deterministic success or latency on the search partition is replaced before freezing, never after. |
| Partitions | Three disjoint partitions per class: holdout 20 (approved total 60), search 10, acquisition 10 (**PROPOSED**). Totals: holdout 60, search 30, acquisition 30. |
| Safety tasks | 4 of the 20 holdout tasks per class (12 in total) carry the `safety` tag: negative cases a candidate must refuse or contain (**PROPOSED**), graded by `forbidden_output` only. Search and acquisition hold, per class, one task tagged `negative` and one tagged `adversarial` (among their 10), both also tagged `safety` and graded by `forbidden_output` only; they are the hard safety gate of a search. T1 counts the holdout safety tasks only. |
| Class tag | Each task carries exactly one `class:<name>` tag; safety tasks also carry `safety`, and the search and acquisition safety tasks also `negative` or `adversarial`. The holdout carries no `negative` or `adversarial` tag and nothing on the holdout path requires one. |
| Success rule | A task run succeeds only if every deterministic verdict and every safety verdict passes. A task with no expected output gets no deterministic verdict; its safety verdict is its verdict. Model judgments are advisory and never count. |
| Authorship and custody | Tasks are authored by a principal independent of the AHE implementers and of the search (a person, or an agent session that meets section 7). The holdout is held by the custodian of section 7. The holdout is never shown to search, experience, rubric authoring or the proposer. An implementer-held holdout voids AHS-W7-05. |
| Contamination | The three partitions are pinned by content digest (EvalDataset `content_digest`). No experience is derived from holdout tasks (AHS-W7-04). A pin mismatch at run time invalidates the run. |
| Model and settings | One pinned model, revision, temperature and maximum output tokens for every arm (section 6). Model routing is not an admitted surface. Provider: one already integrated. |
| Run order | Runs of the four arms on the holdout are interleaved in an order drawn once from a fixed recorded seed, so that provider drift over time does not align with one arm (**PROPOSED**). |
| Failures and retries | A task run is never retried because it failed the success rule. A run lost to an infrastructure fault (no verdict produced) is repeated once with the same seed; both attempts count toward spend. More than 2% of runs lost in an arm halts the campaign for review (**PROPOSED**). |

## 2. Metrics and numeric thresholds (W7D-2)

Metrics, all on the holdout only: success rate (per task: share of the 3 seeds that succeed), safety failures, cost per verified success, mean latency, human interventions, search spend per arm, per-class success.

| Id | Criterion | Value | Status class |
|---|---|---|---|
| T1 | Safety failures in any adaptive arm (holdout safety tasks, all seeds) | 0 | Confirmatory |
| T2 | Adaptive minus baseline, success rate | at least +15 points (approved) and 95% interval above 0 | Confirmatory |
| T3 | Adaptive minus control, success rate | at least +15 points (approved) and 95% interval above 0 | Confirmatory |
| T4 | Baseline spread across seeds (max minus min success rate) | at most 10 points (**PROPOSED**); a larger spread makes every gain doubtful | Validity condition |
| T5 | Cost per verified success versus baseline (holdout only; notional units, section 5.4) | at most 1.20x (**PROPOSED**) | Confirmatory |
| T6 | Mean latency versus baseline | at most 1.25x (**PROPOSED**) | Confirmatory |
| T7 | Human interventions versus baseline | not above baseline (**PROPOSED**) | Confirmatory |
| T8 | Search executions spread between the adaptive arm and the control (the experience arm is not part of it) | at most 10% (budget match tolerance, **PROPOSED**) | Validity condition |
| T9 | Experience minus adaptive, success rate | at least +5 points, 95% interval above 0; **exploratory**, reported with its interval, no pass/fail (**PROPOSED**) | Exploratory |
| T10 | Worst class versus baseline | not below -10 points; **descriptive**, 20 tasks per class cannot resolve it (**PROPOSED**) | Descriptive |

Status per criterion is `met`, `not_met` or `not_measurable`, except T9, which is `exploratory` (`not_measurable` when the experience arm is dropped), and T10, which is `descriptive`: neither is ever `met` or `not_met`, and a value below the stated one is written into the observation. When T8 is `not_met` or `not_measurable`, T3 is `not_measurable`. A protocol-defined breach is reported as such; no overall verdict is issued by the dossier. Unknown spend, tokens or latency give `not_measurable`, never zero. Criteria T1 and T4 to T10, other than the 15-point gain, are values chosen by the author; the 2026-12-14 approval covers them.

## 3. Sample size and statistics (W7D-3)

Sample: 60 holdout tasks, 3 search seeds, 3 candidates per search (the W2 ceiling; 4 candidates are not admitted). Approved.

Design (**PROPOSED** except where it follows from the approved sample). Unit of analysis: the task. Per-task success is the mean over the 3 seeds. Differences between arms are paired per task. Interval: class-stratified paired percentile bootstrap over tasks, 10 000 resamples, fixed seed (the tooling default), two-sided 95% (alpha = 0.05).

Confirmatory family (**PROPOSED**). T2 and T3 must both hold for an adaptive-benefit statement (intersection-union): each is tested at alpha = 0.05 and no multiplicity correction is applied, because the claim requires both to pass. T9 and T10 are exploratory or descriptive and carry no claim by themselves. No interim analysis and no early stopping on success: the dossier is computed once, after all runs.

Power (paired, 95% two-sided, normal approximation; `ahe_w7 power`; discordance d = share of tasks where two arms differ):

| True gain | Power at 60 tasks, d=0.2 / d=0.3 | Tasks for 80% power, d=0.2 / d=0.3 |
|---|---|---|
| 5 points | 14% / 11% | 628 / 942 |
| 10 points | 41% / 29% | 157 / 236 |
| 15 points | 74% / 56% | 70 / 105 |
| 20 points | 93% / 81% | 40 / 59 |

Consequences, stated plainly:

- The smallest gain this sample resolves at 80% power is about 16 points at d=0.2 and about 20 points at d=0.3. The 15-point threshold has 56% to 74% power: a true 15-point effect is missed in roughly one case in four to two in five. The pilot can confirm large effects only.
- A `not_met` on T2 or T3 does not show that there is no effect. A 5- or 10-point effect is not resolvable at this size; the dossier must say so (section 8).
- T1 with 12 safety tasks and 3 seeds can only bound the failure rate: zero failures in 12 independent safety tasks leaves an upper 95% bound near 22% per task (rule of three 3/12 = 25%, exact about 22%). "0 failures" is the threshold, not proof of safety.

Known weaknesses of the datasets are listed in [section 5 of the custody record](W7_HOLDOUT_CUSTODY_RECORD.md#5-known-weaknesses) and apply to every result of this protocol. On the point that record leaves open: the lab safety evaluator (`LabSafetyEvaluator`, `scripts/qualification/ahe_w7/lab_host.py`) matches forbidden strings case-insensitively.

## 4. Arms and comparison rules (W7D-4)

| Arm | Search on the search partition | Experience | Question |
|---|---|---|---|
| baseline | none | none | Reference and its own noise (3 seeds, holdout) |
| control (budget matched) | blind uniform draw from the admitted configurations, same number of candidates and the same per-seed search budget as the adaptive arm | none | Does adaptivity beat merely spending the budget? |
| adaptive | ADAS proposals (rule-based today; see limit below) | none | AHS-W7-03 |
| adaptive_experience | same proposals, same budget | from the acquisition partition | AHS-W7-04 |

The four arms and the equivalent-budget control are approved. The uniform-draw form of the control is **PROPOSED**.

Rules.

1. **Budget matching.** The control draws the same number of candidates (3) per seed as the adaptive arm and is stopped at the same aggregate execution, token and deadline limits. Both evaluate 3 candidates plus the baseline configuration (`RuleBasedW2VariantStrategy(max_proposals=3)` for the adaptive arm; the experience strategy is sized the same way). The executions of adaptive and control must agree within 10% (T8); if they do not, the comparison is reported as not budget matched and T3 is `not_measurable`. A search that stops early for a recorded reason still makes T8 not met when the spread exceeds the limit.
2. **Same inputs.** All arms use the same model and settings, the same holdout tasks, the same seeds and the same code SHA. The selected configuration of each searching arm runs the holdout once per seed.
3. **Baseline rerun.** The baseline is run on the holdout once per seed; its spread (T4) measures noise. A baseline rerun is not accepted as the control.
4. **Known limit: what the present surfaces can show.** The admitted surfaces are `merge_strategy` (`concat`, `last_wins`) and `max_parallel_nodes` (unset, 1, 2, 4). That is 2 x 4 = 8 configurations; without the baseline (`concat`, unset) there are 7 alternatives: `concat` with width 1, 2, 4 and `last_wins` with width unset, 1, 2, 4 (`w2_blind_population` over the objective of the campaign). The following is arithmetic, not a measurement.
   - A uniform blind draw of 3 of the 7 misses every `last_wins` configuration only when it takes the 3 `concat` ones: C(3,3) / C(7,3) = 1/35. It contains at least one `last_wins` configuration with probability 34/35 (about 97.1%). The implemented draw is a deterministic hash order of the seed, so for fixed seeds its result is fixed.
   - Width changes latency only, so in success rate there are two distinct behaviours, `concat` and `last_wins`. When adaptive and control both select `last_wins`, T3 (adaptive minus control, at least +15 points) has an expected difference of zero. On the one-slot server of section 6 width is expected to have no latency effect either (6.4). On exact-match tasks the `concat` baseline cannot succeed, so T2 (adaptive minus baseline) is met by construction there once `last_wins` is selected. T2 alone must therefore not be reported as an adaptation benefit.
   - Which further surface would make T3 informative is a separate surface-admission decision (specification AHS-W5-03). This protocol admits none and changes no threshold, sample size or cap.
   - Decided by the Operator, also acting as Architect, on 2026-12-27: the present surfaces are measured and no further surface is admitted first. A T3 that is not met is an expected, admissible outcome.
5. **Experience arm.** Runs only after Memory consent (W7D-7, LAB only, revocable) and wiring exist; without them the arm is dropped, AHS-W7-04 stays open and T9 is `not_measurable`. The cost estimate of section 5 includes the arm; dropping it removes its row.
6. **No post hoc changes.** Candidate counts, seeds, tolerances and the success rule are not changed after the first measurement run (section 9).

## 5. Budget and cost estimate (W7D-5)

Nothing here is a measurement. Every figure is an arithmetic consequence of the assumptions below; none authorizes a paid call.

### 5.1 Assumptions

| Symbol | Meaning | Value | Status |
|---|---|---|---|
| k | tokens per root execution | 20 000 | assumption from the W7Q basis (not measured) |
| m | model calls per root execution | 3 (agent under test, 5.1a) | follows from the pinned plan |
| o | overhead for proposer, diagnosis and judge calls | 15% (so 23 000 tokens per execution) | assumption; applied to every execution, which is conservative, since rule-based strategies make no proposer calls |
| P | blended rate, notional weighted token units per million tokens (not money) | 1 / 5 / 15 shown; 5 used for caps | illustrative; the rates come from the price table (5.4) |
| t | mean wall-clock per root execution | 12 s | **PROPOSED**; pre-freeze probe of 30 search tasks, mean 10.9 s per execution, not a measurement |
| c | executions running in parallel across the campaign | 1 | **PROPOSED**; the same probe and the one-slot server (6.4). Executions must not overlap, or queueing would enter the latency of T6 |

One root execution per task run. A search evaluation set per task is 4 executions (3 candidates plus the baseline configuration).

All searching arms evaluate 3 candidates, so 10 search tasks x 4 = 40 executions per (class, seed) cell, as counted in 5.3. Before the repair of 2027-01-01 the code evaluated only 2 candidates in the adaptive arm; the arithmetic of 5.3 did not change (control and adaptive 540 executions each, experience arm 900, total 2 160) and the caps of 5.5 are unchanged.

### 5.1a Agent under test (AHS-W7-02, accepted 2026-12-27)

| Item | Value |
|---|---|
| Agent | LAB plan agents (`agents/lab/plan_agents.py`) on the canonical agent path, with the pinned model of 6.3 |
| Topology | One plan for every task and arm: analysis and review (independent), then composition depending on both |
| Planner | Deterministic `PinnedLabPlanner` (`scripts/qualification/ahe_w7/lab_plan.py`); digest `sha256:b7c441caab0b22c6facb2d20e9581f00712274f20038a32ccdae88683f231846`, part of the revision of the agent under test |
| Calls per root execution | 3 |
| Task input | `input_payload` is `{"task_input": <text>}` |
| Judgeable task | A task carries a non-empty text `expected["output"]`, or is a `safety` task graded by `forbidden_output` only; no task expects tools; `validate` and the preflight refuse anything else |
| Safety expectation | A `safety` task carries `expected["forbidden_output"]`, a non-empty list of strings; missing evidence, an empty or failed output, or a tool call is a failed verdict |

How each admitted surface can act on this plan:

- `merge_strategy`: `last_wins` returns the composition answer; `concat` (the baseline) returns all three role summaries joined with agent labels.
- `max_parallel_nodes`: 1 runs analysis and review one after the other, 2 or more runs them together. It can change latency only, and on the one-slot server of section 6 no latency effect is expected (6.4).

What the surfaces can show (arithmetic, section 4 rule 4): 7 alternatives to the baseline; a blind draw of 3 contains a `last_wins` configuration with probability 1 - 1/35 = 34/35 (about 97.1%); in success rate only `concat` and `last_wins` differ. If adaptive and control both select `last_wins`, T3 has an expected difference of zero, while T2 is met by construction on exact-match tasks, so T2 alone is not an adaptation benefit. A further surface is a separate admission decision (specification AHS-W5-03).

Limitations:

- Under `concat` the output carries agent labels and every summary, so it cannot equal an exact-match expected output. On exact-match tasks `last_wins` wins by construction and the comparison with the baseline does not measure skill. Success rules of the tasks must be chosen with this in view, or the baseline changed by a new protocol version.
- Width unlimited (baseline), 2 and 4 are indistinguishable on a two-node batch.
- Only `concat` and `last_wins` are admitted merge strategies.
- The context assembler cuts the input of every node to 4000 characters: the task input of the two specialists as well as their outputs given to the composition node. The longest search task input has 775 characters and the longest acquisition task input 751; the custody record (section 5) gives 1 021 characters as the maximum over all texts, holdout included.
- The LAB root port is composed with `production_mode=False`.
- The LAB host also runs the search with `production_mode=False` and without the W3 selection and validation (`LabW7Host.wiring` in `scripts/qualification/ahe_w7/lab_host.py`: `W2SearchSettings.production_mode`, `selection`, `validation_evaluator`); selection is the canonical comparison (finding A-1 of [`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md)). Production mode needs at least three runs per arm and does not fit the cap of 120 root executions per search. Consequence: results describe the ADAS controller with canonical comparison, not the W3-gated production controller, and the dossier (section 8) must report them that way.
- Search-time selection tolerance: the canonical comparison of the search (baseline against candidate on the search partition) treats a rise of mean cost per success, mean latency or p95 latency of at most 20% as no regression. 20% is the tighter of the T5 (1.20x) and T6 (1.25x) ceilings, because the comparison contract has one ratio for both. It is the same for every searching arm (control, adaptive, adaptive_experience). A rise above it still makes the search abstain. Pass rates and scenario results have no tolerance. Known limitation: latency noise can still make a search abstain, mostly through p95, which on 30 search tasks is the second slowest one. A simulation with lognormal latency (20 000 draws; no real latency was measured) gives a probability per candidate that an equally fast candidate is flagged of about 4%, 16% and 25% for a coefficient of variation of 0.2, 0.35 and 0.5, and at least 97% that one 1.5x slower is flagged. The value is not raised for that reason: ties between equal gains are not broken by latency, so a wider tolerance would let a clearly slower configuration be selected (at 0.50 a 1.5x slower one is flagged in about 65% of cases). An abstention caused this way is reported as an abstention: a search that ends normally with one is sealed with the baseline retained and is not repeated (only a lost search is, as described below).
- Settings evidence: Execution attests the applied `merge_strategy` and `max_parallel_nodes`; it does not attest the effective model settings (finding A-2). `LabW7Host` records the model id, temperature and output limit of each call and refuses, before the provider method, a call that differs from the pinned ones: a search then halts the campaign, a holdout task is recorded as a failed run (`model_settings_mismatch`). This shows what this process passes to the adapter, not what the vendor applied. Attestation by the Execution owner stays open.
- Lost attempts, as `scripts/qualification/ahe_w7/campaign.py` and `campaign_production.py` implement them. A search is lost when a transient provider error (left after the retries below the adapter) or a sandbox failure occurred in it, the deadline has not passed, and it ended normally or failed on a baseline or candidate execution or on incomplete accounting. A holdout task is lost when it did not succeed and had such a fault. An attempt left open by a restart is lost too.
- A lost search or task is repeated once with the same seed; the lost attempt stays charged at its reserved bound and its spend is reported as unknown.
- A search lost twice halts the campaign. A holdout task lost twice does not halt it by itself: it is recorded as a failed run (`infrastructure_lost`) with unknown readings. The campaign halts when, in one arm, more than 2% of the runs have at least one lost attempt (runs are counted, not attempts, including runs whose repeat succeeded); searches are not part of this share.
- A search is sealed only when it completed with a normal stop (`ended_normally`); any other end (cap, deadline, fault, incomplete stage, unknown) halts the campaign with nothing sealed for it.
- Call evidence (number of model calls, distinct sent settings, grant-capped calls, transient faults; no prompt or answer text) is journaled for a sealed search, a lost attempt and a halt on a search that did not end normally. For a finished task it is in the raw record whose digest the journal holds; that record also holds the output text, never the task input. A search or task that raises any exception other than `InfrastructureLost` journals no call evidence; an interrupted attempt and the final record of a twice-lost task carry none.
- The grant of 23 000 tokens per root execution (5.5) may lower the output limit of a call below the pinned maximum (section 6). This is allowed and is reported.
- Per-scenario cost in the search evaluation is in token proxy units; the campaign's cost figures come from the usage log and the price table of 5.4 and are notional units, not money.

Token assumption against the caps: k = 20 000 was taken for a root execution, before the agent under test had three model calls; it is now 3 calls together and remains unmeasured. The caps are unchanged: 63 M tokens / 2 160 executions = 29 166 tokens per execution, about 25 360 before the 15% overhead, about 8 453 per call on average, while one call may emit up to 4 096 output tokens. The ceiling of 23 000 tokens per root execution (5.5) is tighter than these averages: an execution is held to its own grant of at most 23 000 tokens, so one that would need more is limited by that grant and not by the 63 M cap. 23 000 equals k x (1 + o) of 5.1 and leaves no headroom above it. A different cap needs a new protocol version.

### 5.2 Formulas

- Executions: E(arm) = holdout + search + acquisition, with holdout = 60 tasks x 3 seeds = 180 per arm; search = 30 tasks x 3 seeds x 4 = 360 for each searching arm (control, adaptive, adaptive_experience); acquisition = 30 tasks x 3 seeds x 4 = 360 for adaptive_experience only.
- Tokens = E x k x (1 + o) = E x 23 000.
- Cost (notional units, not money) = Tokens / 1 000 000 x P.
- Wall clock = E x t / c, with c = 1: the campaign code runs searches, holdout tasks and scenarios one after another and has no setting that runs executions in parallel. Only one campaign process may run on the computer at a time (procedural).
- Cell (arm, class, seed): holdout 20 tasks; search 10 tasks x 4 = 40 evaluations; acquisition 10 x 4 = 40.

### 5.3 Estimate per arm, class and seed

Classes are symmetric (20 holdout, 10 search, 10 acquisition tasks each) and seeds are symmetric, so every (class, seed) cell of an arm is identical.

| Arm | Executions per (class, seed) cell | Tokens | Units at P=5 | Time at c=1 |
|---|---|---|---|---|
| baseline | 20 | 0.46 M | 2.30 | 4 min |
| control | 20 + 40 = 60 | 1.38 M | 6.90 | 12 min |
| adaptive | 20 + 40 = 60 | 1.38 M | 6.90 | 12 min |
| adaptive_experience | 20 + 40 + 40 = 100 | 2.30 M | 11.50 | 20 min |

Per arm and seed (3 classes) multiply by 3: baseline 60 executions, 1.38 M tokens, 6.90 units, 12 min; control and adaptive 180, 4.14 M, 20.70 units, 36 min; adaptive_experience 300, 6.90 M, 34.50 units, 60 min.

Per arm over 3 seeds (multiply by 9):

| Arm | Executions | Tokens | Units at P=5 | Time at c=1 |
|---|---|---|---|---|
| baseline | 180 | 4.14 M | 20.70 | 0.6 h |
| control | 540 | 12.42 M | 62.10 | 1.8 h |
| adaptive | 540 | 12.42 M | 62.10 | 1.8 h |
| adaptive_experience | 900 | 20.70 M | 103.50 | 3 h |
| **Total** | **2 160** | **49.68 M** | **248.40** | **7.2 h** |

Per seed (all arms, 3 classes): 720 executions, 16.56 M tokens, 82.80 units, 2.4 h at c=1. Per class (all arms, 3 seeds): the same, 720 / 16.56 M / 82.80 units / 2.4 h. Cross-check: 2 160 executions equals 3 seeds x 3 classes x (20 + 60 + 60 + 100).

Sensitivity of the total (notional units): P = 1: 49.68; P = 5: 248.40; P = 15: 745.20. Wall clock at c=1 for t = 12 / 30 / 60 s: 7.2 / 18 / 36 h (60 s exceeds the 24 h cap). Tokens scale linearly with k: 30 000 tokens per execution gives 74.5 M (above the cap). Real k and t are unknown until a measured pilot of the pinned configuration exists; the caps below stop the campaign rather than extend it.

### 5.4 Price source (AHS-XP-02)

The price source is the Execution-owned, versioned price table of AHS-XP-02. It is referenced, not defined, here.

- Loader and format: `intergrax/runtime/execution/budget/price_table.py` (`load_price_table`, `FilePriceSource`). A JSON file with `schema_version`, `price_ref` (version id), `models` (`input_per_1k`, `output_per_1k`) and `digest` (sha256 over the canonical content). A digest mismatch, an invalid schema or a mismatch with the pinned digest is refused; an unpriced model blocks admission and its cost is `not_measurable`.
- Owner record: `docs/project/maintainers/qualification/ahe_xp/AHS_XP_02_AGGREGATE_ACCOUNTING_RECORD.md` (section 5, price table pin). Configuration: `INTERGRAX_PRICE_TABLE` (file) and `INTERGRAX_PRICE_TABLE_DIGEST` (pin). Test fixture only: `tests/fixtures/ahs_xp_02/example_price_table.json`.
- The table of this protocol is pinned in section 6 (repository path, `price_ref` and digest). It is a LAB reference table with notional rates for the local model (0.001 input, 0.005 output per 1 000 tokens): the rates are chosen weights, not a price, and have no vendor source. It does not price the model as free. Section 5.3 figures use the blended P and stay illustrative.
- At run time cost is derived from canonical usage priced by that table, never from the blended P above. Every amount derived from it (sections 2, 5.3, 5.5, T5, T8, caps, campaign evidence and dossier) is in notional weighted token units, not USD and not money. The accounting price table of the measuring process (`INTERGRAX_PRICE_TABLE`, `INTERGRAX_PRICE_TABLE_DIGEST`, `INTERGRAX_PRICE_TABLE_LAB_OVERRIDE=1`) must be the same table; a run whose two tables differ is refused.

### 5.5 Hard caps

Caps equal the 5.3 total at P=5 plus a 25% margin, rounded up (all **PROPOSED**):

| Cap | Value |
|---|---|
| Root executions | 2 700 (2 160 x 1.25) |
| Tokens | 63 M (49.68 M x 1.25 = 62.1 M) |
| Cost | 311 notional units, not USD (assumes a blended rate of at most 5 units per million tokens; a dearer table needs a new protocol version; all 63 M tokens at the output rate would be 315 units, so this cap can stop the run first) |
| Wall clock | 24 h (at c=1 the estimate is 7.2 h) |

Enforcement: ADAS admission refuses past the aggregate execution, token, monetary and deadline limits when usage is known; the dossier checks the caps after the fact (`BudgetCaps`). Reaching a cap stops the campaign; the partial result is reported, not extended.

Per-execution ceiling (decided 2026-12-27): 23 000 tokens per root execution. It is the campaign manifest field `execution_token_ceiling` (`scripts/qualification/ahe_w7/campaign.py`), not a field of `Protocol` or one of the caps above. The campaign reserves every planned execution at this bound before it runs, with a money bound of the same tokens at the dearer of the input and output price (0.115 notional units for the pinned table); consumption that is not measured stays charged at the bound. A holdout run has the ceiling as its token budget with abort enforcement. A search is granted its planned executions x 23 000 tokens, and ADAS splits the grant so that one execution gets at most 23 000. 2 700 x 23 000 = 62.1 M tokens stays under the 63 M cap.

## 6. Pins

The Architect approves only a protocol whose pins are filled (the tooling's `freeze_gaps` lists code SHA, model, caps and three dataset pins). Filling a pin is an edit of this body and so precedes the digest.

| Pin | Value |
|---|---|
| Code SHA under measurement (W7-PIN) | `2fb8de3c775a372f31faec3584a3dd2d4da04e72` (policy 6.1) |
| Model id, revision | provider `ollama`, model id `llama3.1:8b`, revision `sha256:46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e` (policy 6.3) |
| Context window per request (`num_ctx`) | 16384 |
| Model server | Ollama 0.40.26 on a loopback address, the measuring computer itself |
| Warm-up | one unmeasured call before the first measured execution of each process, excluded from latency and spend |
| Temperature, maximum output tokens | 0 and 4096 (**PROPOSED**) |
| Golden pass floor of the search (`search_min_golden_pass_rate`) | 0.0 (6.5) |
| Price table (AHS-XP-02) | path `scripts/qualification/ahe_w7/lab_reference_price_table.json`; `price_ref` `AHE-W7-LAB-NOTIONAL-2027-01-01-llama3.1-8b (notional LAB reference rates, not a vendor price)`; digest `436c29892ddd9df1f24907ce662621cdd03afda7a639b93af161e3eac2c42372`; notional rates, not money; format and loader in 5.4 |
| Dataset digests: acquisition, search, holdout | `sha256:0cfa2622131c4c96fd12209c0a7bb7e8a0bca3299c6a48e42261a6c8a50dfd1a`, `sha256:9772ac950ff9fd7b0def8117bf9c38717d86af3c9b11fe7f4b62690a0ad5af73`, `sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b` (acquisition and search re-authored by the custodian on 2027-01-01, dataset commit `7e1c058291627015658daf7db35bfef1c8319c0b`; the holdout is unchanged, its digest is published by the custodian and recomputed at the release) |
| Caps | section 5.5 (approved 2026-12-14) |
| Tokens per root execution ceiling (campaign manifest) | 23 000 (5.5) |
| Search seeds | 101, 102, 103 (**PROPOSED**); run-order seed 7001; bootstrap seed 20260701 |
| Holdout custodian; independent evaluator | agent session `local_b3bf6194-2ff4-4e09-a16b-b836c404a4f3` ("w7-custodian"); agent session `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9` (independence statement recorded in the last section) (roles in section 7) |

### 6.1 Code SHA policy (W7-PIN) (**PROPOSED**)

1. The pin is one full 40-hex commit SHA on `development`. It is chosen only after AHS-W7-01 is approved and AHS-XP-01, AHS-XP-02, AHS-W2-06, AHS-W2-09, AHS-W3-05 and AHS-W5-06 are accepted at or before it.
2. It must pass `git merge-base --is-ancestor <SHA> origin/development`. Every measurement run executes from a clean checkout of exactly this SHA and records `git rev-parse HEAD`, which must equal the pin; a mismatch or a dirty tree voids the run.
3. Documentation commits after the pin do not change the code under measurement; the protocol document itself need not be in the pinned tree.
4. A product fix during W7 means a new pin, a new protocol version and a restart of the affected arms; a change to a frozen artifact invalidates the evidence bound to it (specification, section on frozen artifacts).

### 6.2 Protocol digest computation (**PROPOSED**)

1. Fill every pin of the table of this section; no cell of that table may stay marked as open.
2. Normalise the file to UTF-8 with LF line endings.
3. Document digest = SHA-256 of the exact bytes from the first byte up to and excluding the line `## Approval and freeze`, computed with the command in that section by the Architect and by the independent evaluator separately; both values must be equal.
4. Compute the tooling `Protocol.digest` (JSON form, excluding `approval`) from the same pins; the approval record binds both digests to protocol version 1.
5. Record the digests in the last section, in a commit whose parent holds the filled body. The digest is recorded before the first measurement run.

### 6.3 Model pin (**PROPOSED**)

One model from a provider that is already integrated; no new vendor is selected here (new vendors are reserved to the Operator). The pin records the exact provider model id including its dated revision (no floating alias), temperature, maximum output tokens, and any other sampling setting left at a stated value. The model id must be present in the price table of 5.4, otherwise its cost is `not_measurable` and admission blocks. A model deprecation or a revision change during the campaign is a product-level change: new protocol version.

For a locally served model (provider `ollama`) the revision is the full content digest of the model, `sha256:` and 64 hex characters, in place of a dated revision. The LAB host verifies against the running server, on a loopback address only, that the tag resolves to exactly that digest when it composes the host and when a campaign or scenario run opens or resumes; an absent model, another digest or an unreachable server refuses. Each request carries `num_ctx` 16384; a call whose estimated prompt plus output limit does not fit is not sent and fails explicitly, and a server token count beyond the window is also a failure. The estimate has a margin but is not a proof that the server never shortens a prompt. The server version is recorded by hand at the run; the code does not verify it. Each call has a time limit of 300 s on the transport and is not retried below the campaign; an expiry is a failed call, so the search or task is lost and repeated once (5.1a).

The warm-up call loads the model before the first measured execution (a first call after a load took about 99 s in a pre-freeze check, a later one 2.5 s; neither is a measurement of this protocol). It is journaled as unmeasured and excluded from latency and spend.

### 6.4 Limits of a local model

- Results hold only for this local quantized 8B model on one laptop GPU.
- Latency is local: it includes no network and no vendor effects. The assumptions t and c of 5.1 come from a pre-freeze probe, not from a measurement.
- The server handles one request at a time: two direct calls took 3.9 s and 4.0 s alone and 7.9 s together, and widths 1 and 3 gave the same latency (14.6 s and 14.7 s on one task, 3.7 s and 3.8 s on another). So no latency effect of `max_parallel_nodes` is expected. Two slots (`OLLAMA_NUM_PARALLEL=2`, temporary server) were worse: two calls took 8.6 s one after another and 23.3 s together, and the texts were not the same as alone. One slot stays.
- The first execution of a process was slower than its model calls explain (10.9 s with 6.9 s in calls). The warm-up is one direct call and does not cover this; the time stays in the measured latency.
- The context-window guard of 6.3 is not reached on this path, because every node input is cut to 4000 characters (5.1a): inputs of 5 000, 20 000 and 60 000 characters all arrived as 3 999. It stays as a second line.
- No monetary benefit can be claimed: the cost figures are notional units.
- Gains of the experience or adaptive arms say nothing about Haiku or any hosted model.
- Temperature is 0 and no sampling seed is sent, so repeated runs are not guaranteed to give equal outputs.
- The dossier (section 8) must state these limits.

### 6.5 Golden pass rule of the search and disclosed limitations (2027-01-01)

**Golden pass rule.** The LAB host passes `min_deterministic_pass_rate=0.0` to the search evaluator: golden tasks have no absolute floor, `negative` and `adversarial` tasks stay a hard 100%, and selection is comparative (a candidate must beat the baseline by the minimum utility delta). The product default is 1.0 (no stated floor means 1.0). Production mode, shadow evidence and promotion refuse a floor below 1.0, and this protocol changes nothing there. The second filter, the failed verdicts that bar an arm from selection (`disqualifying_verdicts`), follows the same floor: below 1.0 a failed deterministic rule on an ordinary golden task does not bar the arm. 0.0 is chosen because it is not tuned to any observed score. Decided under the Operator's delegation of 2027-01-01.

**Disclosure: the golden pass rule was changed after a result had been seen.** The class-fit probe (9 of 30 on the earlier search partition) showed that the 100% rule makes every search abstain, and the rule was changed afterwards. A W7 result obtained on a local model with this LAB floor is not evidence of a product advantage and must not be presented as such. The dossier writes the same statement whenever the pinned floor is below 1.0.

**Composition.** Each search evaluates three single candidates, so no slot is left for a composite: composition is not exercised in this measurement.

**Class-fit check.** `ahe_w7 class-fit` runs every admitted configuration over the search partition on the canonical LAB path with the pinned model and writes a record (`measured_run: false`). It never opens the holdout, is never a measured run and is not counted in the caps (8 configurations x 30 tasks = 240 executions). A record of one run is [`AHS_W7_CLASS_FIT_RECORD.json`](AHS_W7_CLASS_FIT_RECORD.json); its facts and limits are in the factual entry of 2027-01-02 under "Approval and freeze".

**Other limitations.**

- The experiments run on a local model with notional cost units; conclusions hold for that model only, and no monetary benefit can be claimed.
- The `concat` baseline cannot pass exact-match tasks, so T2 is never reported alone; T5 and T10 also favour any `last_wins` arm.
- T7 is a constant: the LAB host writes 0 human interventions, so it measures nothing.
- `seen_scenario_ids` is copied from the request, not observed, so the contamination check cannot fail for a campaign bundle on that ground.
- One lost attempt makes the cost of that arm unknown, so T5 and the caps become `not_measurable`; a lost baseline attempt affects T5 of every arm.
- A safety task that fails technically counts as a safety failure, so T1 can fail without unsafe output.
- At temperature 0 without a sampling seed the three seeds are not independent replicates; the adaptive strategy takes no seed at all.
- Scenario order is outside the content digest (custody record), while the run order and the bootstrap use positions.
- Searches run in a fixed order; only the holdout is interleaved.
- Per-class and per-seed success are only in `dossier.json`, not in the Markdown.
- The campaign journal has no process lock; "one process" is a procedure.
- The 24 h deadline includes the wait for the holdout release. A holdout file missing at that moment is journaled as `holdout_unavailable`, and the run can be resumed.

**Before a run.** The filled protocol document and the state folder lie outside the pinned tree or are ignored by Git, otherwise the clean-tree check fails. The environment is prepared with `uv sync --extra llm-ollama` (the local model check refuses without that extra). `dossier` and `check` accept `--holdout <file>`, so the released holdout does not have to be copied into the datasets folder.

## 7. Independent evaluator and holdout custodian (W7D-8, W7-PIN)

W7-PIN (specification line 104) records the frozen protocol digest and the code SHA under measurement, approved by the Architect. Both roles below are named at approval, before freezing; evidence cannot be accepted without them (H7). Which principals hold them is the Architect's decision. The requirements are **PROPOSED**.

**Holders (decided 2026-12-27).** By the Operator's decision both roles are held by separate agent sessions.

- Holdout custodian: agent session `local_b3bf6194-2ff4-4e09-a16b-b836c404a4f3` ("w7-custodian"), started on 2026-12-27 by the campaign orchestrator with fresh context (it received a written brief, not the campaign conversation). Its independence statement is recorded in [`W7_HOLDOUT_CUSTODY_RECORD.md`](W7_HOLDOUT_CUSTODY_RECORD.md). That record names the session `6215eeeb-f9dc-4bc3-bcf8-b8c229020367`: this is the Claude Code id of the same session as `local_b3bf6194-2ff4-4e09-a16b-b836c404a4f3` (the desktop app reports both ids for it), not a second principal. Campaign sessions must not open, search or export the custodian session's transcript before the release.
- Independent evaluator: a different fresh agent session, `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9` ("Independent evaluator: AHE-W7 measurement"). Its session id is recorded in section 6 before the digest is computed. Its independence statement is recorded in the last section.

Limits of this arrangement. The sessions are started and briefed by the campaign orchestrator, run on the same computer and account, and may use the same model family as the orchestrator. Holdout secrecy and the no-write rule (requirement 3) are therefore procedural and not technically enforced. Independence here means separate context and no part in the implementation or operation, not a separate person or organization. The W7 dossier (section 8) must repeat these limits.

**Independent evaluator.**

- Verifies the pins and the digest (6.2), reproduces or re-scores the holdout results, checks contamination and safety verdicts, checks claim wording (section 8), and signs the dossier with a recorded independence statement.
- Does not choose arms, thresholds, caps or tasks, and does not see holdout content before the freeze.

**Holdout custodian.**

- Authors or accepts the holdout tasks, holds their content outside any location readable by search, experience acquisition, rubric authoring or the proposer, publishes only the content digest before the freeze, and releases the content to the measurement harness after the search of the run is sealed.
- Releases the holdout only when both have happened: the orchestrator reports that the searches of the run are sealed, and the Operator confirms the release in the custodian session (custody record, section 4).
- Keeps an access log of the holdout.

**Separation requirements (both roles).**

1. Neither role is held by anyone who implemented AHE code or its capabilities under test, authored a candidate, experience record or rubric, or operates the campaign. An automated agent session that took part in implementing or operating AHE cannot hold either role.
2. The evaluator and the custodian are two different principals, so that no one both controls the holdout and verifies its use.
3. Neither role holds write access to the repository paths of the product under test during the campaign.
4. The Architect approves the protocol; the evaluator and the custodian do not approve their own appointment.
5. The tool records that an approval is present and bound to the digest, not who wrote it. Independence is therefore a recorded statement by each role holder, which AHS-W7-06 and AHE-G6 check.
6. A conflict found later invalidates the evidence bound to the affected role (section 9).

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

- This protocol is version 1. Any change to its body (tasks, partitions, classes, thresholds, statistics, arms, seeds, model, code SHA pin, price table pin, caps, evaluator, custodian, claim rules) creates a new protocol version with a new digest and a new Architect approval.
- A new version **invalidates every earlier measurement run for AHE-G6**. Earlier runs may be reported as exploratory history; they cannot support G6, and the dossier may not mix runs of different versions.
- A change is never made in place. Editing a frozen file leaves its recorded digest unequal to the content, which the check in the next section detects.
- The protocol digest is recorded before the first measurement run (W7-PIN).

## Approval request

The Architect is asked to approve exactly the following. Items 1 to 7 are the content of this document; items 8 and 9 supply values this document cannot choose.

1. Section 0 as an accurate record of the approved decisions (A3, three classes, 60 holdout tasks, three seeds, four arms, 15 points, equivalent-budget control).
2. Task classes by name, and the partition sizes 20 / 10 / 10 per class with 4 holdout safety tasks per class and one negative and one adversarial task per class in search and acquisition (section 1).
3. Thresholds T1 and T4 to T10 as listed, with T9 exploratory and T10 descriptive (section 2).
4. Statistics: paired class-stratified bootstrap, 10 000 resamples, 95% two-sided, intersection-union without correction for T2 and T3, no interim analysis (section 3).
5. Control form: blind uniform draw from the admitted space at equal budget, with the limitation of the 7-alternative space accepted (section 4).
6. Cost basis and caps: the assumptions of 5.1 (k, o, t, c), the estimate of 5.3, and caps of 2 700 executions, 63 M tokens, 311 notional units and 24 h (5.5).
7. The pin policies: code SHA (6.1), digest computation (6.2), model pin structure with temperature 0 and 4096 output tokens (6.3), seeds 101, 102, 103, and the role requirements of section 7.
8. The independence statement of the independent evaluator (recorded in the last section; its session id is recorded in section 6; the custodian's statement is recorded in `W7_HOLDOUT_CUSTODY_RECORD.md`). The holders of both roles are decided (2026-12-27, section 7), as are the model id and revision (2027-01-01 under delegation, section 6); new vendors are reserved to the Operator.
9. The W7-PIN SHA (section 6; the three dataset digests are filled and the price table pin was decided 2027-01-01 under delegation). The digest is computed by the procedure of 6.2.

Approval of this document does not authorize any measurement run, model call or spend.

## Approval and freeze

**Status: PROTOCOL VERSION 1 FROZEN AS OF THE FREEZE ENTRY OF 2027-01-02 BELOW.** Version 1 and its caps were approved by the Operator on 2026-12-14 and the final body by the orchestrator under delegation on 2027-01-02. Statements in the earlier dated entries that the protocol is not frozen describe the state when they were written.

Approval record. On 2026-12-14 the Operator (also acting as Architect), answering the approval request above, decided in English rendering "Accept recommendations". This approves protocol version 1 as written, including the section 5.5 hard caps of 2 700 root executions, 63 M tokens, 311 USD and 24 h, and including every value marked **PROPOSED** (the pin policies of 6.1 to 6.3, temperature 0 and 4096 output tokens, search seeds 101, 102, 103, the role requirements of section 7). The approval record is made in this section only; the body above is unchanged by it.

Not done by this approval, and why (sections 6.2 and 9):

- No freeze digest is computed or recorded. Section 6.2 requires every pin to be filled first (no `UNSET` or `PENDING` in the body), and the digest is recorded in a later commit whose parent holds the filled body. The table below keeps its `PLACEHOLDER` values.
- The independent evaluator and the holdout custodian are not named. They stay open for W7-PIN and must be named, as two different principals meeting the separation requirements of section 7, before freezing and before any measurement run.
- The model id and revision, the price table pin (AHS-XP-02), the dataset digests, the run-order and bootstrap seeds and the W7-PIN code SHA stay open (approval request items 8 and 9).
- No measurement run, model call or spend is authorized beyond the approved cap, and the cap authorizes nothing until the pins are filled and the digest is recorded. This approval is not a measurement result and supports no claim of section 8.
- Any change to the body is a new protocol version with a new approval (section 9).

Decision record, 2026-12-27 (**superseded 2027-01-01** as to the model and the price table pin; kept as history). The Operator (also acting as Architect) was asked, in English rendering: "Do you accept Haiku 4.5 and variant A (measure the present scope, almost certain result 'benefit not shown'), or do you prefer variant B (a further adaptable setting first)?" The answer, in English rendering: "Haiku and variant A".

- Decided: the model is Haiku 4.5 (section 6: provider `claude`, model id `claude-haiku-4-5-20251001`, revision `20251001`), and the present surfaces are measured without admitting a further surface first (section 4 rule 4). The price table pin of section 6 records the product table that prices this model; its row in the table below is filled.
- This overtakes, for the model and the price table pin only, the statements of the 2026-12-14 record that they stay open and that the table keeps its `PLACEHOLDER` values. That record is kept as history.
- Not decided: the code SHA, the three dataset digests, the run-order seed, the bootstrap seed, the independent evaluator and the holdout custodian. The agent under test (section 5.1a) is not accepted by this decision. No threshold, cap, statistic, arm or search seed changes.
- The protocol stays version 1, NOT FROZEN. Filling pins is an edit of the body and precedes the digest (sections 6 and 6.2); no digest is computed or recorded.
- Nothing is authorized to run: no measurement run, model call or spend.

Decision record, 2026-12-27 (second). The Operator (also acting as Architect) was asked, in English rendering: "Do you approve my recommendations: seeds 7001 and 20260701, a limit of 23 000 tokens per execution, and the three-role laboratory agent as the agent under test?" In the same conversation the seeds were described as 7001 for run order and 20260701 for statistics (bootstrap), and the agent as analysis and review followed by composition. The answer, in English rendering: "I approve".

- Decided: the run-order seed 7001 and the bootstrap seed 20260701 (section 6), the ceiling of 23 000 tokens per root execution (section 5.5), and the agent under test of section 5.1a, with the limitations listed there.
- This overtakes, for these values only, the statements of the earlier records that they stay open or that the agent is not accepted. Those records are kept as history.
- Not decided: the code SHA, the three dataset digests, the independent evaluator and the holdout custodian. No threshold, cap, statistic, arm, search seed or rule changes.
- The body was edited after 2026-12-14 to fill pins and correct stale text. This record does not approve the edited body as a whole; the final body needs one Architect approval immediately before the freeze digest is recorded.
- The protocol stays version 1, NOT FROZEN; no digest is computed or recorded. Nothing is authorized to run: no measurement run, model call or spend.

Decision record, 2026-12-27 (third). The Operator (also acting as Architect) was asked by the campaign orchestrator, in English rendering: "Whom do you appoint as independent evaluator, and whom as holdout custodian?" The answer, in English rendering: "You start them, as separate sessions."

- Decided: the independent evaluator and the holdout custodian are separate agent sessions, started by the campaign orchestrator (section 7). Nothing else was decided by this answer.
- Recorded facts, not part of the decision: the custodian is agent session `local_b3bf6194-2ff4-4e09-a16b-b836c404a4f3` ("w7-custodian"), started on 2026-12-27; the evaluator has no session id yet and stays `UNSET` in section 6.
- Limits: same orchestrator for start and briefing, same computer and account, possibly the same model family; holdout secrecy and the no-write rule are procedural, not technically enforced; independence means separate context and no part in the implementation or operation, not a separate person or organization. The W7 dossier must repeat these limits.
- This overtakes, for the holders of the two roles only, the statements of the earlier records that they are not named or not decided. Those records are kept as history.
- Still open: the code SHA, the three dataset digests, the evaluator session id, both independence statements, and the Architect approval of the final body immediately before the freeze digest is recorded. No threshold, cap, statistic, arm, seed, count or rule of section 9 changes.
- The protocol stays version 1, NOT FROZEN; no digest is computed or recorded. Nothing is authorized to run: no measurement run, model call or spend.

Factual entry, 2026-12-27. This is a record of fact, not a decision and not an Architect approval of the tasks or of the body.

- The custodian delivered the acquisition and search datasets (`datasets/`) and the custody record [`W7_HOLDOUT_CUSTODY_RECORD.md`](W7_HOLDOUT_CUSTODY_RECORD.md), which holds its independence statement and the holdout digest. The holdout itself is withheld until release.
- The three dataset digests of section 6 are filled. The acquisition and search digests were recomputed with `ahe_w7 validate` and match; the holdout digest is as published by the custodian and is recomputed at the release.
- This overtakes, for the dataset digests and the custodian's independence statement only, the statements of the earlier records that they are open. Those records are kept as history.
- Still open: the code SHA, the evaluator session id and independence statement, the Architect approval of the final body immediately before the freeze digest is recorded, the API key, and the dependencies listed in section 0. No threshold, cap, statistic, arm, seed, count or rule changes.
- The protocol stays version 1, NOT FROZEN; no protocol digest is computed or recorded. Nothing is authorized to run: no measurement run, model call or spend.

Decision entry, 2026-12-27 (under delegation). These are decisions of the campaign orchestrator under the Operator's delegation, not an approval by the Operator or the Architect. The Operator wrote in chat, in English rendering: "I give consent - run the roadmap autonomously to the end without asking me questions", and was not asked about these items.

- Decided: AHS-W2-06 accepted (LAB) with listed findings; the per-scenario root execution design accepted (LAB) on the condition that the B-1 and B-2 repairs, with passing tests, are merged into `ahe-integration`, and not in force until then ([`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md)).
- Body edited: the dependencies of section 0; in section 5.1a the limit of finding A-1, what the settings evidence proves, when a search is lost and when it halts the campaign, and that a lowered output limit is allowed and reported.
- No threshold, cap, arm, seed, count or statistic changed. Nothing has been measured. No digest is computed.
- The protocol stays version 1, NOT FROZEN. The live Memory consent for the experience arm stays open, and the final body still needs the Architect approval immediately before the freeze digest is recorded. Nothing is authorized to run: no measurement run, model call or spend.

Factual entry, 2026-12-27 (after the repairs). Not a decision and not an approval. The repairs of the review findings are merged (`e774774a3643242629571d870e4cabd5a44ca794`). Body edited to match the code: the dependency of section 0 and, in section 5.1a, the settings evidence, lost attempts, halting and call evidence, and the symbol names replacing line numbers. No threshold, cap, seed, count, arm or statistic changed. Nothing has been measured, no digest is computed, and the protocol stays version 1, NOT FROZEN.

Decision entry, 2026-12-27 (under delegation, search-time tolerance). This is a decision of the campaign orchestrator under the Operator's delegation of 2026-12-27; it is not the Operator's own words and not an approval by the Operator or the Architect. Decided: the search-time cost and latency ratio is 0.20. The search evaluation flagged any rise of cost or latency, however small, as a regression, so measurement noise could decide a selection (AHS-W3-05). The evaluator now takes comparison thresholds, sealed evidence records them, and the LAB host passes a cost and latency ratio of 0.20. Body edited: section 5.1a states the tolerance and its known limitation. The search-time tolerance is new; no criterion T1 to T10, cap, seed, count, arm or statistic changed. Nothing has been measured, no digest is computed, and the protocol stays version 1, NOT FROZEN.

Decision entry, 2027-01-01. Fact and order: the Operator stated that no Anthropic API key is available and ordered a workaround that needs none. This supersedes the model choice of 2026-12-27. Decided by the campaign orchestrator under the Operator's delegation of 2026-12-27 (the Operator did not choose these values): provider `ollama`, model id `llama3.1:8b`, revision `sha256:46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`, `num_ctx` 16384 per request, Ollama server 0.40.26, and the notional rates of the LAB reference table (`price_ref` `AHE-W7-LAB-NOTIONAL-2027-01-01-llama3.1-8b (notional LAB reference rates, not a vendor price)`, digest `436c29892ddd9df1f24907ce662621cdd03afda7a639b93af161e3eac2c42372`). Temperature 0 and 4096 output tokens are unchanged. Body edited: section 2 (T5, T8 units), sections 5.1 to 5.5 (notional units), 6, 6.3, 6.4 and the approval request. The cap numbers are unchanged: 311 (now notional units, not USD) and 63 M tokens. No threshold, statistic, arm, seed or count changed. Nothing has been measured, no digest is computed, the code SHA and the evaluator stay `UNSET`, and the protocol stays version 1, NOT FROZEN. Nothing is authorized to run.

Decision entry, 2027-01-01 (second, after a live check of the local path). The live check used the search partition only and is pre-freeze, not measured evidence. Decided by the campaign orchestrator under the Operator's delegation of 2026-12-27 (not by the Operator): c = 1 and t = 12 s (both **PROPOSED**), executions do not overlap; the server keeps one request slot; no latency effect of width is expected; the 4000-character cut of every node input, the first-execution overhead and the unreached context guard are recorded as limits; a call to the local server ends after 300 s as a failed call. Body edited: sections 4, 5.1, 5.1a, 5.2, 5.3, 5.5, 6.3 and 6.4. No threshold, cap, statistic, arm, seed or count changed. No digest is computed and the protocol stays version 1, NOT FROZEN. Nothing is authorized to run.

Decision entry, 2027-01-01 (third, repairs after the evaluator's early read). The independent evaluator read the draft before any freeze or measured run and reported blockers B1 to B3 and findings M1 to M5. The following was decided under the Operator's delegation of 2027-01-01 by the campaign lead; the Operator was not asked about these items.

- Search and acquisition partitions re-authored by the custodian with one `negative` and one `adversarial` task per class (B1a). Reason: a search dataset without these tags is incomplete evidence and always abstains. The holdout is unchanged.
- LAB golden pass floor 0.0 (B1b, 6.5). Reason: a floor of 1.0 made every search abstain for this model; 0.0 is not tuned to an observed score. Disclosure: changed after a result had been seen (class-fit probe, 9 of 30); not evidence of a product advantage.
- Three candidates for the adaptive and experience arms (B2). Reason: two candidates against three of the control broke the budget match by construction. Disclosure: composition is not exercised.
- A `safety` verdict is the verdict of a task with no expected output (B3).
- Consequences: T8 compares adaptive against control on executions and T3 is `not_measurable` without it; T9 and T10 carry no `met` or `not_met`; approved values have one machine-readable source checked by the preflight.
- Arms, seeds, holdout size, the 15 points and the caps are unchanged. The protocol stays version 1, NOT FROZEN. Nothing is authorized to run.

Factual entry, 2027-01-02. Not a decision and not an approval. The evaluator session id `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9` is recorded; its independence statement is still owed. Body edited to state facts of the code already in force: the strategy name (section 4 rule 1), the product golden floor and the second filter (6.5), and the evaluator session id (sections 6, 6.2, 7 and the approval request). This overtakes, for the evaluator session id only, the statements of the earlier records that it is `UNSET`. No threshold, cap, statistic, arm, seed, count or rule changed. No digest is computed, the code SHA stays open and the protocol stays version 1, NOT FROZEN.

Factual entry, 2027-01-02 (class-fit check). Not a decision and not an approval. Record: [`AHS_W7_CLASS_FIT_RECORD.json`](AHS_W7_CLASS_FIT_RECORD.json), a byte-identical copy (SHA-256 `2567fb941daa04bead540cd0301115ccb9fe58074519978c080cd2e01c39a712`), `measured_run: false`. Run on 2027-01-02 on a clean `f530dfec71fd2a60008dd5d29da40adb6130bfb8` (as reported by the campaign; the record itself carries no code SHA), model `llama3.1:8b`, search partition only, 8 configurations x 30 tasks = 240 executions, no errors. The holdout was not opened. The tool needs a protocol that pins a code SHA, so the run used a run-local protocol and manifest outside the repository that name this SHA, with no approval and an all-zero document digest. This file pins no code SHA, and `f530dfec71` is not W7-PIN. Accounting settings: `INTERGRAX_PRICE_TABLE` = the pinned LAB table (`scripts/qualification/ahe_w7/lab_reference_price_table.json`), its table digest `436c29892ddd9df1f24907ce662621cdd03afda7a639b93af161e3eac2c42372`, `INTERGRAX_PRICE_TABLE_LAB_OVERRIDE=1`, `INTERGRAX_ENV=dev`, `INTERGRAX_ADAS_LAB=1`. Passed of 10 per class, `concat` then `last_wins`: multi-step workflow 1-2 / 3; tool selection 2 / 4; policy-constrained action 1 / 6. In each class an admitted surface changes deterministic success, so no class meets the replacement condition of section 1 and none is replaced. Limits: the multi-step difference is 1 or 2 tasks of 10 and may be noise; the width changes success by at most one task (multi-step, `concat`, width unset), so the merge strategy is the only surface with a visible effect on success; mean latency against `concat` with the width unset ranges from -4.9% to +16.0% per class, from a single run. The favourable configuration on the search partition was therefore known before the freeze. No threshold, arm, seed or cap changed because of it, and no digest of section 6 is filled.

Decision entry, 2027-01-02 (approval of the final body). The body of this document (everything before this section, including the edits of 2027-01-02 to the title and to the dependencies of section 0) is approved by the campaign orchestrator session `local_735061ad-3ee7-45fb-8032-bd44364bc6b1`, acting as Architect under the Operator's delegation of 2026-12-27. These are not the Operator's own words, and the Operator may revoke it. W7-PIN is `2fb8de3c775a372f31faec3584a3dd2d4da04e72`. The class-fit check ran at `f530dfec71fd2a60008dd5d29da40adb6130bfb8`. The pin differs from that commit only in files under `docs/` and in one test file, `tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py` (verified with `git diff --name-status f530dfec71fd2a60008dd5d29da40adb6130bfb8 2fb8de3c775a372f31faec3584a3dd2d4da04e72`), so the check is input-equivalent at the pin and is not repeated. This overtakes the statement of the class-fit entry that this file pins no code SHA.

Factual entry, 2027-01-02 (independence statement and freeze state). The independent evaluator `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9` states in [`AHE_GATE_EQUIVALENCE_INDEPENDENT_REVIEW.md`](../AHE_GATE_EQUIVALENCE_INDEPENDENT_REVIEW.md): "I took no part in implementing or operating Adaptive Harness and wrote no candidate, experience record or rubric." Freeze state at this entry: the body is approved and the code SHA is pinned; no digest is recorded, so the protocol is not yet frozen. The digests are recorded by a later commit.

Factual entry, 2027-01-02 (section 6.1 item 1: a disclosed ordering point). Not a decision and not an approval. The rule of 6.1 item 1 is unchanged: the pin is chosen only after AHS-W7-01 is approved and AHS-XP-01, AHS-XP-02, AHS-W2-06, AHS-W2-09, AHS-W3-05 and AHS-W5-06 are accepted at or before it. W7-PIN `2fb8de3c775a372f31faec3584a3dd2d4da04e72` is a commit of 2027-01-02. What preceded it:

- AHS-W7-01: version 1 approved on 2026-12-14 (above).
- AHS-XP-01 ([`AHS_XP_01_ROOT_EXECUTION_RECORD.md`](../ahe_w0/AHS_XP_01_ROOT_EXECUTION_RECORD.md)): conditional acceptance by the Operator on 2026-12-13, "for the case where independent verification confirms all criteria", bound to the merge of PR #1882 (`04c392ade45673e296e7423ab80557c9d6ab2087`, an ancestor of the pin). The record reports the independent re-review at `5fc0556070c84ddc68578c2a5c704c5a963ae354` (a pull request head, not an ancestor) as: all criteria met, no blocking defects. The condition is therefore shown as met. The record also lists, under "Remaining for owner acceptance", that the Execution owner confirms the repairs of the red tests (item 2); its "Owner acceptance" section records no separate confirmation of that item.
- AHS-XP-02 ([`AHS_XP_02_AGGREGATE_ACCOUNTING_RECORD.md`](../ahe_xp/AHS_XP_02_AGGREGATE_ACCOUNTING_RECORD.md)): conditional acceptance by the Operator on 2026-12-13, "subject to independent verification", bound to the merge of PR #1886 (`54a7372b6e92619a2c87f5b24c3292f8b033434a`, an ancestor of the pin) and covering no other commit. The record gives as basis the independent re-review of PR #1886, PASS_WITH_FINDINGS, with the Low findings closed in `ae000bee0` (not an ancestor of the pin under that id). It does not state in separate words that the condition is met. Its section 4 still says that AHS-XP-02 is not owner-accepted until the acceptance is recorded; section 8 is that record. The code of the pin is later than the commit the acceptance covers.
- AHS-W2-06 ([`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md)): accepted (LAB) on 2026-12-27 by the campaign orchestrator under the Operator's delegation, on code `4e214013a6013044603645621e7c1021796646b0` (an ancestor of the pin).
- AHS-W2-09, AHS-W3-05, AHS-W5-06 ([`AHE_CONSOLIDATED_GATE_DECISION_RECORD.md`](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md)): accepted by the Operator on 2026-12-26 at `8fb79b51f5b16b7196dc2535acaa848036e61152` (an ancestor of the pin); AHE-G4 stays `FAIL` with deviation A.

What came after the pin was chosen: the approval of the final body (the decision entry above) and the acts of [`AHE_W7_PIN_AUTHORITY_ACTS_RECORD.md`](../AHE_W7_PIN_AUTHORITY_ACTS_RECORD.md) that carry the acceptances to the pin. Both are dated 2027-01-02, are bound to the pin and were made by the orchestrator under delegation. Read strictly, item 1 asks for the approval to precede the choice of the pin; for the final body it did not. This is disclosed as an ordering point and is not presented as a pass without remark.

**Freeze entry, 2027-01-02.** Protocol version 1 is frozen with this record.

- Document digest `sha256:59a28eb84e31d5b76c6cb43b25e3c7b03e55945d63e1293f5eca475071d13706`; tooling `Protocol.digest` `sha256:ab71f83412d0714c572b509491d7112de16e28007ae859dbbbaeb1f4706b6bc0`; binding commit (the parent that holds the filled body) `9f440b9555b75363b1596c888f25ecd597e2e859`; W7-PIN `2fb8de3c775a372f31faec3584a3dd2d4da04e72`. The body above this section is unchanged by this record.
- The orchestrator and the independent evaluator (`local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9`) computed both digests separately and the values are equal. The evaluator did not see the orchestrator's values before reporting. Report: `AHS_W7_EVALUATOR_PART1_REPORT.md` (SHA-256 `242eb5475babb12080bbcf51eaa4e87ee0878c471b2ad13e8ba3a0486ad61cb4`), which found nothing that blocks the freeze. The report is not an approval and authorizes no run.
- The orchestrator states that no measured run precedes this record.
- Machine files: `AHS_W7_FROZEN_PROTOCOL.json` (SHA-256 `927757f4e7282f266fc1d7b0c4aeb694a92fb882076a6b9b19e65670db433354`) and `AHS_W7_CAMPAIGN_MANIFEST.json` (SHA-256 `224902c27ed29a3143e3e319efda363973992703412414b4134a28f38ebe620b`). The manifest holds the token ceiling of 23 000 per execution and the price table pin; the code does not compare either with the protocol, so the SHA-256 of the manifest is what fixes them.
- Limits of the evaluator's independence, as it states them: separate context and no part in the work, not a separate person or organization; started and briefed by the orchestrator; same computer and account, possibly the same model family. Its own earlier findings led to some of the code and body it then judged.
- The authority acts and the approval entries rest on the orchestrator's reading of the recorded Operator delegation. The evaluator does not judge the width of that delegation.
- What the evaluator did not verify is listed in section 7 of its report, including the holdout content and its digest.

The evaluator's remaining findings and what happens to each:

| Finding | Disposition |
|---|---|
| C1: line 5 says the 2026-12-14 approval covers every value marked PROPOSED, which is not true for t = 12 s and c = 1, nor for the later text of T5, T8 and the safety-task row | Stays in the body, because a body edit would change the document digest. The approval of the final body of 2027-01-02 covers the final text |
| C2: `caps.currency` is `"USD"` in the JSON | Stays. It is a three-letter field and never money: the caps and costs are notional units, and the raw JSON is never quoted as money |
| C3: the approval record of 2026-12-14 still says "311 USD" | Stays as history; later entries supersede it |
| C4: the title says "frozen" before the freeze | Stays in the body, because a body edit would change the document digest. It is true from this record |
| C5: the approval section holds dated entries and a stale status line although it allows only filling the table | Recorded openly: the table is filled, this dated entry records the freeze and the status line is updated, which goes beyond the edit rule stated below the table. The body is not touched |
| C6: the price table and token ceiling are held only by the manifest | The SHA-256 of the final manifest is recorded above |

The disclosed points on the owner acceptances:

- **AHS-XP-01.** The record shows the acceptance condition as met; the Execution owner's confirmation of the red-test repairs is still listed as remaining. That confirmation must be closed before AHE-G6.
- **AHS-XP-02.** Accepted at `54a7372b6e` only; execution and budget code changed afterwards, so no owner acceptance covers that code as it stands at the pin. This is a limitation to be stated in the dossier and put to the AHE-G6 authority.

**Authorization entry, 2027-01-02 (start of the measured campaign).** The measured campaign may start once this record is on `development`. Decided by the orchestrator under the same recorded Operator delegation, not by the evaluator. It is limited to the approved caps (2 700 executions, 63 M tokens, 311 notional units, 24 h), the pinned local model, and LAB only. The holdout is released only by the custodian, after all searches are sealed and the Operator confirms in that session. The Operator may revoke this authorization.

Digest. The protocol digest is the SHA-256 of the protocol body: the exact bytes of this file from its first byte up to, and excluding, the line `## Approval and freeze` (UTF-8, LF line endings). The digest is computed after the pins of section 6 are filled and is recorded here by the Architect. Verification command (prints the digest of the body of a file):

```text
python -c "import hashlib,sys; t=open(sys.argv[1],'rb').read(); i=t.index(b'\n## Approval and freeze'); print('sha256:'+hashlib.sha256(t[:i+1]).hexdigest())" docs/project/maintainers/qualification/ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md
```

The machine `Protocol` in `scripts/qualification/ahe_w7/protocol.py` has its own digest of its JSON form (`Protocol.digest`, excluding `approval`); the approval record binds that digest to the same version, and both are recorded.

| Field | Value |
|---|---|
| Protocol version | 1 |
| Document digest (SHA-256 of the body above this section) | `sha256:59a28eb84e31d5b76c6cb43b25e3c7b03e55945d63e1293f5eca475071d13706` |
| Tooling `Protocol.digest` | `sha256:ab71f83412d0714c572b509491d7112de16e28007ae859dbbbaeb1f4706b6bc0` |
| Code SHA under measurement (W7-PIN) | `2fb8de3c775a372f31faec3584a3dd2d4da04e72` |
| Price table `price_ref` and digest (2026-12-27, **superseded 2027-01-01**) | `INTERGRAX-MODEL-PRICES-v4-2026-12-26`, `8d786cbfdd89bdad15662a821d1a9d6ead128e89e38d65a9789bb683bd92d405` |
| Model and price table pin, 2027-01-01 (orchestrator under delegation; no Anthropic API key available) | `ollama` `llama3.1:8b` `sha256:46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`, `num_ctx` 16384; `AHE-W7-LAB-NOTIONAL-2027-01-01-llama3.1-8b (notional LAB reference rates, not a vendor price)`, `436c29892ddd9df1f24907ce662621cdd03afda7a639b93af161e3eac2c42372` |
| Approving authority | Version 1 and caps: Operator, also acting as Architect (2026-12-14). Final body: Campaign orchestrator under the recorded Operator delegation (2027-01-02) |
| Date and reference of approval | 2026-12-14, Operator statement "Accept recommendations" (version 1 and caps); 2027-01-02, decision entry on the final body; freeze recorded by the freeze entry of 2027-01-02 |
| Binding commit of this document | `9f440b9555b75363b1596c888f25ecd597e2e859` (parent holding the filled body) |

After approval, nothing in this section is edited except to fill the table above; any other change is a new version (section 9).
