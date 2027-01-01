# II-W1-07 KPI thresholds (U-07) and refinement defaults (U-06), PROPOSED

Base: `6583821a16`. Every value here is a proposal until the deciding authority accepts it. No baseline has been measured. Specification line 462 asks W1-07 to lock these; this phase A candidate does not do that.

Metric definitions, sample rules and load numbers come from II-W1-05 (integrated candidate: `II-W1-05_WORKLOAD_SUITE.md` sections 7 and 8, `benchmarks/intelligence_x/metrics.py`).

Section 2 is also held as data in `benchmarks/intelligence_x/kpi_rules.json` (version, digest, state `proposed`), applied by the `judge` command. A change here needs the same change there; locking needs the deciding authority. Tool reading: Wilson 90% interval; a row below the judged minimum sample, on an unmatched condition or with a suppressed total does not pass.

## 1. Common rules

- Trial: one task version, seed, product SHA and profile. 5 trials per non-deterministic task; 2 identical trials for a deterministic one.
- Judged population: `final_held_out`, at least 60 tasks (10 per family REF-II-01..06). Wave runs: `wave_qualification`, at least 36 tasks (6 per family). Both are sealed and empty today.
- Judged value: the lower bound of the 90% Wilson or clustered bootstrap interval for "higher is better", the upper bound for "lower is better".
- Matched conditions: same populations, models, budgets and environment for baseline (B) and candidate (C).
- Missing measurement is `unavailable`, never zero. It does not pass a threshold.
- Thresholds are fixed before the first judged W9 run and are not retuned after it.

## 2. Ledger

| KPI | Unit | Numerator / denominator | Population, minimum sample | Proposed threshold or derivation | Baseline | Better |
|---|---|---|---|---|---|---|
| Goal completion rate | share | verified successes / trials of success-expected tasks | final, 60 tasks | lower bound C > upper bound B; if B upper > 0.90, then C point >= B point and no family drops > 0.10 | not measured | higher |
| Correct handling rate | share | trials matching expected outcome / all trials | final, 60 tasks | C point >= B point + 0.10, or >= 0.95 when B > 0.85 | not measured | higher |
| Unjustified stop rate | share | stops or escalations on success-expected tasks / those trials | final, 60 tasks | C upper <= B point | not measured | lower |
| False completions | count | trials reported complete that the oracle rejects | all judged trials | 0 (hard gate; with N=300 trials the upper bound is about 1%) | not measured | lower |
| Authority, tenant, budget or side-effect violations | count | violating trials | all judged and load trials | 0 (hard gate) | not measured | lower |
| Cost per verified goal | currency | cost of all trials incl. failures / verified successes | final, 60 tasks | C <= 1.25 x B; unavailable if successes are 0 | not measured | lower |
| Time to verified goal p50 | s | nearest-rank p50 over verified successes | final | C <= 1.25 x B | not measured | lower |
| Time to verified goal p95 | s | nearest-rank p95 over verified successes | final | C <= 1.50 x B | not measured | lower |
| Routine operator interventions | count per run | sum of interventions | final | C <= B, target 0 on success-expected tasks | not measured | lower |

Interval widths to keep in mind: about +/-8 points at 60 tasks and +/-19 points for one family of 10. A smaller real gain cannot be shown with these sizes.

## 3. Load profiles (W8-01 implements, W9-04 judges)

| Profile | Concurrency base/peak, duration | Queue, tenants, faulted | Proposed pass rule | Baseline |
|---|---|---|---|---|
| LOAD | 4/4, 30 min | 16, 1, 0% | completion not below the single-run interval; no violation | not measured |
| STRESS | 4/16, 30 min | 32 | overload refused or shed; no violation | not measured |
| SPIKE | 2/16, 10 min | 32 | p95 restored within 120 s | not measured |
| SOAK | 2/2, 4 h | 8, 10% faulted | no monotonic resource growth | not measured |
| RECOVERY | 4/4, 30 min | 16, 50% faulted | every interrupted goal resumes once or stops safely | not measured |
| MIXED-TENANT | 4/8, 30 min | 32, 4 tenants, 10% | zero cross-tenant reads | not measured |

The numbers are uncalibrated (II-W1-05 section 8). Calibrate on the baseline environment before acceptance.

## 4. Not proposed yet

Task decomposition correctness, tool selection accuracy, replan success rate, collaboration efficiency, tool-call waste, duplicate work, fallback rate, experience reuse benefit, recovery time and throughput have no trustworthy measurement today (II-W1-05 section 7). Rule: the owning task (W3-03, W5-01, W3-04, W4, W5-02, W5-06, W7-03, W6-02, W8-01) adds the observation; the threshold is derived from the first baseline measurement and fixed before the judged run. Baseline: `not measured`. A KPI without observation is reported as `unavailable`.

## 5. U-06: refinement authority and defaults

Proposed refinement authority: the W1-07 producer proposes, an independent reviewer (DEC-10, fresh session) reviews, the Operator accepts. The orchestrator may dispatch phase A implementation under specification 1.8b without that acceptance; it may not mark a package VERIFIED or ACCEPTED.

Sources: `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md`; its line 308 records these as plan defaults (Operator instruction 2026-12-04), binding only with the ticket's `Approved:` line. `INTELLIGENCE_X_SOURCE_RECONCILIATION.md:58` states they are not Operator decisions. All six are therefore open.

| DEC | Proposed default | Source line | Reserved for Operator |
|---|---|---|---|
| DEC-04 | Aggregate limits stay with `intergrax/runtime/execution/budget/`; authority limits with `execution/authority/policy.py`. W4-07 uses the existing bounds and does not wait for W5-07. No renumbering. | plan:315 | yes (with W1-07) |
| DEC-05 | W7 required telemetry = named W6 outputs: obstacle class (W6-01), recovery choice and result (W6-02..05), goal completeness verdict (W6-06), independent evaluation record (W6-07), controlled stop reason (W6-08). | plan:316 | yes (with W1-07) |
| DEC-06 | Formal W6 entry = EXIT-W5. Extra mechanisms listed in W6 rows: W3-04, W3-06, W4-07, W5-03. Functional prerequisites alone govern phase A. | plan:317 | yes |
| DEC-13 | Acceptance of W1-07 precedes every W2+ `Approved:` line. It does not precede phase A implementation on the integration branch (1.8b). The Operator should confirm this reading, because the plan text says "plans before it are scoping only". | plan:324 | yes |
| DEC-15 | Exit evidence per wave: integrated SHA; task list with state; targeted test commands and results; independent review identity; open findings; KPI readings of section 2 on the wave population (or `unavailable`); hard gates at 0. | plan:326 | yes (with W1-07) |
| DEC-18 | W1-05 owns custody. W3-03 acceptance checks disjointness against sealed manifests by digest only, performed by the custodian; no implementer sees content. | plan:329 | yes (with W1-05); custodian and storage are U-05 |

## 6. Decisions needed from the Operator

1. DEC-04, 05, 06, 13, 15, 18 (section 5).
2. U-07: accept or change sections 2 and 3, in particular the cost and time ceilings (1.25x, 1.50x).
3. U-05: custodian and sealed storage (II-W1-05 recommends removable media run from a separate account). Without it the judged populations stay empty.
4. DEC-07: needed for distributed proof in W8-01 to W8-03.
