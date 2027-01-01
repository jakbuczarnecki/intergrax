DRAFT - no result, no acceptance.

# II-W9-04: cost and latency verification

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-04; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: per-metric results, percentile distributions, telemetry overhead, cost denominator, workload manifests | Released reports, load run records, manifests and digests |
| II-OPR-03.01..15; 04.01, .03, .04, .06, .08, .09, .10, .11, .14; 05.06, .07, .08, .11; 06.14, .15 (30 obligations, A.5) | Coverage rows with `producing_task` IIS-W9-04 (command of II-W9-03) |
| II-OPR-03.11: all model and tool calls with retries, verification and repair | Call counts from IIS-W5-01, -02, -03, -06 against the matched denominator |
| II-AC-07, 10, 11 | The rows above and the load profiles |
| Positive: quality-constrained cost, latency, throughput meet approved thresholds, failed attempts counted | Cost and time ratios of `Q/w1/II-W1-07_THRESHOLDS.md` section 2; load pass rules of section 3; attempts and retries reported |
| Negative: reject omitted queue time, retries, interventions, missing p99, unsupported scale claim | `check_w9_04_claim` (`benchmarks/intelligence_x/metrics.py`) returns the refusal reasons |
| Acceptance: cost and time per verified goal, no hidden intervention or uncounted retry; reviewer other than producer | Reports with interventions and retries; review record |

## 2. Preconditions

- II-W9-01 accepted; thresholds and load values locked (IIS-W1-07); load numbers calibrated on the baseline environment.
- The observations of section 7 added by their owners; a load runner available (IIS-W8-01).
- p99 needs at least 100 samples.

## 3. Commands

Per-trial cost and time come from the W9-01 release and the W1 baseline release (section 3 of II-W9-01 and II-W9-02). Obligation rows:

```
uv run python -m benchmarks.intelligence_x coverage --evidence <evidence.json> --candidate <sha> --output <matrix.json>
```

Load profiles LOAD, STRESS, SPIKE, SOAK, RECOVERY, MIXED-TENANT: no command exists (gap 1).

## 4. Results

| Field | Value |
|---|---|
| Candidate SHA | not measured |
| Cost per verified goal, B and C | not measured |
| Time to verified goal p50, p95, p99 | not measured |
| Queue time, planning time, orchestration and telemetry overhead | not measured |
| Throughput, concurrent goals, call amplification, duplicate work, saturation, recovery time | not measured |
| Retries and interventions | not measured |
| Per load profile: duration, concurrency, tenants, outcome | not measured |
| Refusals of `check_w9_04_claim` | not measured |
| Reviewer; verdict | not measured |

## 5. Who judges

An evaluation or observability reviewer other than whoever ran the measurement.

## 6. Stop rules

- A required metric unavailable or uncounted: the claim is refused, never read as zero.
- A scale claim above the measured load is refused.
- Measurement bias (uncounted retry, hidden intervention, unmatched host): invalidate the affected claim and rerun matched.
- An empty refusal list is not a pass.

## 7. Known limits

- Not measurable today: throughput, concurrent goals, planning time, orchestration overhead, queue time, time to first useful result, call amplification, duplicate work, resource saturation, recovery time, telemetry overhead. Cost units are never filled (`Q/w9/II-W9-04_COST_LATENCY_TOOL.md`). Every W9-04 claim is therefore refused today.
- Capacity is process-local (`Q/w8/II-W8-01_CAPACITY.md`); the shared budget covers processes of one host on one file (`Q/w8/II-W8-02_DISTRIBUTED_BUDGET.md`). DEC-07 is open: no multi-host claim.

## 8. Gaps in tooling

1. No runner for the load profiles of `benchmarks/intelligence_x/load_profiles.py`.
2. Closed in tooling: `python -m benchmarks.intelligence_x w9-04-claim --candidate <report or open run> [--baseline <...>] [--claim PROFILE:concurrency:seconds:tenants]... [--measured <json>]`. Exit 1 lists the refusals; exit 0 grants no pass. It takes only values the report holds, so load-only metrics stay refused unless a report carries them.
