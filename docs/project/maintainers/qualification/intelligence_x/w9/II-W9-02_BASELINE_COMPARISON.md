DRAFT - no result, no acceptance.

# II-W9-02: comparison with the W1 baseline

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-02; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: paired or controlled comparison, per-family outcomes, cost and time, limitations | Released aggregates of the W1 blind baseline and of the W9-01 run side by side; `baseline-compare` output for open populations; limitation list |
| II-OPR-03.16, II-OPR-07.08; II-AC-11 | Per-family differences with intervals and the matched-condition record |
| Positive: measured improvement supports the required locked claims without safety or quality loss | II-W1-07 rows for correct handling, completion, cost and time ratios; hard gates at 0 |
| Negative: reject a model upgrade attributed to the harness, cherry-picked results, invalid denominator | Both `plan.json` profiles equal except `profile_id` and authority; every planned trial present; failed trials in the denominator |
| Negative case: reconcile manifest IDs, conditions, access history; report unmatched limits | Manifest hash equal in both plans; custody log; explicit "unmatched" statement where a condition differs |
| Acceptance: matched comparison with uncertainty; exact identity; reviewer other than producer | Both SHAs, intervals, review record |

## 2. Preconditions

- II-W9-01 run and released.
- W1 blind baseline (IIS-W1-06) on the same `final_held_out` manifest, measured at the recorded post-freeze SHA and released only as aggregates. Without it the comparison is recorded as unmatched.
- Same provider, model, temperature, token cap, trial count, limits, seeds, platform and machine.

## 3. Commands

Baseline release, if not already done in W1:

```
uv run python -m benchmarks.intelligence_x baseline-release --run-dir <store>/runs/<baseline id> --store <store> --public-manifest benchmarks/intelligence_x/manifests/final_held_out.json --actor <custodian> --custody-authority "<ref>"
```

Open populations (supporting evidence only, never a substitute for the final set):

```
uv run python -m benchmarks.intelligence_x baseline-compare --baseline <baseline run> --candidate <target run>
```

`baseline-compare` refuses sealed runs. For the final set the two released aggregate reports are read without the sealed raw data:

```
uv run python -m benchmarks.intelligence_x compare-released --baseline <baseline.json> --candidate <candidate.json>
uv run python -m benchmarks.intelligence_x judge --baseline <baseline.json> --candidate <candidate.json> --output <judgement.json>
```

Both refuse a matched claim on any unmatched condition. A report released before it recorded its host counts as unmatched on platform.

## 4. Results

| Field | Value |
|---|---|
| Baseline SHA and candidate SHA | not measured |
| Matched conditions and any unmatched one | not measured |
| Correct handling difference per family | not measured |
| Completion, unjustified stops, false completions, violations: B and C with intervals | not measured |
| Cost per verified goal; time p50 and p95: B, C, ratio | not measured |
| Claims supported and claims unproven | not measured |
| Reviewer; verdict | not measured |

## 5. Who judges

An evaluation reviewer who produced neither run. The Operator or certifier accepts.

## 6. Stop rules

- Any unmatched condition: no matched claim; repeat under matched conditions or mark the mandatory claim unproven.
- A family suppressed for fewer than 5 tasks also suppresses the total: no total claim from that report.
- A contaminated or invalidated W9-01 or baseline run invalidates the comparison.
- The comparison names no winner; a difference alone supports no claim.

## 7. Known limits

- `baseline-compare` computes differences for correct handling only; other rows are read from the two reports.
- Cost stays `null` because adapters report tokens, not money (`Q/w1/II-W1-06_BASELINE_RUNNER.md` section 6). A cost ratio is then `unavailable` and does not pass.
- The baseline loop is a benchmark fixture: the result is "product goal path against this loop", with one worker and one tool set (`Q/w9/II-W9-02_TARGET_RUNNER.md`).

## 8. Gaps in tooling

1. Closed in tooling: `compare-released` and `judge` read released aggregate files (section 3). Nothing has been compared.
2. Closed in tooling, not yet used for a measurement: a baseline of a SHA without Intelligence changes is started from the harness checkout with `python -m benchmarks.intelligence_x.product_run baseline-run --product-root <checkout of that SHA>` (`Q/w1/II-W1-06_BASELINE_RUNNER.md` section 4). The comparison reports `harness_sha_matches`, and `judge` refuses a matched claim when the harness differs; released aggregates carry `harness_sha`. That product has no configured price source, so baseline cost stays `null`.
