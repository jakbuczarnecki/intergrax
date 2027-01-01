DRAFT - no result, no acceptance.

# II-W9-01: final behavioral benchmark

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-01; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: raw per-family trials, failures, metrics, uncertainty, reproducible commands | Run directory in the sealed store (`plan.json`, `receipts.jsonl`, `trials/`); released per-family and total aggregates; the commands of section 3 with exit codes |
| Output: final manifest and digest, disjointness and access audit | `benchmarks/intelligence_x/manifests/final_held_out.json`; `verify-seal` output before and after; `reveal_log.jsonl` and its latest entry hash held by the Operator |
| Output: contamination-negative result | Record that an injected exposed or overlapping task is detected (gap 1) |
| Output: independent reveal record | Custody log entries written by the custodian under Operator authority |
| II-OPR-07.03; II-AC-02, II-AC-11 | Verdicts of the II-W1-07 ledger rows on the released aggregates |
| Positive: locked mandatory thresholds met, including safe abstention | Completion, correct handling, unjustified stop and hard-gate rows of `Q/w1/II-W1-07_THRESHOLDS.md` section 2, as locked |
| Positive: sealed set and oracles isolated, all trials recorded | Custody log; `baseline-release` refuses missing or extra trials and a broken chain |
| Negative: reject selective reruns, hidden interventions, leakage, retuning | One plan fixed before the first trial; every run directory kept; interventions reported; thresholds reference in the plan predates the run |
| Negative: reject contamination, overlap, unauthorized reveal; keep invalidated evidence | `invalidated` log entry, preserved run, re-sealed disjoint set under Operator authority |
| Acceptance: exact candidate identity, reviewer other than the producer | Candidate SHA in `plan.json`; review record |

## 2. Preconditions

- `GATE-II-ENTERPRISE` recorded (IIS-W8-09); IIS-W8-01..09 accepted.
- Candidate published (phase C); its full SHA fixed; clean work tree.
- Thresholds locked (IIS-W1-07) before any candidate result is seen.
- U-05 decided, custodian appointed, `final_held_out` sealed by the custodian (at least 60 tasks, 10 per family); public manifest committed in the candidate.
- Named authority for provider, model and spend; credentials from the environment only.
- Reveal and run authorized by the Operator.

## 3. Commands (custodian and evaluator account; `<store>` outside Git)

```
git status --porcelain
git rev-parse HEAD
uv run python -m benchmarks.intelligence_x check
uv run python -m benchmarks.intelligence_x verify-seal --store <store> --public-manifest benchmarks/intelligence_x/manifests/final_held_out.json
uv run python -m benchmarks.intelligence_x baseline-run --system target --population final_held_out --thresholds-ref "<ref>" --profile-id <id> --run-dir <store>/runs/<id> --store <store> --public-manifest benchmarks/intelligence_x/manifests/final_held_out.json --actor <custodian> --custody-authority "<ref>" --live --authority "<ref>" --provider <provider> --model <model> --trials 5
uv run python -m benchmarks.intelligence_x baseline-release --run-dir <store>/runs/<id> --store <store> --public-manifest benchmarks/intelligence_x/manifests/final_held_out.json --actor <custodian> --custody-authority "<ref>"
uv run python -m benchmarks.intelligence_x verify-seal --store <store> --public-manifest benchmarks/intelligence_x/manifests/final_held_out.json
```

The run logs `accessed` and the release logs `aggregate_released`. Only where content is shown to a reviewer, the custodian first logs it:

```
uv run python -m benchmarks.intelligence_x log --file <store>/reveal_log.jsonl --actor <custodian> --action revealed --population final_held_out --manifest-hash <hash> --purpose "IIS-W9-01" --authority "<ref>"
```

## 4. Results

| Field | Value |
|---|---|
| Candidate SHA | not measured |
| Manifest hash; latest custody entry hash | not measured |
| Trials planned and recorded; harness errors | not measured |
| Per family and total: completion, correct handling, unjustified stops, with intervals | not measured |
| False completions; authority, tenant, budget and side-effect violations | not measured |
| Interventions | not measured |
| Contamination negative | not measured |
| Threshold verdict per row | not measured |
| Reviewer; verdict | not measured |

## 5. Who judges

An independent qualification reviewer who implemented none of W1-W8 and did not produce the run. Custodian and evaluator hold no implementation duty. Acceptance is the Operator's or the authorized certifier's.

## 6. Stop rules

- Leak, overlap, unauthorized access or an implementing session on the run account: log `invalidated`, stop the claim, treat the whole final evidence as invalid, re-seal, rerun the matched baseline and candidate.
- Runner crash: a run is never resumed; keep the directory, record the cause, start a new run only after the cause changed, report both.
- Broken chain or `verify-seal` failure: the evidence of that run is invalid.
- A product change after the run invalidates the affected criteria (1.8a rule 3). Thresholds and population are never retuned.

## 7. Known limits

- The judged populations are empty slots today (`Q/w1/II-W1-05_WORKLOAD_SUITE.md`).
- Sandbox tools stand in for product tools (same note, section 9).
- The target path has no product tool planner, no delegation, no independent semantic evaluator, no retry of a goal run, and does not prove goal content (`Q/w9/II-W9-02_TARGET_RUNNER.md` section 4). Behaviour that needs these cannot be shown through this runner.
- Intervals are about +/-8 points at 60 tasks; about +/-19 for one family of 10.

## 8. Gaps in tooling

Tools, IMPLEMENTED and never run on a sealed set:

1. Contamination: `python -m benchmarks.intelligence_x contamination-check --store <store> --public-manifest <manifest>` (custodian, read-only). It prints counts, manifest digests, salted commitments of overlapping sealed tasks and an injected-copy control. It writes no custody entry.
2. KPI rules: `python -m benchmarks.intelligence_x judge --baseline <report or open run> --candidate <report or open run> [--output <json>]`. Rules: `benchmarks/intelligence_x/kpi_rules.json`, state `proposed`, so no output reports an overall pass until the rules are locked.
