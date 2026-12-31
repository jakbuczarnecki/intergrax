Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-W7-04 - Model/tool optimization recommendations (phase A candidate)

State: candidate prepared in phase A on `ce57c4fe16`. No test was run. **No host calls the recommender**,
so no recommendation is produced in any running application.

AD = `intergrax/runtime/adaptive`, AS = `intergrax/applications/_shared`,
W = `AS/optimization_recommendation_wiring.py`.

## Behaviour

| Item | Rule |
|---|---|
| Path | `OptimizationRecommender.recommend` builds an `AdaptationProposalCandidate` and passes it to `ProposalBuilder.build_package` (`AD/proposal_builder.py:15`) |
| Authority | `RECOMMEND`, `requires_human_approval=True`; the package is not recorded as issued, stored, promoted or applied |
| Verified only | cited signals are read from the `SignalStore`, tenant-filtered, id prefix `sig_verified_` (`intergrax/runtime/execution/verified_outcome_feed.py`) |
| Matched | same tenant, task class and application; both strategies cover the same set of `work_key` |
| Quality | sum of verified `quality_score` / attempted work items; a failed item counts as zero |
| Full cost | mean per attempted item of model + retries + failed attempts + tools + verification |
| Unknown | a cost part that is `None`, or an item with neither a signal nor `failed`, refuses; never zero |
| Thresholds | all caller-supplied, no defaults (U-07 open) |

Refusals (`RecommendationRefusal`): `direct_change`, `no_change`, `unknown_strategy`, `unqualified_strategy`,
`unmatched_samples`, `insufficient_samples`, `unknown_cost`, `unknown_quality`, `unverified_signal`,
`signal_scan_incomplete`, `cost_only_gain` (cheaper, quality loss beyond the limit), `quality_loss`,
`cost_increase`, `no_benefit`.

## Why `RoutingTuningEngine.propose` is not used

`AD/routing_tuning_engine.py:41-57` proposes only when average utility is below a threshold, and picks one of
three fixed arms (`:20`) by bandit sampling. It takes no candidate strategy and no comparison, so its output
would not be the compared recommendation.

## Host call needed

```python
recommender = OptimizationRecommender(
    signal_store=adaptive_wiring.signal_collector.store,
    qualification=host_qualification,   # StrategyQualification over the existing admission
    proposal_builder=ProposalBuilder(AdaptationGovernancePipeline()),
)
result = recommender.recommend(RecommendationRequest(...))
```

The host supplies, per work item of each strategy: `work_key`, the verified `signal_id` or `failed`, and the
five cost parts in one currency unit.

## Owner changes (not made; no AHI owner agreement is recorded)

| Owner file | Change |
|---|---|
| `intergrax/runtime/execution/verified_outcome_feed.py` | pass `last_llm_call` and the tool ids used, so identity comes from the run |
| `AD/contracts.py:67` | signal fields: tool ids, comparable work key, cost by part with "unknown"; today no tool identity and unknown cost is `0.0` |
| AS feed / AHI intake | record failed and unverified attempts; only verified completed outcomes reach the store |
| `AD/routing_tuning_engine.py:41` | accept a compared candidate strategy instead of fixed arms |
| `AD/signal_store.py:138` | `ORDER BY ... ASC LIMIT` returns the oldest rows; `InMemorySignalStore` (`:61`) returns the newest |
| `AS/llm_routing_wiring.py:50-69` | read the active version, not the last listed one |

## Limits

- Strategy identity, failures and cost parts are host statements. Only the verified outcome is checked against the
  store; a signal that names a model or provider must agree, but the W7-01 feed records neither.
- The id prefix marks the feed; it does not authenticate it. Anyone who can write the store can forge it.
- The signal store holds no work key, so pairing is the host's statement.
- The draft payload is evidence of a recommendation, not a runnable profile. Do not store it as an
  `LLM_ROUTING` profile version before the `llm_routing_wiring` change: the latest version, even a draft,
  would hide an earlier routing hint.
- A mixed model and tool change is one draft of type `LLM_ROUTING`; a tool-only change is `ORCHESTRATION`.
- No significance test: benefit is a point estimate over the matched sample.
- Capability-graph and golden-scenario gates get no input here.

## Phase B

| Run or confirm | |
|---|---|
| `tests/unit/applications/test_iis_w7_04_recommendations.py` | written, not run |
| Adjacent | AHI, routing, ToolRuntime and evaluation tests |
| Thresholds | locked KPI values and units (U-07) |
| Host wiring | qualification source and work-item cost source, then an end-to-end recommendation |
| Review | independent evaluation by an authority other than the producer |

Rollback: remove the three files; no state, schema or host behaviour changes.
