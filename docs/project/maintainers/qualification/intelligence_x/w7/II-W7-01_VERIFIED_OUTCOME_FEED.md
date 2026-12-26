Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

# IIS-W7-01 Feed verified outcomes into AHI

State: candidate prepared in phase A on branch `ii-w7-01-verified-outcome-feed`, base `8623c90d31`. No pytest run. The new test bodies were executed once from a plain script as a smoke check and raised nothing; that is not a test result. No host calls the feed yet. Nothing is qualified or accepted.

## 1. Signal mapping

`intergrax/applications/_shared/verified_outcome_feed_wiring.py`: `VerifiedOutcomeFeed.feed` projects the goal with `project_goal_completion` over `VerifiedGoalEvidence`, then appends one `HarnessOutcomeSignal` through `SignalCollector.assemble_signal` and `SignalStore.append`. `runtime/adaptive/**` is unchanged. No new store, verifier or promotion path.

| Signal field | Source |
|---|---|
| `signal_id` | `sig_verified_` + digest of tenant, application, task, goal id, goal revision |
| `tenant_id`, `run_id` | task and recorded run lineage |
| `agent_id`, `task_class` | task result and task |
| `latency_ms`, `total_tokens`, `cost_normalized`, step and call counts | `RunMetricsExport` |
| `quality_score`, `validation_passed`, `eval_mode` | collector rule for a passed outcome without an online observation |

Provenance (goal id, revision and digest, plan id and revision or `None`, evidence refs, task, run, attempt and execution id) is returned to the caller and logged.

## 2. Accepted and refused inputs

| Input | Result |
|---|---|
| Completed task, every mandatory criterion verified, known metrics | fed |
| Same task and goal revision again, also after resume | `already_fed` (store primary key) |
| No `VerifiedGoalEvidence`, no admitted goal on the task, no record, or no mandatory criterion | `unverified` |
| Task not completed, or only some criteria satisfied | `incomplete` |
| Domain verifier is the producer | `self_verified` |
| Task goal reference moved, record superseded or of another goal revision | `revoked` |
| Feed, task, goal, evidence or metrics of another tenant | `cross_tenant` |
| Result, lineage or metrics of another run, or no execution id | `foreign_run` |
| Metrics, behaviour counts, tokens or a cost basis missing | `measurements_unknown` |
| Projection or intake raises | `intake_failed`, logged; the result is not touched |

No runtime event is an input, so none can permit a promotion.

## 3. Host call, not made here

No edit of `adaptive_wiring.py` is needed, and none was made: the AHI packages change that file.

```python
feed = wire_verified_outcome_feed(adaptive_wiring, tenant_id=tenant_id)  # None when adaptation is off
feed.feed(task=task, result=result, goal_request=goal_request, execution=lineage, run_metrics=metrics, run_budget=budget)
```

The call belongs where a host has awaited the task and holds its `GoalProjectionRequest`. `HarnessHostRuntime` has no such point today and no production caller builds a `GoalProjectionRequest` (W6-06 section 4). `lineage` is the `task_id`, `run_id`, `attempt_id` and `execution_id` the finisher writes to `result.metadata["goal_completion"]` (the `GOAL_COMPLETION_METADATA_KEY` projection).

## 4. Owner changes needed in AHI (not worked around)

1. `HarnessOutcomeSignal` has no provenance or verification marker and forbids extra fields, so consumers cannot tell a verified signal from any other and the provenance of section 1 is not stored with it. Needed: an optional typed provenance field.
2. Measurements are non-optional numbers with default zero, so "unknown" cannot be stored; the feed refuses instead.
3. `SignalStore.append` states no duplicate rule. `SQLiteSignalStore` refuses a repeated id; `InMemorySignalStore` accepts it. Needed: an idempotent append with a typed duplicate result.
4. There is no retraction: an outcome revoked after it was fed stays in the store.
5. `NexusLoop._maybe_record_adaptive_outcome_signal` (`runtime/nexus/nexus_loop.py`) already records a signal for every completed task, unverified, in the same store. A verified run therefore appears twice, and unverified outcomes still reach proposals. Stopping or marking that signal is an AHI and runtime decision; it depends on item 1.

## 5. Phase B

Run `tests/unit/applications/test_iis_w7_01_verified_outcome_feed.py`, wire section 3 from a host, then prove that a proposal read from the store changes nothing without the promotion authority. Rollback: stop calling the feed.
