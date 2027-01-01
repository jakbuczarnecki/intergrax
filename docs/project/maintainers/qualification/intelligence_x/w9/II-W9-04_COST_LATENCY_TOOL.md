# II-W9-04 Cost and latency tool

Phase A: the tool is IMPLEMENTED. Nothing has been measured; nothing here is VERIFIED or ACCEPTED.

- `metrics.py`: p99 needs at least 100 samples, otherwise no number and the reason. Cost and time per verified goal charge all trials, failed ones and retries included; `attempts` and `retries` are reported.
- Report cells and summaries carry `unavailable` (metric to reason). Receipts written earlier stay readable with the same hash: `usage.observed` is left out when absent.
- `check_w9_04_claim` refuses when a required metric is unavailable or uncounted, or a load claim exceeds the measured load. An empty result grants no pass and applies no threshold (II-W1-07 values are proposals).

## Observations

Recorded per trial in `usage.observed` for both systems by the same code; no grade reads them. A run without them reports the metrics as unavailable.

| Metric | Method and limit |
|---|---|
| throughput | trials per second from the first trial start to the last trial end of one serial run; whole run only, not a load capacity |
| planning_seconds | total time of the product's own model requests (the target's planner); the baseline makes none and stays unavailable. The product's `planning_latency_ms` is not read |
| model_calls, tool_calls | adapter requests (failed ones included; provider SDK retries unseen) and tool calls the worker issued (refused ones included) |
| call_amplification | (model + tool calls) of the target over the baseline on matched trials; in `baseline-compare` and `claim_values(summary, baseline)` |
| first_useful_result_seconds | p50 over verified trials of the time to their only submission; several submissions in one trial leave it unavailable |
| duplicate_work | tool calls repeating the same tool and arguments within a trial; retries and re-reads included. Repeated model work is not identified |
| recovery_seconds | mean time from a model fault or lost process to the next answered model request, or from a tool fault to the next success of that tool; unavailable with no fault or any unrecovered one |
| orchestration_overhead | total of trial wall time minus model and tool time; includes host construction and stores |
| cost | reported input and output tokens on the requested route, priced by the configured repository price table (`configs/pricing/model_price_table.json`), in its currency; unpriced route or unreported usage is unknown |

Cost is kept in `observed.priced_cost`, not in `usage.cost_units`: the latter is graded against the task's `max_cost_units`, whose unit the protocol does not tie to a currency. Cached input tokens are priced at the input rate, as the price table has no other. The new time metrics are totals or means; no percentile distributions of them are produced.

## Unmeasured

`concurrent_goals`, `queue_seconds`, `resource_saturation`, `telemetry_overhead` need load runs (IIS-W8-01, decision DEC-07). So a W9-04 claim is still refused. No load has been measured.
