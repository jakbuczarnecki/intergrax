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

## Load runner (`load-run`)

IMPLEMENTED: `benchmarks/intelligence_x/harness/load.py` runs one profile over `TrialRunner` on one Windows host.

```
uv run python -m benchmarks.intelligence_x load-run --load-profile <profile> --population development --profile-id <id> --run-dir <run> --arrivals-per-second <rate> [--scale <0..1>] [--telemetry-pairs <n>]
```

Live runs need the same `--live`, `--authority`, `--provider`, `--model` (target: `--thresholds-ref`) as `baseline-run`. Open populations only. Output: `load_report.json` and `goals.jsonl`.

- `topology: single_process`, `host_sharing: one_host_per_goal`: every goal gets its own host and stores. Nothing is claimed about several processes (DEC-07) or a shared host, so no cross-tenant isolation evidence comes from it.
- Arrivals are open loop at the stated rate for base concurrency, scaled with the phase's concurrency. Phase splits are proposals (SPIKE thirds base/peak/base; other ramps one third base, two thirds peak). A full queue sheds and counts. The queue is drained after the window.
- Faulted share: a model fault (`unavailable`), in RECOVERY a process interruption, through the sandbox's existing fault point.
- One warm-up goal runs alone before the clock and is in no figure (see limits).
- Pass conditions are recorded, not judged. A scaled or offline run states no measured load and refuses every claim.

| Metric | Method and limit |
|---|---|
| concurrent_goals | largest number of goals running at once |
| queue_seconds | p95 wait from arrival to start over started goals (p50, p99 reported beside it; p99 needs 100) |
| resource_saturation | larger of process CPU time over wall x logical CPUs and largest sampled working set over physical memory; harness included. A share of the whole host, so a single process bound to about one core reads low |
| telemetry_overhead | `--telemetry-pairs` (at least 5): mean wall seconds per goal with the durable trace store and runtime event journal on, minus `observability_profile.trace_sqlite_enabled=False`. In-memory tracing and metrics plugins stay on in both and are not measured. Serial, after the load run |

## Unmeasured

Without a load run `concurrent_goals`, `queue_seconds`, `resource_saturation` and `telemetry_overhead` stay unavailable; `metrics.UNMEASURED` still describes the serial runs. No live load has been run, so nothing is measured and a W9-04 claim is still refused. A load report has no `call_amplification` (no matched baseline).

## Observed limits (offline stub, diagnostic only)

- Product: concurrent first-time `bootstrap_catalogs` raised `ValueError: ... contract spec category 'embedding_provider' is already registered`; the function now runs under one lock. The warm-up goal stays, to keep the cold start out of the figures.
- Throughput in one process did not rise with concurrency (host construction is CPU-bound Python).
- Harness: an injected model fault is raised for both systems as the typed `LLMProviderError` of the adapter boundary, retriable unless the fault is persistent (`count: null`). The baseline loop asks again; on a planning request the product uses `planner_parse_retries` (0 in the harness host, so no second request) and then the typed fallback plan. Runs recorded before this change are biased against the target.
