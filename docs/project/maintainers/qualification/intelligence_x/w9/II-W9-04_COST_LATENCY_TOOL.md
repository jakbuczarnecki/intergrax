# II-W9-04 Cost and latency tool

Phase A: the tool is IMPLEMENTED. Nothing has been measured; nothing here is VERIFIED or ACCEPTED.

- `metrics.py`: p99 needs at least 100 samples, otherwise no number and the reason. Cost and time per verified goal charge all trials, failed ones and retries included; `attempts` and `retries` are reported.
- Report cells and summaries carry `unavailable` (metric to reason). Existing receipts are unchanged.
- `check_w9_04_claim` refuses when a required metric is unavailable or uncounted, or a load claim exceeds the measured load. An empty result grants no pass and applies no threshold (II-W1-07 values are proposals).

Not measurable today (no receipt or record provides it): throughput, concurrent goals, planning time, orchestration overhead, queue time, time to first useful result, call amplification, duplicate work, resource saturation, recovery time, telemetry overhead. Cost units are a record field that the harness runtime never fills. So every W9-04 claim is refused until the owners add these observations (II-W1-07 section 4; load runs: IIS-W8-01). No load has been measured.
