# ECS-S5-34: physical run on local Docker, WL-7 one-hour mixed soak (2027-01-01)

This record sets no qualification status, no finding disposition and no `PASS`. A disposition quoted below is the harness's own. Earlier records are unchanged. An independent review decides what the run shows.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-WL7. Consent: OPD-140 (local Docker only, images already on disk, one-hour WL-7 once, no 4 h test, nothing pulled).

## Run

- Code under test: `6b01ef1c2952c14e4b6d6ea2fa85254b5e633c06`, clean committed tree; the manifest carries this `code_sha`.
- Command: `python -m pytest tests/qualification/dist_scale_x/wl_07_soak_mixed_load.py::test_p6_wl07_mixed_soak_stability -v`, bounded at 6000 s with the stall check raised to 6600 s.
- Environment: `DIST_SCALE_X_WL7_DURATION_SECONDS=3600`, `DIST_SCALE_X_WL7_MIN_ENVELOPE_SECONDS=3600`. The sample intervals and worker count variables were unset (defaults: queue 60 s, RSS 300 s, p95 window 900 s, 2 workers). `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset. PostgreSQL 16.6 container on port 5434, RabbitMQ 3.13 container on 5672.
- One run; no earlier start and no rerun. Before it, a read-only check confirmed that PostgreSQL, RabbitMQ and Celery were reachable.
- Started 2027-01-01T04:08:41Z, ended 05:09:05Z. Pytest: 1 passed in 3618.16 s. Measured soak duration: 3604.45 s. Process exit code 0.
- Manifest `wl07-soak-a780d5864397`: harness disposition `PASS`, `envelope_profile` `amended-1h-substitute`, `four_hour_soak` "NOT PROVEN: scoped 1 h substitute only, 14400 s not run".

## Results as the manifest reports them

| Signal | Value |
| --- | --- |
| Operation slots | 30426 |
| Error count | 0 |
| Correctness violations | none |
| Governance negatives run | `mse_denial`, `cross_tenant_queue_read` |
| Skipped read slots | 0 |
| Max slots / hot-key submissions in flight | 4 / 4 |
| WL-6 injected faults | 202 (of 4564 WL-6 slots, 4.4 %; 5 % offered) |
| Queue depth | max 4, 62 samples |
| RSS (harness process and all descendants) | 14 samples, slope 46706688 bytes per sample |
| Handles (harness process only) | slope 155.9 per sample |
| p95 latency, whole run | 1312 ms (30426 samples) |
| p95 per window | 532, 953, 1828, 1625, 2109 ms |
| p99, throughput, error rate, retry amplification | not reported (`null`) |

### Mix

Shares computed from the manifest's executed counts; the harness tolerance is 3 percentage points.

| Workload | Slots | Share | Locked | Difference |
| --- | --- | --- | --- | --- |
| WL-1 | 12171 | 40.00 % | 40 % | < 0.01 |
| WL-3 | 6085 | 20.00 % | 20 % | < 0.01 |
| WL-4 | 4564 | 15.00 % | 15 % | < 0.01 |
| WL-6 | 4564 | 15.00 % | 15 % | < 0.01 |
| WL-5 | 3042 | 10.00 % | 10 % | < 0.01 |

### Sampling gaps and worker liveness

- The manifest records sample counts, not sample times or gap sizes. The harness turns the disposition to `FAIL` for a gap over 1.5 times the locked interval (450 s for RSS and handles, 90 s for queue depth); it did not. Exact gaps are not known.
- The test asserts, after the soak and before stopping the workers, that no spawned worker process has exited (2 queue workers and 2 Celery workers). The assertion held. Worker output was not kept: pytest drops captured output of a passing test.

### Latency, throughput, backlog and memory trends

These readings are derived here from the manifest; the harness sets no threshold on any of them.

- Latency rose during the run. The four full 900 s windows have p95 532, 953, 1828 and 1625 ms. The fifth value (2109 ms) covers only the last seconds after 3600 s and is not comparable.
- Throughput is not in the manifest. 30426 slots over 3604.45 s is about 8.4 slots per second on average; a WL-3 slot counts once for four submissions. Change over time is not recorded.
- Backlog: the largest sampled queue depth was 4. The individual samples are not retained.
- Memory grew. The slope is (last sample - first sample) / 13, so the last sample is about 579 MiB above the first. The first was taken a few seconds after the workers were spawned, so part of the difference may be start-up.
- Handles of the harness process grew by about 2027 between the first and last sample.
- The raw samples are not retained, so this record cannot say whether memory or handle growth levelled off. The run does not show that there is no leak.

## Host load

| Time (UTC) | CPU | Free RAM | Note |
| --- | --- | --- | --- |
| 04:08:41, before | 32 % | 15096 MB | `pg_stat_database.sessions` 161821, `TIME_WAIT` on 5434: 1 |
| 04:09:14, during | 57 % | 13153 MB | single snapshot; 8 other `python` pytest processes counted |
| 05:09:07, after | 31 % | 17889 MB | sessions 194787, `TIME_WAIT` 700 |

Other work ran on the same host. Processes of other projects and sessions were seen near the start (count only) and shortly after the end (some had started at 05:04 to 05:08, among them pytest runs). They were not touched. No load sample exists between 04:09:14 and the end, so their effect on the latency figures cannot be separated.

## What the run does not show

- One hour, not four. The 14400 s soak was not run.
- One Windows host, Docker Desktop containers, one broker and one database instance, workers as local processes. No multi-host behaviour.
- The locked environment is declared, not verified: `ACTUAL RUN ENVIRONMENT NOT DECLARED`; the PostgreSQL server version is declared, not detected.
- No latency, memory or handle limit was applied.
- `test_dist_scale_x_p6_qualification_batch.py` (which includes chaos N) was not run.

## Evidence

`evidence_dist_docker_20270101_wl7/`: logs (paths and user name redacted), the manifest (byte copy), `SHA256SUMS.txt` (digests of the committed bytes). Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths. Both containers are left running.
