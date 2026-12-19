# DIST-SCALE-X — Capacity envelope (P7)

> **Pre-D7 envelope** (DP-62, EQOA-A5-009): recorded before PDC-X D7; it does not describe the product after D7.

| Field | Value |
| --- | --- |
| **Mode** | `ENVELOPE_ONLY` / `NOT_LOCKED` (OD-04) |
| **SAC** | `SAC-DIST-SCALE-X-v1` |
| **AUDIT_BASELINE_SHA** | `IMPLEMENTATION_SHA` @ P7 publication (see [DIST_SCALE_X_P7_READINESS_RECONCILIATION.md](DIST_SCALE_X_P7_READINESS_RECONCILIATION.md)) |

## Tested topology (qual)

| Component | Configuration |
| --- | --- |
| PostgreSQL | `postgres:16.6`, host `:5434` |
| RabbitMQ | `rabbitmq:3.13-management` (**M**) |
| LKW workers | **2** baseline (P2/P6); **4** for WL-3-class |
| Tenants | **2–3** (WL-2/3/5 slices) |
| HTTP qual | loopback WL-4 idempotent POST |

## Observed points (not product SLO)

| Workload / slice | Duration / load | Notes |
| --- | --- | --- |
| P5 I PG pause | ~30 writes @ 0.1s | Errors during pause; recovery post-unpause |
| P5 I Rabbit | 25 s outage | Broker restore + readiness |
| P5 L admission | `max_concurrent_calls=1` | REJECT on second acquire |
| P6 WL-7 harness | **120 s** default PG write loop | Full **14400 s** envelope **pending** operator wall clock |
| P6 chaos N | 4 seeds | Delegates P4 G/F + P5 I |

Numeric caps remain **TO BE LOCKED** per [DIST_SCALE_X_THRESHOLD_LOCK_RECORD.md](DIST_SCALE_X_THRESHOLD_LOCK_RECORD.md) unless OD-THRESHOLD-PRODUCT.

## Shape properties (PASS without numeric lock)

- `CorrectnessInvariantViolation` empty on accepted physical runs.
- Admission overload → REJECT or bounded WAIT (L).
- No marketing throughput claim from qual envelopes alone.

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F13) The `P6 WL-7 harness` row above is outdated: after the 120 s run, a 3600 s substitute run (`wl07-soak-c8e86ebef60e`, EXECUTION_SHA `9a062322826de8444d430eed1556d7463a2cd2bf`) was recorded under the 1 h amendment. The 14400 s envelope stays NOT PROVEN.
- (F2, F3) Run `wl07-soak-c8e86ebef60e` executed single-tenant, single-thread PostgreSQL checkpoint writes only (about 10% of counted operations were read slots that wrote nothing). It did not exercise the locked WL-1/3/4/5/6 mix, two workers, three tenants, RabbitMQ, HTTP, a hot key or governance negatives, whatever its `fault_description` says. Queue depth was not sampled, the p95 comes from four samples, and `rss_slope_per_sample=0.0` should be read as not measured.
- (F14) `AUDIT_BASELINE_SHA` of the P7 publication is `9ac74ca3849013e729dbc8c893f64427ef588f94` (the commit that added the P7 readiness reconciliation).

## Correction notes 2 (2026-12-12, ECS-S5-34 DIST2)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md) and [DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md). No qualification status is changed and no PASS is granted here; historical text and manifests are not edited; re-review is pending. Disposition of every finding: [DIST_SCALE_X_FINDING_DISPOSITION.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_FINDING_DISPOSITION.md).

- (F2, F3) State of the code, not of the evidence, and only what the code guarantees. The WL-7 harness (`wl_07_soak_mixed_load.py`, `wl07_profile.py`, `wl07_backends.py`, `wl07_monitoring.py`) is written to the locked mix (WL-1/3/4/5/6 at 40/20/15/15/10 %), 2 workers, 3 tenants, 4 driver threads, a 5 % WL-6 handler fault and two governance negatives. A run cannot pass unless: queue depth, RSS and handle samples were all measured (at least as many as the duration and the sampling interval imply), RSS covers the harness process and every descendant process (the venv `python.exe` is a launcher on Windows, so the spawned pid is not the worker), p95 rests on at least 100 samples overall and 20 per window, the WL-6 fault was injected at least once (only the handler's own injected faults count, not lock-conflict retries) and, for a complete envelope, at least 100 WL-6 slots ran. These minimum counts are harness evidence floors added by the harness; no locked threshold, duration, mix or profile value is changed. A missing measurement or backend fails the gate (`BLOCKED`/`FAIL`), never `0`. **Both findings stay open until a physical run**: no run exists at this harness, the fake-backend tests do not prove the monitoring against real workers, and `wl07-soak-c8e86ebef60e` and `wl07-soak-41ad330f8ef2` are runs of the earlier single-workload loop and keep that reading. The 3600 s run at the new harness has not been run (it needs RabbitMQ, Celery and PostgreSQL); the 14400 s soak stays NOT PROVEN.
