# DIST-SCALE-X — Dimension M Evidence (P6)

| Field | Value |
| --- | --- |
| **Envelope** | `DIST-SCALE-X-ENVELOPE-P6-v1` |

## WL-7 soak

| Item | Value |
| --- | --- |
| Test | `test_p6_wl07_mixed_soak_stability` |
| Original P6 lock | 14400 s — **NOT conducted** (see amendment) |
| **1 h substitute** | 3600 s — both `DIST_SCALE_X_WL7_DURATION_SECONDS` and `DIST_SCALE_X_WL7_MIN_ENVELOPE_SECONDS` |

**Exit 11 (amendment path):** `soak_complete_envelope=1` @ **3600 s** — [DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md](DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md).

## Harness @ `9ac74ca…`

| run_id | duration_s | soak_complete_envelope | errors |
| --- | --- | --- | --- |
| `wl07-soak-41ad330f8ef2` | 120 | 0 | 0 |

## Physical 1 h substitute @ `9a062322826de8444d430eed1556d7463a2cd2bf`

| run_id | duration_s | soak_complete_envelope | errors |
| --- | --- | --- | --- |
| `wl07-soak-c8e86ebef60e` | 3600 | **1** | 0 |

Manifest: `.tmp/proof/dist-scale-x/wl07-soak-c8e86ebef60e/`. **4 h NOT PROVEN.**

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F2, F3) Run `wl07-soak-c8e86ebef60e` executed single-tenant, single-thread PostgreSQL checkpoint writes only (about 10% of counted operations were read slots that wrote nothing). It did not exercise the locked WL-1/3/4/5/6 mix, two workers, three tenants, RabbitMQ, HTTP, a hot key or governance negatives, whatever its `fault_description` says. Queue depth was not sampled, the p95 comes from four samples, and `rss_slope_per_sample=0.0` should be read as not measured.
- (F1) The cited P6 and P4 manifests are rejected by the program's own validator, so they do not support the zero-invariant-violation statement. The harness now refuses to write such a manifest; new evidence needs a physical rerun.

## Correction notes 2 (2026-12-12, ECS-S5-34 DIST2)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md) and [DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md). No qualification status is changed and no PASS is granted here; historical text and manifests are not edited; re-review is pending. Disposition of every finding: [DIST_SCALE_X_FINDING_DISPOSITION.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_FINDING_DISPOSITION.md).

- (F2, F3) State of the code, not of the evidence, and only what the code guarantees. The WL-7 harness (`wl_07_soak_mixed_load.py`, `wl07_profile.py`, `wl07_backends.py`, `wl07_monitoring.py`) is written to the locked mix (WL-1/3/4/5/6 at 40/20/15/15/10 %), 2 workers, 3 tenants, 4 driver threads, a 5 % WL-6 handler fault and two governance negatives. A run cannot pass unless: queue depth, RSS and handle samples were all measured (at least as many as the duration and the sampling interval imply), RSS covers the harness process and every descendant process (the venv `python.exe` is a launcher on Windows, so the spawned pid is not the worker), p95 rests on at least 100 samples overall and 20 per window, the WL-6 fault was injected at least once (only the handler's own injected faults count, not lock-conflict retries) and, for a complete envelope, at least 100 WL-6 slots ran. These minimum counts are harness evidence floors added by the harness; no locked threshold, duration, mix or profile value is changed. A missing measurement or backend fails the gate (`BLOCKED`/`FAIL`), never `0`. **Both findings stay open until a physical run**: no run exists at this harness, the fake-backend tests do not prove the monitoring against real workers, and `wl07-soak-c8e86ebef60e` and `wl07-soak-41ad330f8ef2` are runs of the earlier single-workload loop and keep that reading. The 3600 s run at the new harness has not been run (it needs RabbitMQ, Celery and PostgreSQL); the 14400 s soak stays NOT PROVEN.
