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
