# DIST-SCALE-X — Failure envelope (P7)

> **Pre-D7 envelope** (DP-62, EQOA-A5-009): recorded before PDC-X D7; it does not describe the product after D7.

| Field | Value |
| --- | --- |
| **Mode** | `ENVELOPE_ONLY` |
| **SAC** | `SAC-DIST-SCALE-X-v1` §3.1 automatic FAIL invariants |

## In-scope failure classes (closed-world)

| Class | Qual path | Expected behavior |
| --- | --- | --- |
| Broker unavailable | P5 I-01 | Bounded outage; recovery after `docker start` |
| PG unavailable | P5 I-02, P4 WL-5 | Typed errors / fail-closed; no tenant bleed |
| Worker crash | P4 G, P6 N-01 | Durable state; reclaim work |
| Event store deny | P4 F, P6 N-05 | Fail-closed append |
| Admission saturation | P5 L | `DependencyConcurrencyExceededError` (REJECT) |
| Retry storm | P3 WL-6 | Bounded amplification (cited SHA) |

## Explicit N/A (with evidence)

| ID | Mechanism |
| --- | --- |
| I-NA-01 | Consensus / WAN partition tolerance |
| I-06 | Redis KV partition @ default LKW qual topology |

## Out of scope / forbidden chaos (G-04)

Volume delete, shared production stop, host-wide network cut, live vendor sandboxes without OD.

## WL-7 soak failure signals (M)

Monitor: RSS slope samples, p95 latency samples, error_count, `soak_complete_envelope` in manifest. **Exit 11** requires 14400 s run with `soak_complete_envelope=1`.

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F13) The 14400 s requirement stated above for exit 11 is the original lock. The 1 h amendment ([DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md](DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md)) substitutes 3600 s for scoped acceptance; 14400 s stays NOT PROVEN.
- (F2, F3) Run `wl07-soak-c8e86ebef60e` executed single-tenant, single-thread PostgreSQL checkpoint writes only (about 10% of counted operations were read slots that wrote nothing). It did not exercise the locked WL-1/3/4/5/6 mix, two workers, three tenants, RabbitMQ, HTTP, a hot key or governance negatives, whatever its `fault_description` says. Queue depth was not sampled, the p95 comes from four samples, and `rss_slope_per_sample=0.0` should be read as not measured.
