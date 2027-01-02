# DIST-SCALE-X — Parent qualification evidence (P7 / L9 dossier)

| Field | Value |
| --- | --- |
| **SAC** | `SAC-DIST-SCALE-X-v1` |
| **START_HEAD** | `ddb18890a216b0c51abc9e463efc31f73dcfe359` |
| **EXECUTION_SHA (P5/P6 physical)** | `9ac74ca3849013e729dbc8c893f64427ef588f94` |
| **AUDIT_BASELINE_SHA** | `6f4193fa9a06204b32fab76a9774511ef0a6ad72` |
| **Disposition** | **`CLOSED — OPERATOR SCOPED ACCEPTANCE`** @ [DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md](DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md) (2026-10-28) |
| **G-06** | Operator scoped acceptance — **no external Protocol 03 audit in repo** |
| **G-07** | `OPERATOR APPROVED — DIST-SCALE-X FORMAL PARENT CLOSURE (SCOPED — WL-7 4H DEFERRED)` |
| **WL-7 EXECUTION_SHA (1 h)** | `9a062322826de8444d430eed1556d7463a2cd2bf` |
| **G-06 handoff** | [DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md](DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md) |

## L9 exit matrix (16 rows) — T-L9-01

| ID | Requirement | Evidence | Phys | EXECUTION_SHA | Disp |
| --- | --- | --- | --- | --- | --- |
| 1 | WL-1..7 specs | [WL specs](DIST_SCALE_X_WORKLOAD_WL1_WL7_SPECS.md); WL-7 **1 h** soak | PG+Rabbit | `9a062322826de8444d430eed1556d7463a2cd2bf` | **PASS (SCOPED)** † 4 h deferred |
| 2 | Production adapters MB-1..5 | P2–P5 reuse + P6 | LKW+PG+Rabbit | Multiple cited | **ALREADY PROVEN** + P5/P6 slices |
| 3 | Multi-worker | P2 WL-1 | N≥2 | `ee5a8371…` | **ALREADY PROVEN** |
| 4 | Overload | P2/P3 | — | P2/P3 SHAs | **ALREADY PROVEN** |
| 5 | Retry storm | WL-6 | Rabbit M | `e6020efc3` | **ALREADY PROVEN** |
| 6 | Hot key | WL-3 | 4 proc | `8656fb7d8` | **ALREADY PROVEN** |
| 7 | Crash/restart | P4 G/H | PG | `f0c49fd3…` | **ALREADY PROVEN** |
| 8 | Partial failure | P4 F + P5 I | PG+HTTP | `f0c49fd3…` + `9ac74ca…` | **PASS** |
| 9 | Tenant stress | WL-2 K | multi-tenant | `8656fb7d8` | **ALREADY PROVEN** |
| 10 | Resource exhaustion L | P5 L + P3 reuse | admission | `9ac74ca…` | **PASS** |
| 11 | Soak M | WL-7 | mixed load **3600 s** | `9a062322826de8444d430eed1556d7463a2cd2bf` `wl07-soak-c8e86ebef60e` | **PASS (SCOPED)** — **1 h PROVEN**; **14400 s deferred non-blocking** |
| 12 | Chaos N | P6 matrix | seeded | `9ac74ca…` | **PASS** |
| 13 | Zero invariant violations | manifests | — | per run | **PASS** on accepted runs |
| 14 | Capacity envelope | [P7 capacity](DIST_SCALE_X_CAPACITY_ENVELOPE.md) | — | `9ac74ca…` | **PASS** (ENVELOPE_ONLY) |
| 15 | Failure envelope | [P7 failure](DIST_SCALE_X_FAILURE_ENVELOPE.md) | — | same | **PASS** (ENVELOPE_ONLY) |
| 16 | Blockers = 0 | this matrix | — | — | **PASS (SCOPED)** — no open implementation blockers |

**Note on row 4 (Overload), added 2027-01-02 by the ENTERPRISE CAMPAIGN.** The status cell is the record of its time and is not changed. It must be read with the later finding: the durable task queue has no admission limit, so rejection of work and producer backpressure at that queue are **NOT PROVEN** ([`PHYSICAL_DOCKER_RUN_20270101_PART6_OVERLOAD.md`](enterprise_campaign/ECS-S5-34/PHYSICAL_DOCKER_RUN_20270101_PART6_OVERLOAD.md), section "No admission limit"). The Operator accepted the missing limit as a limitation: OPD-150 in [`OPERATOR_DECISIONS_2026-12-26.md`](enterprise_campaign/OPERATOR_DECISIONS_2026-12-26.md), section 11. That acceptance is not a proof. Exit 4 as a whole is also **NOT PROVEN**: [`DIST_SCALE_X_PARENT_CLOSURE_CORRECTION_W6.md`](DIST_SCALE_X_PARENT_CLOSURE_CORRECTION_W6.md), row 4, excludes it from the accepted ceiling, and that correction controls where the two records differ. Do not cite the `ALREADY PROVEN` cell as the current status.

## Proof bundle index (T-L9-02)

| Class | Location |
| --- | --- |
| Session logs | `.tmp/session/dist-scale-x-p5-l9/` |
| F02 manifests | `.tmp/proof/dist-scale-x/<run_id>/` |
| P5 provenance | [DIST_SCALE_X_P5_PHYSICAL_PROVENANCE.md](DIST_SCALE_X_P5_PHYSICAL_PROVENANCE.md) |
| P6 provenance | [DIST_SCALE_X_P6_PHYSICAL_PROVENANCE.md](DIST_SCALE_X_P6_PHYSICAL_PROVENANCE.md) |
| P7 reconciliation | [DIST_SCALE_X_P7_READINESS_RECONCILIATION.md](DIST_SCALE_X_P7_READINESS_RECONCILIATION.md) |
| L9 G-06 handoff | [DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md](DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md) |
| WL-7 deferral | [DIST_SCALE_X_WL7_PHYSICAL_DEFERRAL_RECORD.md](DIST_SCALE_X_WL7_PHYSICAL_DEFERRAL_RECORD.md) |

## T-L9-03

† **Operator envelope amendment + 4 h deferral:** full **14400 s** WL-7 soak **NOT PROVEN** — [DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md](DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md); substitute **3600 s** @ [DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md](DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md). Manifest: `.tmp/proof/dist-scale-x/wl07-soak-c8e86ebef60e/`.

**Parent @ publication:** **`CLOSED — OPERATOR SCOPED ACCEPTANCE`** — no global FRZ PASS; no EBH-5 entered.

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F4) The earlier `AUDIT_BASELINE_SHA` pins `1786a7fc762360dfa90c9ac7eddf2ae30c0c4327` and `6f4193fa9a06204b32fab76a9774511ef0a6ad72` do not contain every record cited today (for example `DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md`). `f3ae49ef4170dfcb3452483bccac1096dfdc1bcf` contains the handoff, parent evidence, reconciliation, checklist, amendment and both deferral records. It is a document baseline only, not a new execution SHA: physical evidence stays bound to its own execution SHAs, and these correction notes are newer than that commit.
- (F2, F3) Run `wl07-soak-c8e86ebef60e` executed single-tenant, single-thread PostgreSQL checkpoint writes only (about 10% of counted operations were read slots that wrote nothing). It did not exercise the locked WL-1/3/4/5/6 mix, two workers, three tenants, RabbitMQ, HTTP, a hot key or governance negatives, whatever its `fault_description` says. Queue depth was not sampled, the p95 comes from four samples, and `rss_slope_per_sample=0.0` should be read as not measured.
- (F1) The cited P6 and P4 manifests are rejected by the program's own validator, so they do not support the zero-invariant-violation statement. The harness now refuses to write such a manifest; new evidence needs a physical rerun.

## Correction notes 2 (2026-12-12, ECS-S5-34 DIST2)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md) and [DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md). No qualification status is changed and no PASS is granted here; historical text and manifests are not edited; re-review is pending. Disposition of every finding: [DIST_SCALE_X_FINDING_DISPOSITION.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_FINDING_DISPOSITION.md).

- (F2, F3) State of the code, not of the evidence, and only what the code guarantees. The WL-7 harness (`wl_07_soak_mixed_load.py`, `wl07_profile.py`, `wl07_backends.py`, `wl07_monitoring.py`) is written to the locked mix (WL-1/3/4/5/6 at 40/20/15/15/10 %), 2 workers, 3 tenants, 4 driver threads, a 5 % WL-6 handler fault and two governance negatives. A run cannot pass unless: queue depth, RSS and handle samples were all measured (at least as many as the duration and the sampling interval imply), RSS covers the harness process and every descendant process (the venv `python.exe` is a launcher on Windows, so the spawned pid is not the worker), p95 rests on at least 100 samples overall and 20 per window, the WL-6 fault was injected at least once (only the handler's own injected faults count, not lock-conflict retries) and, for a complete envelope, at least 100 WL-6 slots ran. These minimum counts are harness evidence floors added by the harness; no locked threshold, duration, mix or profile value is changed. A missing measurement or backend fails the gate (`BLOCKED`/`FAIL`), never `0`. **Both findings stay open until a physical run**: no run exists at this harness, the fake-backend tests do not prove the monitoring against real workers, and `wl07-soak-c8e86ebef60e` and `wl07-soak-41ad330f8ef2` are runs of the earlier single-workload loop and keep that reading. The 3600 s run at the new harness has not been run (it needs RabbitMQ, Celery and PostgreSQL); the 14400 s soak stays NOT PROVEN.
- (F5, rows 7 and 8) valid F02 manifests for the crash and restart harness now exist, but not for the runs cited here. `p4-g-g-01` to `p4-g-g-06` and `p4-h-restart-4415dcff1a9e` (all `PASS`, accepted by `load_and_validate_manifest_file`, code SHA `4cc2afcb9f384ca3ab8a3b541b22d408307167a2`) are committed under `enterprise_campaign/ECS-S5-34/evidence_dist_physical_20261212/manifests/` with digests in `SHA256SUMS.txt`. They come from **native PostgreSQL 17.6 on Windows, without Docker, RabbitMQ or Celery: out of the locked profile** (locked: Docker `postgresql:16.6` + `rabbitmq:3.13-management`). The manifests themselves do not name the server (the P4 environment definition is unchanged); the run record does. They are new evidence, not a replacement for `p4-a-20261027-094853` and `p4-a-20261027-091225`, which still hold only `run.log` and have **no manifest**. Rows 7 and 8 are therefore bound as follows: row 7 (G/H crash and restart) has no manifest for the cited runs and has out-of-profile manifests at `4cc2afcb9`; row 8 is split: the P4 F half (PostgreSQL pause, `docker pause`) has **no manifest**, because Docker was not available; the P5 I half has local, uncommitted manifests `p5-i-pg-4505025d49b1` and `p5-i-rabbit-44661d76496e` at code SHA `9ac74ca38`, which are subject to review findings F7 and F8 (harness since corrected, no rerun) and were not rerun on 2026-12-12 (no new run exists). The cited statuses are not changed by this note.
