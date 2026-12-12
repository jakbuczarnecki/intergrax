# DIST-SCALE-X — Dimension G Evidence (P4-A)

| Field | Value |
| --- | --- |
| **START_HEAD** | `50838f077a70d35abb527fc4a499416f5971f1b0` |
| **IMPLEMENTATION_SHA** | `f0c49fd3cff8c00fef096e4db96f7ddcf07c9845` |
| **EXECUTION_SHA** | `f0c49fd3cff8c00fef096e4db96f7ddcf07c9845` |
| **run_id** | `p4-a-20261027-094853` |
| **Envelope** | `DIST-SCALE-X-ENVELOPE-P4-v1` |
| **Disposition** | **DIST-SCALE-X P4-A — CLOSED / INDEPENDENTLY ACCEPTED (SCOPED)** — [DIST_SCALE_X_P4_FORMAL_CLOSURE_RECONCILIATION.md](DIST_SCALE_X_P4_FORMAL_CLOSURE_RECONCILIATION.md) |

## Harness

- `p4_staged_persistence.py` — production ports through F01→F03→F07→F09 boundaries.
- `p4_crash_worker.py` — reach boundary, write `state.json`, sync marker, await kill.
- `p4_pg_state_inspection.py` — independent-process PostgreSQL assertions.
- `p4_physical_crash.py` — SIGKILL + `assert_boundary_snapshot` per boundary.

## Executed scenarios @ EXECUTION_SHA

| ID | Status | Observation |
| --- | --- | --- |
| **G-01…G-06** staged + kill + PG inspect | **PASS** | `p4_physical_crash.py` @ `p4-a-20261027-094853` batch |
| **H** SIGKILL @ G-06 + recovery | **PASS** | `p4_physical_restart.py` in same batch |

## Residual

None for dimension **G** @ `EXECUTION_SHA` on qual PostgreSQL used for this run.

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F5) Runs `p4-a-20261027-094853` and `p4-a-20261027-091225` hold only `run.log`; there is no F02 manifest for them. The G and H harness now writes one after its assertions; a rerun on PostgreSQL is required to produce it.

## Correction notes 2 (2026-12-12, ECS-S5-34 DIST2)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md) and [DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md). No qualification status is changed and no PASS is granted here; historical text and manifests are not edited; re-review is pending. Disposition of every finding: [DIST_SCALE_X_FINDING_DISPOSITION.md](enterprise_campaign/ECS-S5-34/DIST_SCALE_X_FINDING_DISPOSITION.md).

- (F5) Update to the note above: valid F02 manifests for the crash and restart harness now exist, but not for the runs cited here. `p4-g-g-01` to `p4-g-g-06` and `p4-h-restart-4415dcff1a9e` (all `PASS`, accepted by `load_and_validate_manifest_file`, code SHA `4cc2afcb9f384ca3ab8a3b541b22d408307167a2`) are committed under `enterprise_campaign/ECS-S5-34/evidence_dist_physical_20261212/manifests/` with digests in `SHA256SUMS.txt`. They come from **native PostgreSQL 17.6 on Windows, without Docker, RabbitMQ or Celery: out of the locked profile** (locked: Docker `postgresql:16.6` + `rabbitmq:3.13-management`). The manifests themselves do not name the server (the P4 environment definition is unchanged); the run record does. They are new evidence, not a replacement for `p4-a-20261027-094853` and `p4-a-20261027-091225`, which still hold only `run.log` and have **no manifest**. Rows 7 and 8 are therefore bound as follows: row 7 (G/H crash and restart) has no manifest for the cited runs and has out-of-profile manifests at `4cc2afcb9`; row 8 is split: the P4 F half (PostgreSQL pause, `docker pause`) has **no manifest**, because Docker was not available; the P5 I half has local, uncommitted manifests `p5-i-pg-4505025d49b1` and `p5-i-rabbit-44661d76496e` at code SHA `9ac74ca38`, which are subject to review findings F7 and F8 (harness since corrected, no rerun) and were not rerun on 2026-12-12 (no new run exists). The cited statuses are not changed by this note.
