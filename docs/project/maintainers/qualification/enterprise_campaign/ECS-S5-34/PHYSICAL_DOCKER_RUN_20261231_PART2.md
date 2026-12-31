# ECS-S5-34: physical run on local Docker, part 2 (2026-12-31)

This record sets no qualification status, no finding disposition and no `PASS`. Part 1 and earlier records are unchanged. An independent review decides what the runs show.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-DK2. Consent: OPD-140.

Rerun of the batches affected by the three repairs recorded in `../ECS-S5-42/`: `PG_CONNECTION_REUSE_RECORD.md`, `PG_CHECKPOINT_SCHEMA_RECORD.md`, `RABBITMQ_RECONNECT_RECORD.md`. WL-7 was not started.

## Revision and environment

- Code under test: `878edcfddc5cf5fdff3d91b46d9d438fcfb1c3dc`. Clean committed tree for every run; every manifest carries this `code_sha`.
- No product code, test or harness file was changed for this run. `tests/qualification/dist_scale_x` and `testing_support` are the same as in part 1.
- Same containers, images, host and commands as part 1 (PostgreSQL 16.6, checked with `show server_version`; images `postgres:16.6` and `rabbitmq:3.13-management`). Containers were not recreated; the database keeps the data of part 1. Nothing was pulled. Both containers are left running.
- `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset.

## Results

One run each, one after another, in the order of the table. No run was repeated, refused or timed out. Before each run no `run_qual_wave` process was found and at least 3 GB RAM was free. CPU and free RAM are samples taken just before and just after the run, not an average over it.

| Batch | Part 1 (`b2ffb31304`) | Part 2 (`878edcfddc`) | Counts in part 2 (tests inside batches) | Duration | CPU before / after | Free RAM MB before / after |
| --- | --- | --- | --- | --- | --- | --- |
| P3 | RED (`wl_03`) | passed | 10 passed, 0 failed, 0 skipped | 1421.6 s | 99 / 100 % | 5368 / 3872 |
| pg-runtime | RED (started marker) | passed | 37 passed | 40.8 s | 100 / 100 % | 5619 / 4040 |
| P5 | RED (RabbitMQ outage), stopped at the first target | **NOT RUN, not a pass** (batch skips) | 4 passed, 0 failed, **5 skipped** | 174.5 s | 100 / 100 % | 6103 / 7775 |
| P6 chaos | RED (N-03) | passed | 4 passed (N-01, N-02, N-03, N-05) | 169.1 s | 100 / 100 % | 12349 / 12453 |
| P2 | passed | passed | 38 passed | 1117.6 s | 100 / 100 % | 10508 / 7858 |
| P4 | passed | passed | 10 passed | 486.5 s | 99 / 57 % | 7916 / 9246 |
| tool-life PostgreSQL | passed | passed | 19 passed | 17.3 s | 100 / 100 % | 8723 / 7479 |
| partition concurrency | passed | passed | 5 passed | 4.7 s | 100 / 100 % | 6772 / 6916 |
| p5b (J and resource exhaustion, run alone) | 2 passed, 5 skipped | not run alone | covered by P5 above | - | - | - |

- P5 now runs all three targets: `p5_network_unavailable.py` 2 passed (PostgreSQL pause and RabbitMQ outage), `p5_j_evidence_contract.py` 1 passed and 5 skipped (J-01, J-02, J-04, J-07, J-08), `p5_resource_exhaustion.py` 1 passed. No part 1 failure remains in it.
- The five J items are the same as in part 1. Their code, and the four cited workload files, did not change since part 1, so the stale citations of part 1 (R-J-REUSE-STALE) still apply by that comparison; this run's log does not print the inner skip reason. `p5b` was not run separately because its code did not change.
- No test is red.

## Connections and load

`logs/load.log` also records `pg_stat_database.sessions` and the number of sockets for port 5434 in `TIME_WAIT` before and after each run.

- P3, which failed in part 1 with port exhaustion, added 307 sessions.
- P4 added 12983 sessions in about 8.5 minutes and left 5164 sockets in `TIME_WAIT`. P4 passed. The connection reuse covers the document store only (see the reuse record); which callers opened these sessions was not measured. This is relevant to the one-hour WL-7 soak; whether it affects it is not known.

## Claimed profile and manifests

31 manifests in `evidence_dist_docker_20261231_part2/manifests/`; `load_and_validate_manifest_file` raised no error for any; all records have `code_sha` `878edcfddc...`, disposition `PASS` as written by the harness, and no correctness violations. They are written only by tests that passed.

- No manifest says "out of locked profile".
- 22 of them (P2, P3, P5, P6) say: `local Windows; docker compose postgresql:16.6 + rabbitmq:3.13-management; ... PostgreSQL server version declared, not detected; ACTUAL RUN ENVIRONMENT NOT DECLARED (the harness does not detect it; the locked profile is only claimed, not verified; ...)`. So they claim the locked profile without verifying it. The server version above was checked outside the harness.
- Among them, the P3 (9) and P5 (5) envelopes are also marked `ENVELOPE_ONLY`, `NOT_LOCKED`.
- The 9 P4 manifests say `PostgreSQL M; 90/10 write/read; ENVELOPE_ONLY; NOT_LOCKED` and name no environment.
- `container_service_versions` is empty in every record, as in part 1.
- The 4 records with `workload_id` `WL-7` are the P6 chaos rows. They are not the soak.

## Evidence

`evidence_dist_docker_20261231_part2/`: logs (paths and user name redacted), manifests (byte copies), `SHA256SUMS.txt` (digests of the committed bytes). Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths.

## Not run

- WL-7 (`wl_07_soak_mixed_load.py`) and `test_dist_scale_x_p6_qualification_batch.py`, which drives it.
- The 4 h soak (not allowed; stays not proven).
