# ECS-S5-34: physical run on local Docker, part 4 (2027-01-01)

This record sets no qualification status, no finding disposition and no `PASS`. Parts 1 to 3 and earlier records are unchanged. An independent review decides what the runs show.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-DK4.

The batches were run once at one revision, because the code under parts 2 (`878edcfddc`) and 3 (`3edb225a0a`) has changed since: the RabbitMQ worker, the resilience boundary, the governance audit sink and the PostgreSQL document store. **One batch is red: P2.**

## Revision and environment

- Code under test: `890947182be8097405b0933fee990ae1d91719e0`. Clean committed tree for every run; every manifest carries this `code_sha`.
- No product code, test or harness file was changed.
- Local Windows host, Python 3.12.11. Containers `intergrax-postgresql` (`postgres:16.6`, `show server_version` 16.6) and `intergrax-rabbitmq` (`rabbitmq:3.13-management`). They were not recreated and the database keeps earlier data. Nothing was pulled. P5 and P6 pause or stop them; both were running after those batches and are left running. No other container was touched.
- `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset.
- Other projects' processes run on this host. Load was not controlled.

## Results

One run of each batch, one after another, in the order of the table. No batch was repeated, refused or timed out. CPU and free RAM are samples just before and just after the run, not an average over it.

| Batch | Parts 2 and 3 | Part 4 (`890947182b`) | Tests inside batches in part 4 | Duration | CPU before / after | Free RAM MB before / after |
| --- | --- | --- | --- | --- | --- | --- |
| P3 | part 2: 10 passed | passed | 10 passed, 0 failed, 0 skipped | 1402.72 s | 72 / 42 % | 10525 / 10582 |
| pg-runtime | part 2: 37 passed | passed | 37 passed, 0 failed, 0 skipped | 18.41 s | 87 / 36 % | 11988 / 14229 |
| P5 | part 2: 4 passed, 5 skipped; part 3: 9 passed | passed | 9 passed, 0 failed, 0 skipped | 147.08 s | 68 / 90 % | 12242 / 9572 |
| P6 chaos | part 2: 4 passed | passed | 4 passed (N-01, N-02, N-03, N-05) | 141.13 s | 79 / 77 % | 9520 / 11165 |
| P2 | part 2: 38 passed | **RED** | **37 passed, 1 failed**, 0 skipped | 1093.76 s | 68 / 100 % | 13175 / 7840 |
| P4 | part 2: 10 passed | passed | 10 passed, 0 failed, 0 skipped | 434.48 s | 93 / 76 % | 11758 / 13200 |
| tool-life PostgreSQL | part 2: 19 passed | passed | 19 passed, 0 failed, 0 skipped | 13.19 s | 10 / 80 % | 13947 / 14407 |
| partition concurrency | part 2: 5 passed | passed | 5 passed, 0 failed, 0 skipped | 2.59 s | 68 / 34 % | 14549 / 14474 |
| live (new in this part) | not run | passed | 13 passed, 0 failed, 0 skipped (7 RabbitMQ settlement, 6 PostgreSQL document store query) | 60.34 s | 51 / 36 % | 15090 / 15176 |

The live batch is `tests/integration/queueing/providers/test_rabbitmq_settlement_live.py` and `tests/integration/integrations/providers/document_store/test_postgresql_document_store_query_live.py`.

## P2 red

Failed test: `test_p2_dim_c_backpressure_bounded_overload_step`.

```text
offered rate outside 1.5x tolerance: target=7.983/s actual=6.000/s band=[7.025,8.941]
```

The test measures the sustainable rate (completed work with two workers), sets the target to 1.5 times that rate, and offers tasks for 60 s from one thread. Each generator tick enqueues its planned tasks (at most one when the target is under 10/s), counts every pending or running task by reading the whole partition, then sleeps 0.1 s. The plan assumes a tick takes 0.1 s. A longer tick lowers the offered rate.

| Run | Code | Sustainable | Target | Offered | Result |
| --- | --- | --- | --- | --- | --- |
| part 1 | `b2ffb31304` | 2.13/s | 3.19/s | 3.20/s | passed |
| part 2 | `878edcfddc` | 3.69/s | 5.54/s | 5.53/s | passed |
| part 4, batch | `890947182b` | 5.32/s | 7.98/s | 6.00/s | **failed** |
| part 4, diagnostic | `890947182b` | 7.59/s | 11.39/s | 8.27/s | failed |

The diagnostic run is the single red test, run once more after batch 9. It does not replace the batch result: **P2 stays red.** In the batch run 360 tasks in 60 s means about 167 ms per tick; in the diagnostic run about 146 ms.

### Measurement

Scratch measurement, not a test and not evidence of a batch: `logs/measure.py.txt`, `logs/measure.sh.txt`, `logs/measure.log`. Same containers, a new schema for every part of every run, no batch running beside it. Four runs, alternating: A is the current code, B is the part 2 code (`878edcfddc`, exported with `git archive`; `logs/measure.log` prints which `intergrax` and test files were imported).

Median milliseconds with no workers, 20 samples each, by number of tasks in the partition:

| Operation and size | A1 | B1 | A2 | B2 |
| --- | --- | --- | --- | --- |
| pending count, 0 | 4.0 | 3.6 | 2.7 | 3.1 |
| pending count, 100 | 6.6 | 6.0 | 5.8 | 5.3 |
| pending count, 250 | 9.4 | 9.0 | 9.1 | 9.6 |
| pending count, 500 | 14.4 | 14.4 | 16.4 | 17.6 |
| enqueue, 0 | 14.0 | 12.2 | 8.0 | 8.2 |
| enqueue, 100 | 11.3 | 10.7 | 7.5 | 8.3 |
| enqueue, 250 | 9.9 | 18.8 | 7.8 | 8.2 |
| enqueue, 500 | 9.9 | 12.4 | 8.3 | 10.5 |

The test's own 60 s generator loop with its two workers, sustainable rate fixed at 5.322/s (target 7.983/s, as in the red batch run). "Preload" is the number of tasks put in the partition and completed by the workers before the step.

| Run | Preload | Ticks | Tick ms (mean) | Offered | Completed of offered | Count median ms | Enqueue median ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 486 | 123.5 | 7.98/s | 479 / 479 | 10.3 | 11.5 |
| B1 | 0 | 417 | 143.9 | 6.95/s | 312 / 417 | 15.1 | 18.3 |
| A2 | 0 | 504 | 119.0 | 7.98/s | 479 / 479 | 9.4 | 9.2 |
| B2 | 0 | 487 | 123.2 | 7.98/s | 479 / 479 | 10.9 | 11.2 |
| A1 | 500 | 451 | 133.0 | 7.52/s | 451 / 451 | 21.7 | 9.1 |
| B1 | 500 | 409 | 146.7 | 6.82/s | 333 / 409 | 27.4 | 12.3 |
| A2 | 500 | 454 | 132.2 | 7.57/s | 454 / 454 | 21.7 | 9.3 |
| B2 | 500 | 413 | 145.3 | 6.88/s | 333 / 413 | 27.0 | 12.1 |

### Conclusion

**Generator ceiling.** The test's single-threaded generator cannot offer the rate it asks for once the workers are fast enough.

- In these alternating runs, enqueue and pending count at the current revision were not slower than at the part 2 revision.
- The measured sustainable rate rose from 3.69/s (part 2) to 5.32/s and 7.59/s here, so the target rose with it.
- A tick cannot be shorter than the 0.1 s sleep plus one enqueue and one full count. Measured ticks were 119 to 147 ms, which is about 6.8 to 8.4 ticks a second. At the diagnostic target of 11.39/s the band needs at least 518 ticks in 60 s, about 116 ms a tick.
- Not explained: why the ticks of the red batch run (about 167 ms) were longer than any measured here. The load during that run was sampled only before and after it.

Nothing was repaired.

## Connections and load

`logs/load.log` records `pg_stat_database.sessions` and sockets for port 5434 in `TIME_WAIT` before and after each run.

- P3 added 303 sessions.
- P4 added 15120 sessions in about 7.5 minutes and left 5904 sockets in `TIME_WAIT` (part 2: 12983 and 5164). P4 passed. Which callers opened the sessions was not measured.

## Claimed profile and manifests

30 manifests in `evidence_dist_docker_20270101_part4/manifests/`, byte copies. `load_and_validate_manifest_file` raised no error for any; all records have `code_sha` `890947182b...`, disposition `PASS` as written by the harness, and no correctness violations. They are written only by tests that passed, so the red test wrote none (part 2 had 31, including its `dim-c`).

- 21 of them (P2, P3, P5, P6) say `ACTUAL RUN ENVIRONMENT NOT DECLARED`: they claim the locked profile `local Windows; docker compose postgresql:16.6 + rabbitmq:3.13-management` without detecting or verifying it. The server version above was checked outside the harness.
- The P3 and P5 envelopes are also marked `ENVELOPE_ONLY`, `NOT_LOCKED`.
- The 9 P4 manifests say `PostgreSQL M; 90/10 write/read; ENVELOPE_ONLY; NOT_LOCKED` and name no environment.
- `container_service_versions` is empty in every record.
- The 4 records with `workload_id` `WL-7` are the P6 chaos rows. They are not the soak.

## What these runs supersede

For the changed code, these runs are newer than the same batches of part 2 (`878edcfddc`) and the P5 run of part 3 (`3edb225a0a`): P3, pg-runtime, P5, P6 chaos, P4, tool-life PostgreSQL and partition concurrency. The P2 pass of part 2 is at the older code; **there is no passing P2 batch at the current revision.** The live batch has no older part here. Part 1 was already followed by part 2.

The five J entries in P5 are reuse checks. Their citations still point to `878edcfddc` (part 3); they do not run the cited tests.

## Not run

- WL-7 (`wl_07_soak_mixed_load.py`) was **not repeated**. Its run (`PHYSICAL_DOCKER_RUN_20270101_WL7.md`) was at `6b01ef1c29`, and the resilience boundary, the audit sink and the PostgreSQL document store changed after it.
- `test_dist_scale_x_p6_qualification_batch.py`, which drives WL-7.
- The 4 h soak (stays not proven).
- `p5b` was not run separately.

## Evidence

`evidence_dist_docker_20270101_part4/`: logs (paths and user name redacted), manifests (byte copies), `SHA256SUMS.txt` (digests of the committed bytes). Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths.

The checker tests that read manifests, `tests/qualification/dist_scale_x/test_dist_scale_x_review_defects.py`, were run once after this record was written, before commit: 76 passed (`logs/dk4-review-defects.log`).
