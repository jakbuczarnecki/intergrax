# ECS-S5-34: physical run on local Docker, part 6, supplementary sustained overload (2027-01-01)

This record sets no qualification status, no finding disposition and no `PASS`. Part 5 and earlier records are unchanged. An independent review decides what the run shows.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-P2S.

One supplementary test was added and run once: **1 passed**, 0 failed, 507.01 s, one attempt. It is not the locked P2 dimension C step. The locked test, its thresholds (`DIST_SCALE_X_THRESHOLD_LOCK_RECORD.md`) and its assertions are unchanged. The WL-7, P6 and whole P2 batches were not run.

## Revision and environment

- Code under test: `ba753f2aa7a0d0402be2ebf5b4ea98dff865e3cb`, clean committed tree; the manifest carries this `code_sha`.
- Product code is identical to `890947182be8097405b0933fee990ae1d91719e0`: `git diff --stat 890947182be8097405b0933fee990ae1d91719e0 HEAD -- intergrax agents applications` prints nothing.
- Local Windows host. Containers `intergrax-postgresql` and `intergrax-rabbitmq` were already running; nothing was pulled or recreated, no other container was touched. RabbitMQ is checked by the infrastructure gate only; this test sends nothing through it.
- `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset; the manifest says `ACTUAL RUN ENVIRONMENT NOT DECLARED`.
- Host load was not controlled: CPU 71 % before and after, free RAM 9705 MB before and 12723 MB after (`logs/load.log`). No other run of this item ran beside it.

## Test

`tests/qualification/dist_scale_x/test_dist_scale_x_p2_sustained_overload.py`, two OS worker processes, PostgreSQL document store, own schema (dropped afterwards).

1. 3600 tasks were queued for one tenant, then the workers were started. After a 10 s warm-up, completions were counted over 61.7 s with a depth sample about every 2 s; nothing was offered in that time. The test asserts that the backlog never reached zero. Then the queue was emptied.
2. The repaired generator (`run_rate_controlled_overload_step`, called unchanged) offered 1.5 times that capacity for 60 s to another tenant. The 12 % band on the offered rate is the locked one.
3. The margins were committed before the run, in the revision above: at least 1/6 of the offered tasks waiting when offering ends, and a rise of at least 5/72 of the offered count from the first to the centred sixth of the depth samples and again to the last sixth. The reasoning is in the test file.

The three unit tests of the evaluation (growing backlog passes, the part 5 plateau fails, a queue that does not drain fails) need no Docker. Together with the four files named in the item they gave 112 passed, the physical test deselected (`logs/p2s-unit.log`); this ran before the file was reformatted by the formatter.

## Figures

| Figure | Value |
| --- | --- |
| Saturated capacity, two workers | 11.383/s (depth 3587 to 2885 in 61.67 s) |
| Target (1.5x) | 17.074/s |
| Offered | 17.011/s: 1022 tasks in 60.078 s, 337 ticks, at most 7 in one tick |
| Waiting when offering ended (last depth sample, also the largest) | 471 |
| Completed when offering ended (1022 minus 471) | 551, which is 9.17/s |
| Depth read after the step had read all statuses | 421 |
| Drain time after offering ended (upper bound) / limit | 44.11 s / 179.57 s |
| Depth after drain | 0 |
| Task rows / `SUCCEEDED` / `FAILED` | 1022 / 1022 / 0 |
| Task rows with `attempts` equal to 1 | 1022 |

Depth over six equal slices of the samples (slices by tick count, not by time; a tick was 178 ms on average):

| Slice | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Mean depth | 31.2 | 98.4 | 168.6 | 269.8 | 348.4 | 429.2 |
| Lowest / highest | 0 / 63 | 64 / 132 | 133 / 224 | 227 / 305 | 307 / 386 | 388 / 471 |

The centred sixth has mean depth 219.6. The rises asserted are 31.2 to 219.6 and 219.6 to 429.2, each against a floor of 71. The backlog grew through the whole step, unlike part 5.

During offering the workers completed 9.17/s, less than the 11.38/s measured with nothing being offered. The generator's enqueues and its depth count on every tick use the same database at the same time; how much of the difference that explains was not measured. The offered rate was therefore about 1.85 times what the workers completed during the step.

During offering the enqueue raised no error (an exception would have failed the test), both workers were alive after offering, during the drain and at the end, and no submitted task is missing.

## No admission limit

`DocumentStoreTaskQueue.enqueue` (`intergrax/queueing/providers/document_store/document_store_task_queue.py:547-619`) checks the tenant id and the idempotency key, writes the index row and the task row, and returns. It has no count, depth or rate check and no rejection for a full queue. The backlog is therefore bounded by the offered load (and by storage), not by the queue. This run shows that a growing backlog is accepted and later drained; it does not show backpressure on the producer.

## Comparison with the locked step

The locked step's rate called "sustainable" in part 5 was 8.089/s (closed loop, at most 2 in flight), and its target 12.133/s. The saturated capacity here is 11.383/s, 1.41 times that rate, so the part 5 target was only about 1.07 times the capacity measured here. The two figures come from different runs on a host with uncontrolled load (CPU 41 % before part 5, 71 % before this run), so the ratios are indicative, not a measured comparison.

## What stays unproven

- Handler invocations were not counted: the worker handler records nothing. `attempts` equal to 1 shows that each row was claimed once, not that the handler ran exactly once.
- One run, one step of 60 s, one tenant offered. No longer overload, no repetition, no crash or restart during overload.
- No limit of the backlog, and no behaviour at storage or memory exhaustion.
- Latency and memory use were not measured.
- Capacity was measured without concurrent offering, at a backlog of 2885 to 3587 tasks.

## Evidence

`evidence_dist_docker_20270101_part6_overload/`: logs (paths and user name redacted), the manifest (byte copy), `SHA256SUMS.txt` (digests of the committed bytes). `capacity.json` and `overload_accounting.json` are written by the test itself. Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths.

After this record was written, `test_dist_scale_x_review_defects.py` (it reads committed files) was run once more before commit (`logs/p2s-review-defects.log`).
