# ECS-S5-34: physical run on local Docker, part 5, P2 only (2027-01-01)

This record sets no qualification status, no finding disposition and no `PASS`. Part 4 and earlier records are unchanged. An independent review decides what the run shows.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-P2G.

The P2 load generator was repaired (test harness only) and the P2 batch was run once: **1 passed** (the consolidated batch), with 38 tests inside it passed, 0 failed, 0 skipped. **In that run the overload step did not keep overloading the queue** (see "Did the backlog grow").

P2 of part 4 **stays red** at its revision `890947182b`. This run does not change that result.

## Revision and environment

- Code under test: `b0ce29fc4a32ac9cc516a4d217126cb2e2a5ab6a`. Clean committed tree; every manifest carries this `code_sha`.
- Product code is identical to `890947182be8097405b0933fee990ae1d91719e0`: `git diff --stat 890947182be8097405b0933fee990ae1d91719e0 HEAD -- intergrax agents applications` prints nothing.
- `git diff --stat 890947182be8097405b0933fee990ae1d91719e0 HEAD -- tests`:

```text
 .../dist_scale_x/p2_dim_c_overload.py              |  25 +++--
 .../test_dist_scale_x_p2_l3_l4_qualification.py    |   2 +
 .../test_dist_scale_x_p2_overload_generator.py     | 119 +++++++++++++++++++++
 3 files changed, 135 insertions(+), 11 deletions(-)
```

- Local Windows host, Python 3.12.11. Containers `intergrax-postgresql` (`postgres:16.6`, `show server_version` 16.6) and `intergrax-rabbitmq` (`rabbitmq:3.13-management`). They were not recreated, nothing was pulled, both are left running. No other container was touched.
- `DIST_SCALE_X_ACTUAL_ENV_LABEL` was unset.
- Other projects' processes run on this host. Load was not controlled. No other run of this item ran beside the batch.

## Generator change

Cause, measured in part 4: the generator planned a fixed number of tasks per tick and assumed a tick lasts 0.1 s. A tick lasts 0.1 s plus the enqueue and a full partition count, and missed ticks were never made up.

`tests/qualification/dist_scale_x/p2_dim_c_overload.py`:

- Each tick enqueues what is due by elapsed time (`elapsed * target_rate`, capped at the planned total) minus what was submitted. Still one thread, one depth sample per tick, the same pause. No task is enqueued after the step deadline.
- `actual_offered_per_sec` is submitted divided by the measured duration of the offering loop, not by the nominal duration.
- New accounting fields `offering_elapsed_seconds` and `max_tick_batch` (the largest number of tasks sent in one tick). The dim C manifest now carries both.
- An unused `import uuid` was removed and the imports were sorted (required by the pre-commit check).

A stall in the middle of the step followed by a catch-up burst still meets the rate check; `max_tick_batch` is where it shows. A stall that overruns the step lowers the reported rate.

**Limits not changed:** `OVERLOAD_OFFER_MULTIPLIER` 1.5, `OVERLOAD_RATE_TOLERANCE` 0.12, the step duration, the measurement of the sustainable rate, and every assertion. No product code changed.

Other batches of part 4 do not use this generator. `git grep -n "p2_dim_c_overload" -- '*.py'`:

```text
tests/qualification/dist_scale_x/test_dist_scale_x_p2_l3_l4_qualification.py:48:from tests.qualification.dist_scale_x.p2_dim_c_overload import (
tests/qualification/dist_scale_x/test_dist_scale_x_p2_overload_generator.py:11:from tests.qualification.dist_scale_x import p2_dim_c_overload as overload_module
```

The first is a P2 L3/L4 module; the second is the new unit test file.

## Unit tests (no Docker)

New file `test_dist_scale_x_p2_overload_generator.py` (fake queue, fake clock, 5 tests), written before the change.

Red on the old generator, 5 failed (`logs/p2g-red.log`). The first case, slow ticks:

```text
offered rate outside 1.5x tolerance: target=7.983/s actual=5.883/s band=[7.025,8.941]
```

The fast queue case failed on the old generator because 479 / 60 is 7.98333, above the target 7.983. The other three failed because the two new fields did not exist.

After the change, at the committed tree: 98 passed, being the new file, `test_dist_scale_x_review_defects.py` and `test_dist_scale_x_l2_evidence_contract_gates.py` (`logs/p2g-unit.log`).

## P2 result

| Batch | Result | Tests inside the batch | Duration | CPU before / after | Free RAM MB before / after |
| --- | --- | --- | --- | --- | --- |
| P2 (`p2g-p2`) | passed | 38 passed, 0 failed, 0 skipped | 1079.27 s | 41 / 13 % | 12714 / 12074 |

## Did the backlog grow

The figures of the overload step were written by a run-time reporting plugin outside the harness (`logs/p2g_report.py.txt`), which dumps the accounting the step returns (`logs/overload_accounting.json`). It changes no value.

| Figure | Value |
| --- | --- |
| Sustainable rate (closed loop, at most 2 in flight) | 8.089/s |
| Target (1.5x) | 12.133/s |
| Offered | 12.084/s: 726 tasks in 60.078 s, 361 ticks (166 ms mean), at most 6 in one tick |
| Completed when offering ended (726 minus the last depth sample) | 689, which is 11.47/s |
| Completed when the harness read the statuses, after the loop | 713 |
| Outstanding when the harness read the statuses | 13 |
| Queue depth (pending plus running) at start / middle / end of the step | 0 / 32 / 37 (ticks 1, 181 and 361) |
| Largest depth | 38 |

Depth over six equal slices of the step, about 10 s each:

| Slice | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Mean depth | 6.7 | 14.5 | 30.5 | 29.5 | 27.8 | 30.4 |
| Lowest / highest | 0 / 10 | 10 / 24 | 26 / 33 | 26 / 33 | 23 / 31 | 21 / 38 |

**Answer.** The backlog grew in about the first 20 to 25 seconds, to about 30 tasks, and then **stopped growing**. For the rest of the step it moved between 21 and 38 with no sustained rise, so the workers took tasks about as fast as they were offered. Over the whole step they completed 11.47/s against 12.08/s offered, about 1.4 times the "sustainable" rate. The largest backlog was 38 of 726 tasks, about 3 s of work at that completion rate.

So the run shows a bounded backlog that built up early, at an offered rate the workers afterwards kept up with. It does **not** show behaviour under a sustained overload. The measured "sustainable" rate is below what the two workers can complete under this load; why was not measured. `backlog_observed` in `assert_overload_acceptance` is met by one pending task, so the test passing does not show overload. The assertion was not changed.

`depth_before_drain` is 1 and not 37 because it is read after the status of all 726 tasks has been read, and the workers kept draining during that time.

## Manifests

4 manifests in `evidence_dist_docker_20270101_part5_p2/manifests/`, byte copies; `load_and_validate_manifest_file` raised no error for any. Disposition `PASS` there is what the harness writes for a passed test. All four say `ACTUAL RUN ENVIRONMENT NOT DECLARED` and have an empty `container_service_versions`.

## Evidence

`evidence_dist_docker_20270101_part5_p2/`: logs (paths and user name redacted), manifests (byte copies), `SHA256SUMS.txt` (digests of the committed bytes). Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths.

After this record was written, `test_dist_scale_x_review_defects.py` (it reads committed manifests) was run once more before commit: 76 passed (`logs/p2g-review-defects.log`).
