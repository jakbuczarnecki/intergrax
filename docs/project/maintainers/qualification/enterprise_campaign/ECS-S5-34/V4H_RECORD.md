# ECS-S5-34: harness corrections after the independent review V4 (item V4H)

This record sets no qualification status, no finding disposition and no `PASS`. It contains no physical result: no PostgreSQL, RabbitMQ or Docker was used. Existing evidence folders, manifests and the findings register are unchanged.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34.

Review: `INDEPENDENT_REVIEW_S5_34_V4.md`. Base revision: `808b61e8c11fdf31f66389ab0f9c5857bb2a8414`.

No file under `intergrax/`, `agents/` or `applications/` changed. No locked threshold, target, band, duration or workload profile changed. `T` is `tests/qualification/dist_scale_x`. New tests are in `T/test_dist_scale_x_v4_harness_gaps.py` and need no service.

## Changes by finding

| Finding | Change | Tests |
| --- | --- | --- |
| V4-3 | The manifest records `detected_postgresql_version` (`show server_version`) and `detected_rabbitmq_version` (the `version` server property of the AMQP connection) apart from the declared profile; only the version token is stored, no host, DSN or credential. A manifest of phase P2 to P6, P4 and WL-5 included, is refused when a version is not detected or is not 16.6 or 3.13. A declared out-of-profile label does not lift the refusal. | `test_v4_3_*` |
| V4-4 | The manifest records `tree_clean`. A physical manifest is refused on a dirty tree, or when the tree state cannot be read. | `test_v4_4_*`, `test_v4_3_v4_4_physical_manifest_fails_closed` |
| V4-5 | The P1 to P4 batches use `run_selection_batch` with `isolated=True`: a subprocess pytest with a JUnit report, so the root fixtures still apply and an inner skip makes the batch NOT RUN. | `test_v4_5_*` |
| V4-11 | `error_rate` and `hot_share` come from counts. The dimension C backlog message and the drain check state what they measure: one backlog sample, and a backlog after drain below the one at the end of offering. Neither claims a sustained overload. | `test_v4_11_*` |
| WL-7 (review V4-2, measurement part only) | Raw memory, handle, thread, queue depth and latency window samples are written to `wl07_monitoring_samples.json` next to the manifest. Growth and slope after a warm-up of 10 % of the run are recorded as metrics. No pass or fail limit was added. The queue and store paths of the soak are unchanged. | `test_wl07_*` |
| V4-6 | New physical case `test_p5_i_rabbit_outage_confirmed_messages_are_delivered`: product producer and consumer, 100 messages before a broker stop and start, publishes during it, 20 after it. Every confirmed id must be delivered; duplicates are counted. | `test_v4_6_*` |
| V4-8 | New physical case `T/wl_06_rabbitmq_worker_load.py`, in the P3 selection: product `RabbitMQWorker`, three processes, 400 tasks, one process killed while it holds a message, every task in one terminal status, redeliveries counted. The outdated topology text of the storm case is corrected. | `test_v4_8_*` |
| V4-7 | The label and manifest text of the resource case say in-process admission only. No broker alarm test was built. | `test_v4_7_*` |

### Choices

- V4-4: refusal, not a non-PASS disposition. It is one check in the only manifest writer; the other way needs every phase to rewrite its dispositions.
- The tree check covers tracked changes under `intergrax/`, `agents/`, `applications/`, `testing_support/`, `tests/` and `conftest.py`. Untracked files are not counted. The state is read when the manifest is written, not when the run starts.
- The 10 % warm-up is a harness choice for the recorded metrics. It is not a limit.

### Existing tests adjusted

Gates that write a physical-phase manifest now fake the version and tree detection (`test_dist_scale_x_review_defects.py`, fixture `physical_environment`; one case in `test_dist_scale_x_wl07_followup_defects.py`). The gates on the environment label alone now build a phase `P1` manifest. There is no `conftest.py` fake in `T`, so a physical run cannot pick one up.

## Red and green

- Red, before any change: `test_dist_scale_x_v4_harness_gaps.py`, 40 failed, 0 passed.
- Green: the new file together with the service-free files of `T` named by the review, one run, 227 passed, 0 failed, 0 skipped.
- Without the service variables the two new physical cases skip (2 skipped, "PostgreSQL not reachable"). No PostgreSQL connection is attempted without `INTERGRAX_POSTGRESQL_DSN`.

## What stays open

- V4-1 (no admission limit on the queue) and V4-2 (the only soak ran before the repairs and has no growth criterion) wait for the Operator. This item only makes the next soak keep its samples.
- The two new physical cases have never run. Only their counting logic is tested.
- V4-9: described in `../ECS-S5-42/DSQ_RECORD.md` (an existing table needs the `CREATE INDEX CONCURRENTLY` step given there).
- V4-10: `../../DIST_SCALE_X_PARENT_CLOSURE_CORRECTION_W6.md` rules it: "Where this record and section 2 of the reconciliation differ, this record controls.", and its row reads "4 | Overload | ALREADY PROVEN | NOT PROVEN (not in the accepted ceiling) | Excluded". It names only `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md`. The review also cites `DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md`, whose row 4 still says `ALREADY PROVEN` and which the correction does not name.
- V4-12 and V4-13 are outside this item.

## The later physical run

On the final candidate, once, from a clean committed tree. Containers `intergrax-postgresql` (`postgres:16.6`) and `intergrax-rabbitmq` (`rabbitmq:3.13-management`) must both be up for every physical phase, P4 included. Docker control is needed by P5 and P6.

Variables:

- `INTERGRAX_POSTGRESQL_DSN`: the DSN of the `intergrax-postgresql` container (host port 5434), never written to a record.
- `DIST_SCALE_X_WL7_DURATION_SECONDS=3600`
- `DIST_SCALE_X_WL7_MIN_ENVELOPE_SECONDS=3600`
- `DIST_SCALE_X_ACTUAL_ENV_LABEL`: unset.

Commands, one after another, each bounded and logged as in `PHYSICAL_DOCKER_RUN_20270101_PART4.md`, with `T=tests/qualification/dist_scale_x`:

```bash
uv run python -m pytest $T/test_dist_scale_x_p2_qualification_batch.py -v
uv run python -m pytest $T/test_dist_scale_x_p3_qualification_batch.py -v
uv run python -m pytest $T/test_dist_scale_x_p4_qualification_batch.py -v
uv run python -m pytest $T/test_dist_scale_x_p5_qualification_batch.py -v
uv run python -m pytest $T/p6_chaos_matrix.py -v
uv run python -m pytest $T/wl_07_soak_mixed_load.py::test_p6_wl07_mixed_soak_stability -v
uv run python -m pytest tests/integration/queueing/providers/test_rabbitmq_settlement_live.py tests/integration/integrations/providers/document_store/test_postgresql_document_store_query_live.py -v
```

The other batches of part 4 (PostgreSQL runtime, tool lifecycle, partition concurrency) did not change with this item.

Estimated duration: about 2 hours. Part 4 took about 55 minutes of batches and the soak about 60 minutes; the two new cases add a few minutes. This is an estimate, not a measurement.
