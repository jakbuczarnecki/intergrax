# ECS-S5-42-FIXO record

Base: `709e99bfb5`. Repairs the findings of `INDEPENDENT_CHECK_FIXM.md`. All provider behaviour is shown on
in-process fakes; no live Kafka, Redis, DynamoDB or containers were used.

## Findings

| Finding | Result |
|---|---|
| F1, F3, F4 | Repaired: the hand-over of another tenant's record is removed (worker, opener, bundle, constructor, wiring, its test file). The record is settled `FAILED` and committed; the job does not run. |
| F2 | Repaired: the same removal restores `FAILED` (`host_tenant_mismatch`; `tenant_not_covered_by_artifact_retention` for an uncovered tenant). A fail-closed worker and file watcher now refuse at start what the HTTP host refuses (`host/recovery_tenants.py`). A host that is not fail-closed gets no start refusal; the removal of the hand-over changed it too, so such a record now ends `FAILED` there as well (corrected by FIXQ; an uncovered tenant is since refused without a status row). |
| F5 | Repaired: compose runs `lkw-kafka-tenant-topic` (`host/kafka_topic_setup.py`, one partition) before the worker and the watcher; the README names the step outside compose. No producer key: no ordering is promised in the code or the documents read. |
| F6 | Left by FIXO. A padded tenant in the payload is refused by the handler's mismatch check; a padded envelope tenant was accepted, and the earlier statement that the retention check refused it was wrong (corrected by FIXQ, which refuses it in `parse_envelope`). |
| F7 | Repaired: `create_kafka_message_bus` builds the queue over a producer only and opens no consumer. |
| F8 | Repaired: a directly built plain `DynamoDBDocumentStore` and one passed as `table` are announced, once. |
| F9 | Left: a resent delete still answers False; a deleted row cannot say who deleted it, so the plain second form also stays. |
| F10 | Repaired: `float.__repr__`. |
| F11 | Repaired: numbers below the service exponent (-130) raise the local `ValueError`. |
| F12 | Repaired: a caller's `Decimal` is refused, as it would read back as another type. |
| F13 | Repaired: after a short page the read asks for at least 100 rows. |
| F14 | Partly repaired: an item without `data` is no longer treated as expired by `put_if_absent`. Left: the extra read and second write after a failed condition. |
| F15 | Record corrected (`FIXM_RECORD.md`, I5). |
| F16 | Left: a stale row in the all-tenant index is harmless (claims check the source row) and the former-partition query has no safe end point while an older process may still write it. |
| F17, F18 | Tests added: covered non-host tenant, watcher tenant differing from the host, exact topic and group, crash between the two delayed writes and deletes, concurrent claims, long run of expired rows, plain store as table. The crash and claim tests passed before the change (coverage only). Not added: resent delete (behaviour unchanged). |
| F19 | Repaired: receipts name the derived task topic; the background proof resolves the host tenant as the stack does (reading the application `.env`) and fails when it cannot; it also requires its own task id on the topic. The scripts were not run. |
| F20 | Repaired: the two documents name the derived topic. |

## Observed, not changed

`KafkaMessageBusIntegration.close()` calls `close()` on `KafkaTaskQueue`, which has none, so
`ArtifactRetentionSweepSchedule.close()` raises `AttributeError` when the worker stops. It predates this change.

## Red run

Before any product change, on the new and changed tests: 18 failed, 18 passed. One failure was an error in the
new sweep test itself (a wrong stand-in signature) and one the `close()` defect above; the test was corrected.
The long-expired-run test was afterwards given a fake service page of 1000 rows, so it counts the store's reads.

## Test runs

All with `-m "not network"`, one group after another.

- Kafka and document-store queue files, message bus integrations, DynamoDB providers: 408 passed.
- Local Workspace host, first 24 files: 162 passed, 2 failed. Second group (remaining files and the tenant isolation
  file again): 135 passed, 2 failed. Three of the four failures stop on the Ollama model `nomic-embed-text`, not
  present on this machine (`test_execution_surface_convergence`, `test_local_workspace_host_smoke`,
  `test_source_scope_binding_authority`); the fourth was a wrong expected status in the new sweep test, corrected and
  passing in the second group. The three were not run on the base.
- File watcher, background ingest, proof-script contracts, compose discovery (temporary copy of `.env.example`,
  removed), documentation contract, receipts, provider switch gate: 534 passed, 1 skipped, 1 failed. The failure was
  the closed provider-import list refusing the new setup module; the call moved into `message_bus_wiring.py` (the
  list is unchanged).
- After that move: provider switch gate, topic setup, message bus wiring, publish-only bus, message bus
  integrations: 31 passed. The queue group above was run after it.

## Limits and not run

- Compose service and proof scripts were not executed; broker topic creation is shown with a stand-in admin client.
- Real DynamoDB evaluation of the changed condition was not run.
- No live Kafka or Redis, whole tiers or full CI.
