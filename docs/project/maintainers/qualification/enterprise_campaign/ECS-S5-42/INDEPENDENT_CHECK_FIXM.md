# INDEPENDENT_CHECK_FIXM

Independent check of ECS-S5-42-FIXM (findings J1, H1, H2, I3, I5).

## Revision reviewed

- Branch `ec-integration` at `b2ffb31304`, base `14e40e3919`, in checkout `D:\Projekty\_wt\intergrax\ec-integration`. All paths below are relative to that root.
- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-42.

## Method

- The reviewer is an AI session independent of the author. It did not write the change.
- This was static reading only: the product and test diffs, the changed files and their callers, compose files, proof scripts, `FIXM_RECORD.md` and the two earlier independent checks.
- Nothing was executed: no test, probe, broker or DynamoDB table. Every scenario is derived from code. Test counts in `FIXM_RECORD.md` are the author's and were not reproduced.
- Statements about Kafka, librdkafka, DynamoDB and numpy behaviour outside this repository come from general knowledge.
- This is an advisory review, not a certification or a gate result.

## Verdicts

| Finding | Verdict | Reason |
|---|---|---|
| J1 | CLOSED | Topic and group are derived per tenant with a digest. A foreign record is handed over before any key-value access (`kafka_worker.py:204`). No path was found where another tenant's host runs the job. The hand-over adds new problems: F1 to F4. |
| H1 | CLOSED | The reported integral floats, non-finite and out-of-range numbers either round-trip or are refused with `ValueError`. Edge cases remain: F10 to F12. |
| H2 | CLOSED | A bound claim reads only its tenant's delayed partition. The one exception is the documented move of rows from the former shared index. |
| I3 | PARTLY CLOSED | The common injected-object cases warn. Two construction paths stay silent: F8. |
| I5 | PARTLY CLOSED | Insert, replace and TTL are closed. A resent delete still answers False: F9. |

**Overall:** no HIGH finding and no blocker found by reading. The change fixes the reported defects. F1, F2 and F3 are new MEDIUM consequences of the Kafka hand-over and need a disposition before the item is accepted.

## Findings

Format: severity (confidence) | location | defect | scenario.

### Kafka

**F1. MEDIUM (high)** | `intergrax/queueing/providers/kafka/kafka_worker.py:256`, `:171-195`; `applications/local_workspace_application/docker/docker-compose.kafka.yml:37-93` | One record that cannot be handed over stops the worker and blocks the tenant's own jobs.
- `_hand_to_owner` lets every publish error propagate. The record stays uncommitted, `start()` raises, and the record is read again at each restart.
- Scenario: a record with an unknown but well-formed tenant id arrives on a broker without automatic topic creation. The publish fails every time. The same happens with a missing write ACL, or if the owner topic's limits reject the record (`MessageRejectedError` is not treated separately).
- The compose worker has no restart policy, so it stays down.
- Before the change such a record was recorded FAILED and committed. `FIXM_RECORD.md` names only the missing write access.

**F2. MEDIUM (medium)** | `applications/local_workspace_application/host/background_worker_factory.py:173`; `host/artifact_retention.py:113-118` | On a fail-closed host, a job of a covered tenant other than the host's no longer gets a FAILED status.
- Scenario: the watcher tenant, a second API-key tenant or `lkw-background-proof` differs from the host tenant, and no host is bound to it. The job moves to a topic nobody reads and keeps its enqueued status forever.
- Before the change the execution gate recorded `host_tenant_mismatch`.
- `.env.example:97,119` says such a configuration is refused at start. That refusal runs in the HTTP host, not in the worker or the file watcher.

**F3. MEDIUM (medium)** | `host/message_bus_wiring.py:54-59`; `kafka_worker.py:244-258` | The hand-over trusts the tenant id in the envelope and has no limit.
- Scenario: anyone able to write to tenant A's topic can make A's worker publish any number of jobs to tenant B's topic. They appear with A's host credentials, and B runs them as its own.
- With automatic topic creation, arbitrary tenant ids create arbitrary topics.
- Every host needs write access to every tenant's topic, which defeats per-topic ACLs. With a shared topic the writer already had this reach, so this limits the new isolation rather than widening the old exposure.

**F4. LOW (medium)** | `kafka_worker.py:256-257`; `confluent_kafka_message_producer.py:94-99` | The hand-over can duplicate a record.
- Scenario: a crash between publish and commit, or a delivery confirmed only after the 10 s flush limit, puts the record on the owner's topic twice.
- The terminal-status check and the idempotency ledger limit the harm. No loss was found.

**F5. LOW (high)** | `docker/docker-compose.kafka.yml:119,130`; `confluent_kafka_message_consumer.py:146-157` | Nothing creates the derived topic explicitly.
- Compose still creates only the base names. The derived topic appears when a producer first publishes, normally the worker's first retention sweep.
- On a broker without automatic creation the consumer raises after its 30 s grace period, so the worker stops. The record documents the need to create the topic.
- In compose the derived topic gets 3 partitions instead of 1, and the producer sets no key. The former ordering of one tenant's jobs is therefore gone.

**F6. INFO (high)** | `host/message_bus_wiring.py:57` | A padded tenant id is still processed locally.
- Status and result rows are written under the padded id. The retention check refuses it before any ingest effect, so no foreign job runs.
- `kafka_delivery.py:131,138` looks up authority records under the stripped id. Whether that can touch the real tenant's records was not traced.

**F7. INFO (low)** | `intergrax/integrations/providers/message_bus/kafka/bundle.py:102-107,135-142` | Opening a publish-only bus also opens and subscribes a consumer, then drops it. This predates the change.
- In the worker process that consumer uses the worker's own group. If it joins before it is destroyed, some partitions could wait until the session times out.
- The new tests replace the consumer, so they cannot show this.

Checked with no defect found:
- **Same names:** the sweep queue, worker and file watcher use one derivation. The watcher uses the host tenant when it differs from the watched tenant (`file_watcher/sidecar.py:610-614`). The watcher compose overlay sets the same host tenant on all three services.
- **Loops:** a host always serves the tenant whose topic it reads, so no hand-over loop was found.
- **First records:** a new group reads from the earliest offset, so records written before the first subscription are kept.
- **HTTP host bus:** no code that gives the catalog-built bus a key-value store was found. This agrees with the author's statement that it cannot publish.

### DynamoDB

**F8. LOW (high)** | `intergrax/integrations/_shared/p2/factories.py:151` | Two paths to a store without compare-and-set give no warning.
- `table=<plain DynamoDBDocumentStore>` is returned as it is, and constructing the class directly is also silent.
- Callers that require the capability still refuse such a store.

**F9. LOW (high)** | `intergrax/integrations/_shared/p2/clients.py:339-344` | A resent delete that already landed answers False. This is documented.
- Scenario: the client loses the first answer and sends the delete again. The caller treats its own successful delete as a conflict.
- INFO (low): after such a lost answer, the second (plain) form could delete a row another writer re-created with an equal int value.

**F10. LOW (medium)** | `clients.py:77,78,94` | `repr(value)` depends on the float subclass.
- With numpy 2, `repr(np.float64(1.0))` is `np.float64(1.0)`. The row would be stored and then fail to read.
- The repository pins `numpy==1.26.4` (`pyproject.toml:71`), so this is latent. `float.__repr__(value)` would remove it.

**F11. LOW (medium)** | `clients.py:55-68` | Very small numbers pass the local check.
- Values between about 1e-131 and 1e-165 are subnormal in the context, which is not trapped. Only the service refuses them, with a different error. The test uses 1.5e-200 and misses this range.

**F12. LOW (high)** | `clients.py:71-88` | A caller's `Decimal` is neither checked nor tagged.
- `Decimal("1.0")` reads back as int `1`, and `Decimal("1.5")` as a float. The docstring says every number keeps its type and value.

**F13. LOW (high)** | `clients.py:258` | Paging past expired rows can cost one query per row.
- Each round asks only for the rows still missing. Scenario: a page of 100 is full and 1,000 expired rows follow. The look-ahead then sends about 1,000 single-row queries.
- Until the operator enables DynamoDB TTL, those rows are never removed.

**F14. INFO (high)** | `clients.py:349`; `factories.py:219` | Other costs and edges.
- Every failed condition costs an extra read, and a second conditional write when the two forms differ.
- An item without a `data` attribute but with its own numeric `expires_at` can be overwritten by `put_if_absent`.

**F15. INFO (high)** | `FIXM_RECORD.md`, section I5; `intergrax/integrations/providers/document_store/mongodb/client.py:242-272` | The record overstates parity with MongoDB.
- MongoDB skips expired rows on reads and queries. Its insert, replace and delete conditions do not check expiry.

No other code reading the table's raw items was found.

### Queue

**F16. INFO (medium)** | `intergrax/queueing/providers/document_store/document_store_task_queue.py:1118-1160` | Residue and permanent cost.
- A crash between the two index deletes leaves a row in the all-tenant partition. A deployment with only bound claims never removes it.
- Every claim also queries the former shared partition, with no end point.

No lost, stuck or twice-run delayed task was found by reading:
- The source row survives a crash between the two index writes. Stale or duplicate rows are dropped at claim by the status check and compare-and-set.
- Unusual tenant ids cannot collide with another partition.
- Bound and unbound claims can run together.

### Tests, scripts and documents

**F17. LOW (high)** | `applications/local_workspace_application/tests/host/test_lkw_background_foreign_tenant.py:112`; `tests/host/test_lkw_kafka_tenant_isolation.py:154` | The narrowed tenant set of a fail-closed host has no test.
- The first test injects its own worker constructor, which bypasses the hand-over. It proves the gate for a composition the product no longer uses by default.
- The second uses a tenant outside the covered set, so it would also pass without the narrowing at `background_worker_factory.py:173`.

**F18. LOW (high)** | same files, `tests/unit/queueing/` | Behaviour not covered:
- a crash between the two delayed-index writes or deletes, and concurrent claims over them;
- a watcher tenant that differs from the host tenant;
- the exact worker group (line 164 only checks that it is not the default);
- a rejected record or unknown tenant at hand-over, beyond a generic failure;
- a long run of expired rows, a resent delete, and a plain store passed as `table`.

Resends are simulated by a fake. The main tests do prove behaviour: record bytes, commit state and absence of status rows. No weakened assertion was found.

**F19. LOW (high)** | `scripts/run-lkw-file-watcher-e2e-proof.py:1098,1262`; `scripts/run-lkw-background-task-proof.py:82,569,573` (both under `applications/local_workspace_application`) | The proof scripts report or infer the wrong topic.
- The receipts name the base topic, while the count comes from the derived one.
- The background proof falls back to `default` and ignores a host tenant derived from an API key.
- Its non-empty-topic check can be met by retention sweeps alone.

**F20. LOW (high)** | `applications/local_workspace_application/docs/LKW_7_FILE_WATCHER_VERIFICATION.md:82`; `docs/proof/LKW_PLATFORM_PROOF.md:829,837,1808,1816` (same application) | The documents still send the reader to `intergrax.tasks`, which no longer receives these jobs.

## Not checked

- Any execution: tests, mutations, live Kafka, Redis, DynamoDB, MongoDB or compose.
- Real broker behaviour: ACLs, automatic topic creation, rebalancing and limits.
- Real DynamoDB evaluation of the combined conditions and nested number equality.
- Redis key handling of padded tenant ids, and writes under the stripped id (F6).
- Whether numpy values reach the document store today (F10).
- Cassandra and PostgreSQL TTL behaviour beyond a text search.
- The proof scripts end to end; only the topic and tenant parts were read.
- Some large search results were seen only in part, so a further user of the base topic name could exist.
