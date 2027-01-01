# Independent audit record: ECS-X-AUD-B, group LKW_HOST

- Item: ECS-X-AUD-B (Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`)
- Candidate SHA: `7456984b56f86afcfc74800a66bc2dbf627dfc68`
- Baseline: G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`
- Method: reading and text search only. No test, build or command was run, so this record contains no test result.
- Reviewer: AI session, not an external audit

Paths are relative to `D:\Projekty\_wt\intergrax\ec-integration`. `LKW` stands for `applications/local_workspace_application`.

## Verdict

**ACCEPTED WITH FINDINGS.**

- I found no HIGH finding and no cross-tenant read, write, delete or cancel in the code I read.
- The one MEDIUM finding is missing migration and rollback text, not a code defect. Close it before publication.
- The reopen draft (F2) must be corrected before the Operator is asked to approve it.

## Findings

| ID | Rating | Location | Defect |
| --- | --- | --- | --- |
| F1 | MEDIUM | `LKW/README.md:449`, `ARCHITECTURE_REOPEN_DRAFT_LKW_HOST.md:76,85,89` | No rollback procedure for jobs on the suffixed topic. The upgrade has one sentence ("drain it before upgrading") and no steps. |
| F2 | LOW | `ARCHITECTURE_REOPEN_DRAFT_LKW_HOST.md:11,76`, `PUBLICATION_CLASSIFICATION.md:301` | The draft describes behaviour the code does not have and omits four breaking changes. |
| F3 | LOW | `LKW/README.md:449` | The README says a refused foreign job is recorded `FAILED`. In the code it stays `PENDING`. |
| F4 | LOW | `LKW/host/recovery_tenants.py:21` | A leftover Slack tenant stops the host, worker and watcher even when the Slack companion is disabled. |
| F5 | LOW | `LKW/host/background_worker_constructor.py:22-31`, `LKW/host/background_worker_factory.py:190` | An injected worker constructor written for G2 fails at start with `TypeError`. |

### F1. MEDIUM: migration and rollback of Kafka jobs

The records already state the upgrade limit (README:449, `FIXM_RECORD.md:18-19`), and the classification lists the runbook as missing. It is **worse than stated**, because nothing I read describes the rollback loss.

Scenario (rollback):
1. The candidate host or watcher publishes jobs to `intergrax.tasks.<label>-<digest>`. The jobs get status `PENDING` in Redis.
2. The operator rolls back to G2 before the worker has consumed them.
3. The G2 worker reads only `intergrax.tasks` under the unsuffixed group, so the jobs never run and stay `PENDING`.
4. The file watcher's checkpoint may already be past those files. If so, they are not enqueued again and are missing from the index with no error.

Scenario (upgrade): the same happens in the other direction to jobs left on `intergrax.tasks`, for example when the watcher is upgraded after the worker.

Smallest fix: put texts M1 and M2 below into the README and the reopen record. No code change is needed.

### F2. LOW: the reopen draft does not match the code

Statements that are wrong:
- **"Refuses startup on uncovered retention."** An uncovered sweep is refused at run time (`LKW/host/artifact_retention.py:98-126`). Start-up is refused when the recovery list, the Slack tenant or the enabled watcher names another tenant (`recovery_tenants.py:11-29`).
- **"Operators must list covered tenants."** There is no such setting. Coverage is derived from the host tenant, the API-key tenants, the enabled watcher's tenant and, with the bus on, the proof tenant (`artifact_retention.py:151-156`).

Breaking changes that are missing:
- the start-up refusals (M3)
- the constructor protocol change (F5, M5)
- the HTTP host's Kafka bus, which can now publish (`LKW/host/factory.py:176-181`, M6)
- the sync worker's binding to the host tenant (M7)

Failure scenario: an operator who follows the draft looks for a setting that does not exist, and is not warned that the process may refuse to start.

Smallest fix: replace the "Change" and "Compatibility and migration" text with M1 to M7, and correct the classification line.

### F3. LOW: README gives the wrong outcome for a refused job

- README:449 says that, for a tenant covered by retention, a foreign job is recorded `FAILED` (`host_tenant_mismatch`).
- `intergrax/queueing/providers/tenant_coverage.py:37-41` admits only the retention sweep for a foreign tenant. `intergrax/queueing/providers/kafka/kafka_worker.py:225-250` writes no status under that tenant.
- The candidate's own test expects `PENDING`, no result and a `tenant_not_covered` refusal (`LKW/tests/host/test_lkw_background_foreign_tenant.py:140-165`).
- `FAILED` appears only when a test widens the coverage on purpose to exercise the second barrier (same file, lines 168-191).

Scenario: an operator or client polls a misrouted job and waits for `FAILED`, which never comes.

Smallest fix: in README:449, replace the two sentences about covered and uncovered tenants with: "Except for the retention sweep of a covered tenant, it writes no status under that tenant: the job stays `PENDING`, the refusal is logged, and a `refused-record:` entry is kept under the host tenant for 30 days." `FIXM_RECORD.md:14-16` contains the same outdated statement.

### F4. LOW: Slack tenant is checked while Slack is disabled

`recovery_tenants.py:22-25` checks the watcher tenant only when the watcher is enabled. Line 21 checks `LOCAL_WORKSPACE_SLACK_TENANT_ID` always.

Scenario: a G2 installation with Slack disabled still has an old value there. After the upgrade, all three processes stop with `local_workspace_host_recovery_tenant_mismatch: LOCAL_WORKSPACE_SLACK_TENANT_ID`.

This fails closed and names the setting. It may be deliberate, because the connected source also uses this tenant.

Smallest fix: keep the code and publish M3. Alternatively, apply the check only when Slack or the connected source uses the value.

### F5. LOW: constructor protocol change is not announced

The factory always passes `tenant_coverage`. A G2-style constructor without that parameter raises `TypeError`, and the candidate tests this deliberately (`LKW/tests/host/test_lkw_background_injected_constructor.py`). Failing is correct, since ignoring the coverage would be unsafe.

Smallest fix: publish M5.

## Checked, no defect found

- **Request tenant:** the verified API-key tenant wins, then the host tenant. A differing header, body or query value gets 400, and a principal of another tenant gets 403 (`LKW/serving/tenant_authority.py:25-46`). The shipped profile is always fail-closed, so the laboratory branch is not reachable in it.
- **Proof routes:** they require a principal and use the resolved tenant.
- **Host identity:** `lkw_host_identity` is a SERVICE principal. I found no added privilege, and the approval paths I checked refuse it as a human approver.
- **Worker:** a refused record leaves no row under its own tenant and is recorded before the offset is committed.
- **New consumer group:** it starts at `earliest`, so records published before the worker first starts are not skipped.
- **Shutdown of the HTTP-host bus:** the factory registers no explicit close, but each publish flushes the producer (`confluent_kafka_message_producer.py:97-100`). I do not report this.
- **Message-bus tools:** I saw no cross-tenant path. The reuse of a run id is already recorded (`INDEPENDENT_CHECK_FIXO.md`, V6) and is not worse than stated.
- **Layering and secrets:** no agent-to-application import and no secret written to a log or file in the diff. `run-lkw-background-task-proof.py:384-386` copies `.env` values into its own process environment, which child processes inherit. This is a local proof script, so it is a note only.

## Class and reopen judgement

- **Class C is right.** The principal type of host jobs, the production composition roots and the durable topic and group names all change.
- **Invariants:** INV-2, INV-8 and REL-7 are the right core set. From the code read:
  - INV-2 holds: refusals stay closed.
  - INV-8 depends on a decision. `lkw_host_identity` builds a SERVICE identity in the application, so the record should name `tenant_authority.py` as the approved place for it.
  - REL-7: I saw no new lifecycle owner.
- **Add REL-5** to the review list. The refusal entry is now the only durable trace of a refused foreign job, and it expires after 30 days.
- **Dependency to state:** the group imports `tenant_routing.py`, `tenant_coverage.py` and the Kafka bundle from MESSAGING. LKW_HOST must not be published before MESSAGING, and MESSAGING must not be reverted alone. The draft names only IDENTITY and TOOL_AUTHORIZATION.

## Required migration texts

### M1. Kafka topic and group: upgrade

- **Old:** all hosts use `INTERGRAX_KAFKA_TOPIC` and `INTERGRAX_KAFKA_CONSUMER_GROUP` as written. In compose these are `intergrax.tasks` and `lkw-background-ingest`.
- **New:** both names get the suffix `.<label>-<digest>`, derived from the host tenant. The events, status and results topics keep their names.

Operator steps:
1. Stop the file watcher and the HTTP host, so that nothing new is published. Leave the G2 worker running.
2. Check the old group with `kafka-consumer-groups.sh --bootstrap-server <broker> --describe --group <old group>`. Wait until `LAG` is 0 on every partition of the task topic.
3. Stop the G2 worker. Back up the watcher checkpoint and the queue key-value store.
4. Check the tenant settings listed in M3.
5. Keep the base topic and group settings unchanged and identical for host, worker and watcher. Do not add the suffix by hand.
6. Create the topic with `python -m local_workspace_application.host.kafka_topic_setup`, using the host settings and bootstrap servers. It prints the topic name. Compose does this itself (`lkw-kafka-tenant-topic`).
7. Upgrade all three processes together. Start the worker, then the host, then the watcher.
8. Submit one job and confirm it finishes. Confirm that the new group has lag 0.
9. Keep the old topic until the rollback period has ended.

If the broker is shared by several tenants, drain and stop all of them before step 3, because in G2 they share one topic and group.

### M2. Kafka topic and group: rollback

- **Effect:** G2 does not read the suffixed topic. Jobs left there do not run and stay `PENDING`.

Operator steps:
1. Stop the watcher and the HTTP host. Leave the new worker running until the lag of the suffixed group is 0.
2. Stop the worker and deploy G2 for all three processes together, with the same base settings.
3. If the new worker cannot drain the topic, list the jobs still `PENDING` and submit them again on G2. For watcher jobs, restore the checkpoint from M1 step 3 or change the files so that they are detected again. Test this first, because this audit did not verify it.
4. Check the old group's committed offsets before starting G2. If they have expired, the group may read the old topic from the start.
5. Delete the suffixed topic only after every job is settled.

### M3. Start-up refusals

- **Old:** a host could start with recovery, Slack or watcher settings that name another tenant, and recovery touched that tenant's rows.
- **New:** host, worker and watcher refuse to start with `local_workspace_host_recovery_tenant_mismatch: <setting>`.
- **Operator:** before the upgrade, set each of these to the host tenant or leave it empty:
  - `LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS`
  - `LOCAL_WORKSPACE_SLACK_TENANT_ID`, even when Slack is disabled
  - `LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID`, when the watcher is enabled

  Run one host for each further tenant.
- **Rollback:** restore the old values. G2 will then act for the other tenants again.

### M4. Host principal

- **Old:** host-owned jobs ran as a USER principal.
- **New:** they run as a SERVICE principal with the same tenant and account name, and cannot act as a human approver.
- **Operator:** update policies, reports and audit filters that select these jobs by principal type USER.
- **Rollback:** new records are USER again. Records already written keep SERVICE.

### M5. `BackgroundWorkerConstructor`

- **Old:** called without `tenant_coverage`.
- **New:** `tenant_coverage` is always passed, and a constructor without the parameter fails with `TypeError`.
- **Integrator:** add the keyword parameter and pass it to the Kafka worker. Do not accept and ignore it.
- **Rollback:** a constructor with the parameter defaulting to `None` works with both versions.

### M6. HTTP-host message bus

- **Old:** with the bus enabled, the HTTP host's Kafka bus had no key-value store and could not publish.
- **New:** it publishes to the tenant's topic. Any enabled message-bus tool can therefore start real background jobs of its own tenant.
- **Operator:** before the upgrade, review `LOCAL_WORKSPACE_ENABLE_MESSAGE_BUS` and the enabled tool ids. Leave the bus off if this is not wanted.
- **Rollback:** the host stops publishing. Drain the topic first (M2).

### M7. Sync worker binding

- **Old:** ingestion recovery and the sync worker could process rows of other tenants in a shared document store.
- **New:** only the host tenant's rows are processed. Rows of other tenants stay `PENDING`.
- **Operator:** list the tenants with open rows before the upgrade, and run a host for each of them.
- **Rollback:** G2 processes all tenants' rows again.

The constructor change (M5) also needs the deprecation entry required by the governance document, or a stated reason why an immediate break is necessary. The suggested reason is that a compatible fallback would run a worker without a tenant limit.

## Coverage

**Diff:** `LKW_HOST.diff`, 48 files, read completely.

**Read in full:**
- `LKW/host`: `factory.py`, `background_worker_factory.py`, `background_worker_constructor.py`, `background_worker_main.py`, `host_runtime_composition.py`, `artifact_retention.py`, `settings.py`, `message_bus_wiring.py`, `kafka_topic_setup.py`, `environment_profile.py`, `recovery_tenants.py`
- `LKW/serving`: `tenant_authority.py`, `background_task_proof_routes.py`, `fastapi_router.py`
- `LKW/file_watcher/sidecar.py`, `LKW/background_ingest/worker_handler.py`, `LKW/workspaces/request_principal.py`
- `LKW/docker`: `docker-compose.yml`, `docker-compose.kafka.yml`, `file-watcher-e2e.compose.yml`, `Dockerfile`
- `intergrax/integrations/providers/message_bus/kafka`: `bundle.py`, `tenant_routing.py`, `opens.py`, `config.py`
- `intergrax/queueing/providers`: `tenant_coverage.py`, `broker_task_queue_base.py`, and in `kafka/`: `kafka_delivery.py`, `kafka_task_queue.py`, `confluent_kafka_message_consumer.py`, `confluent_kafka_topic.py`
- `intergrax/tools/providers/message_bus`: `service.py`, `handlers.py`
- `intergrax/contracts/request_identity_spine.py`
- `ARCHITECTURE_REOPEN_DRAFT_LKW_HOST.md`

**Read in part:**
- `kafka_worker.py`, `broker_worker_base.py` and `confluent_kafka_message_producer.py`: relevant sections or matching lines only
- `LKW/host/tool_wiring.py`, `LKW/README.md`, `PUBLICATION_CLASSIFICATION.md`, `INTEGRAX_CORE_PLATFORM_FREEZE.md`
- The post-freeze governance document: matching lines only
- The ECS-S5-42 records: matching lines and short sections only
- `background_ingest/handler.py`, `workspace_routes.py`, `ask_service.py`, `document_indexing.py`, `hybrid_ask_execution.py`, `ingestion_recovery.py`, `repository.py`, `sync_runtime.py`, `stages.py`, the proof scripts, `.env.example` and almost all test files: changed parts in the diff, not the whole files

**Not read:**
- `LKW/file_watcher/runtime.py`, so watcher re-detection after a restored checkpoint is not verified
- The host tenant gate implementation
- The handler idempotency store
- The G2 versions of whole files: G2 behaviour is taken from the removed lines of the diff and from the records

**Not verified:** whether the watcher container can lack a setting that the host environment build now needs, and any behaviour against a real broker, Redis or document store.

DONE: LKW_HOST at 7456984b56 is ACCEPTED WITH FINDINGS (0 HIGH, 1 MEDIUM, 4 LOW); Class C is confirmed, and the reopen draft and migration texts must be corrected before publication.
