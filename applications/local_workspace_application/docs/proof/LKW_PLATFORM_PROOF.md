# Intergrax Core Platform Proof - Local Knowledge Workspace

> **Current status (checked 2026-12-22 at `d61a2f21e1`): this host does not serve.**
> `python -m local_workspace_application.host.main` without `LOCAL_WORKSPACE_REFERENCE_PRODUCTION` exits with code 1, and the module `app`
> (`uvicorn local_workspace_application.host.main:app`) refuses every request. With `LOCAL_WORKSPACE_REFERENCE_PRODUCTION=true`,
> reference-production activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust
> admission composition is supplied. No supported operator setting supplies that composition yet.
> The image built from `docker/Dockerfile` sets `LOCAL_WORKSPACE_REFERENCE_PRODUCTION=1`, so the
> `local_workspace` container, including the Compose stack used by the proofs here, is refused the same way.
> Recorded results predate `ad4d42fa3` (2026-12-09) and are not evidence for the current code.

## Choose the right route

| Reader goal | Route |
|-------------|-------|
| Understand the product without running it | [LKW Product Tour](../product/LKW_PRODUCT_TOUR.md) |
| Run the supported indexed product evaluation | [LKW Quick Start](../product/QUICKSTART.md) |
| Inspect bounded technical evidence | This LKW Platform Proof |

**Product Tour ≠ Product Quick Start ≠ Platform Proof.**

**Prerequisite:** For the supported first LKW product run, use the [LKW Quickstart](../product/QUICKSTART.md). This document is the deeper bounded technical reviewer proof. It is not required to complete the product quickstart.

**Product quickstart ≠ platform proof.** The quickstart demonstrates managed upload, indexed Ask, citation, and persisted read for product evaluation. This proof document remains the authoritative bounded technical certification path.

Start with the [root README](../../../../README.md) for the product overview, then use the prerequisites and one-command proof entrypoints documented below.

No `lab_application` or `echo.basic` prerequisite is required.

This document is the guided reviewer path for the proof families below:

```text
LKW Platform Proof
├── Core Platform Proof
├── Product Quick Start proof
├── Indexed Hybrid Ask proof
├── Trusted Ask / Qdrant durability proof
├── Governed Evidence Decision Proof
└── optional OS-specific proofs
```

Within those families:

```text
Core Platform Proof
Optional Operating-System Interaction Proofs
```

The Core Platform Proof verifies platform and application
capabilities that are not specific to one interaction client.

Operating-system interaction proofs are optional extensions.
A reviewer runs only the optional proof that matches the
reviewer's operating system.

Skipping an OS-specific interaction proof does not invalidate
the Core Platform Proof.

Persisted execution receipts (`ProofReceipt` documents) are authoritative.
Structured ProofReceipt documents persisted through the platform DocumentStore
are the live source of truth for recorded proof outcomes.
Terminal output is reviewer convenience.
Markdown is execution and inspection guidance.

A reviewer should not need to inspect raw Docker output or infer what to check from long logs.

**Public proof dashboard:** [`PROOFS.md`](../../../../docs/project/proofs/PROOFS.md)

---

## At a glance

| | |
|---|---|
| **Role** | Bounded LKW technical proof |
| **Product status** | Backend Product Alpha / MVP |
| **Current proof scope** | Bounded application and platform behavior |
| **Primary evidence** | Core Platform Proof claims, certification matrix, ProofReceipt documents in MongoDB |
| **Does not prove** | Hybrid Ask combining indexed and live evidence, complete vendor portfolio, real-user validation, commercial validation, or finished SaaS |

> [!NOTE]
> A **bounded platform proof** validates specific platform and application mechanisms in documented environments. It is **not** product completion, commercial readiness, or universal production certification.

**Historical vs current certification (Protocol v2 audit 2026-08-21):** checked-in certification matrix artifacts record bounded live PASS at specific source revisions (matrix generated 2026-07-21; Windows source `6b71a841...`; Linux Docker source `40a73fbb...`). Those remain **valid historical evidence**. Until [`LKW-PROOF-SOURCE-PROVENANCE-INTEGRITY`](../../../../docs/audit_results/2026-08-18/LKW_PRODUCT_PROOF.md) is remediated, certification freshness is **not** automatically current for the present tree - public docs must not imply silent revalidation on every source change. Current Protocol-v2 gaps do **not** erase historical PASS.

**Governed Evidence Decision Proof manifest gap (accepted remediation):** `advanced_flagship_proof` is publicly documented with a direct module command but is **not** yet registered in the canonical `scripts/proof/intergrax_proof_manifest.py`. This is accepted audit debt ([`LKW-PROOF-05`](../../../../docs/audit_results/2026-08-18/LKW_PRODUCT_PROOF.md)), not silently fixed.

### Reviewer proof flow

```mermaid
flowchart LR
    A[Start environment] --> B[Attach or ingest knowledge]
    B --> C[Worker processing]
    C --> D[Persisted index]
    D --> E[Search or proof action]
    E --> F[Persisted execution receipt]
    F --> G[Inspect evidence]
```

This flow reflects workflows supported by the existing Core Platform Proof. Optional OS interaction proofs and planned live platform proof extend but do not replace this bounded path.

---

## Core Platform Proof

### What this demonstrates (outcome-first)

| Capability demonstrated | Why an evaluator cares |
| --- | --- |
| Application starts and reports readiness | Confirms LKW runs as a real Intergrax application, not a mocked demo |
| Controlled knowledge survives restart | Shows indexed local knowledge persists across non-destructive restart |
| Background work executes through durable infrastructure | Validates real message-bus and worker processing for ingest jobs |
| Execution evidence is persisted and reviewable | ProofReceipt records in MongoDB provide inspectable outcomes |
| Hosted application ownership/restart behavior is controlled | Application Hosting proves readiness, single-instance ownership, graceful stop, and supervised restart |
| Watched knowledge reaches the searchable index automatically | File watcher path indexes new files through Kafka/worker and survives restart |

The numbered steps below are the concrete technical evidence for these outcomes.

```text
1. LKW starts as a real Intergrax application.
2. LKW emits policy-safe observability records into Elasticsearch/Kibana.
3. LKW emits controlled problem signals into local Sentry.
4. LKW persists indexed local knowledge across a non-destructive restart.
5. LKW enqueues and executes background-ingest jobs through the real platform message-bus and worker path.
6. LKW records structured proof evidence through ProofReceiptStore into a real MongoDB DocumentStore.
7. LKW runs through Intergrax Application Hosting as a real foreground process, including readiness, single-instance ownership, graceful stop, lock release and supervised restart.
8. A file created in a watched folder is automatically indexed through the real Kafka/worker path, remains searchable after a non-destructive restart and produces a verified ProofReceipt.
```

**Proofs:** `LKW-CORE-PLATFORM-WINDOWS`, `LKW-CORE-PLATFORM-LINUX`, `LKW-CORE-PLATFORM-MACOS`, `LKW-BACKGROUND-TASK`, `LKW-HOSTING`, `LKW-FILE-WATCHER`

Trusted Ask / durable workspace Ask is a separate proof family:
`LKW-ASK-WORKSPACE-LIVE` - see [Trusted Ask Workspace (MVP-2)](#trusted-ask-workspace-mvp-2).

Governed Evidence Decision Proof is a separate advanced bounded proof family:
`advanced_flagship_proof` - see [Governed Evidence Decision Proof](#governed-evidence-decision-proof).

## Governed Evidence Decision Proof

Advanced bounded proof inside the LKW application stack demonstrating governed
answer admissibility over **live organizational evidence** (`LIVE_ONLY`).

| What it demonstrates | Boundary |
| --- | --- |
| Four policy-derived live obligations from versioned deployment policy | Not Product Quick Start |
| Four independent Docker-backed vendor integrations | Not complete indexed + live Hybrid Ask |
| Execution-time authority revalidation | Not production readiness or commercial validation |
| Temporal admissibility (REV17 / REV18 policy revision) | Not universal vendor certification |
| Typed failure semantics and LLM suppression | Not real-user validation |
| Persisted structural proof with reloadable reason codes | Does not replace Core Platform Proof |

**Proof command:** `uv run python -m proof_infrastructure.governed_hybrid_knowledge_proof.advanced_flagship_proof`

**Canonical narrative:** [Governed Evidence Decision Proof](GOVERNED_HYBRID_KNOWLEDGE_PROOF.md)

## Optional operating-system interaction claims

These proofs validate one concrete operating-system client
adapter. They are not required to complete the Core Platform Proof.

**Proofs:** `LKW-OS-INTERACTION-WINDOWS`, `LKW-OS-INTERACTION-LINUX`, `LKW-OS-INTERACTION-MACOS`

```text
Windows Application Hosting Proof:
  live-certified on native Windows through current shared runner

Windows Optional OS Interaction Proof:
  live-certified on native Windows through shared Python client/proof runner

Linux Application Hosting Proof:
  live-certified in Linux Docker runtime

Linux Optional OS Interaction Proof:
  live-certified in Linux Docker runtime

Linux full multi-phase Core Platform Proof:
  not separately certified by Linux Docker profile

Linux native-host deployment:
  not separately certified

macOS:
  implemented, not live-certified
```

Windows claim (optional):

```text
A real Windows PowerShell wrapper launches the shared Python
interaction client, which sends work through
/v1/interactions/intake into the shared LKW executor and Nexus
path, performing real index and search work.
```

Linux claim (optional, Docker runtime):

```text
A real Linux POSIX shell wrapper launches the shared Python
interaction client inside a Linux Docker certification container,
performing real index and search work with MongoDB-backed
ProofReceipt verification. Native Linux host deployment is not
separately certified.
```

Shared interaction architecture:

```text
Windows PowerShell wrapper ─┐
Linux shell wrapper ────────┼→ invoke-lkw-interaction.py
macOS shell wrapper ────────┘

Windows BAT ─┐
Linux SH ────┼→ run-lkw-os-interaction-proof.py
macOS SH ────┘
```

Frozen OS identities:

```text
windows / lkw.windows_powershell / windows_powershell / windows_powershell
linux   / lkw.linux_shell        / linux_shell        / posix_sh
macos   / lkw.macos_shell        / macos_shell        / posix_sh
```

Implementation is shared. Live certification is OS-specific.

Authoritative cross-platform certification status and evidence summary:

```text
applications/local_workspace_application/docs/proof/LKW_PLATFORM_CERTIFICATION_MATRIX.md
applications/local_workspace_application/docs/evidence/LKW_PLATFORM_CERTIFICATION_MATRIX.json
```

This proof guide remains the execution path. The matrix consolidates
receipt-backed certification artifacts for `windows_native_runtime` and
`linux_docker_runtime`, and records that native Linux host and macOS
remain not live-certified (PROOF-PORTABILITY-1D-MATRIX).

```text
Windows Application Hosting Proof:
  live-certified on native Windows through current shared runner

Windows Optional OS Interaction Proof:
  live-certified on native Windows through shared Python client/proof runner

Linux Application Hosting Proof:
  live-certified in Linux Docker runtime

Linux Optional OS Interaction Proof:
  live-certified in Linux Docker runtime

Linux full multi-phase Core Platform Proof:
  not separately certified by Linux Docker profile

Linux native-host deployment:
  not separately certified

macOS:
  implemented, not live-certified
```

Certification profile `windows_native_runtime` certifies:

```text
platform_application_hosting
platform_windows_interaction
```

Evidence:

```text
applications/local_workspace_application/docs/evidence/LKW_WINDOWS_NATIVE_CERTIFICATION.json
```

Not certified by this Windows native profile:

```text
full multi-phase Core Platform Proof (not re-executed by this run)
Windows Service installation
Windows desktop or tray integration
Linux native-host
macOS
```

Historical Windows full Core Platform Proof reviewer evidence remains
valid and is not silently downgraded by this refresh. This profile
adds a receipt-backed validation of the current shared architecture.

Certification profile `linux_docker_runtime` certifies:

```text
platform_application_hosting
platform_linux_interaction
```

Not certified by this Linux Docker profile:

```text
full multi-phase Core Platform Proof
native Linux host deployment
systemd service integration
native Linux desktop integration
native package installation
macOS
```

Do not read Linux Docker runtime certification as universal Linux
distribution certification, native-host deployment certification, or
full multi-phase Core Platform Proof certification.

Do not read Windows Application Hosting certification as the complete
multi-phase Core Platform Proof.

Local proof endpoints:

```text
LKW API         http://127.0.0.1:8020
Elasticsearch   http://127.0.0.1:9200
Kibana          http://127.0.0.1:5601
Kafka UI        http://127.0.0.1:8085
Mongo Express   http://127.0.0.1:8086
Sentry UI       http://127.0.0.1:9000
```

---

## Choose your operating system

### Windows

Shared core entrypoint implemented and live-tested.

Complete the Core Platform Proof through the shared Python runner
(Windows BAT launcher) or the numbered core steps below.

Optional Windows PowerShell interaction proof remains separate.

The Windows interaction proof is not required for core completion.

### Linux

Shared core entrypoint implemented.

The Linux launcher invokes the same Python core-platform runner.

```text
Linux Application Hosting Proof:
  live-certified in Linux Docker runtime

Linux full multi-phase Core Platform Proof:
  not separately certified in Linux Docker runtime
```

Native Linux host installation was not separately certified.

Optional Linux interaction is live-certified in Linux Docker runtime
via:

```text
applications/local_workspace_application/scripts/run-lkw-linux-container-certification.bat
```

Evidence artifact:

```text
applications/local_workspace_application/docs/evidence/LKW_LINUX_DOCKER_CERTIFICATION.json
```

Do not run Windows .bat or Windows PowerShell interaction steps.

### macOS

Shared core entrypoint implemented.

The macOS launcher invokes the same Python core-proof runner.

macOS core execution is not live-certified.

The optional macOS interaction client and proof runner are
implemented under PROOF-PORTABILITY-1C and are not live-certified.

Do not run Windows .bat or Windows PowerShell interaction steps.

---

## Operating-system proof status

| Operating system | Core reviewer path                       | Optional OS interaction proof                         | Certification status                          |
| ---------------- | ---------------------------------------- | ----------------------------------------------------- | --------------------------------------------- |
| Windows          | Shared Python runner through Windows BAT | Shared Python interaction proof through Windows BAT   | Application hosting + interaction live-certified on native Windows (`windows_native_runtime`); historical full Core reviewer path preserved |
| Linux            | Shared Python runner through Linux SH    | Shared Python interaction proof through Linux SH      | Application hosting + interaction live-certified in Linux Docker runtime; full multi-phase Core Platform Proof not separately certified |
| macOS            | Shared Python runner through macOS SH    | Shared Python interaction proof through macOS SH      | Implemented, not certified                    |

```text
Implemented:
  executable repository path exists and is contract-tested

Live-certified:
  the path has completed a real run on that OS and produced
  its required persisted evidence

Planned:
  no implementation or certification claim is made
```

---

## Core prerequisites

```text
Docker Desktop or Docker Engine with Docker Compose
Python 3.12
uv
repository checkout
```

## Current reviewer-command requirements

```text
Windows:
  Docker, Python 3.12 and uv
  Windows PowerShell required only for the optional Windows
  interaction proof

Linux:
  Docker Engine/Desktop with Compose, Python 3.12, uv,
  POSIX /bin/sh

macOS:
  Docker Desktop with Compose, Python 3.12, uv,
  POSIX /bin/sh
```

This describes the current reviewer command wrappers only.
It does not imply that the hosting engine itself is Windows-only.

Run all commands from the repository root.

---

## After Product Quick Start

Product Quick Start and Core Platform Proof use **separate execution
lifecycles**.

Product Quick Start intentionally leaves its canonical `intergrax_lkw` stack
running on the host for inspection. Core Platform Proof starts an isolated
`lkw-core-platform-proof` stack and requires exclusive access to its documented
local host ports (including `8020`). The Trusted Ask live proof uses
`lkw-trusted-ask-workspace-proof` with the same port constraints.

If port `8020` or another required LKW port is already owned by Product Quick
Start, Core Platform Proof, Trusted Ask proof, or another process, the runner
should report occupied-port ownership and a recommended action where available.
Do not delete volumes or reset data by default - stop the conflicting documented
stack non-destructively, then rerun the path you want.

Before running the one-command Core Platform Proof below, stop the Product Quick
Start stack with the supported non-destructive lifecycle command documented in
[LKW Quick Start](../product/QUICKSTART.md#stop-the-stack).

---

## Recommended one-command Core Platform Proof

### Windows

```bat
applications\local_workspace_application\scripts\run-lkw-core-platform-proof-windows.bat
```

### Linux

```sh
./applications/local_workspace_application/scripts/run-lkw-core-platform-proof-linux.sh
```

### macOS

```sh
./applications/local_workspace_application/scripts/run-lkw-core-platform-proof-macos.sh
```

```text
All three launchers invoke the same Python implementation.

The launchers contain no proof workload or acceptance logic.

The numbered Core Steps 1–13 below define the proof phases,
expected evidence and manual inspection boundaries.

A reviewer using the one-command entrypoint does not run the
optional OS interaction proof as part of core completion.

The shared core entrypoint was delivered by PROOF-PORTABILITY-1B.
Shared OS interaction client/proof plumbing was delivered by
PROOF-PORTABILITY-1C.
macOS live certification remains open; Linux Docker runtime and
native Windows shared-runner refresh certifications are recorded
under PROOF-PORTABILITY-1D.
```

---

## Step 1 - Start a clean local proof stack

Canonical **all-in-one** startup (base stack + every top-level
`docker-compose.*.yml` overlay, including Sentry/Kafka/Elasticsearch when present):

Windows:

```bat
applications\local_workspace_application\scripts\run-local-docker-all.bat
```

Linux/macOS:

```bash
chmod +x applications/local_workspace_application/scripts/run-local-docker-all.sh
applications/local_workspace_application/scripts/run-local-docker-all.sh
```

These helpers are the reviewer path for a full local proof environment.
They target the isolated Compose project `lkw-core-platform-proof` (same as the
one-command Core Platform Proof runner). They are **not** required for every
minimal LKW launch (base compose only).

For a **hard reset** (remove containers/volumes and local Sentry proof
runtime state, then start the same all-in-one path):

Windows:

```bat
applications\local_workspace_application\scripts\hard-reset-local-docker-all.bat
```

Expected result:

```text
The script finishes and returns to the command prompt.
It launches Docker startup separately instead of keeping this terminal inside a live startup stream.
The last lines point to the next status check.
```

Do not wait on Docker progress output manually. Step 2 is the readiness check.

---

## Step 2 - Verify the stack with the proof status checker

Run:

```bat
applications\local_workspace_application\scripts\check-lkw-platform-proof-status.bat
```

Expected result:

```text
proof_status=PASS
next_step=run-sentry-observability-proof
```

If you get:

```text
proof_status=WAIT
```

wait 30-60 seconds and run the same command again.

Then verify LKW health:

```powershell
curl -i http://127.0.0.1:8020/health
```

Expected result:

```text
HTTP/1.1 200 OK
{"status":"ok"}
```

The raw Docker status command is only for troubleshooting, not for the normal reviewer path.

---

## Step 3 - Emit one controlled problem signal into local Sentry

Run:

```bat
applications\local_workspace_application\scripts\run-sentry-observability-proof.bat --run-id lkw-sentry-live-001 --correlation-id lkw-sentry-live-001
```

Expected result:

```text
proof_result=PASS
backend=sentry
sentry_mode=local_docker
safety_check=passed
sentry_event_sent=true
```

---

## Step 4 - Open the generated Sentry issue

Open local Sentry:

```text
http://127.0.0.1:9000
```

Use this local proof login:

```text
email:    admin@intergrax.local
password: proof-local-only
```

Open the LKW proof project directly:

```text
http://127.0.0.1:9000/organizations/intergrax-local/issues/?project=2
```

Expected: one issue is visible for `lkw-sentry-live-001`.

Useful tags to check:

```text
intergrax.problem_kind        lkw.proof_controlled_failure
intergrax.problem_error_code  LKW_PROOF_CONTROLLED_FAILURE
intergrax.run_id              lkw-sentry-live-001
intergrax.correlation_id      lkw-sentry-live-001
```

---

## Step 5 - Run the Elasticsearch/Kibana proof helper

Windows:

```bat
applications\local_workspace_application\scripts\run-lkw-elasticsearch-proof.bat
```

Expected result:

```text
Proof result: PASS
run_id=<generated_run_id>
kibana_url=http://127.0.0.1:5601
elasticsearch_validation=passed
```

Copy the printed `run_id`.

---

## Step 6 - Open Kibana and inspect the run timeline

Open Kibana:

```text
http://127.0.0.1:5601
```

Create a data view if Kibana asks for one:

```text
Name: intergrax-lkw-observability
Index pattern: intergrax-lkw-observability
Timestamp field: @timestamp
```

Open:

```text
Analytics -> Discover
```

Set time range:

```text
Last 24 hours
```

Use the filter printed by the helper:

```text
intergrax.run_id: "<generated_run_id>"
```

Expected event types:

```text
tool_requested
tool_completed
task_completed
```

---

## Step 7 - Verify persistent local knowledge after restart

Run:

```bat
applications\local_workspace_application\scripts\run-lkw-persistence-proof.bat
```

Expected result:

```text
proof_result=PASS
proof_kind=persistent_vector_storage
restart_mode=non_destructive
volumes_removed=false
before_restart_results=1
after_restart_results=1
reindexed_after_restart=false
```

This proof:

- indexes a marker document into the local vector store,
- verifies search before restart,
- restarts LKW and Qdrant without deleting Docker volumes,
- searches again without reindexing.

`PASS` means indexed local knowledge survived the restart.

Latest recorded live result: [`LKW_5_PERSISTENCE_VERIFICATION.md`](../LKW_5_PERSISTENCE_VERIFICATION.md).

Do not use hard-reset-local-docker-all between the before/after search. Hard reset removes volumes and invalidates this persistence proof.

---

## Step 8 - Verify background task / queue platform proof

Run:

```bat
applications\local_workspace_application\scripts\run-lkw-background-task-proof.bat
```

The helper is idempotent: it starts or refreshes the combined Kafka + MongoDB overlay stack before running the proof, even if the full proof stack was already started in Step 1.

Expected result:

```text
proof_result=PASS
proof_kind=platform_background_task
task_name=lkw.background_ingest.v1
message_bus_provider=kafka
enqueue_mode=real_provider
worker_execution=asynchronous
task_status=SUCCEEDED
task_result_available=true
handler_resolved=true
worker_runtime_received=true
index_ingested=1
search_results=<n>
evidence_marker_found=true
kafka_ui_url=http://127.0.0.1:8085
kafka_topics=intergrax.tasks.<host tenant label>-<digest>,intergrax.task-events,intergrax.task-status,intergrax.task-results
mock_queue=false
inmemory_bypass=false
direct_handler_call=false
direct_indexer_call=false
run_id=<generated_run_id>
correlation_id=<generated_correlation_id>
task_id=<task_id>
marker=<proof_marker>
collection_id=local_workspace
proof_receipt_recorded=true
proof_receipt_verified=true
proof_receipt_store=platform
document_store_provider=mongodb
proof_receipt_id=<generated_proof_id>
proof_receipt_run_id=<generated_run_id>
proof_receipt_result=PASS
proof_receipt_query_verified=true
mongo_express_url=http://127.0.0.1:8086
markdown_source_of_truth=false
direct_mongodb_write=false
direct_pymongo_from_lkw=false
```

Acceptance notes:

- `search_results` must be greater than or equal to `1`; the exact value may vary between runs.
- `run_id`, `correlation_id`, `task_id`, and `marker` are generated per run. Copy them if you want to inspect Kafka UI manually.

This proof:

- enqueues a real `LkwBackgroundIngestJob` through platform `message_bus.enqueue`,
- routes the `TaskRequest` through a **real local message bus provider** in the proof stack (Kafka in Docker),
- executes the registered handler through the platform worker path **asynchronously** (enqueue returns before work completes),
- inspects lifecycle through provider-neutral `message_bus.get_status` / `message_bus.get_result`,
- verifies indexed content through `local.workspace.search` after the task succeeds,
- constructs a `ProofReceipt` from the actual live evidence,
- stores it through `ProofReceiptStore` → platform `DocumentStore` → `MongoDBDocumentStoreIntegration`,
- verifies read-back and query before printing final `proof_result=PASS`,
- fails if receipt persistence is unavailable.

**Platform proof guardrails - this step is not satisfied by:**

- mocks or fake queue implementations,
- in-memory-only or synchronous in-process bypasses,
- unit-test-only handler invocation without the live `message_bus.*` tool surface,
- calling `local.workspace.index` directly while skipping enqueue / queue / worker lifecycle.

The proof stack must include a configured `message_bus` integration, a running broker/queue backend, a worker consumer for `lkw.background_ingest.v1`, and a live MongoDB document store for receipt persistence. LKW remains the proof workload; platform owns contracts, tools, provider adapters, worker execution, and receipt storage.

Open Kafka UI:

```text
http://127.0.0.1:8085
```

Topics to inspect:

```text
intergrax.tasks.<host tenant label>-<digest>
intergrax.task-events
intergrax.task-status
intergrax.task-results
```

Expected in Kafka UI:

- `TaskRequest` message exists for the printed `run_id` / `correlation_id` in the task topic of the host tenant (`intergrax.tasks.<host tenant label>-<digest>`, printed first in `kafka_topics`),
- lifecycle events `task.enqueued`, `task.started`, `task.succeeded`, `task.result_stored` exist in `intergrax.task-events`,
- status/result records exist in `intergrax.task-status` / `intergrax.task-results`.

---

## Step 9 - Inspect the structured ProofReceipt in Mongo Express

After Step 8 prints `proof_receipt_recorded=true` and `proof_receipt_verified=true`, inspect the persisted receipt.

### Open Mongo Express

```text
http://127.0.0.1:8086
```

### Select

```text
database: intergrax_proofs
collection: proof_receipts
```

### Find the receipt

Use the values printed by Step 8:

```text
proof_receipt_id
proof_receipt_run_id
task_id
```

Each stored document is a MongoDB row mapped from `DocumentRecord`. The `data` field contains the full `ProofReceipt` JSON (`schema_version`, `proof_id`, `proof_kind`, `application_id`, `result`, `run_id`, `correlation_id`, `task_id`, `provider_evidence`, `domain_evidence`, `guardrails`, `metadata`, `recorded_at`). Partition and row keys are derived as:

```text
partition_key = proof_receipts/local_workspace
row_key       = proof/platform_background_task/<run_id>
```

### Reviewer checks

Verify in the stored `data` object:

```text
schema_version = intergrax.proof_receipt.v1
application_id = local_workspace
proof_kind = platform_background_task
result = PASS
run_id matches Step 8
correlation_id matches Step 8
task_id matches Step 8
provider_evidence.message_bus_provider = kafka
provider_evidence.worker_execution = asynchronous
provider_evidence.task_status = SUCCEEDED
domain_evidence.task_name = lkw.background_ingest.v1
domain_evidence.search_results >= 1
domain_evidence.evidence_marker_found = true
guardrails.mock_queue = false
guardrails.inmemory_bypass = false
guardrails.direct_handler_call = false
guardrails.direct_indexer_call = false
guardrails.direct_mongodb_write = false
guardrails.direct_pymongo_from_lkw = false
guardrails.markdown_source_of_truth = false
```

### Authority

The MongoDB `ProofReceipt` is the source of truth for this run. This markdown page explains how to execute and inspect the proof but does not store the authoritative result.

### Historical example (non-authoritative)

Older markdown-only closeout blocks are retained only as examples. They are not the live source of truth once receipt recording is enabled.

```text
example_only=true
recorded=2026-07-09
message_bus_provider=kafka
worker_execution=asynchronous
```

---

## Step 10 - Run the Application Hosting proof

Run:

```bat
applications\local_workspace_application\scripts\run-lkw-hosting-proof.bat
```

Optional deterministic reviewer command:

```bat
applications\local_workspace_application\scripts\run-lkw-hosting-proof.bat --run-id lkw-hosting-live-001 --correlation-id lkw-hosting-live-001
```

The helper is idempotent: it starts or refreshes only MongoDB and Mongo Express before running the proof. It does not start the Docker LKW application, Kafka, Redis, Qdrant, Elasticsearch, or Sentry. The accepted APP-HOST-8C/8D live tests own the real hosted LKW processes.

Expected result:

```text
proof_result=PASS
proof_kind=platform_application_hosting
proof_tests_passed=3

foreground_ready=true
real_index_before_restart=true
instance_conflict_verified=true
first_process_remained_ready=true

foreground_clean_stop=true
foreground_shutdown_reason=<signal.sigterm|signal.sigbreak>
replacement_process_ready=true
instance_lock_released=true
replacement_clean_stop=true

restart_requested=true
first_instance_id=<actual first ID>
second_instance_id=<actual second ID>
instance_id_changed=true

first_attempt_exit_kind=restart_requested
first_attempt_cleanup_verified=true
first_lease_released=true
first_context_closed=true

stopped_events_verified=true
restart_events_verified=true

second_instance_ready=true
real_index_after_restart=true

profile_digest=<sha256 digest>
definition_digest=<sha256 digest>
profile_digest_preserved=true
definition_digest_preserved=true

final_exit_kind=clean_stop
final_cleanup_verified=true
final_lease_released=true
final_context_closed=true
final_lock_reacquired=true

proof_receipt_recorded=true
proof_receipt_verified=true
proof_receipt_query_verified=true
proof_receipt_store=platform
document_store_provider=mongodb

proof_receipt_id=<generated_proof_id>
proof_receipt_run_id=<generated_run_id>
proof_receipt_result=PASS
correlation_id=<correlation_id>

mongo_express_url=http://127.0.0.1:8086

inmemory_receipt_store=false
direct_mongodb_write=false
direct_pymongo_from_lkw=false
markdown_source_of_truth=false
manual_evidence_injection=false
```

This proof:

- starts only MongoDB and Mongo Express,
- runs the exact accepted APP-HOST-8C/8D live tests,
- collects structured JUnit evidence,
- records one `ProofReceipt`,
- verifies write/read/query,
- prints `PASS` only after verification.

A green unit test alone is not APP-HOST-8E acceptance.

The reviewer command must complete with `proof_result=PASS` and a verified MongoDB-backed `ProofReceipt`.

This step does not claim Windows Service, systemd, launchd, reboot persistence, service-manager installation, production HA, multi-node supervision, crash recovery, or restart exhaustion.

---

## Step 11 - Inspect the Application Hosting ProofReceipt in Mongo Express

After Step 10 prints `proof_receipt_recorded=true` and `proof_receipt_verified=true`, inspect the persisted hosting receipt.

### Open Mongo Express

```text
http://127.0.0.1:8086
```

### Select

```text
database: intergrax_proofs
collection: proof_receipts
```

### Find the receipt

Use the values printed by Step 10:

```text
proof_receipt_id
proof_receipt_run_id
proof_kind = platform_application_hosting
```

Each stored document is a MongoDB row mapped from `DocumentRecord`. The `data` field contains the full `ProofReceipt` JSON. Partition and row keys are derived as:

```text
partition_key = proof_receipts/local_workspace
row_key       = proof/platform_application_hosting/<run_id>
```

### Reviewer checks

Verify in the stored `data` object:

```text
schema_version = intergrax.proof_receipt.v1
application_id = local_workspace
proof_kind = platform_application_hosting
result = PASS
run_id matches Step 10
correlation_id matches Step 10
provider_evidence.foreground_execution = real_subprocess
provider_evidence.supervisor = HostedApplicationSupervisor
provider_evidence.engine = HostedApplicationEngine
provider_evidence.instance_guard = FileHostedApplicationInstanceGuard
provider_evidence.evidence_source = pytest_junit_properties
provider_evidence.selected_live_tests = 3
provider_evidence.receipt_document_store_provider = mongodb
domain_evidence.foreground_ready = true
domain_evidence.real_index_before_restart = true
domain_evidence.instance_conflict_verified = true
domain_evidence.first_process_remained_ready = true
domain_evidence.foreground_clean_stop = true
domain_evidence.instance_lock_released = true
domain_evidence.restart_requested = true
domain_evidence.first_instance_id != domain_evidence.second_instance_id
domain_evidence.instance_id_changed = true
domain_evidence.first_attempt_exit_kind = restart_requested
domain_evidence.first_attempt_cleanup_verified = true
domain_evidence.first_lease_released = true
domain_evidence.first_context_closed = true
domain_evidence.restart_events_verified = true
domain_evidence.second_instance_ready = true
domain_evidence.real_index_after_restart = true
domain_evidence.profile_digest_preserved = true
domain_evidence.definition_digest_preserved = true
domain_evidence.final_exit_kind = clean_stop
domain_evidence.final_cleanup_verified = true
domain_evidence.final_lease_released = true
domain_evidence.final_context_closed = true
domain_evidence.final_lock_reacquired = true
guardrails.mock_hosting_runtime = false
guardrails.fake_supervisor = false
guardrails.fake_engine = false
guardrails.fake_instance_guard = false
guardrails.inmemory_receipt_store = false
guardrails.direct_mongodb_write = false
guardrails.direct_pymongo_from_lkw = false
guardrails.markdown_source_of_truth = false
guardrails.manual_evidence_injection = false
```

### Authority

The MongoDB ProofReceipt is the authoritative outcome for the Application Hosting proof run.

The pytest JUnit file is temporary evidence transport.

The terminal summary is a reviewer convenience.

This markdown page is the execution and inspection guide.

None of those replaces the persisted ProofReceipt.

---

## Step 12 - Run the File Watcher E2E proof

Run:

```bat
applications\local_workspace_application\scripts\run-lkw-file-watcher-e2e-proof.bat
```

The command:

```text
starts the required stack
warms the real search/embedding path
creates the file only after baseline
uses no manual indexing command
verifies exact source_ref
restarts the mechanism non-destructively
verifies checkpoint restore
records and verifies ProofReceipt
```

Expected core PASS fields:

```text
proof_result=PASS
proof_kind=file_watcher_persistent_search
embedding_warmup_completed=true
reviewer_rerun_required=false
trigger=filesystem_create
manual_index_command=false
direct_enqueue=false
message_bus_provider=kafka
worker_execution=asynchronous
vector_store_provider=qdrant
persistent_index=true
watcher_checkpoint_ready=true
watcher_restored_after_restart=true
task_topic_increased=true
source_ref_found_before_restart=true
restart_mode=non_destructive
volumes_removed=false
source_file_modified_after_index=false
reindexed_after_restart=false
duplicate_enqueue_after_restart=false
source_ref_found_after_restart=true
proof_receipt_recorded=true
proof_receipt_verified=true
proof_receipt_query_verified=true
proof_receipt_store=platform
document_store_provider=mongodb
proof_receipt_result=PASS
proof_receipt_application_id=local_workspace
proof_receipt_task=LKW.7C2
markdown_source_of_truth=false
direct_mongodb_write=false
direct_pymongo_from_lkw=false
manual_evidence_injection=false
```

---

## Step 13 - Inspect the File Watcher ProofReceipt in Mongo Express

After Step 12 prints `proof_receipt_recorded=true` and `proof_receipt_verified=true`, inspect the persisted file-watcher receipt.

Open:

```text
http://127.0.0.1:8086
```

Select:

```text
database:
  intergrax_proofs

collection:
  proof_receipts
```

Document identity:

```text
partition_key =
  proof_receipts/local_workspace

row_key =
  proof/file_watcher_persistent_search/<run_id>
```

Reviewer checks:

```text
schema_version = intergrax.proof_receipt.v1
application_id = local_workspace
proof_kind = file_watcher_persistent_search
result = PASS
run_id matches printed proof_receipt_run_id
provider_evidence.message_bus_provider = kafka
provider_evidence.worker_execution = asynchronous
provider_evidence.enqueue_trigger = filesystem_create
provider_evidence.checkpoint_restore_verified = true
provider_evidence.vector_store_provider = qdrant
provider_evidence.persistent_index = true
provider_evidence.document_store_provider = mongodb
provider_evidence.task_topic_increased = true
provider_evidence.duplicate_enqueue_after_restart = false
domain_evidence.embedding_warmup_completed = true
domain_evidence.reviewer_rerun_required = false
domain_evidence.source_ref_found_before_restart = true
domain_evidence.source_ref_found_after_restart = true
domain_evidence.source_file_modified_after_index = false
domain_evidence.reindexed_after_restart = false
guardrails.manual_index_command = false
guardrails.direct_enqueue = false
guardrails.direct_indexer_call = false
guardrails.direct_ingest_call = false
guardrails.direct_mongodb_write = false
guardrails.direct_pymongo_from_lkw = false
guardrails.markdown_source_of_truth = false
```

### Authority

The MongoDB-backed ProofReceipt is authoritative.

Terminal output is a reviewer convenience.

This markdown page is the execution and inspection guide.

---

## Managed Workspace and Folder Source

This section verifies the first complete LKW product scenario on a
real host through public HTTP endpoints only:

```text
create workspace
→ attach local folder
→ request sync (202 + persisted queued operation)
→ interrupt / restart host while durable work is pending
→ observe durable execution resume or fail-closed retry
→ completed operation
→ search inside the workspace with complete structured evidence
→ confirm source references and isolation
→ verify receipt (no router filesystem fallback)
```

It is not a separate infrastructure proof. It exercises the product
API and records proof kind `managed_workspace_folder_sync`.

Hardening (`LKW-PRODUCT-1-HARDENING`) requires durable MessageBus
execution for sync and typed `search_summary` evidence on `TaskResult`
- the HTTP router must not read source files or invent scores/snippets.

### Windows (current certified product path)

```bat
applications\local_workspace_application\scripts\run-lkw-managed-workspace-live-proof.bat
```

The launcher starts MongoDB (durable workspace state), runs a real
LKW host, creates a temporary folder with two marker files, and
drives the public API end-to-end.

### Linux / macOS

```sh
./applications/local_workspace_application/scripts/run-lkw-managed-workspace-live-proof.sh
```

Do not treat Linux/macOS as certified for this product flow until
the launcher has been run on that OS.

### Public endpoints used by the proof

| Step | Method | Path |
|------|--------|------|
| Create workspace | `POST` | `/v1/local_workspace/workspaces` |
| Register folder source | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/sources` |
| Start sync | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/sources/{source_id}/sync` |
| Poll operation | `GET` | `/v1/local_workspace/operations/{operation_id}` |
| Search workspace | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/search` |

Tenant scope is taken from request context or the `X-Tenant-Id`
header. Do not pass another tenant's id in the body to cross
tenant boundaries.

### Manual reviewer checks (optional)

1. Create a workspace with a clear name (for example `Buildlogic Legal Case`).
2. Register an allowlisted local folder as `source_type=local_folder`.
3. Confirm a path outside the allowlist returns `400`.
4. Start sync and poll until `status=completed`.
5. Search for each marker and confirm `source_path` / `file_name`.
6. Create a second workspace and confirm the first marker is absent.
7. Restart the host and `GET` the original workspace - it must still exist.
8. Inspect the ProofReceipt in Mongo Express for
   `proof_kind=managed_workspace_folder_sync`.

### Expected PASS signals

```text
proof_result=PASS
proof_kind=managed_workspace_folder_sync
receipt_recorded=true
receipt_verified=true
```

Domain evidence must include:

```text
workspace_created=true
source_registered=true
source_policy_verified=true
sync_operation_completed=true
documents_indexed>=2
search_results_verified=true
source_references_verified=true
workspace_isolation_verified=true
second_sync_idempotent=true
direct_provider_write=false
original_files_modified=false
sync_requested=true
operation_persisted=true
operation_queued=true
host_or_worker_interrupted=true
operation_not_lost=true
operation_completed_after_restart=true
duplicate_delivery_safe=true
concurrent_sync_blocked_or_reused=true
search_structured_evidence_present=true
document_id_present=true
source_id_present=true
workspace_id_present=true
source_path_present=true
file_name_present=true
real_score_present=true
real_snippet_present=true
metadata_present=true
router_file_read_used=false
diagnostic_reconstruction_used=false
synthetic_score_used=false
```

### Authority

The live launcher and the recorded ProofReceipt are authoritative.
This markdown page is the external execution guide.

---

## Trusted Ask Workspace (MVP-2)

This section is the **authoritative** MVP-2 live proof. It verifies the
surface-neutral HTTP Ask Workspace vertical slice against the canonical
Docker Compose LKW stack with **persistent Qdrant** and **MongoDB**:

```text
canonical Compose (local_workspace + qdrant + lkw-mongodb + ollama)
→ real managed workspace
→ synchronized local documents (once)
→ POST /ask (first grounded answer + projected citations)
→ non-destructive restart of local_workspace and qdrant
→ no resync / no reindex
→ POST /ask with a different question (new Qdrant-backed retrieval)
→ GET first Ask run (MongoDB-backed run durability; answer/citations unchanged)
```

Authoritative durability claims:

```text
Qdrant-backed retrieval
non-destructive Qdrant restart
new Ask without resync
MongoDB-backed old-run read
```

Unit and API tests may use in-memory fakes for speed. Those tests are **not**
the authoritative persistence evidence. The authoritative live proof uses
Qdrant (`LOCAL_WORKSPACE_VECTOR_STORE=qdrant`) and must not force `inmemory`.

Slack and Teams are out of scope for this proof.

### Command

```sh
uv run --extra integrations-mongodb python applications/local_workspace_application/scripts/run-lkw-ask-workspace-live-proof.py
```

The script starts or refreshes the canonical Compose files:

```text
applications/local_workspace_application/docker/docker-compose.yml
applications/local_workspace_application/docker/docker-compose.mongodb.yml
```

The authoritative Qdrant-backed Ask proof uses a prebuilt LKW image containing
`integrations-mongodb` (deterministic `uv sync` at image build). Compose does
not install Python dependencies at runtime.

Requires the Compose LLM boundary (`INTERGRAX_LLM_PROVIDER` / Ollama in stack).

`--skip-docker` may be used only when the canonical stack is already running
and is demonstrably configured with Qdrant. It must not bypass Qdrant
verification and still print `PASS`.

### Public endpoints

| Step | Method | Path |
|------|--------|------|
| Create workspace | `POST` | `/v1/local_workspace/workspaces` |
| Register folder source | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/sources` |
| Start sync | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/sources/{source_id}/sync` |
| Search (preflight) | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/search` |
| Ask | `POST` | `/v1/local_workspace/workspaces/{workspace_id}/ask` |
| Read completed Ask run | `GET` | `/v1/local_workspace/asks/{run_id}` |

### Expected PASS signals

```text
proof_result=PASS
proof_kind=trusted_ask_qdrant_durability
vector_store_provider=qdrant
inmemory_vector_store=false
qdrant_restart_performed=true
volumes_removed=false
resync_after_restart=false
reindex_after_restart=false
first_ask_status=completed
second_ask_status=completed
second_ask_after_restart=true
old_run_read_after_restart=true
old_run_answer_unchanged=true
old_run_citations_unchanged=true
```

The proof prints tenant/workspace/source/run identifiers for reviewer inspection.
Generated marker documents under `sample_docs/` are removed after the run and
must not be committed.

---

## Core Platform Proof completion

The Core Platform Proof is complete when the required core steps
have produced their expected PASS results and authoritative
ProofReceipt records.

No operating-system interaction proof is required for core
completion.

---

# Optional operating-system interaction proofs

This section is optional.

A PASS result extends the evidence set with one OS-specific client
adapter proof recorded through the shared Python interaction proof
runner.

Its omission does not invalidate the Core Platform Proof.

Run the matching OS launcher only on that operating system.

## Windows users - Optional W1: Run the Windows PowerShell interaction proof

Windows optional interaction remains implemented and live-certified
on native Windows through the shared Python client and shared OS
interaction proof runner.

Native Windows certification profile `windows_native_runtime`
live-certifies Application Hosting plus this interaction proof:

```bat
applications\local_workspace_application\scripts\run-lkw-windows-native-certification.bat
```

Evidence:

```text
applications/local_workspace_application/docs/evidence/LKW_WINDOWS_NATIVE_CERTIFICATION.json
```

Run the interaction proof alone:

```bat
applications\local_workspace_application\scripts\run-lkw-windows-interaction-proof.bat
```

Optional deterministic reviewer command:

```bat
applications\local_workspace_application\scripts\run-lkw-windows-interaction-proof.bat --run-id lkw-windows-interaction-live-001 --correlation-id lkw-windows-interaction-live-001
```

The public BAT delegates to `run-lkw-os-interaction-proof.py --os-family windows`.

The shared runner starts only MongoDB and Mongo Express.

The live test starts hosted LKW itself.

The live test invokes the thin PowerShell wrapper, which launches
the shared Python interaction client.

The shared client calls only `/v1/interactions/intake`.

A green static/unit test alone does not close live certification.

Expected result:

```text
proof_result=PASS
proof_kind=platform_windows_interaction
proof_tests_passed=1
os_family=windows
adapter_invoked=true
adapter_id=lkw.windows_powershell
client_runtime=python
wrapper_runtime=windows_powershell
powershell_runtime=Windows PowerShell
transport=http
intake_endpoint=/v1/interactions/intake
interaction_surface=lab_json
interaction_channel=lab
hosted_ready=true
index_executed=true
index_state=completed
index_task_id=<actual ID>
index_run_id=<actual ID>
search_executed=true
search_state=completed
search_task_id=<actual ID>
search_run_id=<actual ID>
task_ids_distinct=true
run_ids_distinct=true
graceful_stop=true
cleanup_verified=true
proof_receipt_recorded=true
proof_receipt_verified=true
proof_receipt_query_verified=true
proof_receipt_store=platform
document_store_provider=mongodb
proof_receipt_id=<generated ID>
proof_receipt_run_id=<run ID>
proof_receipt_result=PASS
correlation_id=<correlation ID>
mongo_express_url=http://127.0.0.1:8086
direct_run_endpoint=false
direct_task_executor_call=false
direct_nexus_call=false
fake_interaction_service=false
new_platform_interaction_adapter=false
generic_os_hosting_adapter=false
service_installation=false
manual_evidence_injection=false
inmemory_receipt_store=false
direct_mongodb_write=false
direct_pymongo_from_lkw=false
markdown_source_of_truth=false
```

---

## Windows users - Optional W2: Inspect the Windows Interaction ProofReceipt

After Optional W1 prints `proof_receipt_recorded=true` and `proof_receipt_verified=true`, inspect the persisted Windows interaction receipt.

Open:

```text
http://127.0.0.1:8086
```

Select:

```text
database:
  intergrax_proofs

collection:
  proof_receipts
```

Filter:

```text
proof_kind = platform_windows_interaction
run_id = <printed proof_receipt_run_id>
```

Document identity:

```text
partition_key = proof_receipts/local_workspace
row_key = proof/platform_windows_interaction/<run_id>
```

Reviewer checks:

```text
schema_version = intergrax.proof_receipt.v1
application_id = local_workspace
proof_kind = platform_windows_interaction
result = PASS
provider_evidence.os_family = windows
provider_evidence.os_adapter = lkw.windows_powershell
provider_evidence.client_runtime = python
provider_evidence.wrapper_runtime = windows_powershell
provider_evidence.intake_endpoint = /v1/interactions/intake
provider_evidence.intake_service = InteractionIntakeService
provider_evidence.execution_boundary = LocalWorkspaceTaskExecutor
provider_evidence.orchestrator = NexusLoop
domain_evidence.adapter_invoked = true
domain_evidence.interaction_surface = lab_json
domain_evidence.interaction_channel = lab
domain_evidence.powershell_runtime = Windows PowerShell
domain_evidence.index_executed = true
domain_evidence.index_state = completed
domain_evidence.index_task_id is non-empty
domain_evidence.index_run_id is non-empty
domain_evidence.search_executed = true
domain_evidence.search_state = completed
domain_evidence.search_task_id is non-empty
domain_evidence.search_run_id is non-empty
domain_evidence.task_ids_distinct = true
domain_evidence.run_ids_distinct = true
domain_evidence.graceful_stop = true
domain_evidence.cleanup_verified = true
guardrails.direct_run_endpoint = false
guardrails.direct_task_executor_call = false
guardrails.direct_nexus_call = false
guardrails.fake_interaction_service = false
guardrails.new_platform_interaction_adapter = false
guardrails.generic_os_hosting_adapter = false
guardrails.service_installation = false
guardrails.direct_mongodb_write = false
guardrails.markdown_source_of_truth = false
```

### Authority

MongoDB ProofReceipt is authoritative.

JUnit is temporary evidence transport.

Terminal output is reviewer convenience.

Markdown is the execution and inspection guide.

---

## Linux users - Optional interaction proof

Status: implemented and live-certified in Linux Docker runtime

Linux has a thin shell wrapper and shares the Python interaction
client and OS interaction proof runner.

Native Linux host deployment is not separately certified.

Automated Linux Docker runtime certification profile
`linux_docker_runtime` live-certifies:

```text
Linux Application Hosting Proof (platform_application_hosting)
Linux Optional OS Interaction Proof (platform_linux_interaction)
```

The full multi-phase Core Platform Proof is not separately certified
in Linux Docker runtime.

```bat
applications\local_workspace_application\scripts\run-lkw-linux-container-certification.bat
```

Evidence:

```text
applications/local_workspace_application/docs/evidence/LKW_LINUX_DOCKER_CERTIFICATION.json
```

Direct Linux host launcher (when already on Linux):

```sh
./applications/local_workspace_application/scripts/run-lkw-linux-interaction-proof.sh
```

Frozen identity:

```text
os_family=linux
proof_kind=platform_linux_interaction
adapter_id=lkw.linux_shell
source=linux_shell
wrapper_runtime=posix_sh
```

Do not substitute the Windows PowerShell proof.

Do not describe Linux Docker runtime certification as native Linux
host certification, as certification of every Linux distribution, or
as full multi-phase Core Platform Proof certification.

A Linux ProofReceipt can only be produced by a real successful run
on Linux (native or Linux container). Source-code existence is not
live evidence.

---

## macOS users - Optional interaction proof

Status: implemented, not live-certified

macOS has a thin shell wrapper and shares the Python interaction
client and OS interaction proof runner.

Run only on macOS:

```sh
./applications/local_workspace_application/scripts/run-lkw-macos-interaction-proof.sh
```

Frozen identity:

```text
os_family=macos
proof_kind=platform_macos_interaction
adapter_id=lkw.macos_shell
source=macos_shell
wrapper_runtime=posix_sh
```

Do not substitute the Windows PowerShell proof.

A macOS ProofReceipt can only be produced by a real successful run
on macOS. Source-code existence is not live evidence.

macOS optional interaction is not live-certified until
PROOF-PORTABILITY-1D.

---

## Core reviewer shortcuts

Recommended one-command Core Platform Proof launchers:

```bat
applications\local_workspace_application\scripts\run-lkw-core-platform-proof-windows.bat
```

```sh
./applications/local_workspace_application/scripts/run-lkw-core-platform-proof-linux.sh
./applications/local_workspace_application/scripts/run-lkw-core-platform-proof-macos.sh
```

### Legacy/manual Windows phase commands

```bat
applications\local_workspace_application\scripts\hard-reset-local-docker-all.bat
applications\local_workspace_application\scripts\check-lkw-platform-proof-status.bat
applications\local_workspace_application\scripts\run-sentry-observability-proof.bat --run-id lkw-sentry-live-001 --correlation-id lkw-sentry-live-001
applications\local_workspace_application\scripts\run-lkw-elasticsearch-proof.bat
applications\local_workspace_application\scripts\run-lkw-persistence-proof.bat
applications\local_workspace_application\scripts\run-lkw-background-task-proof.bat
applications\local_workspace_application\scripts\run-lkw-hosting-proof.bat
applications\local_workspace_application\scripts\run-lkw-file-watcher-e2e-proof.bat
```

Then open:

```text
Sentry:        http://127.0.0.1:9000/organizations/intergrax-local/issues/?project=2
Kibana:        http://127.0.0.1:5601
Kafka UI:      http://127.0.0.1:8085
Mongo Express: http://127.0.0.1:8086
```

1. Inspect Kafka lifecycle using `run_id` / `correlation_id`.
2. Inspect MongoDB receipt using `proof_receipt_id` / `proof_receipt_run_id`.
3. Inspect the Application Hosting receipt using `proof_receipt_id` / `proof_receipt_run_id` and `proof_kind=platform_application_hosting`.
4. Inspect the File Watcher receipt using `proof_receipt_id` / `proof_receipt_run_id` and `proof_kind=file_watcher_persistent_search`.

Kafka topics to inspect:

```text
intergrax.tasks.<host tenant label>-<digest>
intergrax.task-events
intergrax.task-status
intergrax.task-results
```

Expected in Kafka UI:

- `TaskRequest` message exists for `run_id` / `correlation_id` in the task topic of the host tenant (`intergrax.tasks.<host tenant label>-<digest>`),
- lifecycle events `task.enqueued`, `task.started`, `task.succeeded`, `task.result_stored` exist in `intergrax.task-events`,
- status/result records exist in `intergrax.task-status` / `intergrax.task-results`.

---

## Optional Windows reviewer shortcut

```bat
applications\local_workspace_application\scripts\run-lkw-windows-interaction-proof.bat
```

Inspect the Windows Interaction receipt using `proof_receipt_id` / `proof_receipt_run_id` and `proof_kind=platform_windows_interaction`.

---

## Token optimization claim guardrails

For token-optimization proof wording and claim boundaries, see [`TOKEN_OPTIMIZATION_CLAIMS.md`](../../../../docs/project/capabilities/TOKEN_OPTIMIZATION_CLAIMS.md).

---

## Target platform proof direction (planned - not completed)

**Status honesty:** The Core Platform Proof above validates indexed local-folder knowledge, Ask Workspace over RAG, background ingest, hosting and observability. The following **planned** proof (`LKW-LIVE-PLATFORM-PROOF-1`) is **not** claimed as completed.

### Already proven (Core Platform Proof)

- LKW starts as a real Tier-3 application with policy-safe observability
- Persistent indexed knowledge across restart
- Background ingest through real message-bus/worker path
- Trusted Ask Workspace over **indexed** RAG with citations and persisted runs
- Managed workspaces, folder sources, file watcher E2E

### Implemented and independently accepted

- Managed-file upload and Source Candidate intake
- End-to-end `WEB_URL` Knowledge Intake (`1B-5-2`, including C1 and C2)
- Deterministic application-level real RAG path proof (production staging allowlist; real indexing, vector write, retrieval and safe citation)
- Trusted Ask Workspace over **indexed** RAG with citations and persisted runs

Accepted Web URL product evidence now additionally establishes the **indexed evidence branch of production Hybrid Ask**:

```text
Web URL
→ real document intake
→ real RAG ingest
→ exact tenant/workspace vector scope
→ production Hybrid Ask composition
→ indexed retrieval
→ grounded answer
→ non-empty citation / Web URL evidence
```

Repository verification path:

```text
uv run pytest applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py::test_web_url_http_worker_and_ask_projection_with_test_doubles applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py::test_web_url_end_to_end_real_rag_ask_proof tests/unit/rag/vectorstore/test_native_vectorstore_contracts.py::test_count_exact_workspace_scope_does_not_masquerade_as_tenant_only -q
```

**Proof classification:** not a live external-website certification; not a live provider proof; not final `LKW-LIVE-PLATFORM-PROOF-1`.

This proof does not establish combined indexed + live evidence, complete live-provider behavior, or complete Hybrid Ask.

### Planned proof (future public claim)

```text
1. Start LKW with Ollama.
2. Create or select a workspace.
3. Upload files; add a Web URL.
4. Configure Microsoft 365, Jira, Confluence (collaboration pack).
5. Configure Databricks, Power BI, Atlan (data pack) - read-only.
6. Ask a Hybrid Ask question requiring indexed and live evidence.
7. Receive one answer with citations and live freshness markers.
8. Restart with vLLM; repeat without changing LKW domain behavior.
```

**Not claimed today:** live vendor querying; Databricks/Power BI/Atlan execution; complete Ollama/vLLM product parity; Hybrid Ask combining indexed and authorized live evidence; final Slack platform proof.

Claim types must be labeled: **real provider proof**, **controlled integration proof**, or **deterministic fixture proof**.

Canonical roadmap: [`applications/local_workspace_application/docs/IMPLEMENTATION_PLAN.md`](../IMPLEMENTATION_PLAN.md) · [`KNOWLEDGE_ACCESS_ARCHITECTURE.md`](../KNOWLEDGE_ACCESS_ARCHITECTURE.md).
