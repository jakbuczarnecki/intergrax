# AFS-W3-23-P3: direct serving and artifact retention classification

Scope: Operator decisions D-02 option (b) (A4-040, EDER-F-0149) and D-03 option (c) (W-10) of
`AFS_W3_23_ABSORBED_SCOPE_DISPOSITION.md`, accepted 2026-12-13. Gate:
`tests/unit/architecture/test_afs_w3_23_serving_classification.py`; the older count gate
`tests/unit/architecture/test_g01_direct_serving_count.py` stays.

## Classification (one table for both parts)

A host is strict-production capable when its profile can resolve to `ExecutionMode.STRICT` and it is
served by the hosted runner (`run_hosted_application`) from an activated process composition.

| Entrypoint | Class | Evidence | Serving | Retention |
| --- | --- | --- | --- | --- |
| `applications/attestation_demo/host/main.py:19` | example | fixed manifest (`manifest.py:67`), eager `app = create_...()` | direct `uvicorn.run`, kept | none, not strict |
| `applications/intergrax_assistant_application/host/main.py:19` | development | `lab_defaults` profile (`environment_profile.py:18`) | direct `uvicorn.run`, kept | none, not strict |
| `applications/lab_application/host/main.py` | development | `PROD` plus a secrets backend resolves a STRICT profile (`lab_environment_profile.py`) | direct `uvicorn.run`, kept; **refuses** a strict profile at import | none |
| `applications/poc_template_application/host/main.py:19` | example | fixed manifest (`manifest.py:17`) | direct `uvicorn.run`, kept | none, not strict |
| `intergrax/applications/harness/app.py` (`HarnessApplication.serve`) | development | `.mode("strict")` is possible | direct `uvicorn.run`, kept; **refuses** strict mode | none |
| `intergrax/applications/harness/external_project/app.py:31` | example | fixed `.mode("balanced")`, `reload=True` | direct `uvicorn.run`, kept | none |
| `intergrax/cli/run.py:43` | development | serves any `module:app`; strict hosts export `StrictProductionAsgiPlaceholder`, which raises on every request (`production_host_composition.py:48-67`) | direct `uvicorn.run`, kept | none |
| `intergrax/scaffold/new_application.py:694` | example template | emits the same `run()` text into a new app; not a call site (a string) | unchanged | none |
| `applications/legal_application/host/main.py` | strict-production | `run_hosted_asgi_application` (`main.py:167`) | hosted runner already | composed (`retention_wiring.py`), required for the strict queue worker, no default tenant or path |
| `applications/local_workspace_application/host/main.py` | strict-production | `run_local_workspace_hosted_application` | hosted runner already | composed (`artifact_retention.py`), explicit tenants |
| `applications/research_application/host/main.py` | strict-production | `run_hosted_asgi_application` (`main.py:140`) | hosted runner already | not composed: no sweep consumer |
| `applications/governed_contractor_application` | strict-production | strict serving command, hosted runner | hosted runner already | not composed: no sweep consumer |
| `applications/dispute_sim_application/host/main.py` | strict-production profile (`product_defaults` is STRICT) | `run()` refuses and prints the lifecycle message (`main.py:58-61`) | refuses, no direct serving | not composed: no sweep consumer |

None of the eight direct `uvicorn.run` sites is strict-production capable: none builds from an
activated process composition, so no site adopts `run_hosted_application` in this change. The strict-production hosts already
serve through it.

## Forgone invariants of the development and example entrypoints

A direct `uvicorn.run` bypasses what the hosted runner provides
(`intergrax/applications/_shared/hosted_asgi_serving.py`): the supervised lifecycle with restart
policy (`RestartPolicy.on_failure`), release of an app's resources when startup fails or an attempt
ends (`release_hosted_app_resources`), the bounded shutdown budget (`ShutdownPolicy`), and the stop,
drain and cancel of queue active work (`DeferredAppActiveWorkController`). Signal handling and
process exit are uvicorn's own. These entrypoints are for local development and examples only.
A development entrypoint that can be started with a strict profile refuses with
`DevelopmentServingRefusedError` (`intergrax/applications/_shared/development_serving_guard.py`)
instead of serving: the lab host at import, `HarnessApplication.serve` before building the app.

## Artifact retention (W-10)

Retention is composed only where a sweep consumer exists. The sweep is scheduled by the durable
queue worker (`intergrax/applications/_shared/queue_worker_wiring.py:166-246`, parameter
`artifact_sweep_tenant_ids`). Research and the governed contractor wire no queue worker, so there
is no sweep consumer there. Their `include_queue_worker` setting (`host/settings.py:23` and
`host/settings.py:67`) was read by no host code and a `true` value was ignored silently; in the
strict composition it is now refused with `UnwiredQueueWorkerConfigurationError`
(`unwired_queue_worker_refusal.py`: "no queue worker is wired in the <host> host"). The default
`false` and the non-strict posture are unchanged. The governed contractor `.env.example` set it to
`true`; it is now `false`. Dispute Sim wires a queue worker (`host/factory.py:127-141`) without the
`document_store` the strict durable path needs, so a strict worker raises
`EAGER_WORKER_FORBIDDEN_IN_PRODUCTION` (`queue_worker_wiring.py:294-298`). Retention is not composed
in these hosts because no sweep consumer exists; no new wiring is added and the classification is
pinned by the gate test. Wiring a durable queue worker there is a separate product decision; when
it lands, retention follows the Legal model.

No automatic deletion: the retention period is not decided. Legal returns no retention unless the
queue worker is strict and both `LEGAL_ARTIFACT_RETENTION_TENANT_IDS` and
`LEGAL_ARTIFACT_STORE_SQLITE_PATH` are set (empty by default); a sweep schedule refuses an empty
tenant list. The gate test pins both defaults.

## Responsibility statement: strict-production hosts without an artifact store (AFS-W3-23-P6)

Status: IN FORCE (AFS-W3-23-P7, 2026-12-14). It narrows decision AF-PKG2-D03 option (c); register row AF-PKG2-D03-A1 was merged by the Operator (PR #1822, `07c77b747494e1197adb96b7c47a215122f6c56b`). Node ledger row W-10 is DONE-FORMAL, scoped to the five shipped strict-production hosts named in it; nothing outside them is claimed. Re-checked at `a9df86103`: the gate passes.

- Owner: the owner of the three hosts below (their host composition roots). Orchestrator-proposed under the Operator delegation of 2026-12-13.
- Scope: `research_application`, `governed_contractor_application`, `dispute_sim_application` (strict-production hosts, `host/main.py` exports `StrictProductionAsgiPlaceholder`).
- Fail-closed gate: `test_no_strict_production_host_composes_an_artifact_store_without_retention` in `tests/unit/architecture/test_afs_w3_23_serving_classification.py` finds, by AST and with no host list, every strict-production host that calls an artifact-store opener (`open_artifact_store_at`, `open_sqlite_artifact_store`, `SQLiteArtifactStore`, `InMemoryArtifactStore`) and fails it unless it composes retention (`compose_worker_artifact_services`, `require_worker_retention_composition` or `artifact_sweep_tenant_ids`). Seeded cases prove it can fail; Legal and Local Workspace are the passing case.

Fact it rests on (checked from code at `4d1394f1a`, not from documents):

1. No opener call exists in the three hosts outside tests: `open_artifact_store_at`, `open_sqlite_artifact_store`, `SQLiteArtifactStore` and `InMemoryArtifactStore` are not called under `applications/{research,governed_contractor,dispute_sim}_application`. The only callers are `legal_application/host/retention_wiring.py:67` and `local_workspace_application/host/artifact_retention.py:120`.
2. `RuntimeContext.artifact_store` is `None` by default (`intergrax/runtime/execution/agent_runtime_context.py:157`); `RuntimeContext.build` has no such parameter (`:300-312`) and no non-test code assigns the field. Consequently `create_artifact` raises (`:261-262`, the only `put` is `:280`) and the tool-output spill returns the text unchanged (`intergrax/runtime/nexus/tools/plan_context_invocation.py:66-67`). Nothing writes a runtime artifact in these hosts.
3. Shared wiring: `resolve_memory_platform_wiring` calls `create_sqlite_runtime_persistence` when the integration profile enables SQLite (`intergrax/applications/_shared/memory_wiring.py:312-322`), and that bundle opens an `artifacts.sqlite3` store (`intergrax/runtime/persistence/sqlite_composition.py:127`). The bundle field is opened but never read: no non-test code reads `bundle.artifact_store`, and `MemoryPlatformWiring` copies only the session and profile stores (`memory_wiring.py:318-331`). This is an empty store file with no writer, not a runtime artifact write; it is the one place a future reader would wire in, so it is named here.
4. No sweep consumer: the sweep runs only in the durable queue worker (`intergrax/applications/_shared/queue_worker_wiring.py:133-149, 254`). Research and the governed contractor never call `wire_optional_queue_execution`; Dispute Sim calls it once without `document_store`, `artifact_store` or `artifact_sweep_tenant_ids` (`dispute_sim_application/host/factory.py:127`), so a strict worker is refused.
5. Governed contractor, not in scope of retention: `InMemoryPolicyBundleArtifactStore` (`governed_contractor_application/host/stores.py:186`, built at `host/governed_external_work_host_stores.py:57`; SQLite twin `host/sqlite_governed_external_work_host_store_bundle.py:545`) implements `PolicyBundleArtifactStore` (`stores.py:92`), a protocol of immutable policy bundles keyed by `(bundle_id, version)`. It is not `intergrax.runtime.nexus.artifacts` `ArtifactStore`, has no `ArtifactRetentionClass`, and is not reachable by the sweep. The in-memory form is non-durable (`is_durable` is `False`), so it holds nothing past the process. `SQLiteReplayArtifactStore` (`host/strict_post_run_governance_composition.py:126`) is the replay metadata port (`intergrax/runtime/replay/sqlite_replay_store.py:103`); the host only reads it (`replay_engine.py:39`) and nothing in non-test code calls its `save`. Both are separate stores with their own lifecycle and are out of scope of artifact retention.

Not claimed:

- Not claimed that retention is composed in these hosts, that any retention period is decided (D-04 stays open), or that policy bundles or replay artifacts have a retention rule.
- Not claimed for hosts outside the strict-production set (lab, demo, scaffold), which the classification table already places elsewhere.
- The statement itself is not an Operator decision; it rests on the Operator-merged register row AF-PKG2-D03-A1.

Ends when a scope host composes an artifact store or a durable queue worker. The gate fails at the first (store without retention); a queue worker is the trigger for the second and must be added to the gate with the wiring. Then retention is composed in that host (Legal model) and the host leaves this statement.
