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
