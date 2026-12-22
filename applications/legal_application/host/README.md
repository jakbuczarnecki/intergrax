# Legal product host (Tier‑3)

FastAPI application shell that **composes** Intergrax `fastapi_core` with the Tier‑2 Legal capability (`legal`) via `mount_legal_agent_routes`. `intergrax` never imports this module; only `legal_application` and `legal` import `intergrax`.

## Modules

| File | Responsibility |
|------|----------------|
| `main.py` | ASGI `app`, loads `.env`, CLI `run()` for uvicorn |
| `factory.py` | `create_legal_backend_app()` - `create_app`, CORS/OpenAPI overrides, agent build, route mount |
| `settings.py` | `LegalBackendSettings.from_env()` - prod auth guardrails |
| `wiring.py` | `build_legal_agent()` - profile + LLM from settings |

## Run

> **Current status (checked 2026-12-22 at `d61a2f21e1`): this host does not serve.**
> `python -m legal_application.host.main` without `LEGAL_REFERENCE_PRODUCTION` exits with code 1, and the module `app`
> (`uvicorn legal_application.host.main:app`) refuses every request. With `LEGAL_REFERENCE_PRODUCTION=true`,
> reference-production activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust
> admission composition is supplied. No supported operator setting supplies that composition yet.

From repository root (pytest and `uv run` add `applications/` + `agents/` via repo `conftest.py`):

```bash
uv run python -m legal_application.host.main
# or
uv run uvicorn legal_application.host.main:app --host 0.0.0.0 --port 8000
```

## Queue worker and artifact retention

A STRICT host with `LEGAL_INCLUDE_QUEUE_WORKER=true` composes the durable Celery worker together with the artifact retention sweep and refuses to start unless both are set (no defaults):

- `LEGAL_ARTIFACT_RETENTION_TENANT_IDS` - comma-separated tenants to sweep.
- `LEGAL_ARTIFACT_STORE_SQLITE_PATH` - artifact store of the worker (single host; a `SHARED_MULTI_HOST` environment is refused).

The sweep is on the Celery beat schedule of `main.create_legal_worker_celery_app(process_composition=...)`, so it runs only where Celery beat runs. Per-artifact decisions go to the platform document store; a sweep that deletes artifacts writes an `AUDIT_EVIDENCE` report artifact.

## Next steps (roadmap)

See [`agents/legal/ROADMAP.md`](../../../agents/legal/ROADMAP.md) and [`agents/legal/docs/IMPLEMENTATION_PLAN.md`](../../../agents/legal/docs/IMPLEMENTATION_PLAN.md).
