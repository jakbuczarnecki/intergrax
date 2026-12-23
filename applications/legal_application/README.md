# Legal application (Tier-3)

Deployable **execution environment** for the Legal capability (`agents/legal/`).

**Build & deploy:** [`BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md) · **Architecture:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

| Path | Role |
|------|------|
| `host/` | FastAPI ASGI app - `legal_application.host.main:app` |
| `serving/` | HTTP routes, runtime bridge, chat API |
| `tests/` | Host/serving integration tests |

> **Current status (checked 2026-12-22 at `d61a2f21e1`): this host does not serve.**
> `python -m legal_application.host.main` without `LEGAL_REFERENCE_PRODUCTION` exits with code 1, and the module `app`
> (`uvicorn legal_application.host.main:app`) refuses every request. With `LEGAL_REFERENCE_PRODUCTION=true`,
> reference-production activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust
> admission composition is supplied. No supported operator setting supplies that composition yet.
> The Docker image runs `uvicorn legal_application.host.main:app`, so it refuses every request too.
>
> Accepted by the Operator, OD-AF-49: this is a limitation of the architecture freeze.
> Return condition: see [applications/USAGE.md](../USAGE.md).

**Run:**

```bash
cp applications/legal_application/.env.example applications/legal_application/.env
uv run python -m legal_application.host.main
uv run uvicorn legal_application.host.main:app --host 0.0.0.0 --port 8000
```

**MCP:** FastMCP at `/mcp` (default) - `list_agents`, `run_agent`, `list_catalog_tools`, `describe_catalog_tool` (`LEGAL_INCLUDE_MCP`, `LEGAL_MCP_MOUNT_PATH`).

**Tools:** decided by the shipped manifest environment (`manifest.py`). `LEGAL_ENABLE_RAG` and `LEGAL_ENABLE_WEBSEARCH` do not narrow its tools; they apply only to `build_legal_environment_profile` (used when a manifest has no environment) and `wire_legal_tools` (`host/tool_wiring.py`). See [`intergrax/tools/USAGE.md`](../../intergrax/tools/USAGE.md) and [`BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md#tool-catalog-optional).

**Docker:**

```bash
applications/legal_application/docker/build-docker.sh
# Windows: applications\legal_application\docker\build-docker.bat
```

**Imports:** `legal_application` (this package) + `legal` (capability). Do **not** use legacy `legal_agent` package paths.

See also: [`host/README.md`](host/README.md), [`agents/legal/README.md`](../../agents/legal/README.md).

## Startup requirement: critical-action signing key

A PRODUCT host refuses to start unless `INTERGRAX_CRITICAL_ACTION_SIGNING_KEY` is set to an operator-generated secret of at least 32 characters. Copy `.env.example` to `.env` and fill in the value (for example `python -c "import secrets; print(secrets.token_urlsafe(48))"`). Never commit the value.
