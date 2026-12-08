# Research Application (prototype)

Thin execution environment for the research → summarize multi-agent pipeline.

**Build & deploy:** [`BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md) · **Architecture:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

```bash
cp applications/research_application/.env.example applications/research_application/.env
uv run uvicorn research_application.host.main:app --host 0.0.0.0 --port 8010
```

POST `/v1/research/run` with JSON body `{ "message": "your research question" }`.

**Docker:**

```bash
applications/research_application/docker/build-docker.sh
# Windows: applications\research_application\docker\build-docker.bat
```

**MCP:** FastMCP at `/mcp` - `list_agents`, `run_agent`, `run_research_pipeline`, `list_catalog_tools`, `describe_catalog_tool` (`RESEARCH_INCLUDE_MCP`).

**Tools:** `websearch.query` enabled by default (`RESEARCH_ENABLE_WEBSEARCH`). Wiring: `host/tool_wiring.py` → `ApplicationBuildContext` → `ResearchAgent` `RuntimeConfig`. See [`intergrax/tools/USAGE.md`](../../intergrax/tools/USAGE.md).

## Tests

```bash
uv run pytest applications/research_application/tests -q
```

## STRICT host configuration

- `RESEARCH_HOST_TENANT_ID` (required).
- `RESEARCH_VECTOR_STORE`: `inmemory` (default, beta, refused under STRICT), `chroma` or `qdrant`.
- A durable execution continuation store on the process composition (required); the reference runner opens `RESEARCH_CONTINUATION_STATE_FILE`.
- `RESEARCH_OBSERVABILITY_OTLP_ENDPOINT` (required under STRICT for OTLP export).
- `INTERGRAX_INBOUND_VERIFIER` with the selected verifier's settings (required under STRICT).
- A deployed roster covering every enabled manifest agent (a partial roster is refused).
- Memory admission evidence on the process composition (required; the reference runner runs the built-in SQLite proofs).
