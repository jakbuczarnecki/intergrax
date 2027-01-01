        # Build & deploy - Intergrax Legal API

        Tier-3 application package: ``applications/legal_application``. This document is the **operational runbook** for local development, verification, and container deployment.

        > Quick overview: [`README.md`](../README.md) · Layout canon: [`applications/USAGE.md`](../../USAGE.md) · Engine API: [`intergrax/applications/USAGE.md`](../../../intergrax/applications/USAGE.md)

        ---

        ## Prerequisites

        | Tool | Purpose |
        |------|---------|
        | [uv](https://docs.astral.sh/uv/) | Python deps from repo root ``pyproject.toml`` / ``uv.lock`` |
        | Repo clone | Monorepo; **build context is always repository root** |
        | Docker (optional) | Image build via ``docker`` |
        | Docker Buildx (recommended) | Per-app ``.dockerignore`` via ``--ignorefile`` |

        Tier-2 agents used by this host: **legal** (under ``agents`` on ``PYTHONPATH``).

        ---

        ## 1. Configuration

        ```bash
        cp applications/legal_application/.env.example applications/legal_application/.env
        ```

        Edit ``.env`` (gitignored). Variables use the application prefix **`LEGAL_`** - do not put app secrets only in the repository-root ``.env``.

        | Variable | Default | Role |
        |----------|---------|------|
        | ``INTERGRAX_ENV`` | ``dev`` | ``prod`` for production-like runs |
        | ``LEGAL_BACKEND_HOST`` | see ``.env.example`` | Bind address |
        | ``LEGAL_BACKEND_PORT`` | ``8000`` | HTTP port |

        Agent roster and integrations: ``manifest.py``, ``host/wiring.py``, ``host/tool_wiring.py``. Runtime platform: validating event store + ``bootstrap_nexus_platform()`` (see ``applications/USAGE.md``).

        ### LLM provider

        | Variable | Default | Role |
        |----------|---------|------|
        | ``LEGAL_LLM_PROVIDER`` | (unset) | :class:`~intergrax.llm_adapters.contracts.llm_provider.LLMProvider` slug; wins over ``INTERGRAX_LLM_PROVIDER`` |
        | ``LEGAL_LLM_MODEL`` | (empty) | Model for ``LEGAL_LLM_PROVIDER``; ignored when ``LEGAL_LLM_PROVIDER`` is unset |
        | ``INTERGRAX_LLM_PROVIDER`` / ``INTERGRAX_LLM_MODEL`` | (unset) | Used when ``LEGAL_LLM_PROVIDER`` is unset |
        | ``INTERGRAX_LLM_METRICS_ENABLED`` | ``false`` | Per-tenant/provider token/latency counters |
        | ``calls_per_minute`` (in profile options) | - | Optional LLM rate limit per provider |
        | ``circuit_breaker_threshold`` (in profile options) | - | Optional fail-fast after N errors |

        No provider is chosen by default: with neither ``LEGAL_LLM_PROVIDER`` nor ``INTERGRAX_LLM_PROVIDER`` set, and for an unregistered slug, the host refuses to start. The application dependency project installs the LLM extras ``llm-cohere-native`` and ``llm-ollama`` (all its extras: ``llm-cohere-native``, ``llm-ollama``, ``observability-otlp``, ``rag-langchain-embeddings``, ``vector-qdrant``, ``parsing-docling``); another provider needs its extra added there.

        Metrics HTTP (optional): ``register_llm_metrics_routes(app)`` → ``GET /metrics/llm``. See [architecture/LLM_ADAPTERS.md](../../../docs/project/architecture/LLM_ADAPTERS.md).

        ### Tool catalog (optional)

        The shipped host takes its tools from the manifest environment (``manifest.py``), which ``host/factory.py`` and ``host/main.py`` prefer over settings. ``LEGAL_ENABLE_RAG`` and ``LEGAL_ENABLE_WEBSEARCH`` therefore do not narrow the shipped manifest's tools; ``false`` does not disable RAG or web search.

        | Variable | Default | Role |
        |----------|---------|------|
        | ``LEGAL_ENABLE_RAG`` | ``false`` | Adds ``rag.retrieve`` to the settings-built tool list (not the shipped manifest) |
        | ``LEGAL_ENABLE_RAG_INGEST`` | ``false`` | Register ``rag.ingest_document`` (index local files) |
        | ``LEGAL_ENABLE_WEBSEARCH`` | ``false`` | Adds ``websearch.query`` to the settings-built tool list (not the shipped manifest) |
        | ``LEGAL_USE_TOOL_DECISION`` | ``false`` | LLM tool-decision step before Nexus bridge |
        | ``LEGAL_TOOLS_MODE`` | ``off`` | ToolsAgent planner mode when tools enabled |
        | ``LEGAL_ENABLED_TOOLS`` | (empty) | Comma-separated extra catalog tool_ids |

        ``LEGAL_PRODUCT_PROFILE=research`` sets the RAG, websearch, and tool-decision settings by default (override with env); the manifest limitation above applies.

        Wire vectorstore / websearch backends in ``host/tool_wiring.py`` when enabling RAG/websearch in production. Set ``INTERGRAX_INTEGRATION_DOCUMENT_PARSER=docling`` (and optional ``INTERGRAX_INTEGRATION_RERANK_PROVIDER``) for ingestion/rerank governance. See [`intergrax/tools/USAGE.md`](../../../intergrax/tools/USAGE.md).

        ``LEGAL_INCLUDE_MCP=true`` mounts the MCP server and needs the ``mcp`` extra of ``Intergrax-ai`` (``fastmcp``), which the application dependency project does not declare.

        ---

        ## 2. Local run (development)

        > **Current status (checked 2026-12-22 at `d61a2f21e1`): this host does not serve.**
        > `python -m legal_application.host.main` without `LEGAL_REFERENCE_PRODUCTION` exits with code 1, and the module `app`
        > (`uvicorn legal_application.host.main:app`) refuses every request. With `LEGAL_REFERENCE_PRODUCTION=true`,
        > reference-production activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust
        > admission composition is supplied. No supported operator setting supplies that composition yet.

        From **repository root**:

        ```bash
        uv run uvicorn legal_application.host.main:app --host 127.0.0.1 --port 8000
        ```

        Or use the module CLI (reads ``LEGAL_BACKEND_*`` from ``.env``):

        ```bash
        uv run python -m legal_application.host.main
        ```

        ### Smoke check

        ```bash
        curl -s http://127.0.0.1:8000/health
        ```

        ### Product API

Routes are mounted under ``/v1/legal``. See ``serving`` and application README for contract details.

        ---

        ## 3. Verify before deploy

        ```bash
        uv run pytest applications/legal_application/tests -q
        uv run pytest tests/unit/applications/ -q -k "legal" --ignore-glob="*" 2>/dev/null || true
        ```

        Gate (repo CI):

        ```bash
        uv run pytest -m gate -q
        ```

        ---

        ## 4. Container image

        Build context = **monorepo root** (``.``). Dockerfile lives under this application only as a path reference.

        ### Build scripts (recommended)

        Run from **repository root** or from ``applications/legal_application/docker`` (scripts ``cd`` to repo root):

        ```bash
        # Linux / macOS / Git Bash
        applications/legal_application/docker/build-docker.sh

        # Windows (cmd)
        applications\legal_application\docker\build-docker.bat
        ```

        Override image tag: ``IMAGE_TAG=my-registry/legal:1.0.0`` (sh) or ``build-docker.bat my-registry/legal:1.0.0`` (bat).

        ### Manual - BuildKit

        ```bash
        docker buildx build -f applications/legal_application/docker/Dockerfile \
          --ignorefile applications/legal_application/docker/.dockerignore \
          -t legal-application .
        ```

        ### Manual - classic Docker

        ```bash
        cp applications/legal_application/docker/.dockerignore .dockerignore
        docker build -f applications/legal_application/docker/Dockerfile -t legal-application .
        ```

        **Notes:**

        - First build can take several minutes (full ``uv sync`` inside the image).
        - The image adjusts ``tool.uv.environments`` from ``win32`` to ``linux`` during build (dev lockfile targets Windows).
        - Image ``HEALTHCHECK`` probes ``/health``.
        - Scripts use BuildKit when ``docker buildx`` is available; otherwise they fall back to ``docker build``.

        ---

        ## 5. Run container

        ```bash
        docker run --rm \
          --env-file applications/legal_application/.env \
          -e INTERGRAX_ENV=prod \
          -e LEGAL_BACKEND_HOST=0.0.0.0 \
          -e LEGAL_BACKEND_PORT=8000 \
          -p 8000:8000 \
          legal-application
        ```

        ### Docker Compose

        > **Current status (2026-12-22, `d61a2f21e1`):** the image runs `uvicorn legal_application.host.main:app`, which
        > refuses every request, so the container health check does not pass. See section 2.

        From **repository root**:

        ```bash
        docker compose -f applications/legal_application/docker/docker-compose.yml up --build
        ```

        Ensure ``applications/legal_application/.env`` exists (compose uses ``env_file: ../.env``).

        ---

        ## 6. Production checklist

        - [ ] ``INTERGRAX_ENV=prod`` and application-prefixed secrets in orchestrator / ``.env``, not committed
        - [ ] ``LEGAL_*`` reviewed against ``host/settings.py``
        - [ ] Image tagged and pushed to your registry: ``docker tag legal-application <registry>/legal-application:<version>``
        - [ ] Health check wired to ``GET /health`` (or orchestrator equivalent)
        - [ ] Agent roster in ``manifest.py`` matches agents copied in ``docker/Dockerfile`` / ``.dockerignore``

        ---

        ## 7. Troubleshooting

        | Issue | What to try |
        |-------|-------------|
        | ``unknown flag: --ignorefile`` | Use **Buildx** or copy ``docker/.dockerignore`` to repo root |
        | Import errors for agents | Confirm ``agents/<slug>`` is listed in ``docker/.dockerignore`` exceptions |
        | Slow rebuild | Use BuildKit cache; avoid copying whole repo without per-app ``.dockerignore`` |
        | Wrong agents in registry | Check ``manifest.py`` flags / ``host/wiring.py`` and ``LAB_INCLUDE_*`` (lab) |

        ---

        *Generated for Intergrax Tier-3 scaffold (profile: product).*

## Application dependency project

Canonical packaging: [docs/project/architecture/APPLICATION_DEPENDENCY_MODEL.md](../../../docs/project/architecture/APPLICATION_DEPENDENCY_MODEL.md).

```bash
uv sync --project applications/legal_application
uv run --project applications/legal_application python -m legal_application.host.main
```

The application `pyproject.toml` selects Intergrax platform extras. Docker uses the same application project (`uv sync --frozen --no-dev --project applications/legal_application`); do not pass root `--extra` flags in the Dockerfile.

## Application runtime graph (isolated images)

Canonical packaging and image isolation: [docs/project/architecture/APPLICATION_RUNTIME_GRAPH_MODEL.md](../../../docs/project/architecture/APPLICATION_RUNTIME_GRAPH_MODEL.md).

```bash
uv sync --project applications/legal_application
uv run python scripts/build/build_application_image.py --application legal_application --tag legal-application:local
```

Compose uses docker/runtime-context/ produced by the same builder (--context-dir ... --keep-context). Do not build with repository-root context.

## Vector store (self-hosted Qdrant, default)

The product integration profile binds `vector_store=qdrant`. The application depends on `Intergrax-ai[llm-cohere-native,llm-ollama,observability-otlp,rag-langchain-embeddings,vector-qdrant,parsing-docling]` (the Cohere and Ollama providers, OTLP export, the manifest embedding provider, the vector store and document parsing) and `docker/docker-compose.yml` runs a local `qdrant` service.

- `INTERGRAX_QDRANT_TENANT_ID` is required when the host does not pass a tenant; composition is refused without it. Each tenant has its own collection (`<collection>__tenant__<tenant>`).
- Where compose declares `${INTERGRAX_QDRANT_TENANT_ID}`, it is interpolated from the shell or `--env-file`, not from the service `env_file: ../.env`. Export it first, or run `docker compose --env-file applications/legal_application/.env -f applications/legal_application/docker/docker-compose.yml up --build`.
- `INTERGRAX_QDRANT_URL` (or `INTERGRAX_QDRANT_HOST` / `INTERGRAX_QDRANT_PORT`) selects the server; the default is `localhost:6333`.
- `INTERGRAX_EMBEDDING_PROVIDER` must name the embedding provider; there is no implicit default.
- `LEGAL_OBSERVABILITY_OTLP_ENDPOINT` must name an OTLP collector for the strict host.
- `INTERGRAX_SANDBOX_ROOT` must name the guarded sandbox root; there is no default.
- `INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL` must name a notification channel from the integration catalog; the product binds none by itself.
- `LEGAL_HOST_TENANT_ID` must name the tenant that owns the host's memory; the strict host refuses to compose without it.
- The strict host composes only on an activated process composition. The reference runner (`LEGAL_REFERENCE_PRODUCTION=true`) is written to deploy, activate and serve in one process and needs `LEGAL_CONTINUATION_STATE_FILE`. At `d61a2f21e1` activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust admission composition is supplied, and no supported operator setting supplies it yet.
- The queue worker (`LEGAL_INCLUDE_QUEUE_WORKER=true`) composes only on restart-durable shared storage: the composition root binds it with `create_reference_production_process_composition(platform_persistence=...)`. Without that binding the STRICT host fails closed; the reference runner binds none.
- The server is not probed at startup. When it is unreachable, vector operations raise; nothing falls back to an in-memory store.
