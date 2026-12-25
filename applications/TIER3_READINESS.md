# Tier-3 application layer - readiness checklist

**Status:** Ready to generate new deployable applications (Phase N complete). **Platform maturity:** APP-CON · APP-PROD · APP-EVOL · APP-OPS registers **Done** - see [TIER3 plan §Master backlog](../docs/project/maintainers/plans/TIER3_APPLICATION_ENVIRONMENT.md#master-implementation-backlog-app-unified). Enterprise marketplace UI and signed package distribution are **P4** (not required for host authoring).

## Generate a new application

```bash
# Agent + application (recommended for greenfield)
python -m intergrax.scaffold new-stack my_feature --profile lab --capability my_feature.basic

# Application only (agent already exists)
python -m intergrax.scaffold new-application my_feature --profile lab --agents my_feature

# Product-style host (FastAPI Core + /health)
python -m intergrax.scaffold new-application my_product --profile product --agents echo --port 8000
```

See [`docs/project/technical/guides/AGENT_CREATION_GUIDE.md`](../docs/project/technical/guides/AGENT_CREATION_GUIDE.md) Step **4E**.

## What you get

| Piece | Location |
|-------|----------|
| Composition contract | `manifest.py`, `AgentBinding.mount` |
| Registry wiring | `host/wiring.py` → `build_application_registry` |
| Environment profile | `host/environment_profile.py` + `manifest.environment` |
| Host runtime | `host/factory.py` → `build_harness_host_runtime` |
| Tool catalog (optional) | `host/tool_wiring.py` only with scaffold `--full` |
| Deploy triad | `docker/`, `BUILD_AND_DEPLOY.md`, `ARCHITECTURE.md` § Dependencies |
| Doc pair | `ARCHITECTURE.md` + `IMPLEMENTATION_PLAN.md` (cross-linked) |
| Implementation plan | `IMPLEMENTATION_PLAN.md` - local task queue (scaffold emits on create) |
| HTTP + MCP | `host/factory.py`, `mcp/server.py` |
| Env + deploy | `.env.example`, `BUILD_AND_DEPLOY.md`, `docker/build-docker.*` |
| Smoke tests | `tests/host/` |

## Verify locally

```bash
uv run pytest tests/unit/applications/ -q
uv run pytest applications/poc_template_application/tests -q
```

Gate (CI): `uv run pytest -m gate -q`

## Docker (optional)

Default CI **does not** build images (slow). Scripts are validated in gate; optional integration test:

```bash
uv run pytest tests/integration/applications/test_poc_template_docker_build.py -m integration
```

Requires Docker CLI. See [`USAGE.md`](USAGE.md#docker-and-ci).

## External plugins (lab recipe)

Enable setuptools entry-point discovery for third-party integration/tool/skill packages:

```bash
# .env or shell
INTERGRAX_DISCOVER_PLUGINS=true
```

Lab host (`applications/lab_application/host/integration_wiring.py`) calls
`bootstrap_application_integration_catalog()` which registers the shipped catalog and,
when the flag is set, loads `intergrax.integrations` / `intergrax.tools` / `intergrax.skills`
entry points. Use `bootstrap_catalogs(on_conflict="warn_override")` in custom hosts when
a plugin must replace a shipped slug (logs a warning).

```python
from intergrax.core.catalog_bootstrap import bootstrap_catalogs
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.integrations.contracts.shipped_manifests import SQLITE, LOG

bootstrap_catalogs(
    register_shipped=True,
    discover_entry_points=True,
    integration_preset="full",
)
profile = IntegrationProfile(relational_store=SQLITE, notification_channel=LOG)
```

Scaffold new providers:

```bash
python -m intergrax.scaffold new-integration acme_kv --category key_value_cache
python -m intergrax.scaffold new-tool-bundle acme_ops --tool-id acme_ops.ping
python -m intergrax.scaffold new-skill legal.contract_review
```

See [guides/EXTENSION_AUTHOR_GUIDE.md](../docs/project/technical/guides/EXTENSION_AUTHOR_GUIDE.md).

## Reference hosts

| Application | Profile | Port | Agents | Notes |
|-------------|---------|------|--------|--------|
| `poc_template_application` | lab | 8095 | Echo | Committed scaffold reference |
| `lab_application` | lab | 8090 | Echo, SignoffProbe, Legal, Research, … | Debug API + integrations lab profile + `INTERGRAX_DISCOVER_PLUGINS` |
| `legal_application` | product | 8000 | LegalAgent | Contract review product API |
| `research_application` | product | 8010 | ResearchAgent, SummaryAgent | Multi-agent pipeline |
| `local_workspace_application` | product | 8020 | LocalIndexer, LocalSearch, LocalSynthesizer | **LKW** - first business product |
| `dispute_sim_application` | product | 8025 | DisputeIntake, DisputeAnalyst, DisputeStrategist, DisputeScenario | **DSW** - dispute simulation workspace |
| `intergrax_assistant_application` | lab | 8096 | IntergraxAssistant (+ optional specialists) | **IAA** - harness chat lab, swappable LLM |

Full index: [`applications/README.md`](README.md) · [`agents/README.md`](../agents/README.md)

## Engine package

Composition API: [`intergrax/applications/USAGE.md`](../intergrax/applications/USAGE.md)

Plan tracker: [`docs/project/architecture/intergrax_runtime_architecture.md`](../docs/project/architecture/intergrax_runtime_architecture.md) - Phase N + Tier-3 readiness table.
