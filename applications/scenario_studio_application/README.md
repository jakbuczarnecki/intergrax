# scenario_studio_application

Tier-3 host of the Scenario Factory doors (ADR-SFX-003). LAB only.

The host holds no SFX semantics: every door calls `agents/scenario_factory/services/`.
It composes the platform harness runtime (scaffold lab roster `echo`, required by the platform;
no agent route is mounted) and mounts two doors generated from the operation catalog: API v1
(`POST /v1/sfx/<operation>`) and MCP over streamable HTTP (`/mcp`). No web code exists yet.

Start-up fails closed without `SCENARIO_STUDIO_IDENTITY_PROVIDER` (integration slug). Also read:
`SCENARIO_STUDIO_CORS_ALLOW_ORIGINS` (exact origins, `*` refused), `SCENARIO_STUDIO_WORKSPACE_ROOT`,
`SCENARIO_STUDIO_JOB_WORKER_PRINCIPAL_ID`, `SCENARIO_STUDIO_INCLUDE_MCP` (needs `fastmcp`).
Platform resources are handed to the factory as `StudioResources` (`host/composition.py`); an
operation whose port is not composed answers `sfx.port.unbound`.

`openapi.json` is the committed API snapshot; regenerate it with
`python -m scenario_studio_application.serving.openapi_export`.

The uv workspace registration (member line in the root `pyproject.toml` plus `uv.lock`) is one
Operator dependency change, made at publication.

```bash
uv run uvicorn scenario_studio_application.host.main:app --host 127.0.0.1 --port 8097
```

Run it with `applications/` on `PYTHONPATH`. `package.json` in this folder is the platform
`ApplicationPackage`; the npm manifest belongs under `web/` only.
