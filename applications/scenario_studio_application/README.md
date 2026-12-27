# scenario_studio_application

Tier-3 host of the Scenario Factory doors (ADR-SFX-003). LAB only.

The host holds no SFX semantics: every door calls `agents/scenario_factory/services/`.
It composes the platform harness runtime (scaffold lab roster `echo`, required by the platform;
no agent route is mounted) and currently mounts only what the platform `create_app` provides; API v1,
MCP and the web door are added by later tasks. No web code exists yet.

The uv workspace registration (member line in the root `pyproject.toml` plus `uv.lock`) is one
Operator dependency change, made at publication.

```bash
uv run uvicorn scenario_studio_application.host.main:app --host 127.0.0.1 --port 8097
```

Run it with `applications/` on `PYTHONPATH`. `package.json` in this folder is the platform
`ApplicationPackage`; the npm manifest belongs under `web/` only.
