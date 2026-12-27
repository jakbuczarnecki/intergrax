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

## Started LAB host

Set in `.env` (see `.env.example`): `SCENARIO_STUDIO_BACKEND_ENV=dev`,
`SCENARIO_STUDIO_IDENTITY_PROVIDER`, `SCENARIO_STUDIO_DATA_DIR`, then
`uvicorn scenario_studio_application.host.main:app`. Loading settings from the environment needs
the repository `mcp` extra (`uv sync --extra mcp`).

First membership of an installation (explicit, never granted to a caller):
`python -m scenario_studio_application.host.membership --tenant T --workspace W --principal P`.

Start-up logs one warning per capability that stays unbound. Today:

- Scenario records and every operation on them (`sfx.port.unbound`): no platform object storage
  implements `ConditionalObjectStorage`, which collaborative work content needs. A provider selected
  by the integration profile that implements it is bound automatically.
- Engineering jobs: no local durable `ConditionalDocumentStore`; bound when the profile selects one.
- Sandbox runs, replay, metrics: a scenario composition takes in-process `Agent` objects, and the
  host never imports generated code.
- Approvals: the enforcement gate denies. `provision_operation_governance` writes a profile that
  requires a runtime side-effect request, which the decision-binding operation never sends, so the
  host offers no provisioning command.
- Business measurements (no source); SEF-X submission, delegated engineering, the mission
  driver and grants (off); malware scanner (no vendor, sources stay quarantined).

Bound without records: memberships, run events, capability catalog, decision records. A member is
therefore told that records are unbound and a non-member is refused. Sessions need records.

Durable under the data directory: collaborative work and memberships, sessions, run events,
decision records.
