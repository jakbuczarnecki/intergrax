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
- Business measurements (no source); SEF-X submission, delegated engineering, the mission
  driver and grants (off); malware scanner (no vendor, sources stay quarantined).

Bound without records: memberships, run events, capability catalog, decision records. A member is
therefore told that records are unbound and a non-member is refused. Sessions need records.

Durable under the data directory: collaborative work and memberships, sessions, run events,
decision records.

## Who may approve

Nobody, until an operator says so on the host machine (the data directory must be set and the
person must already be an active member):

`python -m scenario_studio_application.host.approval_rights --tenant T --workspace W --principal P`

It writes the authority grant of scope `sfx.decision_binding.approve`, the workspace ALLOW rule of
that scope and the profile of the decision-binding operation, with no runtime policy layer. The
scope opens only that operation; the operation is shared by all three approval kinds (blueprint,
sandbox certification, dossier export). A human identity-provider principal and no self-approval
are still required.

Add `--revoke` to revoke the grant. Revocation is kept: the command never overwrites a row, so it
does not re-grant a revoked principal. There is no API, MCP or CLI door for either.

