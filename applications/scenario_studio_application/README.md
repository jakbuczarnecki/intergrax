# scenario_studio_application

Tier-3 host of the Scenario Factory doors (ADR-SFX-003). LAB only.

The host holds no SFX semantics: every door calls `agents/scenario_factory/services/`.
It composes the platform harness runtime (scaffold lab roster `echo`, required by the platform;
no agent route is mounted) and mounts two doors generated from the operation catalog: API v1
(`POST /v1/sfx/<operation>`) and MCP over streamable HTTP (`/mcp`, with or without the trailing slash). No web code exists yet.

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

Scenario records are kept in the platform filesystem object storage rooted at
`<data directory>/objects`. A profile that names its own object storage keeps it.

Start-up logs one warning per capability that stays unbound. Today:

- Engineering jobs: unbound until a PostgreSQL server is configured (below).
- Sandbox runs, replay, metrics: a scenario composition takes in-process `Agent` objects, and the
  host never imports generated code.
- Business measurements (no source); SEF-X submission, delegated engineering, the mission
  driver and grants (off); malware scanner (no vendor, sources stay quarantined).

The capability catalog is the shipped tool and skill bundles of the platform, registered at start.

Durable under the data directory: collaborative work and memberships, scenario records, sessions,
run events, decision records.

Blueprint approval, sandbox certification and dossier export: the approving person's command is the
review decision. After every check it is recorded in the platform human decision store, the
platform decision flow is resumed and its outcome made final, then the Collaborative Work binding
is created. The request needs no `decision_proposal`: it is derived from the approval kind and the
exact artifact version, and one that is sent must be that one.

## Engineering jobs

Job records need a durable `ConditionalDocumentStore`. A profile that names a document store keeps
it; otherwise the host uses the platform PostgreSQL document store, composed by the platform's own
function because no integration provider is registered for it. The connection comes only from the
environment, read by the platform `PostgreSQLIntegrationConfig`: `INTERGRAX_POSTGRESQL_DSN`, or
`INTERGRAX_POSTGRESQL_HOST` with `INTERGRAX_POSTGRESQL_PORT`, `_USER`, `_PASSWORD`, `_DATABASE`,
`_SSLMODE`. `INTERGRAX_POSTGRESQL_SCHEMA` names the schema (default `scenario_studio`), created
when missing. The driver is the extra `integrations-postgresql`
(`uv sync --extra mcp --extra integrations-postgresql`).

With neither `_DSN` nor `_HOST` set, engineering jobs stay unbound and the start-up line says so.
A configured server that cannot be used stops the start; neither the message nor the log carries
the connection string.

## Who may approve

Nobody, until an operator says so on the host machine (the data directory must be set and the
person must already be an active member):

`python -m scenario_studio_application.host.approval_rights --tenant T --workspace W --principal P`

It writes the authority grant of scope `sfx.decision_binding.approve`, the workspace ALLOW rule of
that scope and the profile of the decision-binding operation, with no runtime policy layer. The
scope opens only that operation; the operation is shared by all three approval kinds (blueprint,
sandbox certification, dossier export). A human identity-provider principal and no self-approval
are still required.

Add `--revoke` to revoke the grant. Running the command again without it re-activates a revoked
grant of exactly this scope; any other differing row is an error and is not overwritten. There is
no API, MCP or CLI door for either.

