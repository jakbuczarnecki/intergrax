# scenario_studio_application

Tier-3 host of the Scenario Factory doors (ADR-SFX-003). LAB only.

The host holds no SFX semantics: every door calls `agents/scenario_factory/services/`.
It composes the platform harness runtime (scaffold lab roster `echo`, required by the platform;
no agent route is mounted) and mounts two doors generated from the operation catalog: API v1
(`POST /v1/sfx/<operation>`) and MCP over streamable HTTP (`/mcp`, with or without the trailing slash).
The web client is described under "Web client" below.

One host serves one tenant. `SCENARIO_STUDIO_HOST_TENANT_ID` names it (required, no default), and
the tool wiring and the execution gate of the host runtime are bound to it (not memory or RAG, which the
host does not serve). A verified caller of another tenant
gets 403 `sfx.policy.host_tenant_mismatch` on the API and as the same error on MCP, for every
operation, before any record is read or written; record scoping by tenant and workspace stays the
second layer. The API key's tenant is `INTERGRAX_HARNESS_TENANT_ID`: a value naming another tenant
or several stops the start, and an unset one leaves the key refused. The local operator commands
below act only for the host tenant.

Start-up fails closed without `SCENARIO_STUDIO_IDENTITY_PROVIDER` (integration slug) and
`SCENARIO_STUDIO_TOKEN_AUDIENCE` (a token issued for another audience is refused). Also read:
`SCENARIO_STUDIO_CORS_ALLOW_ORIGINS` (exact origins, `*` refused), `SCENARIO_STUDIO_WORKSPACE_ROOT`
(outside every platform checkout, else the start stops: generated code is never written into one),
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
`SCENARIO_STUDIO_HOST_TENANT_ID`, `SCENARIO_STUDIO_IDENTITY_PROVIDER`, `SCENARIO_STUDIO_TOKEN_AUDIENCE`,
`SCENARIO_STUDIO_DATA_DIR`, then
`uvicorn scenario_studio_application.host.main:app`. Loading settings from the environment needs
the repository `mcp` extra (`uv sync --extra mcp`).

First membership of an installation (explicit, never granted to a caller):
`python -m scenario_studio_application.host.membership --tenant T --workspace W --principal P`.

Scenario records are kept in the platform filesystem object storage rooted at
`<data directory>/objects`. A profile that names its own object storage keeps it.

Start-up logs one warning per capability that stays unbound. Today:

- Engineering jobs: unbound until a PostgreSQL server is configured (below).
- Sandbox runs, replay, metrics: unbound until `SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT` is set
  ("Sandbox runs" below).
- Malware scanner: unbound until `SCENARIO_STUDIO_MALWARE_SCANNER` is set ("Uploaded sources" below).
- Business measurements (no source); SEF-X submission, delegated engineering, the mission
  driver and grants (off).

Scheduled diagnoses (LAB, synthetic data only) run when `SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS` names a
file or folder of TEST admission decisions, outside the data and workspace folders, together with
`SCENARIO_STUDIO_WORKSPACE_ROOT`, `SCENARIO_STUDIO_SANDBOX_BUDGETS`,
`SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT` and `SCENARIO_STUDIO_SCHEDULE_WORKSPACES`. The operator writes the
decisions; the host only reads them. Only deterministic scaffold packages start, in the sandbox child process.
Production hosting waits for OD-P-05. Format: installation guide, section 4.

The capability catalog is the shipped tool and skill bundles of the platform, registered at start.

Durable under the data directory: collaborative work and memberships, scenario records, sessions,
run events, decision records.

Blueprint approval, sandbox certification and dossier export: the approving person's command is the
review decision. After every check it is recorded in the platform human decision store, the
platform decision flow is resumed and its outcome made final, then the Collaborative Work binding
is created. The request needs no `decision_proposal`: it is derived from the approval kind and the
exact artifact version, and one that is sent must be that one.

## Web client

`web/` is a React, TypeScript and Vite client of API v1 (ADR-SFX-003). It holds no domain logic.
It has a screen for each of the eleven lifecycle steps (`/scenarios/<id>/<step>[/v/<version>]`:
describe, discover, understand, design, configure, approve, build, test, run, present, improve) and
for the scenario list, the approval inbox and one approval, the catalog, and per scenario the
dossier, the timeline and the mission cockpit.

The browser walks the steps with its own forms: a design is composed and published, the test plan is
made and an approved design is submitted for building. In the panel beside each step only the version
named by the link is shown (no explanations, validation issues or evidence), and the stepper shows no
step status.

After the approval the Test step locks the mission (the goal and the acceptance cases, led by hand or
assisted; neither can be changed afterwards), records which attempt a delivered build is, and evaluates a
recorded run. The service gives the locked cases to nobody: whoever locks them saves them as a JSON file
on that step (made in the browser), evaluation needs this file, and Studio cannot restore it. The dossier
screen records the qualification of an evaluated run; a second person, not its author, certifies it.
Each of these is an act of a person; locking and certifying also ask for a confirmation. No form records an autonomy
grant: bounded autonomy is off by an open Operator decision.
Node `^22.13` or `^24`; packages come from the public npm registry into `web/node_modules`.

```bash
cd applications/scenario_studio_application/web
npm ci
npm run build      # web/dist, served by the host
npm run dev        # development server, proxies /v1 and /mcp to http://127.0.0.1:8097
npm run lint && npm run typecheck && npm test
npm run generate   # API types from ../openapi.json; generate:check fails when they are stale
npm run audit      # no high or critical finding, direct dependencies on the allowlist
npm run e2e        # needs `npx playwright install chromium` once
```

The browser specs need the seeded host (`tests/e2e_host`: invented data, test doubles, never a deployment). Without
`SFX_E2E_TOKEN` they are skipped, except in CI, where a missing variable fails the job. From the repository root, with
two tokens of your own choice in the environment, `SFX_E2E_TOKEN` (approves) and `SFX_E2E_AUTHOR_TOKEN` (writes):

```bash
PYTHONPATH=.:applications:agents uv run python -m scenario_studio_application.tests.e2e_host   # 127.0.0.1:8097
```

(On Windows separate the `PYTHONPATH` entries with `;`.) In the shell of `npm run e2e` set the same two tokens,
`SFX_E2E_WORKSPACE=workspace-a` and `SFX_E2E_SCENARIO=ref1`. The specs change what the host holds, so start it again
before a second run.

**Trial on one computer.** After `npm ci` and `npm run build` in `web/`, start the same host without the two tokens. It
serves the web client on http://127.0.0.1:8097/ and prints the path of a file with the sign-in data of two people: one
writes, the other approves. Nothing is kept after it stops.

`SFX_STUDIO_DEV_HOST` names another host for the development proxy. The host serves `web/dist`, or
the directory in `SCENARIO_STUDIO_WEB_DIST_DIR`, with a strict Content-Security-Policy and
`nosniff`; `/v1`, the MCP path and `/health` are never answered by the client. Without a build the
host starts without the client and logs one warning. Restart the host after a new build.

The token is typed at sign-in and kept in memory only, so a reload signs out.

## Uploaded sources

A source is released only after a malware scan states that it is clean; without a scanner every
upload stays quarantined. `SCENARIO_STUDIO_MALWARE_SCANNER=microsoft-defender` uses the Microsoft
Defender of the machine (Windows): each upload is written to one temporary file, scanned by
`MpCmdRun.exe` without remediation and deleted. A threat, an error, a timeout or an unclear answer
quarantines the source. A host that names Defender on a machine without it does not start.

The host changes no Defender setting. Cloud protection and automatic sample submission follow the
settings of the machine, so Windows may send a suspicious file to Microsoft: upload synthetic
documents only.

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

## Sandbox runs

The host never imports generated code. `sfx.run_sandbox` starts one child process per test case;
the child composes the platform scenario runtime with the generated agents and calls
`execute_scenario_task`. All admission checks, the safety gates included, run in the host first
(`semgrep` and `pip-audit` must be installed for those gates to pass).

**Only deterministic scaffold packages run in that child process.** The host takes the mode and the
tree digest from its own engineering job record and recomputes the digest of a private copy of the
tree before each start. A child process is **not a security boundary for model-written code**.

**Every other package runs only in a platform sandbox** (`host/platform_sandbox.py`). The provider is
the `sandbox_host` of the integration profile, else `INTERGRAX_INTEGRATION_SANDBOX_HOST`. The opened
session must attest the tier `container` or `cloud`, an enforced denial of outgoing traffic and
sandboxed execution; otherwise the run is refused with a `sfx.execution.isolation_*` code before
anything is uploaded. The template of the provider holds Python 3.12 with the platform (`intergrax`)
installed; the host uploads only the verified package copy, the two child protocol files and the
request. The run record names the provider and the tier.

The e2b provider can attest an enforced denial of egress, read back from the sandbox after its
creation; every other shipped provider is refused. **No run in a real e2b sandbox has confirmed this
yet.** The probe of a real sandbox is
`python -m tests.qualification.scenario_factory_x.sandbox_probe --output <file>`.

- The child gets a new minimal environment (temporary directories; on Windows also `SYSTEMROOT` and
  the venv launcher variable), no store path, connection string, token or identity setting. It
  has no model: the platform offline stub answers, as in the generated agents.
- Egress: the platform egress guard covers the platform's outbound HTTP seams, and a Python audit
  hook refuses socket connections, name resolution and new processes. Neither stops native code,
  `ctypes`, or file reads and writes with the rights of the host's operating system user.
- Time: the profile's wall time limits the scenario's work, counted from the moment the child
  states it is ready, which is after the platform is imported and before any package code is loaded
  (the composition of the package's agents counts as its work). Preparation (tree copy, interpreter,
  platform imports) has a fixed limit of 180 seconds; passing it is `BLOCKED` / `ENVIRONMENT`, work
  over its time is `BLOCKED` / `POLICY`. The recorded case runtime covers the work only.
- Limits: the whole process tree is ended when a time limit is passed; a crash, an oversized or
  malformed answer is a failed or blocked run.
- The host stores the run events (`runtime_events.sqlite`) and the replay run record
  (`replay.sqlite`). Not durable: the run trace (the platform trace store cannot import the
  serialized events of another process), so replay steps and metrics of a run exist only until
  the host restarts, and LLM token usage is not recorded. A killed or crashed child leaves no
  events.
- Business measurements have no source and stay unbound.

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

