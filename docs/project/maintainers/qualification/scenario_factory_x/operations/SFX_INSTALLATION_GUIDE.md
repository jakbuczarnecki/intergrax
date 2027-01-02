# Scenario Studio - installation and operation (LAB)

Scope: one tenant on one Windows or Linux machine. The host runs in LAB only. This guide makes no promise about
availability, recovery time or support. Section 10 lists what is missing; read it before you start.

## 1. What the machine needs

| Need | For |
|------|-----|
| Git, [uv](https://docs.astral.sh/uv/), internet access to the Python package index | installing the release |
| Python 3.12 (`uv python install 3.12`) | the host and its commands |
| A PostgreSQL server that is yours to use, and one database with a user that may create a schema | engineering jobs (build) |
| An identity provider: `keycloak`, `okta`, `auth0`, `clerk` or `workos`, with two human users | sign-in and approval |
| `semgrep` and `pip-audit` on `PATH` (`uv tool install semgrep`, `uv tool install pip-audit`) | safety gates before a sandbox run |
| A language model provider (optional) | discovery proposes assumptions; without it it asks fixed questions |
| Microsoft Defender (Windows only, optional) | release of uploaded source documents |

On Windows use a short installation path such as `C:\sfx`.

## 2. Build the release (on the build machine, from the source checkout)

The release is the existing packages at one commit plus the built web client. There is no installer and the
application has no wheel. The Git bundle keeps the commit identity that every sandbox run is measured against.

```text
git tag sfx-release-<date>
git bundle create sfx-release.bundle HEAD sfx-release-<date>
cd applications/scenario_studio_application/web
npm ci
npm run build          # Node ^22.13 or ^24; the result is the folder web/dist
```

Copy `sfx-release.bundle` and the folder `web/dist` to the target machine. Record the SHA-256 of the bundle
(`sha256sum`, on Windows `Get-FileHash`) and compare it there.

## 3. Install

```text
git clone -c core.longpaths=true sfx-release.bundle studio
cd studio
git checkout sfx-release-<date>
uv sync --frozen --extra mcp --extra integrations-postgresql
```

`core.longpaths` is needed on Windows (the sources have long file names) and does no harm on Linux.

Copy `dist` to `applications/scenario_studio_application/web/dist`.

Every command below runs from the folder `studio`, with the three source roots on `PYTHONPATH`:

```text
export PYTHONPATH=.:applications:agents          # Linux
$env:PYTHONPATH = ".;applications;agents"        # Windows PowerShell
```

## 4. Configure

Copy `applications/scenario_studio_application/.env.example` to `.env` in the same folder and fill it. The file
holds secrets: restrict who may read it, and never commit it. Use absolute paths.

Required:

| Setting | Value |
|---------|-------|
| `SCENARIO_STUDIO_BACKEND_ENV` | `dev` |
| `SCENARIO_STUDIO_HOST_TENANT_ID` | the tenant your identity provider reports for the users |
| `SCENARIO_STUDIO_IDENTITY_PROVIDER` | the provider name from section 1 |
| `SCENARIO_STUDIO_TOKEN_AUDIENCE` | the `aud` claim of tokens issued for this application |
| `INTERGRAX_<PROVIDER>_URL` | address of the provider, for example `INTERGRAX_KEYCLOAK_URL`; `/userinfo` is asked there |

Needed to run one scenario:

| Setting | Value |
|---------|-------|
| `SCENARIO_STUDIO_DATA_DIR` | a new folder for everything the Studio stores, outside the installation folder |
| `SCENARIO_STUDIO_WORKSPACE_ROOT` | a folder for generated code, outside every source checkout |
| `SCENARIO_STUDIO_JOB_WORKER_PRINCIPAL_ID` | a name for the builder of engineering jobs, for example `studio-builder` |
| `SCENARIO_STUDIO_MEASUREMENT_REPO_ROOT` | the folder `studio` (the clone) |
| `SCENARIO_STUDIO_SANDBOX_BUDGETS` | see below |
| `INTERGRAX_POSTGRESQL_DSN` | or `INTERGRAX_POSTGRESQL_HOST`, `_PORT`, `_USER`, `_PASSWORD`, `_DATABASE`, `_SSLMODE` |

```json
{"max_llm_calls": 50, "max_tool_calls": 100, "max_total_tokens": 200000,
 "max_wall_time_seconds": 600, "max_cost_minor_units": 500, "currency": "EUR"}
```

Write it on one line in `.env`, inside single quotes. The values are examples; choose your own limits.

Needed to run scheduled diagnoses in LAB, with synthetic data only:

| Setting | Value |
|---------|-------|
| `SCENARIO_STUDIO_TEST_ADMISSION_DECISIONS` | a file, or a folder of `*.json` files, with TEST admission decisions; outside the data and workspace folders |
| `SCENARIO_STUDIO_SCHEDULE_WORKSPACES` | the workspaces whose schedules the host runs, comma separated |

The operator writes the decisions; the Studio only reads them and never issues, renews or widens one. A TEST
decision is not a production admission. A file holds one decision or a list:

```json
{"decision_id": "decision-lab-1", "kind": "TEST",
 "issued_by": {"principal_id": "lab-owner", "actor_kind": "HUMAN"},
 "tenant_id": "<host tenant>", "environment_class": "LAB",
 "package": {"package_id": "<id>", "package_version": "<version>", "package_checksum": "sha256:<digest>"},
 "issued_at": "2027-01-02T00:00:00+00:00", "expires_at": "2027-02-02T00:00:00+00:00", "revoked": false}
```

The package values are those of the delivered package in its engineering job record. The file is read again at
every start, so setting `revoked` to `true` stops the next one. A file that cannot be read or is not a decision
refuses every start until it is corrected. Only a package generated from the deterministic scaffold starts;
other code needs an attested sandbox and is refused (`sfx.deployment.package_not_scaffold`).

Optional: `SCENARIO_STUDIO_MALWARE_SCANNER=microsoft-defender`, `INTERGRAX_LLM_PROVIDER` with that provider's
settings, `SCENARIO_STUDIO_BACKEND_PORT` (default 8097), `SCENARIO_STUDIO_CORS_ALLOW_ORIGINS` (exact origins).

Check before the first start:

```text
uv run --no-sync python -m scenario_studio_application.operation check
```

It prints `configuration accepted`, or one line per wrong, missing or unknown setting with the setting name and
the cause, never the value, and ends with code 2. The host refuses to start for the same reasons.

## 5. People and roles

A person is the identity the provider reports. `--principal` is that user identifier. Two different people are
needed: the author of a record cannot approve it.

```text
uv run --no-sync python -m scenario_studio_application.host.membership --tenant T --workspace W --principal AUTHOR
uv run --no-sync python -m scenario_studio_application.host.membership --tenant T --workspace W --principal APPROVER
uv run --no-sync python -m scenario_studio_application.host.approval_rights --tenant T --workspace W --principal APPROVER
```

Roles of `--role` are `member` (default), `admin` and `observer`. `approval_rights ... --revoke` withdraws the
right to approve.

## 6. Start, health, one scenario

```text
uv run --no-sync uvicorn scenario_studio_application.host.main:app --host 127.0.0.1 --port 8097
```

The host listens on this machine only. Do not expose it to a network without your own TLS front end.

- `GET /live` answers 200 while the process serves.
- `GET /ready` answers 200 only when nothing is missing, else 503 with the name and reason of each missing part
  (`storage`, `model`, `sandbox`, `scanner`, `worker`). Read the list: without the two LAB settings of section 4
  `worker` is missing, and without a container or cloud sandbox `sandbox` is; neither stops a scenario run by
  hand whose package is generated from the scaffold. With the LAB settings the answer also carries `admission`,
  which says the decisions are TEST decisions, and `refused_starts` with the codes of the last worker cycle.

To run one scenario open `http://127.0.0.1:8097/`, sign in with the author's token and walk the steps: describe,
discover, understand, design, configure, then let the approver sign in and approve, then build, test and run.
Each approval is an act of the second person. The token is kept in memory only; a reload signs out.
The same operations exist in the API (`POST /v1/sfx/<operation>`).

## 7. Backup and restore

Stop every host first; the command refuses while one runs. The backup holds the data directory: records,
memberships, decisions and stored content. It holds no `.env` and no credential of the host.

```text
uv run --no-sync python -m scenario_studio_application.operation backup /path/to/backup-2027-01-02
```

The target must be new or empty. Not in the backup: the PostgreSQL schema of the jobs (default
`scenario_studio`; back it up at the same moment with the tools of your database) and the workspace folder.
A backup holds customer content: protect it like the data directory.

Data deleted for a customer must stay deleted. Keep an up-to-date export of the deletions in another place, and
make one after every deletion or closing:

```text
uv run --no-sync python -m scenario_studio_application.operation deletions /safe/place/deletions.json
```

Restore into a new, empty folder, then point `SCENARIO_STUDIO_DATA_DIR` at it:

```text
uv run --no-sync python -m scenario_studio_application.operation restore /path/to/backup --into /new/data \
    --current /old/data
```

If the old folder is lost, give the export instead, with the name of the person who states that it is complete:

```text
... restore /path/to/backup --into /new/data --deletions /safe/place/deletions.json --confirmed-complete-by NAME
```

Restore verifies the digest of every file, applies the deletions made after the backup, and refuses when it
cannot show which ones they are. If it says a customer was closed after the backup, run the closing again
before the host serves: memberships and the closed state are not re-applied.

## 8. Upgrade

1. Stop every host and make a backup (section 7).
2. Take the new release: `git fetch /path/to/new.bundle --tags`, `git checkout sfx-release-<new date>`,
   `uv sync --frozen --extra mcp --extra integrations-postgresql`, replace `web/dist`.
3. `uv run --no-sync python -m scenario_studio_application.operation check`
4. `uv run --no-sync python -m scenario_studio_application.operation upgrade`
5. Start the host.

The upgrade rewrites no record and no digest. If it is interrupted, run it again. A host and a command refuse a
data directory written by a newer release; an older one must be upgraded before it starts.

## 9. Removal

```text
uv run --no-sync python -m scenario_studio_application.operation remove
```

This only says what would be removed and what stays, and prints the installation identifier. To remove:

```text
uv run --no-sync python -m scenario_studio_application.operation remove --confirm <identifier> \
    --deletions-out /safe/place/deletions.json [--workspace]
```

`--deletions-out` is required when customer data was ever deleted here; without that file an old backup could not
be restored. `--workspace` also empties the workspace folder. Then drop the PostgreSQL schema, delete `.env`,
the clone and the backups you no longer need.

## 10. What is missing

Nothing below is built; do not rely on it.

- No production hosting: the background worker runs only with TEST decisions, in LAB, for packages generated
  from the scaffold. Production admission and composition are not built (OD-P-05). The host offers no operation
  to deploy a scenario or to schedule a diagnosis; those records are written by the deployment and scheduling
  services.
- No installer, service unit, automatic start, log rotation or monitoring.
- No backup of PostgreSQL or of the workspace folder, and no scheduled or online backup.
- No network exposure, TLS, user administration or role screen.
- Malware scanning with Microsoft Defender only: on Linux uploaded source documents stay quarantined, and a
  scenario that needs one cannot be run there.
- Sandbox runs of packages that are not generated from the scaffold need a container or cloud sandbox provider;
  no run in a real one has been confirmed.
- This guide has not yet been followed on a clean machine.
