# Research Application (prototype)

Thin execution environment for the research → summarize multi-agent pipeline.

**Build & deploy:** [`BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md) · **Architecture:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

> **Current status (checked 2026-12-22 at `d61a2f21e1`): this host does not serve.**
> `python -m research_application.host.main` without `RESEARCH_REFERENCE_PRODUCTION` exits with code 1, and the module `app`
> (`uvicorn research_application.host.main:app`) refuses every request. With `RESEARCH_REFERENCE_PRODUCTION=true`,
> reference-production activation is refused (`RevisionTrustAdmissionNotComposedError`) until a trust
> admission composition is supplied. No supported operator setting supplies that composition yet.
> The Docker image runs `uvicorn ...:app`, so it refuses every request too.
>
> Proposed, pending Operator decision: this is a limitation of the architecture freeze.
> Return condition: see [applications/USAGE.md](../USAGE.md).

```bash
cp applications/research_application/.env.example applications/research_application/.env
uv run uvicorn research_application.host.main:app --host 0.0.0.0 --port 8010
```

POST `/v1/research/run` with JSON body `{ "tenant_id": "<tenant>", "user_id": "<user>", "message": "your research question" }`. `session_id` is optional. With a verified caller, `tenant_id` and `user_id` must not contradict the credential.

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

## Reference package trust: Operator steps (LKW and Research)

Status: build, sign and install are available; no host calls the installer and the strict refusal is
not enabled, so both reference hosts boot without Operator inputs.

1. Generate the publisher key outside the repository (unencrypted PEM; restrict file access):

   `openssl genpkey -algorithm ed25519 -out <secure-dir>/publisher.pem`

2. Write the public key file `<secure-dir>/publisher.pub`, containing the base64 of the raw
   32-byte public key. The raw key is the last 32 bytes of the DER public key:

   `openssl pkey -in <secure-dir>/publisher.pem -pubout -outform DER -out <secure-dir>/publisher.der`

   `uv run python -c "import base64,pathlib,sys; pathlib.Path(sys.argv[2]).write_bytes(base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()[-32:]))" <secure-dir>/publisher.der <secure-dir>/publisher.pub`

3. Build and sign from the repository root, once with `--application research` and once with `lkw`:

   `uv run python -m intergrax.applications._shared.reference_package_release --application research --output-dir <release-dir> --private-key-file <secure-dir>/publisher.pem --public-key-file <secure-dir>/publisher.pub --publisher-id <publisher-id> --key-id <key-id>`

The output is one zip per roster agent plus `<application>-release.json` (package identity with the
byte digest, and the signed attestation). The private key is read only from the given file path.

### Install and enable refusal

`reference_package_install.install_reference_packages` writes installation and trust records through
the admin service. The host passes the real agent contracts (keyed by logical agent id) to both the
installer and `ReferencePackageMetadataProvider`; they become the declared contracts and the
digest-pinned contract authority. Admission refuses a roster entry whose package digest differs from
its installation record. The reference launcher requires composed trust admission
(`require_composed_trust_admission`). To satisfy it, the Operator must supply:

1. The signed release directory and the pinned publisher public key (publisher id, key id).
2. A qualification per package for its exact digest, with its own evidence. A signature is not a
   qualification. The default trust policy requires `production_qualified`; nothing in the
   repository produces that evidence.
3. A non-lab trust composition: policy, revocation state source, evaluation clock, evidence trail.
4. A host that composes the admin service from them and installs before deploy, with durable
   installation stores (process-local stores are empty after every restart).
5. An install grant: the reference production control-plane policy allows only revision admit and
   activate, so `agent_distribution.install_agent` is denied until the Operator adds that rule or
   installs through another authorized principal.

Changed agent sources give a new digest and installation id, so they need a new release,
qualification and upgrade of the slot.

## Startup requirement: critical-action signing key

A PRODUCT host refuses to start unless `INTERGRAX_CRITICAL_ACTION_SIGNING_KEY` is set to an operator-generated secret of at least 32 characters. Copy `.env.example` to `.env` and fill in the value (for example `python -c "import secrets; print(secrets.token_urlsafe(48))"`). Never commit the value.
