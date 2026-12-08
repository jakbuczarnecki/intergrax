# Research Application (prototype)

Thin execution environment for the research → summarize multi-agent pipeline.

**Build & deploy:** [`BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md) · **Architecture:** [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

```bash
cp applications/research_application/.env.example applications/research_application/.env
uv run uvicorn research_application.host.main:app --host 0.0.0.0 --port 8010
```

POST `/v1/research/run` with JSON body `{ "message": "your research question" }`.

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

Status: build and sign only. Installation and trust records are not written yet and the strict
refusal is not enabled, so both reference hosts boot as before.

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
