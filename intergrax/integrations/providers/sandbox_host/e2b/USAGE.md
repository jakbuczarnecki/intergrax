# E2B (e2b)

Category: `sandbox_host`

## Single public entrypoint

- **`E2bSandboxHostIntegration`** in `integration.py` is the only public provider class.
- Catalog factory: `create_e2b_sandbox_host()` resolves **`E2bSandboxHostBackend`** (not the generic HTTP shim).
- Contract factory: `create_e2b_sandbox_host_integration()`.

## Security-qualified egress (AW-7C P0-3A)

- Adapter: `E2bSandboxHostBackend` (`backend.py`)
- Transport: `E2bSandboxApiClient` / `SdkE2bSandboxApiClient` (`client.py`)
- Optional SDK extra: `uv sync --extra integrations-e2b`
- Credentials: `INTERGRAX_E2B_API_KEY` or `E2B_API_KEY`
- Template: `INTERGRAX_E2B_TEMPLATE_ID` (default `base`)
- V1 scope: exact `https://host:443` only → E2B `network.allowOut` domains + `network.denyOut: ["0.0.0.0/0"]` at create time
- Full deny (`network_egress="deny"`): `network.denyOut: ["0.0.0.0/0"]` and no `allowOut`
- Attestation: provider sandbox info, read back after creation (not requested scope). Full deny is attested only for an empty `allowOut` and the IPv4 global deny in `denyOut`; a sandbox that fails it is destroyed and refused
- Limits: inbound public sandbox URLs keep the provider default; the provider documents no IPv6 rule, and a blocked TCP connect can look successful inside the sandbox. A probe has to judge by an application-level answer
- A command may run as long as the sandbox lives (`sandbox_timeout_seconds`)
- Teardown: `destroy_session` ends one sandbox before its timeout (`HostedSandboxSession.close()`)
- Physical qualification: `tests/integration/providers/sandbox_host/e2b/test_e2b_physical_egress_qualification.py`
