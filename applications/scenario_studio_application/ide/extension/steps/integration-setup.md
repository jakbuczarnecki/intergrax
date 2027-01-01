# Configure: integration plan

Persona: `personas/sfx-integration-advisor.md`.

1. One entry per required integration: a fixture or stub adapter for the sandbox, never a live vendor.
2. Settings carry no secret, no credential URL and no live host; secrets are `secret_ref` names only.
3. List the obligations that remain before any production use.
4. The result is a `sfx.integration_setup_plan.v1` draft; check it with `sfx validate`.
   `sfx_store_integration_plan` stores the plan in the Studio. Always send `expected_version` (the plan version you worked
   from, 0 when none is stored); without it a plan another person saved meanwhile is replaced unseen. On
   `sfx.persistence.conflict` nothing was stored: read the plan again and show the user what changed.
