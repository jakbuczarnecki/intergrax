# Design: blueprint

Persona: `personas/sfx-scenario-architect.md`.

1. Bind only capabilities the resolution report resolved. An unresolved requirement gets no step, tool or agent.
2. Draft `sfx.scenario_blueprint.v1`: steps, agents only where language understanding is needed, an explicit
   tool allowlist, approval points for every write, budgets, egress deny.
3. Check with `sfx canonicalize` and `sfx validate`.
4. `sfx_store_blueprint` resolves the capabilities and stores the versioned blueprint; `sfx_diff_blueprint` shows what
   changed. Only that record can be approved (see `build-and-run.md`). Always send `expected_version` (the blueprint version
   you worked from, 0 when none is stored) and `specification_version`; without them a version another person saved meanwhile
   is replaced unseen. On `sfx.persistence.conflict` nothing was stored: read again and show the user what changed.
5. The design contains only what the specification says. A task for a person that no confirmed rule asks for is shown as
   "my proposal, not agreed" and goes in only after a yes, as a new rule in the specification.
6. Tell the user in plain words what the platform already has, what is missing, and which rule nothing carries out yet.
