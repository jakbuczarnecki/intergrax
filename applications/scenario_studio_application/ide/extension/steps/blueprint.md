# Design: blueprint

Persona: `personas/sfx-scenario-architect.md`.

1. Bind only capabilities the resolution report resolved. An unresolved requirement gets no step, tool or agent.
2. Draft `sfx.scenario_blueprint.v1`: steps, agents only where language understanding is needed, an explicit
   tool allowlist, approval points for every write, budgets, egress deny.
3. Check with `sfx canonicalize` and `sfx validate`.
4. A blueprint can be approved only once the Studio holds it as a versioned record (see `build-and-run.md`).
