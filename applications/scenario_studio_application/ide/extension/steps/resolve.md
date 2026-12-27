# Design: capability resolution

Persona: `personas/sfx-capability-resolver.md`.

1. Map every requirement to an existing platform capability and cite its owner path, or record the gap.
2. A capability exists only if the capability inventory names it. Scenario business logic is not reuse.
3. The result is a `sfx.capability_resolution_report.v1` draft; check it with `sfx validate`.
