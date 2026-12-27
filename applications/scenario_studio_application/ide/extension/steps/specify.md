# Understand: specification

Persona: `personas/sfx-scenario-architect.md`.

1. Stop if a question that blocks drafting is open.
2. Draft `sfx.business_scenario_specification.v1`: actors, inputs, outputs, business rules (deterministic
   unless language understanding is needed, with the reason), decision points with every human approval,
   required integrations (include the model provider whenever a rule or actor needs a model),
   non-functional targets and measurable acceptance criteria.
3. Check with `sfx canonicalize` and `sfx validate`. No catalog operation stores a specification yet.
