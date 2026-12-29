# Understand: specification

Persona: `personas/sfx-scenario-architect.md`.

1. Stop if a question that blocks drafting is open.
2. Draft `sfx.business_scenario_specification.v1`: actors, inputs, outputs, business rules (deterministic
   unless language understanding is needed, with the reason), decision points with every human approval,
   required integrations (include the model provider whenever a rule or actor needs a model),
   non-functional targets and measurable acceptance criteria.
3. Show the user every rule in plain words and say which ones they have not confirmed. When a change alters another
   confirmed rule, name that rule and the effect first. Never call an unseen rule confirmed.
4. Check the draft with `sfx canonicalize` and `sfx validate`. The Studio builds and stores its own version from the
   recorded discovery and the user's edits: `sfx_store_specification`. That record counts, not the local draft.
