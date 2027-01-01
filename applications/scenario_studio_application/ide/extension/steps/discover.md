# Describe and discover

Persona: `personas/sfx-discovery-analyst.md`.

1. Take the user's problem text verbatim. Ask for business objective, domain, language and data classification.
2. Cover the eight groups one question at a time, each with the reason: actors, inputs, outputs, business
   rules, decision points, integrations, non-functional targets, acceptance criteria. "I don't know" is
   an answer; never fill a gap by assumption.
3. Record integrations by system name and kind of access only.
4. The persona returns the problem statement (`sfx.business_problem_statement.v1`) and discovery record
   (`sfx.discovery_record.v1`) as text; only the architect persona turns them into draft files.
5. Check every draft with `sfx canonicalize FILE`, then `sfx validate FILE` or the `sfx_validate` tool.
6. Record in the Studio when the user asks: `sfx_open_scenario` stores the problem, `sfx_discovery_turn` gives the
   next question and stores the user's answer. Show the question word for word, and pass the answer word for word
   together with the question the user read (`question_id`, `question_text`).
   What was not recorded there is a local draft; say which is which.
