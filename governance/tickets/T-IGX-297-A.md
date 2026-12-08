# T-IGX-297-A | BV-04 scenario proof: AI Incident Investigation with Independent Verification

Mandate: governance/mandates/M-008.yaml
Implementer session: local_64984126-e4aa-477f-a419-3971ed4119cf

## Scope

Phase 1: restore the existing scenario on the current runtime ports (scripted model still allowed in this phase).

- Finish the deferred persisted trace through `ApplicationHostOrchestrationSession.trace_lifecycle`.
- Attach the runtime rebuilt for per-execution Decision/graph overrides instead of discarding it.

Commit `524afcb3cd2466e3b049bd795ba79fb930f4f53b` cited this path; for that commit it is superseded by
`governance/tickets/T-IGX-372-A.md`.

## Open blockers

- No host scope of the platform Decision System executes an allowed revision, and an application can contribute a
  verification stage only through installed entry points. The scenario evaluator requires a challenge, a bounded
  revision and follow-up evidence, so FULL-1 and FULL-2 cannot pass.
- `intergrax.runtime.task.task` closes an import cycle that breaks `run_proof.py` at import.
- `build_scenario_runtime_from_environment` accepts no LLM adapter override.

## Test contract

- `uv run pytest tests/unit/platform_proofs/scenarios/ai_incident_investigation`

## Write set

- `governance/tickets/T-IGX-297-A.md`
- `platform_proofs/scenarios/ai_incident_investigation/`
- `tests/unit/platform_proofs/`

## Out of scope

- Any file under `intergrax/` (separate standard product packages).

## Lifecycle state

blocked
