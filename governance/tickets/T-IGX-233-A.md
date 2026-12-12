# T-IGX-233-A: ADAS experience and continual improvement (AHE-W4-01..05)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_2c1ac0da-d67e-461b-bcab-cda094d8e4e1

## Scope

AHE-W4-01..05: scoped experience identity with provenance, lineage, outcome and evidence
references; retention and retrieval only through the Memory owner's public contracts;
applicability and ranking with freshness and scope controls; only qualified experience may
influence deterministic proposals; poisoning, stale, counterexample, deletion and cross-tenant
controls. No multi-candidate search or composition, no model-provider calls.

## Lifecycle state

in_progress

## Write set

- `governance/tickets/T-IGX-233-A.md`
- `intergrax/runtime/adaptive/agent_design_search/experience_contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/experience_memory.py`
- `intergrax/runtime/adaptive/agent_design_search/experience_strategy.py`
- `intergrax/runtime/adaptive/agent_design_search/contracts.py` (additive `evidence_bundle_id_for_candidate`)
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py` (bundle id derived from the candidate id)
- `tests/unit/runtime/adaptive/agent_design_search/test_experience.py`

## Design

- Memory owns the knowledge record (`ProcedureMemoryCapability`). ADAS persists nothing new: the
  experience identity is re-derived from the sealed evidence bundle in the ADAS archive.
- Publication and later validity are decided by a consumed authority port. The default denies.

## Residuals (need an owner)

- No production `ExperienceAuthorityPort` adapter: Memory owner consent for trusted publication is
  reserved (M-004, roadmap section 14.2), so nothing is published by default.
- Memory ships no durable `ProcedureMemoryStore` provider (in-memory only). Restart behaviour is
  proven with a test double provider and the real SQLite ADAS archive.
- Memory's governed projection identity requires `user_id`, so experience is scoped to tenant,
  workspace and user. Workspace-shared experience needs a Memory-owner capability.
- No host wiring into a production composition.
- W2 candidates have no sealed evidence yet (gated W2), so only W1 results can become experience.
- The ADAS archive does not persist `design_rationale`, so cited experience ids stay on the draft.
- When experience blocks the only W1 variant, the existing controller ends the search as failed
  with "strategy returned no candidate"; no candidate root execution is dispatched.
- "Measurable reuse across distinct tasks" (W4 exit) is not claimed; it needs independent
  qualification.

## Verification

On the branch rebased onto `origin/development`: `uv run pytest tests/unit/runtime/adaptive/agent_design_search
tests/unit/memory/test_mem_ent8_procedural_memory.py` 512 passed; ruff check/format clean;
`igx_gov ticket` OK.

## Review

Pending.

Review: PASS @ 602cc67b646493bf93a64ec2f24f518ae3198d99
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
Reviewed PR: #1065 merged as b4dc2315ea662a81bed7d0ce439f3e02f944c325
