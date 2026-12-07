# T-IGX-231-A | AHE-W3-01..04 evaluation and candidate selection

Mandate: governance/mandates/M-004.yaml
Implementer session: local_58927cf3-f21e-4572-98e0-c9d508afd71c

## Scope

- AHE-W3-01: multi-criteria scorecard derived from the canonical `EvalRun`.
- AHE-W3-02: origin-blind submissions under keyed labels, bound to the evaluated output digest.
- AHE-W3-03: rubric-based advisory assessment behind a port; no model-provider calls.
- AHE-W3-04: order-independent selection with baseline fallback, abstention and no-acceptable-candidate.
- Not in scope: multi-candidate search or composition (W2), wiring into the W1 search loop, promotion.

## Test contract

- `uv run pytest tests/unit/runtime/adaptive`

## Residuals

- `search_controller.py` still selects through `AgentCandidateEvaluator.select`; these modules are not wired in.
- Blinding removes known identity tokens only, not free-text self-description.
- Human intervention counts are supplied by the caller; no canonical producer is bound here.
- AHI-ADAS-30 status and independent acceptance are unchanged.

## Lifecycle state

in_progress

## Write set

- `intergrax/runtime/adaptive/agent_design_search/multi_criteria.py`
- `intergrax/runtime/adaptive/agent_design_search/blinded_comparison.py`
- `intergrax/runtime/adaptive/agent_design_search/rubric_assessment.py`
- `intergrax/runtime/adaptive/agent_design_search/candidate_selection.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_adas_w3_selection.py`
- `governance/tickets/T-IGX-231-A.md`

## Review


Review: PASS @ 9634e73552f9352b55e87d8fc8c1f99a7bf2ff57
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
