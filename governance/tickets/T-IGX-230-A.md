# T-IGX-230-A | AHE W1 product gap closure (AHE-W1-05, G-MS, G-EV, G-SC, G-AUD)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_f1e85117-65c5-4932-b6f6-ba85b1daa610

## Scope

Close the W1 product gaps of `AHE_EXECUTION_REGISTER.md` section 4 and package AHE-W1-05: executed witnesses for
architecture 5.30, `merge_strategy` in the orchestration profile resolver, re-verifiable objective and outputs in
the sealed evidence, per-scenario execution, and the code part of audit findings AUD-09, AUD-11, AUD-12, AUD-13.
No acceptance, certification or disposition is issued.

## Design

- G-SC: scenarios with distinct inputs run as child work inside the one root execution of each arm (architecture
  5.25). A port opts in with `dispatches_scenarios`; without it a distinct input stays rejected before dispatch.
- G-EV: new bundle fields are optional and left out of the digest when absent, so stored W1 bundles stay identical.

## Test contract

- `uv run pytest tests/unit/runtime/adaptive tests/integration/runtime/adaptive tests/unit/applications/test_adaptive_orchestration_merge_strategy.py`

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-230-A.md`
- `intergrax/runtime/adaptive/profile_orchestration_resolver.py`
- `intergrax/runtime/adaptive/agent_design_search/`
- `tests/unit/runtime/adaptive/agent_design_search/`
- `tests/integration/runtime/adaptive/agent_design_search/`
- `tests/unit/applications/test_adaptive_orchestration_merge_strategy.py`
- `docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md`
- `docs/project/maintainers/qualification/ahe_w1/`

## Review

pending

Review: PASS @ 080b71a35eae4a5f7b7b08e7e2cb4a7113091dcd
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
Reviewed PR: #1069 merged as 6a0f6e8f8d400ff875f42defd9855b741338e673
