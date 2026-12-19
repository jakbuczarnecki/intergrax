# T-IGX-294-A: Wire W3 selection, W4 experience and W5 stopping/economics into the ADAS search loop

Mandate: governance/mandates/M-004.yaml
Implementer session: local_72939590-fa01-425d-8b67-b46647515263

## Scope

Wire the merged W3-W5 modules into `AgentDesignSearchController`. Every new constructor argument is
optional; without it the search behaves and records as before. No stored record gains a field, no
paid calls, no production activation. `experiment_budget.py` and `experience_memory.py` are not
touched.

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-294-A.md`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`
- `intergrax/runtime/adaptive/agent_design_search/strategies.py`
- `intergrax/runtime/adaptive/agent_design_search/experience_strategy.py`
- `intergrax/runtime/adaptive/agent_design_search/adaptive_stopping.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_search_controller_wiring.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_experience.py`

## Design

- W3 (`selection`): can only tighten the W1 outcome. Either side abstaining abstains; a W1
  selection that W3 does not confirm abstains (not `RETAIN_BASELINE`, which W4 would read as a
  counterexample). A W3 error is an evaluation failure.
- W5 stopping (`trial_history`): recorded trials feed the continuation gate; an unreadable history
  blocks the candidate; a trial that cannot be recorded before sealing fails the search. The
  selection outcome is added to the trial only after sealing (`record` replaces by candidate id).
  `trial_history` requires a `continuation_gate`. A
  dispatched candidate that never reached evaluation counts as invalid.
- W5 economics (`economics`): one cost-per-verified-success report per search with dispatched arms;
  a search that did not complete verifies nothing; a failing sink is logged, never rewrites the run.
- W4: behaviour change - a proposal withheld by a verified counterexample now ends `completed` /
  `ABSTAIN` with `stop_reason` `experience_counterexample:<ids>` instead of `failed`.

## Residuals

- The controller still runs one candidate (no W2 multi-candidate loop), so W3 ranks one candidate.
- No durable `AdasTrialHistoryPort` or economics sink implementation; no host composition.
- Evaluation runs carry no per-scenario cost or latency, so policies ranking them abstain.
- The loop publishes no experience.
- The sealed bundle does not record the W3 policy; the decision digest is only in `stop_reason`.

## Verification

`uv run pytest tests/unit/runtime/adaptive/agent_design_search
tests/integration/runtime/adaptive/agent_design_search tests/unit/memory/test_mem_ent8_procedural_memory.py`
650 passed; ruff check/format clean on the touched directories.

## Review

Pending.

Review: PASS @ b36f75b57e60190fe2d3c41ce29efebe6d6ebccd
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
