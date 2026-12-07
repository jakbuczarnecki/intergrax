# T-IGX-305-A: Durable accounting, trial journal, sealed selection policy and experience publication

Mandate: governance/mandates/M-004.yaml
Implementer session: local_72939590-fa01-425d-8b67-b46647515263

## Scope

Close the controller residuals of T-IGX-294-A. Every new constructor argument is optional; without
it the search behaves as before. No paid calls, no production activation.
`experiment_budget.py`, `experience_memory.py` and `sqlite_aggregate_accounting.py` are not edited.

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-305-A.md`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`
- `intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py`
- `intergrax/runtime/adaptive/agent_design_search/contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py`
- `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_search_controller_gaps.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_contracts.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w1_gap_closure.py`

## Design

- Accounting (`accounting`): the per-arm upper bound is reserved before dispatch under
  `<search_run_id>:<label>` and also caps the admitted token budget. A refused reservation
  dispatches nothing. Consumption is settled afterwards, unknown as unknown; a failed settlement
  fails the arm. The experiment scope is opened by its owner, never by the controller.
- `SQLiteAdasTrialJournal`: durable trial history for W5 and durable economic reports.
- The execution port may report tokens, cost and latency per scenario; absent values stay unknown.
- `AgentCandidateEvidenceBundle.selection_policy`: policy and decision digest, no blinding salt.
  Absent, it is left out of the bundle digest, so stored bundles keep theirs.
- Publication (`publication`): after sealing, SELECT and RETAIN outcomes are offered to
  `AdasExperienceMemory`, whose authority consents or denies. It never changes the search result.

## Residuals

- Single candidate per search (no W2 loop).
- No production execution port; per-scenario measurements come from lab ports only.
- The monetary bound is reserved, not enforced on execution.
- A failed publication is logged only; it can be repeated from the archive.

## Verification

`uv run pytest tests/unit/runtime/adaptive/agent_design_search
tests/integration/runtime/adaptive/agent_design_search
tests/unit/memory/test_mem_ent8_procedural_memory.py -q`: 709 passed. ruff check and format clean.

## Review

Pending.

Review: PASS @ 4ea7ad11588dae725909f7867e1b9f1a841ac159
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b

Review: PASS @ 170a1e5328bc2ac394480771b8d161f600712289
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
