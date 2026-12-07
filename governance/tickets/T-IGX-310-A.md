# T-IGX-310-A: AHE W2 remaining scope (multi-candidate search, trials, composition)

Mandate: governance/mandates/M-004.yaml
Implementer session: local_37582f20-f477-4cfd-9858-165ae441d2df

## Scope

AHE-W2-02 residue and AHE-W2-03..05. On 2026-12-07 the Operator answered "Tak, implementuj W2" to whether
W2-03..05 may be implemented before formal W1 and W2-B01 acceptance. This changes sequencing only: the result is
implemented pending qualification and acceptance is still required to close.

## Lifecycle state

quality_gate

## Write set

- `intergrax/runtime/adaptive/agent_design_search/trials.py`
- `intergrax/runtime/adaptive/agent_design_search/composition.py`
- `intergrax/runtime/adaptive/agent_design_search/w2_store.py`
- `intergrax/runtime/adaptive/agent_design_search/w2_search.py`
- `intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py`
- `intergrax/runtime/adaptive/agent_design_search/static_gate.py`
- `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py`
- `docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md`
- `governance/tickets/T-IGX-310-A.md`

## Design

- W2 has its own controller and records; the W1 controller, models, digests and SQLite tables are unchanged.
- Each arm gets the same envelope, its own aggregate reservation and settlement, and a canonical ledger debit.
  Unknown or over-envelope consumption, shared root identities, cancellation or deadline stop further dispatch.
- `max_parallel_nodes` is carried on the root execution request and must be reported back as effective.
- A composite has two supported parents, an order-independent identity, its own trial and evaluation.

## Residuals

- No qualified real root execution composition implements the execution port (R-11); tests own the port.
- The W2 controller does not use the optional W3 selection settings, W4 experience or W5 stopping and economics.
- The composite is not an `AgentCandidateRecord` and has no sealed evidence bundle; it is persisted in the W2 store.
- Cancellation is observed between dispatch batches, not inside a running arm.

## Verification

- `uv run pytest` over the ADAS unit and integration tests; ruff.

## Review

Pending.

Review: PASS @ d7258ff079a44ce3c0559dfe7ac5b61c9a714b64
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
