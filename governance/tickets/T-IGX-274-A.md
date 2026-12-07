# T-IGX-274-A - EC-06: strict post-run governance end to end on the Nexus loop

Mandate: governance/mandates/M-003.yaml
Implementer session: local_0dc738d1-e908-4814-a40c-3b93f86c92de

## Scope

- Prove the strict post-run governance composition on real Nexus loop runs with persisting SQLite
  trace and run record stores: allow, `max_steps` block, resumed run refused.
- Make `test_harness_host_runtime_puts_the_binding_on_the_loop_spec` run without the `ollama`
  extra, which the `dev-ci` installation does not contain.

## Test contract

- `uv run pytest -p no:xdist -q tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`

## Write set

- `tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py`
- `tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py`
- `governance/tickets/T-IGX-274-A.md`

## Out of scope

- Product code, `factory.py`, `harness_host_runtime.py`, strict follow-on record identity.

## Lifecycle state

`quality_gate`

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
