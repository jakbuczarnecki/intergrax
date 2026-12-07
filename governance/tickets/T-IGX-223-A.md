# T-IGX-223-A | bind agent promotion authorization to its subject and a trusted source (D10=A)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

EX-D5-03, Operator decision D10=A. `scripts/gates/check_mvp_promotion_gates.py` authorizes a promotion only from a
`governance/promotions/<id>.md` record that names the exact agent, version, revision digest and source -> target
stage, carries `Approved: Operator @ <timestamp>`, and is read from the commit `origin` reports for
`refs/heads/development`. The ticket-based authorization (any approved ticket, read from the working tree) is removed.
No record is created here; no merge policy, hook or merge guard change.

Id note: requested as T-IGX-222-A, which another local branch (`igx/t-igx-222-a-d1-d2`) already uses.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py tests/qualification/pdc_x/d5/test_xd08_eval_pass_cannot_authorize_promotion.py tests/qualification/pdc_x/d5_repair/test_d5r_promotion_and_gate.py`

## Write set

- `governance/tickets/T-IGX-223-A.md`
- `intergrax/runtime/architecture/agent_promotion.py`
- `scripts/gates/check_mvp_promotion_gates.py`
- `tests/qualification/pdc_x/d5/test_xd08_eval_pass_cannot_authorize_promotion.py`
- `tests/qualification/pdc_x/d5_repair/test_d5r_promotion_and_gate.py`
- `tests/unit/architecture/test_rw_gates_promotion_unrelated_ticket_denied.py`

## Limits

- The gate is as trustworthy as the checkout that runs it (script, `origin` remote configuration, local git).
- No CI job invokes the gate with `--require-authorization`; the caller of a promotion must run it.
- The revision digest is supplied by the caller; the gate matches it and does not recompute it from artifacts.
- A record stays valid for its exact subject until it is removed from `development`.
- Settlement of the EX-D5-03 register row is not part of this package.

## Lifecycle state

in_progress

## Review

Review: PASS @ bcbff5f8dc7072125c98574bbfb6029cede06ca1
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
