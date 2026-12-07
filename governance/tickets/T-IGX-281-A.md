# T-IGX-281-A | Refuse strict post-run follow-ons before any provider call

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Under strict post-run governance an accept or cancel follow-on reused the create `run_id`: the provider was called,
then the immutable run record could not be saved and the request was refused. The follow-on is now refused before
execution. No schema or contract change. Keying records by execution invocation is not part of this package.
No acceptance or certification is issued.

## Design

- `PostRunGovernanceBinding.follow_on_refusal` reads the run record before execution; an existing or unreadable
  record gives a typed `PostRunFollowOnRefusal`.
- The Nexus loop and the direct agent path return a failed result without executing.
- Create and hosts without the binding are unchanged.

## Test contract

- `uv run pytest tests/unit/runtime/governance/test_post_run_governance_binding.py tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py tests/qualification/prod_q/test_prod_q_r1_strict_http_invocation_identity_qualification.py tests/qualification/prod_q/test_prod_q_r1_strict_http_follow_on_refusal.py`
- `test_h10_...` requires a successful accept and stays red (red before this package).
- `test_h11_...`, `test_h11c_...`, `test_h11u_...` require cancel to reach the provider; they pass before this package
  and fail with it. They are left unchanged and the conflict is open.
- `test_harness_host_runtime_puts_the_binding_on_the_loop_spec` (two cases) is red before this package.

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-281-A.md`
- `intergrax/runtime/governance/post_run_governance_binding.py`
- `intergrax/runtime/nexus/nexus_loop.py`
- `intergrax/runtime/execution/host_task.py`
- `tests/unit/runtime/governance/test_post_run_governance_binding.py`
- `tests/qualification/prod_q/test_prod_q_r1_strict_http_follow_on_refusal.py`
- `docs/project/architecture/GOVERNED_EXECUTION.md`

## Review

pending
