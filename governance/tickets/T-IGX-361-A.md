# T-IGX-361-A | Repair two qualification gates: TRACE-X P6 restart/resume and STATE-X order dependence

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Test-only fixes, no product code.

- TRACE-X P6 (`txp6_q02/q08/q11`): classify `post_run_governance_binding.py` as `D_SANCTIONED_NON_RESUMABLE`.
  It reads resume signals (PRs 1016 and 1106) to refuse judging `max_steps` on a resumed run; it never restores
  or resumes execution. Exact-path entry.
- STATE-X: the outside-entry soundness check aliased the classification dict and left it empty after itself,
  making later tests order-dependent. Copy it before clearing. The pre-commit lint of the touched file also
  required import ordering, formatting and marking its re-exports; no behavior change.

## Test contract

- `uv run pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py tests/qualification/trace_x/test_trace_x_p6_restart_resume_directory_prefix.py -q`
- `uv run pytest tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py::test_r1r1_q16_outside_requires_explicit_entry tests/qualification/trace_x/test_trace_x_p5_r2_p2_persistence_gates.py::test_txp5r2p2_q13_state_x_atomicity_does_not_claim_multi_record_transaction tests/qualification/state_x/test_state_x_final_r1_r1_soundness.py::test_r1r1_q13_discovered_equals_classified -q`

## Write set

- `governance/tickets/T-IGX-361-A.md`
- `tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py`
- `tests/qualification/state_x/_state_x_final_r1_r1_soundness_tests.py`

## Lifecycle state

quality_gate

## Review

Review: PASS @ 3b848a9f5c527c5afd440b6bcc9c1f123ddb8e5d
Reviewer session: cli_1ce1b763-25c8-49a4-9ce0-0861fc1adf8d
Reviewed PR: #1149 merged as b4dff076c8bcfb0c7d9dc29c12c587ff039029da
