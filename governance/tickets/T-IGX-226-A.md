# T-IGX-226-A | Resolve moved gate scripts

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Gate runners and `intergrax doctor --ci` still looked up child scripts at `scripts/<name>.py`
after the move into subfolders, so the checks were skipped or failed on a missing file.
Repoint those lookups. No gate rule, allowlist or threshold changes; a gate that turns red
once its child script actually runs is reported, not relaxed.

## Test contract

- `uv run pytest tests/unit/scripts/test_gate_script_lookup.py`

## Write set

- `governance/tickets/T-IGX-226-A.md`
- `intergrax/cli/doctor.py`
- `scripts/gates/check_audit_ideal_gates.py`
- `scripts/gates/check_product_release_eval_gate.py`
- `scripts/maintenance/check_architecture_boundary_chaos.py`
- `scripts/maintenance/check_policy_change_impact_cli.py`
- `scripts/maintenance/check_shadow_eval_automation.py`
- `scripts/release/record_harness_release_cycle.py`
- `tests/unit/scripts/test_gate_script_lookup.py`

## Out of scope

- getattr/setattr violations and the checker or its allowlists.
- Product reds uncovered by the repaired lookups.
- `scripts/governance/`, `scripts/hooks/`.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 5714ad0f9acaaca97ca85e1f1a5212509cec169d
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
