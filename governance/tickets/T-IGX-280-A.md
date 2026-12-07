# T-IGX-280-A | Repair three red adaptive tests that block W1 certification

Mandate: governance/mandates/M-004.yaml
Implementer session: local_f1e85117-65c5-4932-b6f6-ba85b1daa610

## Scope

Repair `test_nexus_loop_emits_adaptive_outcome_signal_on_completion` and the two flag-evaluation tests of
`test_adaptive_feature_flag_gate.py`. Test-only change: both product contracts are correct, the tests were stale.
No acceptance or certification is issued.

## Design

- Signal test: `NexusLoop.handle_task` requires an admitted execution (id, authority, budget). The test now runs
  through the canonical harness root port and `UnifiedTaskRunner`; it also pins the signal to the requested run id.
- Flag gate tests: a pre-built `feature_flag` integration must be a `FeatureFlagIntegrationContract`. The stub is
  now the client of `UnleashFeatureFlagIntegration.from_client`; the tests also assert the flag was queried.

## Test contract

- `uv run pytest tests/unit/runtime/adaptive tests/integration/runtime/adaptive tests/unit/applications/test_adaptive_*.py`

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-280-A.md`
- `tests/integration/runtime/adaptive/test_nexus_adaptive_signal.py`
- `tests/unit/applications/test_adaptive_feature_flag_gate.py`

## Review

pending

Review: PASS @ 7dbefaa4c67f93339d2dedac341a2b2d5f6b40a8
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
