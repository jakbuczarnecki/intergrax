# T-IGX-229-A | repair three stale ARCH-FREEZE G2 test inventories and fixtures

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 92ecc10be

## Scope

- Pin the two P03 long-path tests from PR #1073 in the EVOL-X VL3 execution manifest (generator output, LF).
- Remove the parseable `check_harness_reliability_wiring.py` from the unparseable census.
- Strict wiring fixtures compose plugin provenance/trust and an explicit embedding binding; the cross-flow test
  uses the shared LLM stub instead of a removed symbol. No product code, gate, skip or xfail changes.

## Write set

- `governance/tickets/T-IGX-229-A.md`
- `tests/integration/platform_plugins/test_plugin_engine_cross_flow.py`
- `tests/qualification/evol_x/data/evol_vl3_execution_manifest.v1.json`
- `tests/unit/applications/test_policy_wiring.py`
- `tests/unit/architecture/test_g01_ebh3_scan_roots.py`

## Lifecycle state

ready_for_audit

## Review

Review: PASS @ 957ce38fa8bd35e79ce68299270a77a1f2f43b52
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
