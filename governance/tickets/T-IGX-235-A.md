# T-IGX-235-A | EC-08: refresh the stale COMPAT-X shim evidence line

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

One EC-08 failure is a stale line pointer: `intergrax/agent_distribution/admin_service.py` moved the recorded
`adapter` import from line 194 to line 210. Only that `evidence_line` changes. Accepted counters, fingerprints,
shim freezes, replay allow lists and source registers are not changed.

## Test contract

- `uv run pytest "tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py::test_each_new_shim_path_reproduces_as_a_heuristic_hit_not_a_compatibility_shim[0]" -q`

## Write set

- `governance/tickets/T-IGX-235-A.md`
- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`

## Lifecycle state

in_progress

## Review
