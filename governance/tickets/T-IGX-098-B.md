# T-IGX-098-B — EC04-DELTA-02 Package C (COMPAT-X / REPLAY-X)

## Scope

EC04-DELTA-02 Package C (R10–R12). OD-EC-02-02 option A: exact COMPAT-X membership delta in `accepted_shim_delta_replay_x_05549f9.json`; EC03 replay disposition wiring; stale `intergrax/runtime/__init__.py` row removal; mechanical gates with exact residuals for RED witnesses.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package C; precedent T-IGX-041-L, T-IGX-066-A)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — OD-EC-02-02 A.

## Write set

```text
tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json
tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py
tests/qualification/roadmap_replay_x/_ec03_prod_delta.py
tests/qualification/roadmap_replay_x/_prod_delta_disposition.py
tests/qualification/roadmap_replay_x/_w06_eqo_prod_delta.py
tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py
governance/tickets/T-IGX-098-B.md
```

## Test contract

```text
uv run pytest tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py tests/qualification/compat_x/test_compat_x_deprecation_r5_p0_gates.py -q
uv run pytest tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q
```

## Out of scope

Classifier/discovery changes; DUP-X re-pin; GCA product deltas.

## Owner checkpoint — EC04-CONTROLLED-FALLBACK-05

- `_prod_delta_disposition.py`: EC04 supplemental scoped rows (`strict_host_dependency_injection`, `tools_summary`, `otlp_transport`); `historical_evidence_invalidation_violations` exempts EC03 residual (RED) accounting paths.
- **Residual:** `test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_prod_delta_empty_since_dup_x` still non-zero on `development` (unscoped intergrax tier delta vs DUP-X pin `a7d83925`) — full EC04 replay settlement out of single incremental patch.

## Lifecycle state

in_progress