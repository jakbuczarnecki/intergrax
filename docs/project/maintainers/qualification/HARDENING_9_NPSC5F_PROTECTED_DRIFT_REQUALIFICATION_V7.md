# HARDENING-9 - NPSC-5F Protected Drift Requalification V7

**Task:** `AFS-W7-05-P10` (delivery specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, task AFS-W7-05)
**Trigger:** CI run 51259789532 (`ci full`) @ `1183937cefc7b3ce3a59c2964c7c48c10ca469d1`: the Final sentinel and the R3 H1 integrated head pin report drift.
**Baseline:** advanced to `7f1bb9865c6c4dad9bca258f3eae258698fb6204` (merged with PR 2293). Final: from `a49ce3dd0f419f0f545218d03d377746681c0e25`. R3 H1 (baseline and record constants): from `815e711aea7036ae20a4b8f3a034123c11c0c4a7`.
**Review status:** this record is an author analysis. It is not an approval, an acceptance or an independent review, and none is claimed.

## Drift

Both `collect_breaking_evidence_plane_production_drift` (from the previous Final baseline) and `collect_post_h1_baseline_event_surface_paths` (from the previous H1 baseline) list exactly one path, changed by one commit:

| Path | Commit | Change |
| --- | --- | --- |
| `intergrax/runtime/events/runtime_event_metric_scope.py` | `7f1bb9865c` | new `RuntimeEventMetricScopeActiveError(RuntimeError)`, raised where a plain `RuntimeError` was raised |

The R1, R2 and R3 collectors report no drift from the previous H1 baseline, neither to `7f1bb9865c` nor to `origin/development`, so advancing the pin absorbs nothing else they watch.

## Semantic analysis

The condition (a scope already active for the task/run), the message and the registry state are unchanged. The new type is a subclass of `RuntimeError`, so a caller that handles `RuntimeError` behaves as before. No event, envelope, persistence, journal, tenant or export surface is touched. The type exists so that the Nexus loop can tell a concurrent execution of the same task/run from other runtime errors; matching on the message would replace it with a weaker contract, so it stays next to the raise site. Result: compatible.

## Mechanism

The pinned SHAs are advanced. No path is added to `_QUALIFIED_COMPATIBLE_PREFIXES` and no protected list is changed, so any later edit of this file is reported again.

## Executed tests

- `tests/unit/testing_support/test_npsc5f_final_protected_drift.py`
- `tests/unit/testing_support/test_npsc5f_baseline_provenance.py`
- `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py`
- `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py`

Results are recorded in the pull request description.
