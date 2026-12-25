# HARDENING-9 - NPSC-5F Protected Drift Requalification V8

**Task:** `AFS-W7-05-P257` (delivery specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, task AFS-G2-01, condition "CI head run green")
**Trigger:** CI run 51861745311 (`ci full`) @ `f80f04b6e2f3fa568d88cab9bd67560113ca8f0d`: the Final sentinel and the R3 H1 integrated head pin report drift.
**Baseline:** advanced from `7f1bb9865c6c4dad9bca258f3eae258698fb6204` to `aec0d221e53590f0dc3778eea399fe109ab5aae9` (PR 2317 merged into `development`), for Final and R3 H1 (baseline and record constants).
**Review status:** this record is an author analysis. It is not an approval, an acceptance or an independent review, and none is claimed.

## Why the drift appeared only now

The collectors compare the pinned SHA with `origin/development`, not with the checked-out head. The causing commits are part of G2 (`75879377930b61c29c420ae3ab7aad2db47abc4e`) and of the head of the green run 51830315458 (`2faaf6edf6`), but they reached `development` only with the merge of PR 2317, after that run.

## Drift

`collect_breaking_evidence_plane_production_drift` from the previous baseline to `origin/development` lists exactly five paths. Both commits belong to the FRZ-DEBT-03 removal of compatibility surfaces.

| Path | Commit | Change |
| --- | --- | --- |
| `intergrax/runtime/events/phase_coverage.py` | `088c969ddf` | deleted: re-export of names defined in `event_catalog` |
| `intergrax/runtime/observability/functional_validation_evidence.py` | `088c969ddf` | deleted: re-export of `intergrax.contracts.functional_validation_evidence` |
| `intergrax/runtime/events/schema_guard.py` | `088c969ddf` | `phase_for_event` imported from `event_catalog` |
| `intergrax/runtime/events/trace_bridge.py` | `088c969ddf` | `phase_for_event` imported from `event_catalog` |
| `intergrax/runtime/events/event_catalog.py` | `9d0e184a1d` | one comment line |

The R1, R2 and R3 collectors report no drift from the previous baseline, neither to `aec0d221e` nor to `origin/development`. No protected path changes between `aec0d221e` and `f80f04b6e2`.

## Semantic analysis

The two deleted modules defined nothing of their own, so every symbol stays the same object at its canonical module. No event type, envelope, payload, persistence, journal, tenant or export behaviour changes. The one narrowing is intended and stated openly: the two former import paths no longer resolve. Their absence is asserted by `tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py`. Result: compatible.

## Mechanism

The pinned SHAs and the test literals that record them are advanced. No path is added to `_QUALIFIED_COMPATIBLE_PREFIXES`, no protected list is changed and no assertion is removed, so any later edit of these files is reported again.

## Executed tests

- `tests/unit/testing_support/test_npsc5f_final_protected_drift.py`
- `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py`
- `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py`

Results are recorded in the pull request description.
