# ECS-S2-01 Exact compat-membership delta - evidence record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-01)
- Requirement: R10
- Measured revision: `38e947003` (development); this package changes no classifier, fixture or product source.
- Record: `COMPAT_EXACT_DELTA.json` (this directory).

## Result

The R10 membership (three added heuristic hits, one removed candidate) is exact and present in the accepted
set. The live delta against the same basis is larger: **ten added and two removed**. The difference of seven
added and one removed members comes from two later re-pins, each listed per path with its cause in the record:

| Re-pin | Added | Removed |
|---|---|---|
| T-IGX-236-A (`2d599ce3f`) | 2 | 1 |
| AFS-W3-22 KR-15 (`2b94ab4a2`) | 5 | 0 |

The acceptance clause "recorded delta equals exactly the three added and one removed members" therefore holds for
the R10 membership step only, not for the cumulative delta at the measured revision. Neither the classifier nor the
expectation was changed to hide this.

## COMPAT-X gates

Command: `uv run pytest` over the negative-control file, `test_compat_x_deprecation_r5_p0_gates.py`,
`test_compat_x_deprecation_r5_shim_reconciliation_pure.py`, `test_compat_x_pdc_x_p7_repin_delta.py` and
`test_compat_x_inventory_gates.py` (all in `tests/qualification/compat_x/`), `-q`; exit code 1; 108 passed,
6 failed. The acceptance clause "COMPAT-X gates exit 0" is **not met**.

All six failures are in `test_compat_x_pdc_x_p7_repin_delta.py`, the same six that
`../ECS-S2-02/EVIDENCE.md` records on `38e947003`. This package changes neither that file, its fixture nor the
inventory. Other COMPAT-X gate files were not run.

### How the delta accounts for that drift

The drift is outside the membership recorded here. It concerns the whole closed-world candidate inventory (wire and
class candidates), not the `compat.shim` set: the live shim delta equals the accepted fixture exactly and the shim
reconciliation gate reports no violation. Comparing candidates of every changed product module between the last
repin measurement `2c3c6b23f` and the measured revision gives:

- one net new candidate: field `_ListIndexUpdatePlan.record_version` in
  `intergrax/runtime/diagnostics/document_store_problem_persistence.py`, from `aaf3bdb0c` (AFS-W3-22, #1573);
- line-number moves of existing wire candidates in other modules, which change their line-bearing ids.

No `compat.shim` member is added or removed by either. Re-pinning those counters, fingerprint and fixture ids is not
part of this package.

## Classifier

The five classifier sources listed in the record have the same git blob identity at the specification baseline
`c44eadcab` and at the measured revision.

## Negative controls

`tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py` seeds an extra path, a hidden
removal and a balanced substitution into the live candidate set; the gate reports violations for each and none on
the unseeded tree.
