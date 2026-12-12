# ECS-S2-01 Exact compat-membership delta - evidence record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-01)
- Requirement: R10
- Measured revision: `889c64e6e` (development) with the ECS-S2-01 re-pin; this package changes no classifier or product
  source.
- Record: `COMPAT_EXACT_DELTA.json` (this directory).
- Operator decision 2026-12-11: a separate re-pin is approved, and the recorded delta may depart from "exactly
  three added and one removed" by the attributed later changes. The specification wording is amended in a
  separate Operator-tier pull request.

## Membership delta

The live `compat.shim` delta against the accepted basis is **twelve added and two removed**. Every member is listed
in the record with its origin commit:

| Origin | Added | Removed | Record section |
|---|---|---|---|
| R10 membership (accepted by `179e25822`) | 3 | 1 | `r10_membership` |
| T-IGX-236-A (`2d599ce3f`) | 2 | 1 | `later_membership` |
| AFS-W3-22 KR-15 (`2b94ab4a2`) | 5 | 0 | `later_membership` |
| AFS-W3G-09 (`b7b6dce70`) | 2 | 0 | `later_membership` |

The AFS-W3G-09 membership list moved from an inline constant of the negative-control file into the record, so the
record is the single source the test compares with the accepted fixture.

## Re-pin

The shim membership did not change since the previous re-pin (AFS-W3G-09, measured at `06db0425a`). The remaining
drift was in the closed-world candidate inventory and is listed id by id in `inventory_repin`:

- one added candidate and surface, `_ListIndexUpdatePlan.record_version` (`aaf3bdb0c`);
- 5 wire exclusion ids that moved by line number only (5 removed, 5 added), per module with origin commits;
- counters: raw 7582 to 7583, remainder 7581 to 7582, surfaces 2083 to 2084, legacy-projected 1986 to 1987,
  exclusions 5499 unchanged; remainder fingerprint re-pinned.

Changed pins: `_compat_x_semantic_identity_reconciliation.py`, `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`,
and the attribution group set of `test_compat_x_pdc_x_p7_repin_delta.py`. No gate, assertion or negative control
is removed or relaxed.

## COMPAT-X gates

COMPAT_GATE_RESULT

## Classifier

Four of the five classifier sources listed in the record have the same git blob identity at the specification
baseline `c44eadcab` and at the measured revision. `_compat_x_closed_world.py` differs: AFS-W3G-09 (`b7b6dce70`,
merged on `development` before this re-pin) added the relocated application modules to the discovery roots, switched
the file walk to `python_files`, removed one unused local and reformatted three expressions. This package does not
change the file. The acceptance clause "classifier source is byte-identical to the baseline" is therefore **not met**
on the measured revision.

## Negative controls

`tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py` seeds an extra path, a hidden
removal and a balanced substitution into the live candidate set; the gate reports violations for each and none on
the unseeded tree.

## Acceptance

| Criterion | State |
|---|---|
| Recorded delta equals the reviewed member list | Met (+12/-2, wording amendment pending) |
| Classifier source byte-identical to the baseline | Not met (`_compat_x_closed_world.py`, `b7b6dce70`) |
| Each negative control fails the gate | ACCEPT_NEG |
| COMPAT-X gates exit 0 | ACCEPT_GATES |
