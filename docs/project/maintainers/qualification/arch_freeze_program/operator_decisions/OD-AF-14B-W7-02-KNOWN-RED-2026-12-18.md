# DECISION - OD-AF-14B W7-02 known-red classification (npsc5f final-head check)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-14B-W7-02-KNOWN-RED-2026-12-18 |
| **Stage** | ARCH-FREEZE AFS-W7-02 |
| **Basis** | Operator chat reply "Zatwierdzam A" on 2026-12-18 in Claude Code orchestrator session 2507f248-c217-445f-bb9b-cff9fc52ab09 (W7-02 option A(b)). Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-18 |
| **Transcribed by** | AFS-W7-02 decision-publication delegate |

## Status

DECIDED (Operator approved option A(b), 2026-12-18)

## Decision

1. The known-red classification of `test_npsc5f_final_head_matches_origin_development` (`tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py:283`) is ENV (PROVEN-ENV).
2. Reason: the test asserts `git rev-parse HEAD == git rev-parse origin/development`. On a FULL run at a pinned SHA that is not the current development tip it fails by construction (FULL at M3 `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0`, branch qual/w7-02-m3). It passes when HEAD equals the development tip.
3. Scope: this applies to FREEZE-certifying and FULL runs at a pinned SHA that is not the development tip. The W7-02 run record cites this record as the classification.
4. Placement: the classification is recorded here and not in `KNOWN_RED_REGISTER.md`, because extending the register needs a post-M3 test change (I-2). The register stays at 46 rows (see DF-054).

## Evidence

- Companion FULL run 50320177227 at c0d10e7f: success (HEAD equals the development tip).
- FULL run 50333804756 at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412`: success (HEAD equals the development tip).
- FULL at M3 `26e8fa20c6d642f32b18fc2ea45d9a4691e6abf0` (branch qual/w7-02-m3): this test red by construction.

## Not decided here

No change of the known-red register, of any test, or of any qualification status; no FRZ row promotion, no ENTRY, no CLOSED.
