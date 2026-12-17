# AFS-W5-07 post-freeze policy activation record (PFP-ACTIVATE)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-07; FRZ-FRZ-10, policy part; contracts C-DOC, C-DEC).

**Status: DECIDED (OD-AF-25, D-W5-07).** The Operator chose option (a) of D-W5-07 (chat "tak", 2026-12-16): the policy text and the guard matrix rows HP-1, HP-2 are activated as they stand. Record: [`arch_freeze_program/operator_decisions/OD-AF-25-PFP-ACTIVATION-2026-12-16.md`](arch_freeze_program/operator_decisions/OD-AF-25-PFP-ACTIVATION-2026-12-16.md). This record sets no ladder rung, changes no FRZ or qualification status and does not claim N11 (AFS-W8-01 verifies at M3). FRZ-FRZ-10 stays OPEN.

## Pins

| Name | SHA | State |
|---|---|---|
| G2 | `bcb445293091656b47c22d6589b23398c0c23666` | LOCKED (ladder); `held_path_freeze.v1.json` ACTIVE, phase `FREEZE_HOLD` |
| FCS | `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` | LOCKED by OD-AF-13 (2026-12-16); merge commit of the AFS-W4-04 PR, published in #2129 |
| M3 | NOT SET | the policy is verified at M3 by AFS-W8-01 |

Policy text prepared in this change: section "ARCH-FREEZE post-freeze policy (PFP-ACTIVATE, AFS-W5-07)" of [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md): contract versioning, deprecation, migration, requalification triggers, escalation. Guard matrix: rows HP-1 (AFS-W3G-01) and HP-2 (AFS-W3G-02) in [`INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md`](INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md).

## N11 inputs

N11 = "Post-freeze policy active and verified" (AFS-W5-07, AFS-W8-01). Inputs and their state in this change:

| # | Input | Location | State |
|---|---|---|---|
| 1 | Policy text: versioning, deprecation, migration, requalification triggers, escalation | governance document, section named above | present; activated by OD-AF-25 |
| 2 | Guard matrix references AFS-W3G-01 and AFS-W3G-02 | guard matrix, rows HP-1, HP-2 | present |
| 3 | Held-path guard (AFS-W3G-01) | `scripts/governance/verify_held_path_freeze.py`; `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | in git; test run recorded below |
| 4 | CI enforcement (AFS-W3G-02) | `.github/workflows/held-path-freeze.yml` | in git ([`AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md`](AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md), W3G-02 MET) |
| 5 | Held-path record at G2 | `arch_freeze_program/held_path_freeze.v1.json` | ACTIVE at G2, phase `FREEZE_HOLD` |
| 6 | Exception record format (POST_FREEZE) | [`HELD_PATH_EXCEPTION_RECORD_FORMAT.md`](arch_freeze_program/HELD_PATH_EXCEPTION_RECORD_FORMAT.md) | present |
| 7 | EBH-7 allowlist for baseline JSON (after M3) | [`AFS_W3G_07_BASELINE_ALLOWLIST_RECORD.md`](AFS_W3G_07_BASELINE_ALLOWLIST_RECORD.md) | present |
| 8 | FCS product-freeze confirmation | [`AFS_W4_04_FCS_RECORD.md`](arch_freeze_program/AFS_W4_04_FCS_RECORD.md) | LOCKED (OD-AF-13; checkpoint 1.8 green) |
| 9 | Verification prep (AFS-W8-01) | [`W8_PFP_VERIFY_PREP.md`](arch_freeze_program/continuation/w8/W8_PFP_VERIFY_PREP.md), [`W8_CLOSURE_DOSSIER_SKELETON.md`](arch_freeze_program/continuation/W8_CLOSURE_DOSSIER_SKELETON.md) (N11 row) | present; its INACTIVE and "no M3" statements predate G2 and are updated by W8-01 |
| 10 | Operator activation row (register) and signature | `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` | DECIDED (OD-AF-25); register row present |
| 11 | Verification at M3 (CHANGED-SINCE) | AFS-W8-01 | not yet possible (M3 NOT SET) |

Inputs 1 to 9 are complete. Inputs 10 and 11 are the open steps and are not in the scope of this task.

## Test run

Command: `uv run pytest -q --basetemp .tmp/pt/w507 tests/unit/governance/test_pfp_post_freeze_policy_gate.py tests/unit/governance/test_held_path_exception_record_format.py` (through `igx_bounded`). Result: 71 passed, exit 0.

## Operator decision (D5, `LATER_GATE_DECISION_PACKET.md`)

- Options: (a) activate the drafted text unchanged; (b) amend first; (c) defer to AFS-W8-01 (then W8-01 cannot verify).
- Recommendation: (a). Consequence: after M3 only the EBH-7 allowlist applies; AFS-W8-01 verifies; a late change returns to W5. Must happen before AFS-W7-01.
- Draft line for the register: `Post-freeze policy docs/project/maintainers/qualification/INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md@<SHA> activated <date>; guard matrix docs/project/maintainers/qualification/INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md@<SHA>; Operator <signature>.`
