# RB-2 / R / FCS preparation note

**DRAFT — no outcome claimed.** Prep note only: no approval, activation, pin, merge or status. No line in this file is a guard approval line.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W4-02..04, sections 1.8, 1.8a, 1.8b phase C.

## State read at `0acf45a0dd`

| Item | Value |
| --- | --- |
| G2 in the ladder | `1ff543331f34402cf596a6374491bc7dd8adb8fc`, provisional pin (OD-AF-71), not the final G2 |
| final G2 | open |
| RB-2 activation decision on record | OD-AF-12 for G2 `4b391807e5` only (OD-AF-67) |
| R in the ladder | `f91e0e77f1`, bound to G2 `ac333eac8` |
| FCS in the ladder | `913a48767b` (g6 round, G2 `ac333eac8`) |

## Order and drafts

| Step | Draft | Needs first |
| --- | --- | --- |
| PT-Q02 audit of the final G2 (AFS-W4-01) | [`PT_Q02_W4_01_AUDITOR_INPUT_DRAFT.md`](PT_Q02_W4_01_AUDITOR_INPUT_DRAFT.md) | final G2 pin |
| RB-2 round and activation (AFS-W4-02) | [`OD_AF_12_RB2_ACTIVATION_DRAFT.md`](OD_AF_12_RB2_ACTIVATION_DRAFT.md) | PT-Q02 verdict PASS; RB-2 evidence; reserved decision |
| R (AFS-W4-03) | [`R_DIFF_RECORD_DRAFT.md`](R_DIFF_RECORD_DRAFT.md) | activation record |
| FCS (AFS-W4-04) | [`FCS_RECORD_DRAFT.md`](FCS_RECORD_DRAFT.md) | R; checkpoint evidence |

The earlier text of this note (train branch `arch-freeze/fc-train`, candidate `ea923cf03d`, OD-AF-12 shown as OPEN for all SHAs) is superseded and remains in git history.

## Not determined

The final G2, the RB-2 round number, the IIAC policy version of the next activation, the delegate and auditor identities.
