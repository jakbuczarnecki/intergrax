# Later-gate decision packet

**DRAFT — no outcome claimed.** SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, sections 1.8a, 1.8b, stages W4, W7, W8. Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

An overview of the decisions still ahead and what each needs. No recommendation is a decision. Older decisions stay in the register and are not re-requested for an unchanged fact (section 1.8a rule 3). A negative result leads to a scoped repair and re-check of the affected items, never to a return to an earlier stage.

## Ahead

| # | Decision or act | Who | When | Inputs | State |
| --- | --- | --- | --- | --- | --- |
| D1 | final G2 pin | delegate under OD-AF-51 (independent of producers) | phase C | qualified candidate; held-path and manifest validators | open (current ladder G2 `1ff543331f` is provisional) |
| D2 | OD-AF-12 RB-2 activation at the final G2 | reserved | after PT-Q02 and RB-2 evidence | [`OD_AF_12_RB2_ACTIVATION_DRAFT.md`](OD_AF_12_RB2_ACTIVATION_DRAFT.md) | open (the OD-AF-67 decision is bound to `4b391807e5`) |
| D3 | FCS pin | delegate under OD-AF-51 | after R | [`FCS_RECORD_DRAFT.md`](FCS_RECORD_DRAFT.md) | open |
| D4 | M3 pin | delegate under OD-AF-51 | after independent B6 | AFS-W6-11 records | open (ladder M3 `026479a835` belongs to an earlier G2) |
| D5 | ENTRY | deciding authority (reserved) | after AFS-W7-21 | [`W7_COORD_ENTRY_LADDER_DRAFT.md`](W7_COORD_ENTRY_LADDER_DRAFT.md) | open |
| D6 | FRZ-FRZ admission rows | independent auditor (W8-03) | after W8-02 | W8 notes | open |
| D7 | OD-AF-16b | reserved | W8-02 or W8-05 | FREEZE bundle | open |
| D8 | OD-AF-15 | reserved | W8-05 | closure text draft | open |
| D9 | OD-ARCH-FREEZE-01 | reserved | W8-05 | admission dossier | open |
| D10 | EDER-D-0170, D-0172, D-0173 | reserved | W8-05 | residual packet | open |
| D11 | CLOSED | publication after D7-D10 | W8-06, then N13 | N1-N13 | open |

## Earlier items of this packet

The packet prepared on 2026-12-14 (base `1725ee5aa`, G2 not set) is superseded and remains in git history. Its items on the ruleset required check (id 20844442), the Path B flags and the post-freeze policy text are not re-assessed here: their current state is not determined; OD-AF-25 records the post-freeze policy activation.

## Not determined

Which of the reserved items are covered by the delegation record OD-AF-61; the named deciding authority for ENTRY.
