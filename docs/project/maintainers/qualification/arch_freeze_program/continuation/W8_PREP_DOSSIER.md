# W8 admission and closure preparation dossier

> **SUPERSEDED** (predates M3 `af686cd4`): use [`w8/W8_FRZ_FRZ_PREP.md`](w8/W8_FRZ_FRZ_PREP.md) (dossier) and [`w8/W8_DS_ADM_PREP.md`](w8/W8_DS_ADM_PREP.md) (Operator acts); the other `w8/` files cover their tasks. Text below is history.

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, stage W8, section 1.8b phase D, Part IV. Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

## Order

ENTRY, then W8-01, W8-02, W8-03, W8-04, W8-05, W8-06, W8-07, W8-08. Documents may be prepared early; closure publication cannot precede ENTRY and admission (Part III).

| Task | Note | State |
| --- | --- | --- |
| AFS-W8-01 PFP-VERIFY | [`w8/W8_PFP_VERIFY_PREP.md`](w8/W8_PFP_VERIFY_PREP.md) | draft |
| AFS-W8-02 FREEZE bundle, post-freeze baseline | [`w8/W8_POST_BASELINE_PREP.md`](w8/W8_POST_BASELINE_PREP.md) | draft |
| AFS-W8-03 independent confirmation, ECAP section 15 | [`w8/W8_INDEP_CONFIRM_PREP.md`](w8/W8_INDEP_CONFIRM_PREP.md) | draft |
| AFS-W8-04 admission dossier (N1-N12) | [`w8/W8_FRZ_FRZ_PREP.md`](w8/W8_FRZ_FRZ_PREP.md) | draft |
| AFS-W8-05 decisions | [`w8/W8_DS_ADM_PREP.md`](w8/W8_DS_ADM_PREP.md) | draft |
| AFS-W8-06 closure publication | [`w8/W8_ROADMAP_PREP.md`](w8/W8_ROADMAP_PREP.md) | draft |
| AFS-W8-07 ECAP section 16 handoff | [`w8/W8_ECAP16_PREP.md`](w8/W8_ECAP16_PREP.md) | draft |
| AFS-W8-08 N13 terminal check | [`w8/W8_N13_TERMINAL_PREP.md`](w8/W8_N13_TERMINAL_PREP.md) | draft; **no executable N13 validator** |

## State before the final pin

- PR 2361 is merged into `development` (merge commit `7f6de042208e7b643574bd4dbd73933fe78269f2`) and G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` is pinned ([`OD-AF-99`](../operator_decisions/OD-AF-99-G2-PIN-4d605cc0-2026-12-27.md), delegate under OD-AF-51, not ratified by the Operator). PR 2360 (pre-pin inputs) is merged (`9e3589c300510c263b2e6a5ae684e6ba97e3b2a1`). `<R>`, `<FCS>`, `<M3>` are not produced; ENTRY is open. DF-253 to DF-258 are open in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). Rows the G2 change touches: [`AFS_W7_FINAL_PIN_CARRY_FORWARD_PREP.md`](../w7_records/AFS_W7_FINAL_PIN_CARRY_FORWARD_PREP.md), [`AFS_W7_FINAL_PIN_RERULING_PREP.md`](../w7_records/AFS_W7_FINAL_PIN_RERULING_PREP.md). The ladder's R, FCS and M3 values (M3 `277d417a70050850833c078bab1818be92d36145`) belong to G2 `75879377930b61c29c420ae3ab7aad2db47abc4e` and are stale.
- OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b are OPEN in the decision register.
- 109 checklist rows read OPEN (of 225), among them the W8 set. Auditor verdicts at T4: [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](../w7_records/AFS_W7_T4_ROW_VERDICT_INDEX.md) (it changes no status).

## Operator acts still required

In order, from here to CLOSED. None of the statements below has been given for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; `<...>` is filled when the evidence exists. Reserved by spec section 1.8a rule 3 and I-9.

| # | Act | Precondition | One-line statement needed |
| --- | --- | --- | --- |
| 1 | OD-AF-12: activate the RB-2 certification policy for this G2 | PT-Q02 independent final binding for G2 | `Approved IIAC policy activation IIAC-2026-11-05.1 for G2 4d605cc0ce7ed1a469ee4b9a42441a91e411d999: operator @ <UTC>` |
| 2 | Merge R: it changes `IIAC_POLICY_ACTIVATION_RECORD.json`, which is `operator_reserved` in `governance/merge_policy/protected_paths.yaml`; no authorization signer is listed, so the Operator merges | RB-2 done; R is a docs-only delta on G2 | `I merge PR <n> (R) at head <head40> myself.` |
| 3 | Consent to the single final full CI (OD-AF-98: once, after the whole roadmap; the OD-AF-94 consent is used up or superseded) | roadmap carried out | `I consent to one full CI run for the final certification at <sha40>.` |
| 4 | AI auditor independence for B6 at the new M3 (OD-AF-82 point 14 covers `277d417a70` only) | M3 pinned; auditor session named | `I recognise AI auditor session <id> as the independent B6 auditor for M3 <M3 sha40>.` |
| 5 | ENTRY | entry counters at M3; who decides by name is not determined | `I record ENTRY for M3 <M3 sha40>.` |
| 6a | OD-ARCH-FREEZE-01, ARCH-FREEZE admission, with the FRZ-FRZ rows ratified | ENTRY; ECAP section 15 dossier | `I admit ARCH-FREEZE at <sha40> (OD-ARCH-FREEZE-01).` |
| 6b | OD-AF-15, closure text and acceptance of the FRZ promotions | row verdicts; closure text | `I accept the closure text and the FRZ promotions (OD-AF-15).` |
| 6c | OD-AF-16b, post-freeze baseline promotion and section 16 handoff | W8-02 bundle | `I approve the post-freeze baseline promotion and the section 16 handoff (OD-AF-16b).` |
| 7 | CLOSED; N13 then checks the resulting closure SHA | N1 to N12; formal publication and handoff | `I declare ARCH-FREEZE CLOSED at <sha40>.` |

Arising only if the evidence requires it: RESIDUAL acceptance, tolerance of a red result in the final certification, a held-path or publication exception, and the merge of any other `operator_reserved` path. Spec rule 3 also lists EDER-D-0170, -0172 and -0173: the register reads `EXCEPTION_ACCEPTED` for them, and [`w8/W8_DS_ADM_PREP.md`](w8/W8_DS_ADM_PREP.md) records no decision read (DF-251).

Whether the OD-AF-61 delegation reaches any of acts 1 to 7 is not determined here; OD-AF-61 by itself ratifies no SHA, pin, verdict or RESIDUAL.
