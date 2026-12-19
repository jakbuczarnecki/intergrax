# ARCH-FREEZE standing signing delegation record (`development`, 2026-12-04)

> **SUPERSEDED by mandate M-002 / OD-AF-M002 (2026-12-06).** Historical record; it grants nothing and is not an instruction. The current authorization is governance/mandates/M-002.yaml.

**Status:** record of a standing Operator decision given in chat on 2026-12-04 to the ARCH-FREEZE orchestrator, published by a fresh operator-delegate session that did not see that chat. The source is the orchestrator's session record `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04_SIGNING_ROUND.md` (a session artefact, not tracked). The record takes effect only when a human merges the pull request that publishes it into `development`. It carries no signature line, grants nothing beyond the rules below, is not an audit verdict, and claims no PASS, closure or certification. The session that publishes it signs no plan digest in the same session. Assurance: `process_enforced`.

## Operator decision (verbatim)

Quoted from the session record named above. The words in quotation marks are the Operator's choices and words in Polish, as recorded; the surrounding lines are the session record's own.

> ## Decisions (Operator, in chat, verbatim choices)
> 1. Five digests: "Review, potem podpis (Recommended)" - independent review bound to the current digest; on PASS/DELTA_OK a fresh delegate session signs without asking again.
> 2. B3: "Poprawki, delta-review, podpis (Recommended)".
> 3. Standing permissions: "Stała delegacja podpisów", "Stałe „tak” na push i PR", "Start audytu PT-Q02".
> 4. Operator words: "W przypadku jakichkolwiek wątpliwości zawsze wybieraj najlepszą dostępną, rekomendowaną opcję, nawet jeżeli nie jest idealna, ale rób to autonomicznie, bez mojego udziału."
>
> Excluded from standing delegation: always-Operator items (G2, FCS, M3, ENTRY, FRZ-FRZ). Merge stays human.

English rendering of the choices that concern signing: "Review, then signature (Recommended)"; "Fixes, delta review, signature (Recommended)"; "Standing signing delegation"; and, in item 4: "In case of any doubt always choose the best available recommended option, even if it is not ideal, but do it autonomously, without my involvement."

This record encodes only the standing signing delegation. The other standing permissions quoted above are not restated here and are not granted by this record.

## Series named by this record

`T-IGX-043-*`, `T-IGX-046-*`, `T-IGX-051-*`, `T-IGX-052-*`, `T-IGX-053-*`, `T-IGX-065-*`, `T-IGX-078-*` and `T-IGX-115-*`.

The wildcards let the strict approval grammar accept this record for any ticket of these series. They do **not** authorize signing by themselves. The record applies to approvals for work on `development` only.

## When the delegate may sign

A fresh operator-delegate session may sign any plan digest (a new ticket, an amendment or a fix) of a ticket of a named series only when all of the following hold:

1. **Independent review bound to the digest.** An independent verdict REVIEW_PASS, or DELTA_OK for an amendment, exists for the same plan digest. The reviewing session neither authored the plan nor signs it. A verdict for another digest does not count.
2. **Digest recomputed.** The delegate recomputes the plan digest from the plan file with `scripts/governance/plan_digest.py` and refuses on any mismatch.
3. **Session independence.** The delegate is a fresh session, is not the implementer session of the ticket, and wrote no part of its plan or implementation. If independence is broken or cannot be shown, the delegate does not sign.
4. **Strict grammar.** The approval block uses the delegate form: the `Approved: operator-delegate @ <ISO 8601 time with offset>` line, directly followed by `Delegation: <path of this record>@<40-hex sha>` and `Delegate session: <session id>`; the ticket carries an `Implementer session:` value that differs from the delegate session. The approval commit message names this record, the review verdict and the signed digest.
5. **No excluded item** is reached.

Decision item 4 (choose the recommended option when in doubt) never replaces a condition above and never opens an excluded item.

## Excluded: always the Operator

The delegate never signs under this record for:

- G2, FCS, M3, ENTRY and FRZ-FRZ (listed in the quoted decision);
- DS-ADM and ROADMAP (excluded by the commission for publishing this record, which narrows the delegation);
- any merge: merges stay human.

## Limits

This record changes no gate, role, hook, script, enrollment, SDD mechanism or IIAC rule. It gives no certification or audit authority. Earlier delegation records and the signatures made under them stay unchanged.

## Ancestry and merge rule

The approval commit of each ticket signed under this record must come after the commit that adds this record. The `Delegation:` reference is the merge commit of the pull request that publishes this record into `development`, or a later `development` commit that contains the file unchanged; it is never an intermediate commit of the pull request branch. That pull request merges with a merge commit, not a squash.
