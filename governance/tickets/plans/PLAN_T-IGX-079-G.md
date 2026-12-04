# PLAN T-IGX-079-G — INTELLIGENCE-X W0 gate-authority and ratification decisions

## Header and digest

- Ticket: [T-IGX-079-G](../T-IGX-079-G.md). Lifecycle: `plan_pending`.
- Target: one documentary amendment of `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (MP) implementing Operator decisions DEC-01, 02, 03, 07, 12, 21 (checkpoint II-W0-G-OPERATOR-DECISIONS-01, 2026-12-04).
- Plan digest: recorded in the ticket line `Plan digest:` (a plan cannot embed its own digest; same convention as `T-IGX-079-F`). Algorithm: `scripts/governance/plan_digest.py`.
- Status: NOT EXECUTABLE until the Operator `Approved:` line bound to the digest.

## Base SHA

Planning base: `91a2cf2e972f6d3302e3717ec9b87f6f889d8b76` (`development`). MP anchors below were re-verified at this SHA. Before execution, re-verify every anchor at the then-current `development` tip.

## Decisions-to-edit map

| Decision | MP anchor | Edit (wording only) |
| --- | --- | --- |
| DEC-02 A | Header rows MP:15 (Corrective candidate), MP:16 (Status), MP:20 (Authority of this file) | Replace pending wording with: ratified by OD-INTELLIGENCE-01 (REG:41; REG:37 evidence, R3.1 G6 in `T-IGX-079-C`), referencing `T-IGX-079-G`. Keep revision label and the statement that MP owns no mutable execution status. |
| DEC-01 A | §5.2 near MP:156; §8 gate rows MP:3232-3237 | ONE sentence in §5.2: the Operator is the sole opening authority for every `GATE-II-*` gate; the §8 owner is the gate evidence owner who assembles and attests the package; `GATE-INTELLIGENCE-CONSUME` unchanged. A short pointer note below the §8 gate table to that sentence. No table cell is rewritten. |
| DEC-12 A | §4.1 MP:109-121 (binding approval, ENTRY evidence) | No change to normative §4.1 text unless an anchor needs a pointer. Decision is recorded in the ticket and in the DEC-01 sentence's evidence clause: Operator records FOUNDATION-ACCEPTED in one record after formal ARCH-FREEZE closure, with independent evidence verification, dated at write time. Binding approval stays in `T-IGX-079-F`. |
| DEC-21 A | §8 `GATE-II-ENTRY` row MP:3232 (pointer note); MP:38, MP:121 | In the §8 pointer note: II-W1-01 contributes to ENTRY only its read-only / proposal-only baseline candidate (MP:38; "compatible baseline" MP:121); executable W1-01 starts after `GATE-II-ENTRY`. Explicitly no graph edge change; §12 rule MP:3463 unaffected. |
| DEC-03 A | §10 MP:3396-3410; MP:3414 | One sentence at the end of §10 (or in §11): execution-environment qualification is owned by the unnumbered ticket "II-ENV-QUALIFICATION" after EXIT-W1 (implementer in disposable worktree at pinned SHA; independent auditor, fresh session; Operator records ENV-QUALIFIED); not a 70th package. The ticket itself is not created here. |
| DEC-07 A | §10 / W8-01 MP:2468-2474 / AC-10 MP:3247 | Choice: the non-normative note goes into the existing §11 "Non-normative note" section (MP:3412), the only section already labelled non-normative; W8-01 and AC-10 text is not touched. Note content: the freeze conflict is an inference; W1-07 defines "required infrastructure" within the freeze and marks whether it satisfies MP:2470-2474; the Operator decides on any freeze change before `GATE-II-ADAPTIVE`. If review finds §11 unfitting, fallback is ticket-only (already recorded in the ticket). |

## Write-set table

| Path | Action |
| --- | --- |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | Wording amendments per the map above, nothing else |
| `governance/tickets/T-IGX-079-G.md` | Lifecycle, `Approved:` (Operator only), execution checkpoints |
| `governance/tickets/plans/PLAN_T-IGX-079-G.md` | This plan (changes after approval invalidate the digest) |

## Out of scope

- `docs/project/capabilities/**`; the register follow-up, including stale REG:52, is deferred to the next II acceptance-record update.
- Any gate opening; any product path; `T-IGX-079-E` and `T-IGX-079-F`.
- Creating the "II-ENV-QUALIFICATION" ticket; any change to package count, IDs, dependencies or graph.

## Digest procedure

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-G.md`
2. Record the value as `Plan digest:` in the ticket.
3. Re-run after any plan edit; a changed value invalidates a prior approval.
4. The Operator adds `Approved: <name> @ <ISO8601>` to the ticket. Agents never add it.

## Validation commands

```text
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-G.md
uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-079-G.md --plan governance/tickets/plans/PLAN_T-IGX-079-G.md
uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-G.md
git diff --check
```

While `plan_pending`, `verify_plan_approval` is expected to report NOT approved (no `Approved:` line), and `verify_ticket_lifecycle` runs without `--plan` (as for `T-IGX-079-F`). After approval, add `--plan governance/tickets/plans/PLAN_T-IGX-079-G.md` to the lifecycle check. `check_docs_domain_pairs` does not apply (no `docs/project` domain change).

After the MP edit, additionally verify by diff that only the mapped anchors changed and that the package count (69), package IDs and the §7/§12 tables are byte-identical.

## Rollback

Documentary only: revert the execution commit(s) that touch the MP; the scaffold commit is reverted separately. No state outside git changes.

## Risks

- The MP is normative: wording must not change the package count (69), IDs, dependencies or graph. Any edit that does requires impact review (MP:3463) and is out of this plan.
- Line anchors may drift as other tickets amend the MP; re-verify by heading and quoted text before editing, and re-digest if the plan is adjusted.
- Table-cell rewrites could silently alter gate semantics; this plan forbids them (pointer note only).
- Misreading the recorded decisions as approval; mitigated by the explicit checkpoint statement.

## Independent review step

After the MP edit, an independent reviewer (not the implementer) checks: diff limited to mapped anchors; no graph or count change; wording equals the Operator decisions; DEC-07 stated as inference. Findings are closed before `quality_gate`.

## Approval gate

The Operator's `Approved:` line in the ticket, bound to the current plan digest, is required before any MP edit. Without it the ticket stays `plan_pending`.
