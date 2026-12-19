# PLAN T-IGX-079-G — INTELLIGENCE-X W0 gate-authority and ratification decisions

## Header and digest

- Ticket: [T-IGX-079-G](../T-IGX-079-G.md). Lifecycle: `plan_pending`.
- Target: one documentary amendment of `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (MP) implementing Operator decisions DEC-01, 02, 12, 21 (checkpoint II-W0-G-OPERATOR-DECISIONS-01, 2026-12-04). DEC-03 and DEC-07 are recorded in the ticket only.
- Plan digest: recorded in the ticket line `Plan digest:` (a plan cannot embed its own digest; same convention as `T-IGX-079-F`). Algorithm: `scripts/governance/plan_digest.py`.
- Status: NOT EXECUTABLE until the Operator `Approved:` line bound to the digest.

## Base SHA

Planning base: `91a2cf2e972f6d3302e3717ec9b87f6f889d8b76` (`development`). MP anchors below were re-verified at this SHA. Before execution, re-verify every anchor at the then-current `development` tip.

## Decisions-to-edit map

| Decision | MP anchor | Edit (wording only) |
| --- | --- | --- |
| DEC-02 A | Header rows MP:15 (Corrective candidate), MP:16 (Status), MP:20 (Authority of this file) | Replace pending wording with: "Master Roadmap v1.0 R3 ratified by OD-INTELLIGENCE-01 (T-IGX-079-C; formal G6 II-W0-R31-FORMAL-G6-01)". Do not rename the revision. Keep the intent of MP:20 ("II-W0-RATIFICATION-01 is not authority") and the statement that MP owns no mutable execution status. Reference REG:37, REG:41. No line-initial `Approved:` is introduced. |
| DEC-01 A | §5.2 near MP:156 (sentence 1); pointer note after the §8 table | Sentence 1: the Operator is the sole opening authority for every `GATE-II-*` gate; the §8 owner is the gate evidence owner who assembles and attests the package; `GATE-INTELLIGENCE-CONSUME` unchanged. The pointer note refers to this sentence. No table cell is rewritten. |
| DEC-12 A | §5.2 near MP:156 (sentence 2); §4.1 MP:109-121 unchanged | Sentence 2: the FOUNDATION-ACCEPTED record is written by the Operator after formal ARCH-FREEZE closure, with independent verification of the evidence; its date is the record date. Binding approval (Operator plus affected AF/EC owners) stays in `T-IGX-079-F`. Record location is fixed before ARCH-FREEZE closure (ticket). §5.2 gets exactly two sentences in total (DEC-01, DEC-12). |
| DEC-21 A | Pointer note immediately after the whole §8 traceability table, before `### 8.1` (~MP:3261); MP:38, MP:121 | Note: II-W1-01 contributes to `GATE-II-ENTRY` only its read-only / proposal-only baseline candidate (MP:38; "compatible baseline" MP:121); executable W1-01 starts after `GATE-II-ENTRY`. State explicitly that no table row is split or rewritten, no graph edge changes and the §12 rule MP:3463 is unaffected. |
| DEC-03 A | None (ticket-only) | Reservation of the unnumbered ticket "II-ENV-QUALIFICATION" is recorded in the ticket only. No MP edit in §10 or §11. §12 ENV-QUALIFIED prerequisites (~MP:3447) unchanged. The ticket itself is not created here. |
| DEC-07 A | None (ticket-only) | Recorded in the ticket only as a note for the future II-W1-07 ticket; final Operator decision before `GATE-II-ADAPTIVE` / W8. W8-01, AC-10, §10 and §11 are not touched. |

## Write-set table

| Path | Action |
| --- | --- |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | (a) header MP:15, 16, 20; (b) §5.2 near MP:156, exactly two sentences; (c) pointer note immediately after the §8 traceability table, before `### 8.1` (~MP:3261). Nothing else |
| `governance/tickets/T-IGX-079-G.md` | Lifecycle, `Approved:` (Operator only), execution checkpoints |
| `governance/tickets/plans/PLAN_T-IGX-079-G.md` | Pre-approval only (changes after approval invalidate the digest) |

## Out of scope

- `docs/project/capabilities/**`; the register follow-up, including stale REG:52, is deferred to the next II acceptance-record update.
- Any gate opening; any product path; `T-IGX-079-E` and `T-IGX-079-F`.
- Creating the "II-ENV-QUALIFICATION" ticket; any MP edit for DEC-03 or DEC-07; any change to package count, IDs, dependencies or graph.

## Digest procedure

1. `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-G.md`
2. Record the value as `Plan digest:` in the ticket.
3. Re-run after any plan edit; a changed value invalidates a prior approval.
4. The Operator adds the `Approved:` line (name and ISO8601 timestamp) to the ticket. Agents never add it.

## Validation commands

```text
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-G.md
uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-079-G.md --plan governance/tickets/plans/PLAN_T-IGX-079-G.md
uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-G.md
git diff --check
```

While `plan_pending`, `verify_plan_approval` is expected to report NOT approved (no `Approved:` line), and `verify_ticket_lifecycle` runs without `--plan` (as for `T-IGX-079-F`). After approval, add `--plan governance/tickets/plans/PLAN_T-IGX-079-G.md` to the lifecycle check. `check_docs_domain_pairs` does not apply (no `docs/project` domain change).

After the MP edit, additionally verify by diff that only the three mapped locations changed, that no line-initial `Approved:` was introduced, and that the package count (69), package IDs and the §7/§12 tables are byte-identical.

## Rollback

Documentary only: revert the execution commit(s) that touch the MP; the scaffold commits are reverted separately. No state outside git changes.

## Risks

- The MP is normative: wording must not change the package count (69), IDs, dependencies or graph. Any edit that does requires impact review (MP:3463) and is out of this plan.
- Line anchors may drift as other tickets amend the MP; re-verify by heading and quoted text before editing, and re-digest if the plan is adjusted.
- Table-cell rewrites could silently alter gate semantics; this plan forbids them (pointer note after the table only).
- Misreading the recorded decisions as approval; mitigated by the explicit checkpoint statement.

## Independent review step

After the MP edit, an independent reviewer (not the implementer) checks: diff limited to the three mapped locations; no graph or count change; wording equals the Operator decisions; no `Approved:` line introduced into the MP. Findings are closed before `quality_gate`.

## Approval gate

The Operator's `Approved:` line in the ticket, bound to the current plan digest, is required before any MP edit. Without it the ticket stays `plan_pending`.
