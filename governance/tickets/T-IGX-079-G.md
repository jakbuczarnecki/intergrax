# T-IGX-079-G — INTELLIGENCE-X W0 gate-authority and ratification decisions (documentary amendment)

## Purpose

Record the Operator decisions of 2026-12-04 on DEC-01, DEC-02, DEC-03, DEC-07, DEC-12 and DEC-21 (INTELLIGENCE-X execution plan §8) and plan one documentary amendment of [`INTELLIGENCE-X-MASTER-PLAN.md`](plans/INTELLIGENCE-X-MASTER-PLAN.md) (MP) that implements the MP-relevant ones. This ticket is separate from `T-IGX-079-F` by Operator choice, so the `T-IGX-079-F` plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0` stays untouched.

Plan: [PLAN_T-IGX-079-G.md](plans/PLAN_T-IGX-079-G.md).

**Status:** Closed on 2026-12-04 (see checkpoint II-W0-G-CLOSURE-01). Plan digest was approved by the Operator on 2026-12-04 (see `Approved:` below). MP edits were permitted only within the write-set.

## Plan digest

Plan digest: 7e82b7003b75f2b1da99f2d2c5a981801cddcc302add99ba49b6fcefc18236f6

Approved: operator @ 2026-12-04T08:13:50+01:00
(digest 7e82b7003b75f2b1da99f2d2c5a981801cddcc302add99ba49b6fcefc18236f6; chat answer "Tak, zatwierdzam")

## Authority and scope

- MP is normative. The later amendment is documentary and wording-only: it must not change the package count (69), package IDs, dependencies or the procedural graph (MP §12 integrity rule, MP:3463, applies unchanged).
- REG = `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` is read-only here.
- Recording the decisions below is not a plan approval, not a gate opening and not a ratification act by an agent.
- MP edits are limited to three: (a) DEC-02 header correction; (b) §5.2 near MP:156, exactly two sentences (DEC-01, DEC-12); (c) one pointer note immediately after the whole §8 traceability table (DEC-01, DEC-21). DEC-03 and DEC-07 are recorded in this ticket only.

## Operator decisions

Source of the recommendations: orchestrator decision briefs of 2026-12-04 (session artifact, not a tracked record). Each decision is option A of its brief.

| ID | Decision (A) |
| --- | --- |
| DEC-02 | The ratification by OD-INTELLIGENCE-01 is authoritative (REG:41; REG:37 evidence OD-INTELLIGENCE-01, R3.1 G6 in `T-IGX-079-C`). The MP header rows (MP:15, MP:16, MP:20) are to be corrected to reflect the ratification, using the wording "Master Roadmap v1.0 R3 ratified by OD-INTELLIGENCE-01 (T-IGX-079-C; formal G6 II-W0-R31-FORMAL-G6-01)". The revision is not renamed; the intent of MP:20 ("II-W0-RATIFICATION-01 is not authority") is kept. |
| DEC-01 | The Operator is the sole opening authority for every `GATE-II-*` gate. The §8 owner (MP:3232-3236) is the gate evidence owner, who assembles and attests the evidence package. `GATE-INTELLIGENCE-CONSUME` is unchanged ("Operator / authorized certifier"). Wording: one of the two §5.2 sentences near MP:156, plus a short pointer note after the §8 table; table cells are not rewritten. |
| DEC-12 | The Operator plus the affected AF/EC owners approve the Foundation binding (MP:109, in `T-IGX-079-F`). The Operator records fulfilment of the FOUNDATION-ACCEPTED criteria in one record after formal ARCH-FREEZE closure, with independent verification of the evidence. The record's date is the date it is written. The record location (new GATE-II-ENTRY decision ticket or a `T-IGX-079-F` checkpoint) is to be fixed before ARCH-FREEZE closure. The second §5.2 sentence carries this decision. |
| DEC-21 | The contribution of II-W1-01 to `GATE-II-ENTRY` (MP:3232) is limited to the read-only / proposal-only baseline candidate permitted before ENTRY (MP:38; the "compatible baseline" of MP:121). Executable W1-01 starts after `GATE-II-ENTRY`. No graph edge changes, so the §12 integrity rule (MP:3463) is unaffected. |
| DEC-03 | Execution-environment qualification (§10 five trials, MP:3396-3410) is owned by a separate, unnumbered ticket "II-ENV-QUALIFICATION", run after EXIT-W1. The implementer runs it in a disposable worktree at a pinned SHA; an independent auditor assesses it in a fresh session; the Operator records ENV-QUALIFIED. It is not a 70th package (MP:3410, MP:3414). Ticket-only reservation: no MP edit (neither §10 nor §11); the §12 ENV-QUALIFIED prerequisites (MP:3447) are unchanged. This ticket records the decision and the reservation only and does not create that ticket. |
| DEC-07 | The conflict between distributed infrastructure (W8-01 MP:2468-2474, AC-10 MP:3247, W9-04) and the operator environment freeze (`agent-env/rules/intergrax-core.md` C10/C15) is an inference of the orchestrator, not a statement of MP. Ticket-only: no MP edit. Note for the future II-W1-07 ticket: define "required infrastructure" within the freeze and mark whether it satisfies MP:2470-2474. The final Operator decision on any freeze change is taken before `GATE-II-ADAPTIVE` / W8. |

## Write-set for the later execution phase

Applies only after the Operator `Approved:` line. Exact set, no alternatives:

| Path | Action |
| --- | --- |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | (a) header MP:15, 16, 20; (b) §5.2 near MP:156, exactly two sentences; (c) pointer note immediately after the §8 traceability table, before `### 8.1` (~MP:3261). Nothing else |
| `governance/tickets/T-IGX-079-G.md` | Lifecycle, `Approved:` (Operator only), execution checkpoints |
| `governance/tickets/plans/PLAN_T-IGX-079-G.md` | Pre-approval only (changes after approval invalidate the digest) |

## Out of scope

- `docs/project/capabilities/**`. The register follow-up, including stale REG:52, is deferred to the next II acceptance-record update.
- Any gate opening.
- Any product path (`intergrax/`, `agents/`, `applications/`, `scripts/`).
- `T-IGX-079-E` and `T-IGX-079-F` (files, lifecycle and digest).
- Creating the "II-ENV-QUALIFICATION" ticket.
- Any MP edit for DEC-03 or DEC-07.

## Lifecycle

plan_pending -> (Operator `Approved:` bound to digest) plan_approved -> in_progress (MP amendment) -> independent review -> quality_gate -> ready_for_audit -> closed.

## Lifecycle state

closed

## Checkpoints

**II-W0-G-OPERATOR-DECISIONS-01 (2026-12-04):** The Operator answered two questions. Answers are quoted verbatim in the original language; the first question is a paraphrase because its exact wording is not verifiable.

1. **Question (paraphrase):** "Przygotować briefy decyzyjne dla DEC-01, 02, 03, 07, 12 i 21?" **Answer:** „Tak, przygotuj”
2. **Question:** "Przyjmujesz cały pakiet rekomendacji, a poprawkę osobnym ticketem W0?" **Answer:** „Tak, osobny ticket”

These recorded decisions are NOT a plan approval. The `Approved:` line stays absent until the Operator adds it. No gate is opened and no MP edit is authorized by this checkpoint.

**II-W0-G-OPERATOR-PLAN-APPROVAL-01 (2026-12-04):** The Operator approved plan digest `7e82b7003b75f2b1da99f2d2c5a981801cddcc302add99ba49b6fcefc18236f6`. **Question:** "Zatwierdzasz digest `7e82b700…236f6` linią `Approved:` w `T-IGX-079-G.md`?" **Answer:** „Tak, zatwierdzam”. Lifecycle moves `plan_pending` -> `plan_approved`. The plan file is unchanged. No gate is opened by this approval.

**II-W0-G-MP-AMENDMENT-EXECUTED-01 (2026-12-04):** The three approved MP edits were executed in the commit that carries this checkpoint (base: approval commit `defa6c70680035fffb6dca7c4feed98ba7f6ea51`; this commit's own SHA is its git identity): (a) DEC-02 header rows (MP:15, 16, 20); (b) two sentences in §5.2 near MP:156 (DEC-01, DEC-12); (c) one pointer note after the §8 traceability table, before `### 8.1` (DEC-21, DEC-01). No package, ID, graph, table row or line-initial `Approved:` changed in the MP. Validators at execution: `plan_digest` = `7e82b7003b75f2b1da99f2d2c5a981801cddcc302add99ba49b6fcefc18236f6` (unchanged); `verify_plan_approval` exit 0; `verify_ticket_lifecycle --plan` exit 0; `git diff --check` exit 0. Lifecycle stays `in_progress`: independent review is pending before `quality_gate`. The ticket is not closed.

Review fixes applied (3 LOW wording fixes); independent review PASS_WITH_FIXES.

**II-W0-G-QUALITY-GATE-01 (2026-12-04):** Base `1da6d05da26dc6b2c5a1ef63e6913f36d1b534fb` (`origin/development`, contains merge of PR #824). `uv run python -m scripts.governance.igx_gov ticket` exit 0 (`PASS push-fast`, `[INFO] igx_gov ticket: OK`). Lifecycle `in_progress` -> `quality_gate` -> `ready_for_audit`. Documentation-only ticket; no product path touched.

**II-W0-G-CLOSURE-01 (2026-12-04):** Operator explicitly requested closure (chat 2026-12-04, verbatim: „Tak, domknij”). Work merged to `development` via PR #824, merge commit `1da6d05da26dc6b2c5a1ef63e6913f36d1b534fb`. Independent reviews: ticket and plan PASS_WITH_FIXES; executed MP amendment PASS_WITH_FIXES; all fixes applied in commits `a1430c7b4` and `703086431`. Plan digest unchanged: `7e82b7003b75f2b1da99f2d2c5a981801cddcc302add99ba49b6fcefc18236f6`. Lifecycle `ready_for_audit` -> `closed`. This closure opens no gate and does not authorize W1. The register refresh (REG:37 blob, REG:52) stays out of scope and is deferred to the next II acceptance-record update. Approval line normalised to ISO 8601 with offset per verify_ticket_approvals (CI ticket-governance failure on PR #824); timestamp = recording commit defa6c706 author time, exact chat time not available; Operator instruction 'Tak, popraw'.
