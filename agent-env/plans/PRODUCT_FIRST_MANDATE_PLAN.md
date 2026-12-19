# PRODUCT FIRST EXECUTION ARCHITECTURE - mandate package (T-IGX-177-A)

Source: Operator directive "INTEGRAX - PRODUCT FIRST EXECUTION ARCHITECTURE" (2026-12-06).
One package, one PR, Operator merge (protected merge-control paths). Worktree `D:/Projekty/_wt/intergrax/t-igx-177-a`,
branch `igx/t-igx-177-a` from `origin/development`.

## Root cause of Ticket First (active path, development @2cae9f361)

- C1 (`agent_merge.check_ticket` + `ticket_approval`): routine ticket needs `Approved: operator-delegate` +
  `Delegation:` record naming the ticket by exact ID + a separate `Delegate session` (approval session).
- C8 (`check_write_set`): the plan `## Write set` is read at `origin/development`, so the plan must be published
  before the package can merge.
- C5: merging session must differ from implementer AND reviewer (third AI session).
- CI `ticket-governance` (`verify_ticket_approvals --since`) and `verify_ticket_lifecycle` reject a post-plan ticket
  without an `Approved:` line.

## Steps

- [x] S1 Mandate contract: `scripts/governance/mandate.py` (schema `intergrax.mandate.v1`, strict, fail-closed),
  `governance/mandates/README.md` (field reference). Mandate file `governance/mandates/M-<NNN>.yaml` is valid only
  when read at `refs/remotes/origin/development` (Operator-merge-only path).
- [x] S2 Gates on the shared interpretation: agent_merge mandate branch (C1 mandate validity, C8 diff within ticket
  `## Write set` and mandate paths, C5 merger != implementer, C7 squash), ticket_approval strict check,
  verify_ticket_lifecycle (`Mandate:` substitutes `Approved:` in post-plan states), protected fields, self-check list,
  protected_paths, role_registry. Legacy approval path unchanged.
- [x] S3 Continuation: stop guard (PLAN COMPLETE refused while steps open, `- [!]` blocked steps, ESCALATION with
  independent open steps continues, plan bound to owner session).
- [x] S4 Canonical text + adapters: core autonomy lines, ticket-driven-work (mandate default), plan-ticket-scope
  (legacy), github-pr-workflow, igx-run-plan, igx-autonomy, POLICY-HIERARCHY, devos README; sync + pins.
- [x] S4b Complete Ticket-First elimination (Operator directive "COMPLETE TICKET-FIRST ELIMINATION", same package):
  sweep of active sources (rules, skills, agents, adapters, hooks, registries, DevOS docs, guides, templates,
  validators, CI, tests pinning the old method); remove or rewrite every active instruction; migrate skill/policy ids
  containing ticket-driven/ticket-first with all references, routing registry, adapters and pins; new ticket without
  `Mandate:` cannot use the legacy approval path; legacy path kept only for tickets already on development;
  L0 cap 8192 bytes held; final residue search recorded.
- [x] S5 Tests (real git objects) for T1-T4/T7/T8 mechanics + stop guard; one pytest run.
- [x] S6 Independent review, draft PR, authorization package to Operator (C5 change named explicitly).
- [ ] S7 After Operator merge + first real mandate: two real product packages under the mandate (T1, T5, T6, T7),
  evidence, final report.

## Checkpoint 2026-12-06 16:30

- Pass 1 (bd90d329d) + pass 2 rebased on development: 13 commits, head 5e8fd450d, worktree clean; residue 214 hits, 0
  instructing new work (`.tmp/session/t177/residue.txt` in the worktree).
- Independent review: PASS, 7 minor; findings 1-6 being fixed by the pass-2 implementer (legacy path: only approvals
  already on base; PLAN COMPLETE refused with `[!]` steps; shared mandate interpretation in plan/lifecycle verifiers;
  CI reads mandates at TRUSTED_REF; strict new-ticket test; exact excluded file paths).
- Next: push, PR to development (protected paths -> Operator merge), authorization package (C5 change, M-001 proposal).

## Checkpoint 2026-12-06 (PR)

- Review fixes 1-6 in 42655f352 (targeted rerun 383 passed, L0 8188 B). Pushed; PR #980 to development (ready, CI
  running). Operator: decide C5/permission changes and merge #980; then author/merge governance/mandates/M-001.yaml
  (proposal `.tmp/session/t-igx-177-a/M-001.proposal.yaml`). Then S7.

## Checkpoint 2026-12-06 (after #980 merge)

- #980 merged (development @1606218c4, CI 7/7). Independent verification found 5 discrepancies; Operator ordered one
  correction before the product trial.
- [x] S6b Correction T-IGX-178-A (worktree `D:/Projekty/_wt/intergrax/t-igx-178-a`): reviewer publication path + C5
  text alignment; mandate migration + session handover; C7 `History: preserve`; requirement/version/budget
  reachability at trusted ref (no mechanical cost-control claim); stop-guard session isolation + auto start.
  Targeted tests only; independent review; PR (Operator merge). M-001 proposal updated to full SHAs.
- PR #981 ready (head 79f976d9f): review FAIL -> 6 fixes -> re-review PASS -> low fail-open fixed. Operator: merge #981,
  then author/merge governance/mandates/M-001.yaml (proposal with full SHAs in `.tmp/session/t-igx-177-a/M-001.proposal.yaml`).
  Then S7 (product trial: KR-24 + recurrence under M-001).

## Checkpoint 2026-12-06 (S7 product trial)

- #981 merged (f2c9a4725); M-001 merged via #982 (43105f10c), check_trusted OK for all five operations.
- T-IGX-179-A KR-24 -> PR #984 (19 targeted passed, xfail removed); T-IGX-180-A recurrence wiring -> PR #983
  (9 targeted passed; 11 qualification failures pre-existing on base 68311a354).
- Operator merged #983 (cbec326fb) and #984 (80d3722de) by hand before the independent review session ran; the
  review-record + igx_gov merge path was not exercised in this trial. Tickets keep empty `## Review`.
- Open: docs row for recurrence in BACKGROUND_TASKS.md (F-D7-05) and KR-24 register row still describe the old state.
