# PLAN T-IGX-106-A - EC-0010 acceptance of the EC-0007 R04 repair on a development candidate fixed after the ticket merge

Base: `development` at the time of ticket publication. Branches: `sdd/ec-0010-ticket` (ticket and plan only), then
`sdd/ec-0010-accept` (SPEC and REPORT only). Worktree `_wt/intergrax/ec-0010`.

## Goal

EC-0009 verified the EC-0007 R04 repair on development commit `6ccbef3afd911194a70c7c769299a6759b9dd867` (independent
verifier PASS, green push run 47288394580), but `file_exchange_accept` returned OPEN for its REPORT:
`PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT` (the ticket and plan files under `governance/tickets/` and unrelated
merges lie between the candidate and the REPORT; only `coordination/` may differ), plus `CI_MISSING` and
`POST_GATE_PENDING` for the report publication identity.

EC-0010 removes that structural cause without weakening any gate:

1. The ticket and plan (this batch, with delegate signing) are merged to development first, on their own pull request.
2. The candidate is the development tip after that merge that has a green push CI run of the Regression gate and whose
   tree still has the unchanged R04 production file and R6 test file (byte-identical to `2fecb00`).
3. The SPEC and the REPORT are published right after the candidate is fixed and touch only `coordination/`. If a
   foreign merge lands on development between the candidate and the REPORT merge, the batch stops with an
   ESCALATION: no rebase, no rewrite, no gate relaxation.
4. A fresh W4.3 verifier replays R01-R05 and CP01-CP04 on the candidate and tree.

The EC-0010 REPORT states the blocker truthfully: it names the `file_exchange_accept` verdict it observed or states that
the verdict is pending, and never writes NONE ahead of that verdict. The EC-0008 and EC-0009 REPORTs are immutable and
are not edited; the EC-0009 OPEN reasons are restated in the EC-0010 SPEC.

## Operator decisions

- OD-EC10-1: one more cycle, "EC-0010 (jeszcze cykl)" (Operator, 2026-12-04, relayed by the orchestrator).
- OD-EC10-2: push, pull request and merge of this batch are authorized; approval signing is delegated to a separate
  session (see the ticket).
- OD-EC10-3: tests stay minimal, by node ID, one process at a time, genuine pytest exit codes via a `pytest.main`
  wrapper.

## Write set

Pull request 1 (ticket batch):

- `governance/tickets/T-IGX-106-A.md`
- `governance/tickets/plans/PLAN_T-IGX-106-A.md`

Pull request 2 (acceptance batch, `coordination/` only):

- `coordination/enterprise-campaign/0010-ec-0007-r04-acceptance-after-ticket-merge/SPEC.md`
- `coordination/enterprise-campaign/0010-ec-0007-r04-acceptance-after-ticket-merge/REPORT.md`

Scratch evidence under `.tmp/` only, never committed. Out of scope: every product tree, tests, CI, hooks, `scripts/`,
EVOL-X records, the EC-0007, EC-0008 and EC-0009 SPEC and REPORT, the roadmap acceptance register (Coordinator-owned).

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Executor | Publish ticket and plan. | `verify_plan_approval` |
| 2 | Delegate (fresh) | Record the approved plan digest in the ticket (strict delegate grammar). | `verify_ticket_approvals` |
| 3 | Executor | Pull request 1, CI, merge with `--match-head-commit`. Fix the candidate: development tip with a green push run. | `gh run list` |
| 4 | Executor | Publish the SPEC, then run R01-R04, CP02, CP04 on a detached checkout of the candidate; R05, CP01, CP03 by Oracle. | the SPEC node IDs |
| 5 | Verifier (fresh, read-only) | Replay every R/CP on the same candidate and tree; structured result with session and request id and an integer exit code per witness. | the SPEC node IDs |
| 6 | Executor | Publish the REPORT with the verifier result embedded unchanged; check no foreign merge landed after the candidate. | `check_file_exchange.py report` |
| 7 | Executor | Pull request 2, CI, merge with `--match-head-commit`, `file_exchange_accept`. | `gh pr checks` |

## Success gates

1. `verify_plan_approval` and `verify_ticket_approvals --since origin/development` pass for this ticket.
2. `check_file_exchange.py spec` and `report` pass for the EC-0010 artifacts.
3. The verifier result is PASS with identity distinct from the executor and from the EC-0008 and EC-0009 verifiers.
4. `git diff --name-only <candidate> <REPORT publication commit>` lists only `coordination/` paths.
5. `file_exchange_accept` is run for the REPORT and its verdict is recorded as is.

## Stop conditions

- A witness fails on the candidate: report FAILED or PARTIAL truthfully; no edit of the candidate.
- A foreign merge touching non-`coordination/` paths lands on development between the candidate and the REPORT merge:
  ESCALATION to the orchestrator; no rebase, rewrite or gate relaxation.
- The verifier cannot be started or returns a non-PASS verdict: ESCALATION to the orchestrator.
- `file_exchange_accept` does not return ACCEPTED: report the verdict as is.
