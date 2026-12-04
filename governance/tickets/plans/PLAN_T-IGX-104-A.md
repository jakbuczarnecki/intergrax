# PLAN T-IGX-104-A - EC-0009 independent verification and acceptance of a green development candidate carrying the EC-0007 R04 repair

Base: `development` @ 10db2bee6. Branch: `sdd/ec-0009-accept` (worktree `_wt/intergrax/ec-0008`).

## Goal

EC-0008 verified the EC-0007 R04 behavior on `2fecb00a6850e67aca18b6dffa3cb973505e5892`, but File Exchange acceptance
returns RECOVERY for that SHA: its push run 47050053464 is red on the EVOL-X gates `governance-fast` and
`evol-x-b4-preflight`, which were repaired later on development by T-IGX-101-A (d2b932f43). A `workflow_dispatch` run on
the old tree is rejected: those two jobs only run for `pull_request` and `push` to main or development, so a dispatch
would not exercise them and its success would mask the red jobs instead of clearing them.

EC-0009 therefore accepts a new candidate: development commit `6ccbef3afd911194a70c7c769299a6759b9dd867` (tree
`60a76fb7812a7cd7b9cbfa5697d02971ed4fe05e`). It has `2fecb00` and `d2b932f43` as ancestors and a green push run
(Regression gate 47288394580: ci-smoke, governance-policy-pin, evol-x-b4-preflight, governance-fast success). The R04
production file and its R6 test file are byte-identical to `2fecb00`. A fresh verifier replays R01-R05 and CP01-CP04 on
the new candidate; the EC-0009 REPORT also corrects the EC-0008 CI statements (CI on `2fecb00` is red, not pending;
blocker is not NONE; CP02 first run exit 1 was a wrong-checkout artifact). No product, test, CI or governance-engine
change. EC-0007 and EC-0008 are not edited.

## Operator decisions

- OD-EC9-1: new candidate from development instead of dispatch on the old tree (Operator, 2026-12-04, option "Nowy
  kandydat z dev").
- OD-EC9-2: push, pull request and merge of this batch are authorized; approval signing is delegated to a separate
  session (see the ticket).
- OD-EC9-3: tests stay minimal, by node ID, one process at a time, genuine pytest exit codes via a `pytest.main` wrapper.

## Write set

- `coordination/enterprise-campaign/0009-ec-0007-r04-repair-acceptance-on-green-development/SPEC.md`
- `coordination/enterprise-campaign/0009-ec-0007-r04-repair-acceptance-on-green-development/REPORT.md`
- `governance/tickets/T-IGX-104-A.md`
- `governance/tickets/plans/PLAN_T-IGX-104-A.md`
- scratch evidence under `.tmp/` only, never committed

Out of scope: every product tree, tests, CI, hooks, `scripts/`, EVOL-X records, the EC-0007 and EC-0008 SPEC and REPORT,
the roadmap acceptance register (Coordinator-owned).

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Executor | Publish ticket and plan, then the SPEC as separate pushes (the range guard rejects mixed File Exchange ranges). | `check_file_exchange.py spec` |
| 2 | Delegate (fresh) | Record the approved plan digest in the ticket (strict delegate grammar). | `verify_ticket_approvals` |
| 3 | Executor | Run R01-R04, CP02, CP04 on a detached checkout of the candidate; R05, CP01, CP03 by Oracle. Save original outputs. | the SPEC node IDs |
| 4 | Verifier (fresh, read-only) | Replay every R/CP on the same candidate and tree; return a structured result with session and request id and an integer exit code per witness. | the SPEC node IDs |
| 5 | Executor | Publish the REPORT with the verifier result embedded unchanged. | `check_file_exchange.py report` |
| 6 | Executor | Post gates, push, pull request, CI, merge with `--match-head-commit`, `file_exchange_accept`. | `gh pr checks` |

## Success gates

1. `verify_plan_approval` and `verify_ticket_approvals --since origin/development` pass for this ticket.
2. `check_file_exchange.py spec` and `report` pass for the EC-0009 artifacts.
3. The verifier result is PASS with identity distinct from the executor and from the EC-0008 verifier.
4. The net diff of the batch contains only the write set above.

## Stop conditions

- A witness fails on the candidate: report FAILED or PARTIAL truthfully; no edit of the candidate.
- The verifier cannot be started or returns a non-PASS verdict: ESCALATION to the orchestrator.
- `file_exchange_accept` does not return ACCEPTED for the new candidate: report the verdict as is; no gate relaxation.
