# PLAN T-IGX-102-A - EC-0008 independent verification and acceptance of the EC-0007 R04 candidate

Base: `development` @ 13801e268. Branch: `sdd/ec-0008-accept` (worktree `_wt/intergrax/ec-0008`).

## Goal

Close the open W4.3 gap of EC-0007: a fresh verifier session replays R01-R05 and CP01-CP04 against the already
published candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` (tree `bdefe4cf314445553bd2054b7051caa7ef3d9261`),
and the original verifier receipt is published in an EC-0008 REPORT. No product, test, CI or governance-engine file
changes. EC-0007 is not re-implemented.

## Operator decisions

- OD-EC8-1: Path A (successor SPEC accepting the existing candidate, REPORT_ONLY, baseline = candidate).
- OD-EC8-2: push, pull request and merge of this batch are authorized; approval signing is delegated to a separate
  session (see the ticket).
- OD-EC8-3: tests stay minimal, by node ID, one process at a time.

## Write set

- `coordination/enterprise-campaign/0008-ec-0007-candidate-acceptance-verification/SPEC.md`
- `coordination/enterprise-campaign/0008-ec-0007-candidate-acceptance-verification/REPORT.md`
- `governance/tickets/T-IGX-102-A.md`
- `governance/tickets/plans/PLAN_T-IGX-102-A.md`
- scratch evidence under `.tmp/` only, never committed

Out of scope: every product tree, tests, CI, hooks, `scripts/`, EVOL-X records, the EC-0007 SPEC and REPORT, the
roadmap acceptance register (Coordinator-owned).

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Executor | Publish ticket and plan, then the SPEC as separate pushes (the range guard rejects mixed File Exchange ranges). | `check_file_exchange.py spec` |
| 2 | Delegate (fresh) | Record the approved plan digest in the ticket (strict delegate grammar). | `verify_ticket_approvals` |
| 3 | Executor | Run R01-R04, CP02, CP04 on a detached checkout of the candidate; R05, CP01, CP03 by Oracle. Save original outputs. | the SPEC node IDs |
| 4 | Verifier (fresh, read-only) | Replay every R/CP on the same candidate and tree; return a structured result with session and request id. | the SPEC node IDs |
| 5 | Executor | Publish the REPORT with the verifier result embedded unchanged. | `check_file_exchange.py report` |
| 6 | Executor | Post gates, push, pull request, CI, merge with `--match-head-commit`. | `gh pr checks` |

## Success gates

1. `verify_plan_approval` and `verify_ticket_approvals --since origin/development` pass for this ticket.
2. `check_file_exchange.py spec` and `report` pass for the EC-0008 artifacts.
3. The verifier result is PASS with identity distinct from the executor.
4. The net diff of the batch contains only the write set above.

## Stop conditions

- A witness fails on the candidate: report FAILED or PARTIAL truthfully; no edit of the candidate.
- The verifier cannot be started or returns a non-PASS verdict: ESCALATION to the orchestrator.
