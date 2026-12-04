# T-IGX-140-A | File Exchange acceptance: resolve P first-parent and qualify evidence by protected paths

## Scope

`scripts/governance/file_exchange_accept.py` and `tests/unit/governance/test_file_exchange_accept.py`.
(1) Resolve the publication commit P with `--first-parent` on the target. (2) Qualify a commit of `candidate..P` as
evidence when it changes no protected path (protected set derived from the SPEC, fail-closed). (3) Keep and extend the
negative controls. Security-control change: an independent audit is mandatory before merge.

## Plan digest

Plan digest: ebf0a8f15839c69c19ba549a61f5a50ed50afeb73c21c454bad26409e1e1c5eb

Plan: governance/tickets/plans/PLAN_T-IGX-140-A.md

## Test contract

`uv run pytest tests/unit/governance/test_file_exchange_accept.py` passes (existing tests unchanged in meaning, new
tests listed in the plan); ruff check, ruff format --check and pyright pass on the two changed Python files.

## Out of scope

`file_exchange_contract.py`, the checker, the SPEC/REPORT templates, workflows, GitHub settings, product trees, existing
SPEC/REPORT artifacts.

## Approved

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), relayed by the orchestrator session
`local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`.

Authorization relayed by the orchestrator (not a verbatim Operator reply to a question naming this digest): the Operator
instructed, on 2026-12-04, "Commission implementation of all recommendations so that the last autonomy blockers are
removed" (labelled English rendering), and approval signing is delegated to a separate session that does not
implement. The orchestrator is asked to put the plan digest above to the Operator and supply the verbatim decision
before the designated session records the approval.

Designated session: a fresh, independent signing session started by the orchestrator. Scope: record the granted
approval of the exact plan digest above in the `Approved` section. Expires upon recording this decision. Assurance:
`process_enforced`.

## Lifecycle state

plan_pending
