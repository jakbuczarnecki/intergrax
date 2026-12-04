# T-IGX-105-A — AHE W2 Propose-Probe-Compose: plan and ticket preparation

## Scope

Preparation only, under **OD-AHE-W2 option A (staged)** with D-1..D-4 as accepted by the Operator: register the AHE W2 plan, this ticket and the AHE roadmap execution plan. Write set (3 paths): `governance/tickets/T-IGX-105-A.md`, `governance/tickets/plans/PLAN_T-IGX-105-A.md` and `governance/tickets/plans/AHE_ROADMAP_EXECUTION_PLAN.md`.

Canonical plan: [`plans/PLAN_T-IGX-105-A.md`](plans/PLAN_T-IGX-105-A.md).

Companion document, non-normative: [`plans/AHE_ROADMAP_EXECUTION_PLAN.md`](plans/AHE_ROADMAP_EXECUTION_PLAN.md). It grants no authority; every launch gate LG-01..LG-16 still needs its own decision.

W2 status is **PLANNED**; execution is **NOT started**. Staging: W2-B01 execution only after AHE-0004 is accepted; W2-B02 and W2-B03 additionally after W1 formal acceptance. Entry and exit conditions: plan, section 8.

D-1 re-decision: from "governed prompt/instruction reference field" to the existing orchestration-version key `max_parallel_nodes` with ADAS allow-list {1, 2, 4}, adopted under Operator standing instruction OP-5. Reason: the prompt reference field was not found (`OrchestrationProfile`, `intergrax/contracts/host_profile_slices.py:203-221`, has none; the resolver `intergrax/runtime/adaptive/profile_orchestration_resolver.py:19-36` applies only `max_parallel_nodes`, `retry_policy_name`, `long_running_enabled`). W2-B01 is no longer blocked on D-1 (plan, sections 1.3 and 2).

## Plan digest

Plan digest: a8c8de6cf9470a2534cfcb8065f27d513335f07e67900de53e9641412fac3b30

Plan: governance/tickets/plans/PLAN_T-IGX-105-A.md

## Test contract

- `uv run --no-sync python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-105-A.md`
- `uv run python -m scripts.governance.igx_gov ticket`

Batch execution gates are listed in the plan, section 9; none of them is run or claimed by this ticket.

## Out of scope

Product or test code; File Exchange SPEC or sequence reservation; delivery-method enrollment or changes to delivery mechanisms; execution of W2-B01..B03; AHE-0004 work; roadmap or ADAS register updates; production activation, promotion, trusted memory publication or external effects; W3 and later waves; F-AHE-08 settlement; `96079e545` disposition; any G6/IIAC verdict.

## Approved

Approved: operator @ 2026-12-04T19:22:38+01:00

Transcribed by the W2-B01 implementer session from the Operator reply in that session's own chat (the time above is the transcription time). Question asked there (verbatim): "Czy zatwierdzasz T-IGX-132-A i PLAN_T-IGX-105-A (LG-09) tutaj, z aktualnymi digestami?" Operator reply (verbatim): "Tak, zatwierdzam". Binds plan digest a8c8de6cf9470a2534cfcb8065f27d513335f07e67900de53e9641412fac3b30 only; a changed digest is not covered.

## Lifecycle state

plan_approved
