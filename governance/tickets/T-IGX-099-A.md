# T-IGX-099-A | IGX-SDD functional delivery and qualification

## Scope

Delivery DevOS only. Prepare the digest-bound plan, then implement K1â€“K5 subject to approval. Independent empirical qualification precedes rollout. The baseline, exact owner paths, requirements R01â€“R12, publication modes, measurement rules and recovery criteria are in the plan.

## Plan digest

Plan digest: 059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020

Plan: governance/tickets/plans/PLAN_T-IGX-099-A.md

## Approved

Approved: operator-delegate @ 2026-11-29T14:45:49+01:00
Delegation: governance/tickets/T-IGX-099-A.md@b8c97c3083cda0af9ec1072e5ea029b112bfbc70

## Operator signing delegation

Commission date: 2026-11-29 (Europe/Warsaw), operator chat.

> Wyznaczam nowÄ…, niezaleĹĽnÄ… sesjÄ™ wyĹ‚Ä…cznie do podpisania w moim imieniu juĹĽ udzielonej zgody na T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`. Mandat wygasa po zapisaniu tej decyzji.

Prior operator decision (verbatim):

> Zatwierdzam plan T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`.

Designated session: `/root/sdd_plan_signer` (fresh independent signing session). Scope: record the already granted approval of the exact plan digest above. Expires: â€śpo zapisaniu tej decyzjiâ€ť (upon recording this decision). Assurance: `process_enforced`.

R-2 attestation supplied by the designated session:

> I am a newly started Codex agent session, dedicated solely to recording the Operatorâ€™s previously granted approval of the T-IGX-099-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Test contract

K0 checks the plan digest, pre-plan lifecycle and strict ticket validation, owner diff and applicable pre-push gates. The implementation, independent paired trials and rollout use the test contract in the plan.

## Out of scope

Domain implementations, production configuration, external owner decisions, protection changes, weakening existing gates and certification by the implementer.

## Lifecycle state

plan_approved

## Checkpoint

K0 published digest-bound plan and ticket. K1 delivery controls (R01–R02) landed on development. K2 session ledger semantics (R03–R04) qualified in `test_sdd_delivery.py`. K3 evidence and scope gates (R05–R06) qualified in `sdd_evidence.py`. K4 publication binding (R07–R08) on push, publisher and stop hook. K5 EVC/DMC (R09): trial disposition, ledger-interval DMC, digest-persisted reports under `.tmp/session/sdd/`, `sdd report` finalize. K6–K7 and independent qualification remain pending.
