<<<<<<< HEAD
# T-IGX-099-A | IGX-SDD functional delivery and qualification

## Scope

Delivery DevOS only. Prepare the digest-bound plan, then implement K1–K5 subject to approval. Independent empirical qualification precedes rollout. The baseline, exact owner paths, requirements R01–R12, publication modes, measurement rules and recovery criteria are in the plan.

## Plan digest

Plan digest: 059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020

Plan: governance/tickets/plans/PLAN_T-IGX-099-A.md

## Approved

Approved: operator-delegate @ 2026-11-29T14:45:49+01:00
Delegation: governance/tickets/T-IGX-099-A.md@b8c97c3083cda0af9ec1072e5ea029b112bfbc70

## Operator signing delegation

Commission date: 2026-11-29 (Europe/Warsaw), operator chat.

> Wyznaczam nową, niezależną sesję wyłącznie do podpisania w moim imieniu już udzielonej zgody na T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`. Mandat wygasa po zapisaniu tej decyzji.

Prior operator decision (verbatim):

> Zatwierdzam plan T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`.

Designated session: `/root/sdd_plan_signer` (fresh independent signing session). Scope: record the already granted approval of the exact plan digest above. Expires: “po zapisaniu tej decyzji” (upon recording this decision). Assurance: `process_enforced`.

R-2 attestation supplied by the designated session:

> I am a newly started Codex agent session, dedicated solely to recording the Operator’s previously granted approval of the T-IGX-099-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Test contract

K0 checks the plan digest, pre-plan lifecycle and strict ticket validation, owner diff and applicable pre-push gates. The implementation, independent paired trials and rollout use the test contract in the plan.

## Out of scope

Domain implementations, production configuration, external owner decisions, protection changes, weakening existing gates and certification by the implementer.

## Lifecycle state

plan_approved

## Checkpoint

K0 published the digest-bound ticket and plan. The designated signing session recorded the prior operator decision. K1–K5 delivery, K6 measurement, and K7 rollout remain pending.
=======
# T-IGX-099-A | IGX-SDD functional delivery and qualification

## Scope

Delivery DevOS only. Prepare the digest-bound plan, then implement K1–K5 subject to approval. Independent empirical qualification precedes rollout. The baseline, exact owner paths, requirements R01–R12, publication modes, measurement rules and recovery criteria are in the plan.

## Plan digest

Plan digest: 059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020

Plan: governance/tickets/plans/PLAN_T-IGX-099-A.md

## Approved

The operator commissioned the delivery programme. The digest-bound approval of the canonical plan is pending.

## Decision reconciliation (executor record; not approval)

Operator decision relayed from the orchestrating session (Polish, verbatim): «Zatwierdzam plan T-IGX-099-A o digescie `059ef73a954e81fd7566d39ce2f594fdc67cf74478fb8aa64d4afceb59e32020`.»
Executor registering this record: Cursor Composer 2.5 (`INTEGRAX | DEVOS | IGX-SDD | K1-K5 IMPLEMENTATION`). This block is not an `Approved:` line and does not satisfy `governance/tickets/README.md` §Approved.

### Missing canonical approval entry (operator personal)

```text
Operator @ <ISO8601-with-offset> (prefix Approved per README)
```

Basis: `governance/tickets/README.md` — implementer must not write `Approved:` for its own ticket (R-3).

## Test contract

K0 checks the plan digest, pre-plan lifecycle and strict ticket validation, owner diff and applicable pre-push gates. The implementation, independent paired trials and rollout use the test contract in the plan.

## Out of scope

Domain implementations, production configuration, external owner decisions, protection changes, weakening existing gates and certification by the implementer.

## Lifecycle state

plan_pending

## Checkpoint

<<<<<<< HEAD
K0 prepares two governance files. Product delivery, measurement and rollout remain pending.
>>>>>>> c4fa974c7 (﻿Implement IGX-SDD K1-K5 delivery controls for T-IGX-099-A.)
=======
K0 published digest-bound plan and ticket. K1 delivery controls (R01–R02) landed on development. K2 session ledger semantics (R03–R04): atomic replace, lock, idempotent events, ready-task selection, residual fingerprint and recovery budget qualified in `test_sdd_delivery.py`. K3–K7 and independent qualification remain pending.
>>>>>>> 05e197e36 (Harden IGX-SDD K2 session ledger residual and recovery semantics.)
