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

K0 published digest-bound plan and ticket. K1 delivery controls (R01–R02) landed on development. K2 session ledger semantics (R03–R04) qualified in `test_sdd_delivery.py`. K3 evidence and scope gates (R05–R06) qualified in `sdd_evidence.py`. K4 publication binding (R07–R08) on push, publisher and stop hook. K5 EVC/DMC (R09): trial disposition, ledger-interval DMC, digest-persisted reports under `.tmp/session/sdd/`, `sdd report` finalize. K6 recovery: publication-only enrollment ownership transfer (`OWNERSHIP_TRANSFER` marker, `transfer-enrollment` CLI, Cursor prompt hook) qualified in `test_sdd_cursor_stop.py` for SDD-K6-CANARY-02 closeout without historical conversation reopen. K6 independent qualification and K7 rollout remain pending.

## K6 ownership transfer authorization

Authorized: operator @ 2026-11-30 (Europe/Warsaw), Cursor session `INTEGRAX | DEVOS | SDD | K6 | AUTONOMOUS RECOVERY AND FINAL CLOSEOUT` in workspace `D:\Projekty\intergrax`.

Scope: bind the current Cursor conversation to the completed SDD-K6-CANARY-02 continuation ledger at revision 7 in `k6-CANARY-CONT` for publication-only closeout. Preserve ledger revision history, contract digest, publication base `1b244609656843b48ba42d923a3c13b6d20203c6`, candidate `1cb1a167a505199ddc49f2feda712fc6eb9d4445`, and witnesses. No additional implementation under the Canary contract.

## Operator decision — OD-SDD-CONTROLLED-FALLBACK-01 (2026-11-30)

Decision recorded from the operator's explicit acceptance in the orchestration conversation. This is a scope-limited release of the roadmap suspension, not a new plan approval, delegated signature, independent verdict, or qualification waiver.

Operator authorization (verbatim):

> Wznowienie roadmap **Arch-Freeze**, **Enterprise Campaign**, **Adaptive Harness Evolution**, **Integrax Intelligence** w kanonicznym **DevOS / Cursor Direct Execution** z istniejącymi kontraktami architektonicznymi i pomiarami z kontekstu SDD.
>
> **Rozdzielenie**: rozwój funkcjonalny Integrax vs. kwalifikacja silnika **IGX-SDD** (SDD może być otwarte bez blokowania autoryzowanych pakietów funkcjonalnych).
>
> Brak **K7**, obejścia enrollmentów, osłabienia bram, nieautoryzowanych publikacji i pomijania **niezależnej akceptacji**.

### Effective scope and precedence

Once this decision record is published on trusted origin/development, the four named roadmaps may resume independent, already-authorized functional batches via their existing canonical DevOS / Cursor Direct Execution route. This decision supersedes only the blanket roadmap suspension in PLAN_T-IGX-099-A.md for those batches. The approved parent plan and digest remain unchanged. The earlier conditional SDD pilot authorization is not activated by this decision. K6 remains OPEN; K7 is NOT_AUTHORIZED.

Use architect-owned FSC, EXC, RCC, residual-driven deltas and proportional EVC/DMC as planning/reporting disciplines. Supply complete executable instructions, canonical ticket and pinned plan/delta references, exact write scope, tasks, dependencies, tests and the existing authorized publication route. The references alone do not authorize execution. For fallback batches do not emit DELIVERY_METHOD: IGX-SDD v0.2 or invoke SDD preflight/advance as if the corrected engine were qualified. Preserve every existing required or active enrollment and its publication controls; if these preclude fallback, report that exact residual and select other eligible work. No migration, ownership transfer, or removal of a required marker is authorized here.

DIRECT_DEVELOPMENT continues to require normal guarded development push; AUTHORIZED_INTEGRATION continues to require its existing trusted authorization and publisher, including any existing draft PR restriction. No new publication route or PR #815 mutation is authorized by this decision. Domain-specific scope, approval, external dependencies, independent acceptance and formal review requirements remain binding. Each domain architect resolves its current canonical register, ticket, plan and last independent verdict before issuing the maximal ready batch. Report actual accepted requirements/hour and delivery cost; no performance claim without comparable evidence.

### Qualification residuals

CONT publication and automatic continuation are reported by the executor; independent evidence acceptance remains pending. CANCEL oracle FAIL (reported followup to B; binding cancelled; B not implemented). Preserve both trials, ledgers and evidence, including .tmp/session/SDD-K6-CANARY-02/k6_cancel_reconciliation.json. No new live SDD enrollment or engine-driven domain pilot is authorized by this fallback. Further SDD qualification requires its own applicable authorized plan/ticket and independent review, separate from feature delivery. No K6 GO, K7 activation, retrospective certification, or gate waiver.

Recording baseline: dda4db140a4fccc04422d4dc90d84e7d9e45bdf7. Ticket lifecycle remains plan_approved. This record does not close T-IGX-099-A.
