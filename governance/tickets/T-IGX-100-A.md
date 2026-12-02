# T-IGX-100-A | SDD delivery recovery (lean-first)

## Scope

Delivery DevOS only. Deploy SDD-ARCH-001 2.0-R1 / SDD-ROADMAP-001 2.0-R1 in the lean-first variant: W1 runtime regressions, W2 File Exchange 1.5 core (shared contract, guard parity, artifact CI, templates, acceptance reconcile), W3 IIAC ACT-N11 scope correction, W4 EC-0006 pilot, W5 debt settlement, optional W6 A5 handoff. Waves, decisions D0-1..D0-5, write set and test contract are in the plan.

## Plan digest

Plan digest: cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5

Plan: governance/tickets/plans/PLAN_T-IGX-100-A.md

## Approved

Pending: the Operator, or a signing session the Operator designates, adds the approval block here and sets the lifecycle state to `plan_approved`.

Implementer session: local_1f67c841-66ea-4712-9941-e9bc961bdd5c

## Test contract

Per task: the single `uv run pytest` command on its task card plus independent reviewer PASS. Per wave: one `uv run pytest tests/unit/governance -q` run and green wave-PR CI (`governance-fast`, `evol-x-b4-preflight`, File Exchange artifact job once it exists). No assertion is weakened to reach green.

## Out of scope

Multi-host finalization arbiter, cryptographic verifier attestation, dispatcher database, Antigravity/Codex runtime qualification, held-path changes once G2 is set, rebinding historical audit SHAs, product code outside existing domain tickets, push/PR/merge (Operator).

## Lifecycle state

plan_pending

## Checkpoint

W0: plan and ticket written; baseline recorded (30 failing tests, see plan section 9).
