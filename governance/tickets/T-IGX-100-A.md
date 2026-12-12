# T-IGX-100-A | SDD delivery recovery (lean-first)

## Scope

Delivery DevOS only. Deploy SDD-ARCH-001 2.0-R1 / SDD-ROADMAP-001 2.0-R1 in the lean-first variant: W1 runtime regressions, W2 File Exchange 1.5 core (shared contract, guard parity, artifact CI, templates, acceptance reconcile), W3 IIAC ACT-N11 scope correction, W4 EC-0006 pilot, W5 debt settlement, optional W6 A5 handoff. Waves, decisions D0-1..D0-5, write set and test contract are in the plan.

## Plan digest

Plan digest: cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5

Plan: governance/tickets/plans/PLAN_T-IGX-100-A.md

## Approved

Approved: operator-delegate @ 2026-12-02T09:34:27+01:00
Delegation: governance/tickets/T-IGX-100-A.md@0265ccf316b079652620baaf66bd63eb6d8f09f8
Delegate session: local_b3c60593-96a7-4dfc-9dd1-16fc826b1938

Implementer session: local_1f67c841-66ea-4712-9941-e9bc961bdd5c

## Operator signing delegation

Commission date: 2026-12-02 (Europe/Warsaw), operator chat.

> Wyznaczam nową, niezależną sesję wyłącznie do zapisania w moim imieniu już udzielonej zgody na ticket T-IGX-100-A o digescie `cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5`. Mandat wygasa po zapisaniu tej decyzji.

English rendering: designate a new, independent signing session solely to record in the Operator's name the already granted approval of ticket T-IGX-100-A at plan digest `cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5`; the mandate expires once the decision is recorded.

Prior operator decision (verbatim):

> Zatwierdzam plan T-IGX-100-A o digescie `cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5`.

English rendering: I approve plan T-IGX-100-A with digest `cb3414f22fdbf2510d30674f244d98417285284c19ea1978d497b13643387dc5`.

Designated session: Operator signing session T-IGX-100-A (fresh independent signing session in worktree `D:/Projekty/_wt/intergrax/sdd-wave1`). Scope: record the already granted approval of the exact plan digest above. Expires: upon recording this decision. Assurance: `process_enforced`.

R-2 attestation supplied by the designated session:

> I am a newly started Cursor Composer session, dedicated solely to recording the Operator's previously granted approval of the T-IGX-100-A plan under this commission. I continue no prior session, have had no prior role in the ticket, and have performed no implementation or audit for it. My mandate ends upon recording this decision.

## Test contract

Per task: the single `uv run pytest` command on its task card plus independent reviewer PASS. Per wave: one `uv run pytest tests/unit/governance -q` run and green wave-PR CI (`governance-fast`, `evol-x-b4-preflight`, File Exchange artifact job once it exists). No assertion is weakened to reach green.

## Out of scope

Multi-host finalization arbiter, cryptographic verifier attestation, dispatcher database, Antigravity/Codex runtime qualification, held-path changes once G2 is set, rebinding historical audit SHAs, product code outside existing domain tickets, push/PR/merge (Operator).

## Lifecycle state

plan_approved

## Checkpoint

W0: plan and ticket written; baseline recorded (30 failing tests, see plan section 9).

- 2026-12-02 Operator scope extension (chat, English rendering: "Yes, option (a)"): W1.5 adds a classification entry to scripts/qualification/pdc_x_inventory.py (and the committed inventory output if the precedent regenerates one) for SDD_AUTONOMOUS_DELIVERY_ROADMAP.md and, if equally unmapped, SDD_AUTONOMOUS_DELIVERY_ARCHITECTURE.md; plan text and digest unchanged.
- 2026-12-02 W2.6: `CONTRACT_1_5_ACTIVATION` = `47c50fc84aa455d6dcacc9576c52e5209dc4de80`; W2 contract/guard/accept tests green (135 guard+contract; 93 contract); IIAC `IN_FORCE` product `NOT_CERTIFIED` per E-1; EVOL-X B4 reconciliation pending batched re-run.
- 2026-12-02 W1 complete: task branches sdd-w1-l0/xos/uv merged into sdd/sdd-wave1 (54c086b68); all 6 RC-07 tests pass; remaining failures are ACT-N11 (W3) and the PDC-X inventory gap fixed by W1.5.

## Operator decision — OD-SDD-MODEL-NEUTRAL-01 (2026-12-03)

Direct Operator instruction (chat, English rendering): confirm the proposed targeted corrections, especially removal of fixed model names from general execution instructions, use runtime-specific adapters for native dispatch, capability-based eligibility and reconcile conflicting instructions without rewriting the approved plan or historical evidence.

Prospective scope: remove mandatory model/vendor selection in shared DevOS rules, skills and IGX role instructions; project the neutral rules through existing adapter generator and generated targets; use inherited/configured models in native IGX agent profiles; keep native invocation details in the existing runtime adapter. Update only the corresponding regression assertions and intentional adapter-surface pins, plus this decision record. No product, hook, CI, security policy, permission, enrollment, dependency or unrelated roadmap change. No new framework.

Upon qualified publication this decision replaces D0-5's mandatory model/vendor selection for future assignments and continuation dispatches within T-IGX-100-A, including W4. Select an actually eligible top-level agent and independent verifier by required capabilities and Operator-selected runtime/model, with exact candidate, role separation, current permissions and actual evidence. No automatic qualification of any runtime, no retrospective authorization or certification of earlier work, and no removal of a separate domain-specific binding. Preserve immutable EC-0007 and other historical artifacts; record actual runtime and deviations. D0-3 Operator publication and all required gates remain in force. The approved PLAN_T-IGX-100-A.md and its digest remain unchanged. This record transcribes the direct decision; it is not a new independent signature or acceptance verdict.
