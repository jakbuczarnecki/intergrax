# AHE campaign run (M-004)

Mandate: governance/mandates/M-004.yaml

Goal: AHE CLOSED / AHE-G7 ACCEPTED (roadmap section 15). Roadmap and register:
`docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`, `AHE_EXECUTION_REGISTER.md`.
Baseline: `784eaef8d`. Local run file; not committed (agent-env/ is outside M-004).

Delivery per package: implementer session (Sonnet, own worktree, own ticket) -> PR -> `review-run` -> guarded merge by
the orchestrator.

## Steps

- [x] P1 T-IGX-230-A: W1 closure product gaps (AHE-W1-05 witnesses, G-MS, G-EV, G-SC, G-AUD) - PR 1069 merged
- [x] P2 T-IGX-231-A: W3 evaluation and selection (AHE-W3-01..04) - PR 1063 merged
- [x] P3 T-IGX-232-A: W5 resource-aware adaptation (AHE-W5-01..03, W5-05; W5-04 recommendations) - PR 1064 merged
- [x] P4 T-IGX-233-A: W4 experience (AHE-W4-01, 03, 05 and Memory-facing port for 02/04) - PR 1065 merged
- [x] P5 T-IGX-234-A: W6 evidence completeness, promotion/rollback contracts and negatives (consumer of owner ports) - PR 1114 merged
- [x] P6: W1 and W2-B01 qualification evidence package; AHE execution register update (T-IGX-235-A) - merged: 1096, 1101 (ticket T-IGX-275-A); adaptive test fixes 1108
- [x] P7: W2 later stages (AHE-W2-02..05), implemented pending qualification (Operator, chat 2026-12-07) - PRs 1129, 1133 merged
- [x] P8: W7 protocol proposal and qualification tooling (T-IGX-293-A); running W7 waits for the Operator and Execution - PR 1118 merged; D1-D8 open for the Operator
- [x] P10 T-IGX-291-A: wire W3 selection, W5 stopping/budget and W4 strategy into the search controller - PR 1119 merged 1a145dd50
- [x] P11 T-IGX-292-A: durable aggregate budget accounting (W5) and durable experience store (W4) - PR 1116 merged
- [x] P9: W8 consumer contracts (T-IGX-330-A) - PR 1124 merged 1c84252fb (2026-12-07, outside the AHE sessions); register row W8 PARTIAL
- [x] P12: W6 product gaps: promotion states, durable approvals, active pointer, rollback trigger (T-IGX-300-A) - PRs 1131, 1138 merged
- [x] P13: controller follow-up: reserve/settle, trial history, economics sink, experience publication (after 1119) - PR 1125 merged
- [!] P15: remaining AHE code gaps (production adapters, rollback monitor scheduling, host workspace overrides, rollback residuals) - waits for ARCH-FREEZE CLOSED
- [!] P16: independent qualification and acceptance of W1 and W2-B01 - needs a green gate on one certification SHA and the Operator's dispositions
- [!] P17: W7 measured run - waits for Operator decisions D1-D8 and Execution

## Closed by the Operator

- 2026-12-08: the Operator ordered the campaign to stop. P15-P17 stay open and are not being executed; AHE is not closed.

## Decisions

- Dependencies of roadmap section 10 are kept: no W2 later-stage code before formal W1 acceptance.
- W3-W6 functions that consume existing contracts may be built now and stay IMPLEMENTED_PENDING_QUALIFICATION.
- 2026-12-07 Operator (chat): the Operator is the certification authority for W1 and W2-B01. This designates the authority only; it is not an acceptance. P6 records it in the register.

## Checkpoint

- Sessions: P1 local_f1e85117, P2 local_58927cf3, P3 local_e36c3f26, P4 local_2c1ac0da (all Sonnet).
- On each DONE: verify PR head, `review-run --pr <n> --sha <head> --ticket <path>`, `pr-ready`, guarded `merge
  --session local_f7ac85de-7d0b-4791-b765-42f89095c806` from this worktree (fast-forwarded to origin/development).
- Ticket numbers 230-234 are reserved for P1-P5.
- Wave 1 merged: 1063 109a3cb11, 1064 58b676ded, 1065 b4dc2315e, 1069 6a0f6e8f8 (reviewer local_7b63f63b).

## Checkpoint 2026-12-07 (supersedes the session list above)

- Merged: 1063-1065, 1069, 1096, 1101, 1108, 1114, 1116, 1118. 1119 merged 1a145dd50.
- Working: reviewer+merger local_7b63f63b; controller local_72939590; W6 gaps local_2254d3af; W8 local_f6d84072.
- Open for Operator: W2-03..05 before acceptance AUTHORIZED 2026-12-07 (acceptance still required to close), W1/W2-B01 acceptance (package recommends reject), W7 D1-D8.
- Outside M-004: R-11 Execution root composition, 8 test_nexus_loop_* failures, 3 budget gate failures.
- Automated turns cannot start sessions: delegate to existing sessions via SendMessage.
- [x] P14: fix EBH-5 SQLite gates broken partly by PR 1131 (Operator approved in chat 2026-12-07; outside M-004, standing chat mandate) - PR 1141 merged; register PR 1137 merged
- Freeze (reported by ARCH-FREEZE session local_6d3db48d, 2026-12-07): no new AHE features in intergrax/, agents/, applications/, scripts/ until ARCH-FREEZE CLOSED; PR 1124 held. Fixes (1138, EBH-5) and docs may land before G2. Ticket ids 34x/35x belong to ARCH-FREEZE.
