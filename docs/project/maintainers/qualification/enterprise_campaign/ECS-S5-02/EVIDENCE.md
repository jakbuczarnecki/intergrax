# ECS-S5-02 - EQO-W2-01 / T-IGX-043-A product-change verification

Contract C-RUN. Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-02 .. ECS-S5-14). Reuse: nothing is REUSED (ECS-S5-01 classification); all tests were re-executed.

## Change location

T-IGX-043-A (EQO-A FC-1: execution routing and Nexus construction; A4-044, A4-009, A4-037, A4-024, A4-015, A4-031; FRZ-EXE-02, FRZ-PLG-05 amendments). All commits are ancestors of `origin/development` `1054041b5` (verified with `merge-base --is-ancestor`; run tree = `6fb11eca9`, fast-forward of that head).

| Commit | Content |
|---|---|
| `65ef1f196` (PR #680) | PT-FC1 merge: `NexusLoop(production_mode=)`, `AgentRouter` posture, host-task routing, store posture, sweep |
| `82068cf42`, `46627ae87` | FRZ-EXE-02 witness test (agent RuntimeContext construction), red-first merge |
| `e083aa45f`, `2f37d6b72` (PR #875) | amendment A4: STRICT plugin admission bound to installed files (FRZ-PLG-05) |
| `7f8c08c21`, `4e0fc256c` (PR #902), `d7c87f8c8`, `94f57c23e` (PR #936) | FC-1 test posture fixes under strict host admission |

Ticket `governance/tickets/T-IGX-043-A.md` lifecycle state: `implemented_pending_pt_q02` (independent audit PT-Q02 not claimed here).

## Test run

Revision `6fb11eca95792df302a5bea468a824ee09cda503` (origin/development `1054041b5` plus a docs-only fast-forward; clean worktree). No goal was open, so no `test-claim` was possible (`bad goal id`); one run, no `-n`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `uv run pytest tests/unit/architecture/test_rw_exe02_agent_runtime_context_construction.py tests/unit/architecture/test_rw_bnd05_runtime_context_construction.py tests/unit/architecture/test_fc1_router_and_loop_construction_gate.py tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py tests/unit/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py -q` | 0 | 57 passed, 0 failed (185 s) |

These are the FC-1 new test files (NT-FC1-xx, NT-BND-05-1) and the FRZ-EXE-02 witness named in the ticket test contract. The sweep proof (104 files) and regression slices R1-R5 were not re-run (broad scope, not required by the acceptance).

## Routed findings

None routed to this instance.

## Verdict

Met: change located on identified revisions, test run passes. This is not a PT-Q02 audit or FRZ promotion.
