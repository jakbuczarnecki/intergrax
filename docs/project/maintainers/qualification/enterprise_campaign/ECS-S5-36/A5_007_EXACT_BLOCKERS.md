# ECS-S5-36 - EQOA-A5-007: exact blockers for the remainder

**This record is not a disposition and not a pass.** An exact blocker is not a disposition (section 1.8). The A5-007
disposition is in `A5_007_DISPOSITION_RECORD.md` (completed requalification, scoped to `7b85af7ae`). The entries below
are what that disposition does not cover.

| # | Open part | Why it is open | Owner item |
|---|---|---|---|
| B1 | Counters 0 on the current or product-final revision | On later `development` (`16533be31`) one unscoped production path exists (`intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py`, `b7cc95a8b`, PR 1649); the unscoped-delta gate is expected red there. Not run by this item | ECS-S5-30 (classification), ECS-S5-31 (targeted replays and binding) |
| B2 | Replay of the 962-path window `4dc76c0ea..4cc2afcb9` | 951 paths have no evidence; 11 are named in executed records only; all UNKNOWN | ECS-S5-30 (classification), ECS-S5-31 or ECS-S6-01 per class |
| B3 | Counters 0 at FCS from an executed run (register EDER-F-0163 closure) | `7b85af7ae` is not FCS | ECS-S6-01 (joint qualification on one revision) and the ARCH-FREEZE FCS owner |
| B4 | Independent acceptance of the register closure | Not given for the register row | a separate verifier after B1 to B3 |
| B5 | Roadmap text correction | `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` line 574 states "six replay counters **0**" without a revision; the register cites it as "roadmap-L493". Allowed writes of this item exclude the roadmap | roadmap owner (doc change) after B1 |
| B6 | Non-vacuous `unresolved_replay_blockers` | 0 register rows, so 0 is vacuous | ECS-S5-30 or the gate owner; the gate is not changed here |
