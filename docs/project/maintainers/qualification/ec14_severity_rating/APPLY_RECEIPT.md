# EC-14 severity ratings: apply receipt

Package: `T-IGX-964-A` (mandate M-003), under decision D2 and the rubric [`SEVERITY_RATING_RUBRIC.md`](../enterprise_debt_register/SEVERITY_RATING_RUBRIC.md). This receipt closes nothing, grants no exception and changes no impact class, owner or limitation.

## 1. Counts

Shard rows: 682. Applied as `OWNER_RATED`: 645. Held for Operator confirmation: 25. Left unrated: 12.

| Severity | Register before | Register after |
|---|---|---|
| BLOCKER | 6 | 6 |
| HIGH | 14 | 14 |
| MEDIUM | 156 | 289 |
| LOW | 94 | 403 |
| INFO | 121 | 324 |
| UNRATED | 682 | 37 |

| Lifecycle | Before | After |
|---|---|---|
| INGESTED | 878 | 878 |
| TRIAGED | 195 | 195 |

Review overrides applied: D-0325 to HIGH, D-0354 and X-0008 to LOW, D-0206 to UNRATED; justifications replaced for X-0029 (escalation dropped) and D-0660 (severity unchanged, MEDIUM).

## 2. HIGH proposals awaiting Operator confirmation

These rows stay `UNRATED` in the register until confirmed. No `BLOCKER` was proposed.

| Row | Reason | Source |
|---|---|---|
| EDER-D-0046 | Multi-instance trust anchor and global first-writer unqualified; tenant isolation proof incomplete for multi-instance deployment. Overlaps D-0051; the agent platform runtime declares multi-instance unsupported at its current adapter tier | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:17` |
| EDER-D-0047 | Operator production auth profiles unqualified; no-auth-bypass control proven only at architecture scope | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:18` |
| EDER-D-0048 | Real provider sandboxes not qualified; isolation boundary unproven for those providers | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:19` |
| EDER-D-0049 | E2B/Modal/Daytona production qualification open; provider trust boundary unproven | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:20` |
| EDER-D-0051 | Global first-writer across instances unproven; idempotency can fail under multi-instance deployment. Overlaps D-0046; the agent platform runtime declares multi-instance unsupported at its current adapter tier | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:22` |
| EDER-D-0057 | Fail-closed on unsupported operator production configuration unproven for live profiles | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:28` |
| EDER-D-0059 | Zero production-only bypass is unproven for unqualified operator profiles | `shard_1.jsonl`; `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_PATH_B_DEFERRED_OBLIGATIONS.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:30` |
| EDER-D-0182 | Sandbox egress isolation was physically qualified only on Docker Desktop privileged Ubuntu; the mandatory isolation control is unproven on a production host. Not BLOCKER: no bypass shown. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:1983` |
| EDER-D-0185 | COMPAT-X closed while the live Redis behavioural matrix is freeze debt without an owner stage; idempotency/durability on the Redis path is unproven. Current code has a basic live Redis ledger test (flow, duplicate, invalid transition) but no schema-gate legacy/unknown matrix. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:425` |
| EDER-D-0190 | COMPAT-X-R2 persisted-schema closure leaves the live Redis behavioural matrix unrun with no owner stage; replay/durability on Redis unproven. Current code has a basic live Redis ledger test (flow, duplicate, invalid transition) but no schema-gate legacy/unknown matrix. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:439` |
| EDER-D-0191 | Idempotency schema gates for SQLite and Redis are static only, live Redis not run; the replay control is unproven on the Redis path. Current code has a basic live Redis ledger test (flow, duplicate, invalid transition) but no schema-gate legacy/unknown matrix. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:447` |
| EDER-D-0192 | Row 441 states the live Redis matrix is deferred for the universal idempotency schema gate; mandatory replay control unproven on Redis. Current code has a basic live Redis ledger test (flow, duplicate, invalid transition) but no schema-gate legacy/unknown matrix. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:441` |
| EDER-D-0274 | POSIX process-group ownership tests exist but skip on Windows and no workflow under .github runs them; ownership/termination of spawned execution stays unproven on POSIX. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:472` |
| EDER-D-0275 | No Windows job-object use exists in intergrax or tests at the current revision, so descendant termination after parent exit is still unproven. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:472` |
| EDER-D-0278 | POSIX PGID tests skip on Windows and there is no job-object implementation for Windows descendants; containment remains unproven. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2103` |
| EDER-D-0282 | Unproven entrypoints, legacy CREATE and the global bypass census are not certified, so a mandatory admission control is unproven across production entrypoints. Not re-verified against current code; later repairs are possible. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:481` |
| EDER-D-0287 | Exclusions include live DR, integrated overload E2E, terminal census and unqualified entrypoints; recovery and durability on production are unproven. No disaster-recovery test was found under tests at the current revision. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:482` |
| EDER-D-0289 | Live DR and unqualified entrypoints are excluded and non-hosted degraded=null means unknown health; recovery is unproven on those paths. No disaster-recovery test was found under tests at the current revision. | `shard_2.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2105` |
| EDER-D-0296 | P09-B leaves HTTP duplicate-POST cardinality, physical provider termination and full timeout/shutdown/recovery e2e unproven, so replay and recovery controls on the HTTP production path are unproven. Not BLOCKER: no observed loss or bypass, effects need duplicate or failure conditions. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2129` |
| EDER-D-0325 | Review override to HIGH (rater proposed MEDIUM): composite residual that contains the P09-B replay debt; recovery and live behaviour are partly unproven. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2130` |
| EDER-D-0364 | Legacy CREATE admission must deny unknown history, but implementation is blocked on a trusted history-evidence inventory; on an upgraded or restored store, replay protection for external CREATE is unenforced. Not BLOCKER: needs unknown or rolled-back history. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2123` |
| EDER-D-0366 | The anti-rollback trust anchor is not proven: after a store rollback or restore, a previously dispatched external CREATE can be admitted again with no independent evidence. Not BLOCKER: requires a rollback/restore condition. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2122` |
| EDER-D-0371 | No production HistoryContinuityAuthority wiring or CREATE gate predicate: the composition module exists but no production module imports it, so the history-continuity control is unenforced on the CREATE path. Not BLOCKER: harm needs a rollback/restore. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2124` |
| EDER-D-0395 | Anchor trust domain, global provider invocation store and cross-store continuity gates are unimplemented: rollback or multi-instance operation can lose replay protection for external CREATE. Not BLOCKER: requires rollback/restore or the not-yet-supported multi-instance target. | `shard_3.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:2121` |
| EDER-D-0447 | Checked in current code: durable tool-operation composition is wired only when INTERGRAX_TOOL_LIFE_DURABLE_WIRING_ENABLED is set and the topology is eligible (intergrax/applications/_shared/tool_life_host_bootstrap_wiring.py:19,31-34,58-61), and OD-R4-G-A07-PROD-ACTIVATE is OPEN / NOT AUTHORIZED, so durability and recovery are not in effect on a default production host. Not BLOCKER because an opt-in exists, the state is disclosed and no data loss is shown. | `shard_4.jsonl`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@258bbf6abb6fdbb92ef0185d058527fbb1e47f04:488` |

## 3. Decision D3: collective acceptance proposals

41 `EXCEPTION_CANDIDATE` rows now rated `INFO` or `LOW` with impact `NONE`. Proposals only: no exception is granted and no row changes disposition. Reopen conditions are the ones recorded in the register.

**R0** (default): Reopen if any cited evidence path changes after closure without a linked update row, or if the consistency check re-opens the row; or if the closing SHA is no longer an ancestor of the freeze candidate.

| Row | Severity | Source | Reopen condition |
|---|---|---|---|
| EDER-D-0100 | LOW | REGISTER_TOKEN | R0 |
| EDER-D-0108 | LOW | REGISTER_TOKEN | if a host readiness-probe pattern exists (register: DEFERRED unless host pattern exists) |
| EDER-D-0634 | INFO | OWNER_RATED | R0 |
| EDER-D-0635 | INFO | OWNER_RATED | R0 |
| EDER-D-0636 | INFO | OWNER_RATED | R0 |
| EDER-D-0637 | INFO | OWNER_RATED | R0 |
| EDER-D-0638 | INFO | OWNER_RATED | R0 |
| EDER-D-0639 | INFO | OWNER_RATED | R0 |
| EDER-D-0640 | INFO | OWNER_RATED | R0 |
| EDER-D-0643 | LOW | OWNER_RATED | R0 |
| EDER-D-0644 | INFO | OWNER_RATED | R0 |
| EDER-D-0645 | INFO | OWNER_RATED | R0 |
| EDER-D-0647 | LOW | REGISTER_TOKEN | R0 |
| EDER-D-0648 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0649 | INFO | OWNER_RATED | R0 |
| EDER-D-0651 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0652 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0653 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0654 | INFO | OWNER_RATED | maintain |
| EDER-D-0655 | INFO | OWNER_RATED | requal if signature changes |
| EDER-D-0656 | INFO | OWNER_RATED | EVOL-gated requal |
| EDER-D-0657 | INFO | OWNER_RATED | R0 |
| EDER-D-0658 | INFO | OWNER_RATED | R0 |
| EDER-D-0659 | INFO | OWNER_RATED | R0 |
| EDER-D-0664 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0666 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0667 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0673 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0674 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0675 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0677 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0679 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0680 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0690 | INFO | OWNER_RATED | R0 |
| EDER-D-0691 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0693 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0699 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0701 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0705 | INFO | REGISTER_TOKEN | R0 |
| EDER-D-0706 | INFO | REGISTER_TOKEN | R0 |
| EDER-F-0043 | INFO | AUDIT_FINDING | R0 |

## 4. Other rater escalation notes

37 rows below HIGH carry an `escalate` note in their shard file (possible impact-class or severity questions). Nothing was changed on their account beyond the rated severity:

EDER-D-0016 (shard 1), EDER-D-0073 (shard 1), EDER-D-0075 (shard 1), EDER-D-0132 (shard 1), EDER-D-0177 (shard 1), EDER-D-0178 (shard 1), EDER-D-0179 (shard 1), EDER-D-0254 (shard 2), EDER-D-0259 (shard 2), EDER-D-0264 (shard 2), EDER-D-0268 (shard 2), EDER-D-0269 (shard 2), EDER-D-0270 (shard 2), EDER-D-0297 (shard 3), EDER-D-0300 (shard 3), EDER-D-0301 (shard 3), EDER-D-0320 (shard 3), EDER-D-0323 (shard 3), EDER-D-0328 (shard 3), EDER-D-0329 (shard 3), EDER-D-0391 (shard 3), EDER-D-0398 (shard 3), EDER-D-0436 (shard 4), EDER-D-0440 (shard 4), EDER-D-0441 (shard 4), EDER-D-0539 (shard 5), EDER-D-0575 (shard 5), EDER-D-0578 (shard 5), EDER-D-0660 (shard 5), EDER-D-0779 (shard 6), EDER-N-0001 (shard 6), EDER-X-0004 (shard 6), EDER-X-0022 (shard 6), EDER-X-0024 (shard 6), EDER-X-0026 (shard 6), EDER-X-0028 (shard 6), EDER-X-0039 (shard 6).
