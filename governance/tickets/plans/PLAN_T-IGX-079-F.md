# T-IGX-079-F — II-W0-06-W0-C-DEPENDENCY-ADOPTION-PREPARATION-01

## Authority and purpose

Prepare and, after Operator approval, execute **documentary-only** II-W0-06 adoption per INTELLIGENCE-X master plan §4.1, §4.2 and package **II-W0-06 — Roadmap dependency amendments**. Reuse [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md) as the consolidated contract; do not regenerate it.

**Preconditions:** Operator approval of this exact plan digest; affected-owner acceptances per proposal §9.1 rows 5–11; EQO applicability table supplied by competent external authority; no executable W1; W0-B preservation.

**Negative rules:** Do not invent EQO applicability; do not modify EQO canonical closure matrix; do not restore SFX `T-IGX-070-C` approval; do not require actual Foundation S2 satisfaction for W0-C documentary closure alone.

## Normative references (read-only unless listed in write-set)

- `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` §4.1, §4.2, II-W0-06 package, gates, §6 dependency graph
- `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`
- EQO normative criterion text: Cursor plan `eqo_closure_master_7499b85e.plan.md` §6 (via `EQO_MASTER_COMPLETION_PLAN.md` index)
- EC accounting: `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/C01_C25_ACCOUNTING.json`

## Preparation write-set (this batch)

| Path | Action |
| --- | --- |
| `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | §9 authority sequence correction only until broader approval |
| `governance/tickets/T-IGX-079-F.md` | Ticket lifecycle and checkpoints |
| `governance/tickets/plans/PLAN_T-IGX-079-F.md` | This plan |

Post-approval execution write-set (not authorized in preparation): versioned SFX/SEF overlays, global roadmap stage registration, Foundation binding manifest amendments, before/after DAG artifacts — exact paths to be enumerated in a plan revision after rows 5–11 authority completes.

## Execution contract (after approval only)

1. Bind approved Foundation definition (S1) to finite §4.1 criteria with evidence locators (predicate vs satisfaction separated).
2. Apply authorized EQO applicability rows without re-running EQO qualification.
3. Publish owner-approved dependency overlays and roadmap registration per approved tables.
4. Reconcile II-FIND-11 and II-FIND-12 under separate required authority without backdating.
5. Produce source-pinned before/after DAG and acyclic validation record.
6. Run candidate-bound qualification; then independent pre-publication review; then `quality_gate` publication; then `ready_for_audit`; then formal G6.

## Qualification contract (after approval)

| Step | Command / check | Pass criterion |
| --- | --- | --- |
| Q01 | `plan_digest.py` on this plan | Matches ticket digest |
| Q02 | `verify_plan_approval.py` | Exit 0 after `Approved:` |
| Q03 | `verify_ticket_lifecycle.py` | Lifecycle legal |
| Q04 | Proposal §8.4 cycle + §10 checks | PASS recorded |
| Q05 | `git diff --check` on write-set | Exit 0 |
| Q06 | `igx_gov ticket --profile smoke` | Exit 0 |
| Q07 | Product path diff | Zero changes under `intergrax/`, `agents/`, `applications/` unless separately authorized |

## Rollback

Revert commits under `Ref: governance/tickets/T-IGX-079-F.md` on `development`; preserve W0-B and protected normative blobs.

## Preparation record

**II-W0-C-FINAL-SOURCE-AND-EXECUTION-READINESS-01:** Ticket and plan at `plan_pending`; proposal §9 sequence corrected; execution **NOT AUTHORIZED**.