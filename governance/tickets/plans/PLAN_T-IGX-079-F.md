# T-IGX-079-F — II-W0-06-W0-C-DEPENDENCY-ADOPTION-PREPARATION-01

## Authority and purpose

Prepare and, after Operator approval, execute **documentary-only** II-W0-06 adoption per INTELLIGENCE-X master plan §4.1, §4.2 and package **II-W0-06 — Roadmap dependency amendments**. Reuse [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md) as the consolidated Foundation binding and reconciliation dossier.

**Preconditions:** Operator approval of this exact plan digest; affected-owner acceptances per proposal §9.1 rows 5–11; EQO orchestrator classification accepted by competent owners; no executable W1; W0-B preservation.

**Negative rules:** Do not invent EQO applicability; do not modify EQO canonical closure matrix; do not restore SFX `T-IGX-070-C` approval in preparation; do not require actual Foundation S2 satisfaction for W0-C documentary closure alone.

## Normative references (read-only unless listed in write-set)

- `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` §4.1, §4.2, II-W0-06 package, gates, §6 dependency graph
- `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`
- EQO normative criterion text: Cursor plan `eqo_closure_master_7499b85e.plan.md` §6 @ SHA-256 `a7b0c49d3bdd99dee863a304f26c853b07b0cbd1c26a2cbaf153c361c3511d5e`
- EC accounting: `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/C01_C25_ACCOUNTING.json` @ git blob `30b221f68d6c5f59cfc507362a0091932c936062`

## Preparation write-set (this batch)

| Path | Action |
| --- | --- |
| `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | Foundation binding, EQO classification, SFX reconciliation contract |
| `governance/tickets/T-IGX-079-F.md` | Ticket lifecycle and checkpoints |
| `governance/tickets/plans/PLAN_T-IGX-079-F.md` | This plan |

## Post-approval execution write-set (proposal — not authorized in preparation)

| # | Path | Role |
| --- | --- | --- |
| 1 | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | Versioned Foundation binding dossier (as amended by approval) |
| 2 | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | Global enterprise completion roadmap stage registration |
| 3 | `governance/tickets/plans/SFX-MASTER-PLAN.md` and/or `docs/project/maintainers/qualification/scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md` | SFX master plan or explicitly authorized versioned dependency overlay |
| 4 | `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` and/or `docs/project/maintainers/qualification/scenario_factory_x/r2/SFX_R2_SEF_CROSS_PROGRAM_AMENDMENT.md` | SEF master plan or authorized versioned dependency overlay |
| 5 | `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | SFX Wave 6 entry decision packet reconciliation |
| 6 | `governance/tickets/T-IGX-070-C.md` | Applicable SFX ticket reconciliation (**only** with separate explicit authority) |
| 7 | `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` | Intelligence execution register |
| 8 | `governance/tickets/T-IGX-079-F.md` | Ticket + canonical qualification records under `docs/project/maintainers/qualification/intelligence_x/` |

**Finalization residuals:** Before/after DAG artifact path not yet versioned (to be named in first post-approval plan revision); formal G6 dossier directory under `.tmp/proof/` only after candidate qualification — exact slug **pending** approval batch ID.

## Documentary acceptance oracles (execution phase)

- No new mandatory AF predecessor beyond approved finite Foundation binding.
- No new mandatory `SCENARIO-GATE` predecessor from Intelligence registration alone.
- No removal of existing unrelated mandatory predecessors.
- `SFX-P5+` requires **both** applicable entry conditions after adoption.
- Independent SEF engineering unchanged.
- `SCENARIO-READINESS-X` unchanged as authoritative predecessor set member.
- Historical plan digests and approval provenance preserved.
- Finite Foundation criteria **definition** approved (S1); actual criterion satisfaction **not** required for W0-C documentary closure alone.
- Before/after cross-program DAG mechanically acyclic.
- Zero product-code delta unless separately authorized.

## Formal lifecycle sequence (unchanged)

`plan_pending` → `Approved:` digest → execution commits → candidate qualification → independent review → `quality_gate` publication → `ready_for_audit` → formal G6 → operator closure.

**This preparation batch:** lifecycle remains **`plan_pending`**. No `Approved:` line. No effective normative adoption.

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

**II-W0-C-FINAL-FOUNDATION-BINDING-AND-PLAN-PUBLICATION-01:** EQO orchestrator classification materialized; RM499 46-row inventory preserved; SFX historical approval reconciliation **contract recorded**; execution write-set and oracles defined; ticket `plan_pending`; execution **NOT AUTHORIZED**; execution readiness **PREPARATION_COMPLETE_PENDING_OPERATOR_PLAN_APPROVAL**.