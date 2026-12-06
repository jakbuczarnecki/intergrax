# T-IGX-079-F — II-W0-06-W0-C-FINAL-REQUIREMENT-CONVERGENCE-01

## Authority and purpose

Prepare and, after Operator approval, execute **documentary-only** II-W0-06 adoption per INTELLIGENCE-X master plan §4.1, §4.2 and package **II-W0-06 — Roadmap dependency amendments**. Reuse [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md) as the consolidated Foundation binding and reconciliation dossier.

**Preconditions (authority order; none of these is obtained or claimed in this preparation batch):** (a) affected-owner acceptances per proposal §9.5 rows 5–11, obtained **before** plan approval (proposal §9.0.1 step 3 precedes step 4); owner acceptance as recorded per §9.5 — Operator co-decisions on rows 5–6 do not replace owner verdicts; (b) EQO orchestrator classification accepted by competent owners; (c) then Operator approval of this exact plan digest; (d) write-set rows 2–4 (protected roadmap and master plans) require formally authorized amendment per master plan line 450 (competent owner acceptance as the authorizing evidence) before they are edited, and row 7 is created only under the separate SFX/governance/roadmap authority named in that row; (e) no executable W1; W0-B preservation.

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

## Post-approval execution write-set (exact — no alternatives)

| # | Path | Role |
| --- | --- | --- |
| 1 | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | Versioned Foundation binding dossier |
| 2 | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | Global enterprise completion roadmap stage registration |
| 3 | `governance/tickets/plans/SFX-MASTER-PLAN.md` | Versioned SFX dependency overlay (additive; preserve history) |
| 4 | `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | Versioned SEF dependency overlay (additive; preserve history) |
| 5 | `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | SFX Wave 6 entry decision packet reconciliation |
| 6 | `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` | Intelligence execution register |
| 7 | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_FIND11_FIND12_RECONCILIATION_RECORD.md` | II-FIND-11/II-FIND-12 reconciliation record; created only at execution under separate SFX/governance/roadmap authority; no backdating; T-IGX-070-C untouched |
| 8 | `governance/tickets/T-IGX-079-F.md` | Ticket lifecycle + qualification record binding |

Rows 2–4 are protected targets requiring authorized amendment per precondition (d).

**Conditional path (separate SFX/governance authority — not in batch 01 write-set):** `governance/tickets/T-IGX-070-C.md` (II-FIND-11). Do not modify in preparation; do not restore approval.

**DAG evidence location:** proposal §8.5 + §8.1–§8.4 graph. Full cross-program mechanical validation runs only on post-approval candidate.

**Formal G6 dossier:** `.tmp/proof/<approval-batch-id>/` after candidate qualification — slug pending authorized adoption batch ID.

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

## Formal lifecycle sequence (aligned with proposal §9.0.1)

`plan_pending` (current; source recovery and scope definition done per §9.0.1 steps 1-2) → owner acceptances (§9.5 rows 5–11) → Operator `Approved:` digest → execution commits → candidate qualification → independent review → `quality_gate` publication → `ready_for_audit` → formal G6 → operator closure.

Operator approval does not substitute for owner acceptance.

**This preparation batch:** lifecycle remains **`plan_pending`**. No `Approved:` line. No effective normative adoption.

## Execution contract (after approval only)

1. Bind approved Foundation definition (S1) to finite §4.1 criteria with evidence locators (predicate vs satisfaction separated).
2. Apply authorized EQO applicability rows without re-running EQO qualification.
3. Publish owner-approved dependency overlays and roadmap registration per approved tables.
4. Reconcile II-FIND-11 and II-FIND-12 under separate required authority without backdating; record at write-set row 7.
5. Produce source-pinned before/after DAG and acyclic validation record.
6. Run candidate-bound qualification; then independent pre-publication review; then `quality_gate` publication; then `ready_for_audit`; then formal G6.

## Qualification contract

### Preparation (this batch)

| Step | Command | Pass criterion |
| --- | --- | --- |
| P01 | `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-F.md` | Digest recorded in ticket |
| P02 | `uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md` | **Exit 1** — missing `Approved:`; not approval PASS |
| P03 | `uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-F.md` | **Exit 0** — ticket lifecycle only (no `--plan` while `plan_pending`) |
| P04 | `uv run python scripts/docs/check_docs_domain_pairs.py` | Exit 0 |
| P05 | `git diff --check` on preparation write-set | Exit 0 |

### Future execution (after `Approved:` only)

| Step | Command / check | Pass criterion |
| --- | --- | --- |
| Q01 | `plan_digest.py` | Matches ticket digest |
| Q02 | `verify_plan_approval.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md` | Exit 0 |
| Q03 | `verify_ticket_lifecycle.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md` | Lifecycle legal |
| Q04 | Proposal §6.4 finite populations + §8.5 DAG + §9 decisions | 25/25 criteria; no unsupported exclusions; competent authority recorded |
| Q05 | Mandatory AF / Path B preservation oracles | RM499 + Path B unchanged |
| Q06 | Before/after predecessor sets + mechanical cycle validation | Cross-program DAG acyclic |
| Q07 | Exact execution write-set paths only | No extra tracked paths |
| Q08 | `git diff --check` on adoption write-set | Exit 0 |
| Q09 | `uv run python -m scripts.governance.igx_gov ticket --profile smoke` | Exit 0 |
| Q10 | Product path diff | Zero under `intergrax/`, `agents/`, `applications/` unless separately authorized |

## Rollback

Revert commits under `Ref: governance/tickets/T-IGX-079-F.md` on `development`; preserve W0-B and protected normative blobs.

## Preparation record

**II-W0-C-FINITE-BINDING-AND-AUTHORIZATION-READINESS-01:** EQO orchestrator classification materialized; RM499 46-row inventory preserved; SFX historical approval reconciliation **contract recorded**; execution write-set and oracles defined; ticket `plan_pending`; execution **NOT AUTHORIZED**; finite manifest §6.4 embedded; exact write-set frozen; execution readiness **PREPARATION_CANDIDATE_PENDING_OPERATOR_PLAN_APPROVAL**.

**Correction II-W0-C-PLAN-CORRECTION-BEFORE-APPROVAL-01 (2026-12-04):** Operator "fix first": §9.1 → §9.5 rows 5–11; authority order aligned with proposal §9.0.1; write-set row 7 added (II-FIND-11/12 record; ticket row renumbered to 8); rows 2–4 formally authorized amendment per master plan line 450 (competent owner acceptance as the authorizing evidence). Lifecycle remains `plan_pending`; no `Approved:` line; no owner acceptance obtained or claimed.
