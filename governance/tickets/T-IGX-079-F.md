# T-IGX-079-F — INTELLIGENCE-X W0-C roadmap dependency amendments (II-W0-06 preparation)

## Scope

Documentary preparation and authorized adoption batch for package **II-W0-06 — Roadmap dependency amendments** per [PLAN_T-IGX-079-F.md](plans/PLAN_T-IGX-079-F.md), [INTELLIGENCE-X-MASTER-PLAN.md](plans/INTELLIGENCE-X-MASTER-PLAN.md) §4.1, §4.2, and consolidated proposal [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md).

**W0-B preservation:** W0-B evidence, qualification records, R2 approval residuals, and `T-IGX-079-E` lifecycle remain unchanged by this preparation batch.

**Baseline publication:** W0-C contract @ `55002824dd62cd97b15c964b522a834241b04447`; preparation commit `6cc868f43eebcdfb74fa7e48038c53fc83dd5383` preserved on `development` ancestry.

**Functional scope (when approved for execution):** finite Foundation acceptance binding; preservation of mandatory AF predicates and Path B; EQO applicability decisions supplied externally; global roadmap registration with explicit quantifier exclusions; versioned SFX and SEF dependency overlays; II-FIND-11 reconciliation under separate authority; II-FIND-12 authoritative predecessor reconciliation; source-pinned before/after dependency graph; independent cycle validation; canonical documentary qualification; independent review and formal G6; operator closure; execution register reconciliation.

**Draft status:** **NOT EXECUTABLE** until `Approved:` line and digest-bound plan approval. Undefined normative write-set, required authority, or EQO applicability blocks execution.

## Plan digest

Plan digest: c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0

## Test contract

After Operator approval only:

```text
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/docs/check_docs_domain_pairs.py
uv run python -m scripts.governance.igx_gov ticket --profile smoke
```

Process-scoped PATH adjustment permitted when `uv` is not on default PATH.
**Preparation gates (plan_pending — Delta 1.1):**

```text
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-079-F.md --plan governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-F.md
uv run python scripts/docs/check_docs_domain_pairs.py
```


## Out of scope

Executable W1 qualification; product code (`intergrax/`, `agents/`, `applications/`); gate opening; actual Foundation S2/S3 satisfaction for W0-C documentary closure; EQO closure matrix edits; SFX approval restoration or T-IGX-070-C backdating; protected AF normative records; self-certification; formal G6 before qualified candidate publication.

## Lifecycle state

plan_pending

## Checkpoint

**II-W0-C-OPERATOR-CONDITIONAL-DIGEST-APPROVAL-01 (2026-12-04):** The Operator approved plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`, conditional on the affected-owner acceptances per proposal §9.5 rows 5–11 and the EQO classification acceptance (plan preconditions (a)–(b)). **Question (exact):** „Czy po uzyskaniu akceptacji właścicieli (§9.5, wiersze 5–11) zatwierdzasz digest `c89c189c…` planu PLAN_T-IGX-079-F?” **Operator statement (exact):** „Tak, zatwierdzam”. Source: Operator chat @ 2026-12-04. The approval line is deferred until the rows 5–11 owner acceptances and the EQO acceptance are recorded; it must then bind this same digest, or approval must be re-requested if the plan changes. No owner acceptance is obtained or claimed. Lifecycle `plan_pending`. Not executable.

**II-W0-C-PLAN-CORRECTION-BEFORE-APPROVAL-01 (2026-12-04):** Operator decision "fix first": PLAN_T-IGX-079-F corrected before digest approval. Four corrections: (1) §9.1 → §9.5 rows 5–11 (affected-owner acceptances); (2) authority order aligned with proposal §9.0.1 (owner acceptance before plan/Operator approval; Operator approval does not substitute for owner acceptance); (3) write-set row 7 added for the II-FIND-11/II-FIND-12 reconciliation record (ticket row renumbered to 8); (4) rows 2–4 (protected roadmap/master plans) formally authorized amendment per master plan line 450 (competent owner acceptance as the authorizing evidence). The review premise of a master-plan edit was not confirmed: the master plan is not in the write-set. Old plan digest `23a1c98dbc9ae0baa6a0d8e4c652943910642f70b983b5710497e24c51f7b5ff`; new plan digest `717351f6df53e1703787efbfefc8687cb71e24fd4bada1d8a2966fcaebff7ddf`. Proposal line ~1121 still cites the old digest (later rebind). Lifecycle `plan_pending`; no `Approved:` line; no owner acceptance obtained or claimed. Follow-up (T10 review): wording aligned; digest `717351f6df53e1703787efbfefc8687cb71e24fd4bada1d8a2966fcaebff7ddf` → `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`.

**II-W0-CROSS-ROADMAP-DEPENDENCY-RESOLUTION-01 (2026-11-30):** Cross-program dependency settlement @ preparation baseline `e9b638517076c70cfae381b65cd7b9102d7f4f86`. Record-only reconciliation per proposal §9.1.1; R2 digest `3cbe9efab492e966ea6a6ed137a13bba26c79fb54f555c215612e03b831eda4d`; **no** global PASS on W0B-R-*; Foundation S1 mechanically settled (manifest v1.2, §6.3–§6.5, §9.2–§9.3); **S2 not established**; `GATE-II-ENTRY` `NOT_REACHED`. Preconditions A–G: A satisfied; **B partial** (S1 mechanical settlement). Lifecycle **`plan_pending`**. Terminal: `W0_CROSS_ROADMAP_DEPENDENCIES_RESOLVED_S1_DEFINITION_READY_FOR_PLAN_APPROVAL`.

**II-W0-CONSOLIDATED-AUTHORITY-RESOLUTION-01 (2026-11-29):** Delta 1.4 — Operator decision `OD-II-W0-C-SCOPED-ADOPTION-01` recorded (architectural direction only). **Operator statement (exact):** „Zatwierdzam OD-II-W0-C-SCOPED-ADOPTION-01 dokładnie w przedstawionym zakresie. Autoryzuję skonsolidowane rozliczenie właściwych akceptacji domenowych i zależności W0-B/W0-C, z zachowaniem wszystkich wymienionych warunków i ograniczeń.” **Source:** Operator chat @ 2026-11-29. **Preconditions A–G:** A satisfied; B–G unresolved. Lifecycle **`plan_pending`**; plan blob/digest unchanged.

**II-W0-FINAL-AUTHORITY-AND-DEPENDENCY-SETTLEMENT-01 (2026-11-29):** Delta 1.3 — §6.5 foundation authority residual joins (manifest v1.2); §9 four-group authority packet (A–D); W0-B dispositions from `T-IGX-079-E` (no W0-B re-qualification); manifest witness `manifest_witness_1_2.py` recovered; P01/P03 PASS; P02 exit 1 expected; `plan_pending`; plan blob/digest unchanged.

**II-W0-C-FINAL-MANIFEST-REPRODUCIBILITY-AND-CONVERGENCE-01 (2026-11-29):** Delta 1.2 manifest reproducibility — C07 membership=2, C04/C20/C21 source_records, dual membership/unique accounting, independent mechanical witness in `.tmp/session/ii-w0-c-finite/`; `plan_pending`.

**II-W0-C-FINAL-REQUIREMENT-CONVERGENCE-01 (2026-11-29):** Reconciled §6.4 manifest bindings, EDER `reg_id`, C07 severity/impact split, membership accounting; P02 exit 1 expected; P03 ticket-only exit 0; foreign `development` commits preserved; `plan_pending`.

**II-W0-C-FINITE-BINDING-AND-AUTHORIZATION-READINESS-01 (2026-11-28):** Orchestrator EQO classification (10 REQUIRED / 12 SCOPED / 2 INHERITED / 1 NO_ADDITIONAL_GATE); per-row Foundation binding records; SFX approval reconciliation contract; finalized execution write-set and documentary oracles in plan. Finite SCOPED manifest §6.4; exact post-approval write-set; DAG contract §8.5; Group A/B authority packet §9.2–§9.3. Terminal preparation target `W0_C_FINITE_BINDING_AND_EXACT_EXECUTION_PLAN_PUBLISHED_FOR_COMPETENT_AUTHORITY`. No adoption execution; no `Approved:` line.
