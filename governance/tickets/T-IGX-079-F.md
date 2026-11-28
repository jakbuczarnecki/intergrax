# T-IGX-079-F — INTELLIGENCE-X W0-C roadmap dependency amendments (II-W0-06 preparation)

## Scope

Documentary preparation and authorized adoption batch for package **II-W0-06 — Roadmap dependency amendments** per [PLAN_T-IGX-079-F.md](plans/PLAN_T-IGX-079-F.md), [INTELLIGENCE-X-MASTER-PLAN.md](plans/INTELLIGENCE-X-MASTER-PLAN.md) §4.1, §4.2, and consolidated proposal [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md).

**W0-B preservation:** W0-B evidence, qualification records, R2 approval residuals, and `T-IGX-079-E` lifecycle remain unchanged by this preparation batch.

**Baseline publication:** W0-C contract @ `55002824dd62cd97b15c964b522a834241b04447`; proposal blob `16719098f3c3a0eb5e894a2da8be486eb224d8e5`.

**Functional scope (when approved for execution):** finite Foundation acceptance binding; preservation of mandatory AF predicates and Path B; EQO applicability decisions supplied externally; global roadmap registration with explicit quantifier exclusions; versioned SFX and SEF dependency overlays; II-FIND-11 reconciliation under separate authority; II-FIND-12 authoritative predecessor reconciliation; source-pinned before/after dependency graph; independent cycle validation; canonical documentary qualification; independent review and formal G6; operator closure; execution register reconciliation.

**Draft status:** **NOT EXECUTABLE** until `Approved:` line and digest-bound plan approval. Undefined normative write-set, required authority, or EQO applicability blocks execution.

## Plan digest

Plan digest: 6a8889232c1a61d392555856c37fe36b25b9fba4bd2ef49993456cfbae52d817

## Test contract

After Operator approval only:

```text
uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-079-F.md
uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-079-F.md
uv run python scripts/governance/verify_plan_approval.py governance/tickets/plans/PLAN_T-IGX-079-F.md governance/tickets/T-IGX-079-F.md
uv run python -m scripts.governance.igx_gov ticket --profile smoke
```

Process-scoped PATH adjustment permitted when `uv` is not on default PATH.

## Out of scope

Executable W1 qualification; product code (`intergrax/`, `agents/`, `applications/`); gate opening; actual Foundation S2/S3 satisfaction for W0-C documentary closure; EQO closure matrix edits; SFX approval restoration or T-IGX-070-C backdating; protected AF normative records; self-certification; formal G6 before qualified candidate publication.

## Lifecycle state

plan_pending

## Checkpoint

**II-W0-C-FINAL-SOURCE-AND-EXECUTION-READINESS-01 (2026-11-28):** Mechanical source recovery (EQO Cursor plan, EC accounting), SFX historical approval evidence comparison, §9 authority-sequence correction in W0-C proposal, dedicated ticket scaffold. No adoption execution; no `Approved:` line.