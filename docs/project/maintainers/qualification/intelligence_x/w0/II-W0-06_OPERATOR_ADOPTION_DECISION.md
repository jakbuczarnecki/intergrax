# II-W0-06 - Operator adoption decision

**Decision id:** OD-II-W0-06-ADOPTION-01
**Date:** 2026-12-13 (Operator, in chat)
**Package:** IIS-W0-06 / II-W0-06 (ticket `T-IGX-079-F`)
**Nature:** transcription of an Operator decision and record of its execution; not an approval by the writing agent.
**Not claimed:** II-W0-06 is not closed (independent G6 is pending), `EXIT-W0` is incomplete and `FOUNDATION-ACCEPTED` is not satisfied. This record is S1 plus adoption only; it is not S2 (actual satisfaction) and not S3 (gate use).

## 1. Question and answer (verbatim, English rendering)

Question: "Do you accept D-1..D-9 as recommended, also on behalf of the program owners?"

Operator answer: "Yes, as recommended."

The question presented the decisions of section 7 of the package below with the recommendation recorded there for each row. The Operator holds the owner roles ARCH-FREEZE, roadmap, EQO, SFX, SEF and governance for this decision. AM-10 is optional; the recommendation is to skip it, and it is skipped.

## 2. Package locator

| Item | Value |
|---|---|
| Package | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_ADOPTION_PACKAGE.md` and companion `II-W0-06_PROPOSED_AMENDMENTS.md`, merged as PROPOSED at `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d` (`a28cf1d2`, PR #1862) |
| Section | 7 of the package (decisions D-1..D-9); digests of section 5.2; DAG evidence of section 4 |
| Specification | `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, item IIS-W0-06 (read only) |

## 3. Decisions

Every row is adopted as recommended in section 7 of the package, except F-3 (inside D-5a), which is **PENDING** (the package gave no value for it). Ratifier column: the Operator, also acting as the named owner role(s).

| ID | Decision | Adopted outcome | Ratifier |
|---|---|---|---|
| D-1 | Foundation binding S1 | The 46 RM499 rows stay mandatory ARCH-FREEZE predicates; MEP-AF2 N1-N13 are bound by reference through `ARCH-FREEZE` = CLOSED (no explicit rows for N5-N13: derived from "bound by reference"; the Operator's answer did not name N5-N13 separately); `INTELLIGENCE-X` is outside both. Recorded separately from S2 in `II-W0-06_ARCH_FREEZE_OWNER_RECORD.md` (AM-13) | Operator, also acting as ARCH-FREEZE owner |
| D-2 | Roadmap registration of `INTELLIGENCE-X` and the quantifier exclusions | Ratified: the row is placed after `SCENARIO-GATE` (F-5) and the quantifier exclusions are in force (AM-01..AM-04). The Operator's authorization required by roadmap section 2.2 for a new canonical stage row is given by this decision | Operator, also acting as roadmap owner and ARCH-FREEZE owner |
| D-3a | Scoped or full EC evidence for `FOUNDATION-ACCEPTED` | Scoped (`EC-EVIDENCE-SCOPED`: the REQUIRED and SCOPED classes), not full `EC-CLOSURE`; full closure is not chosen | Operator, also acting as EQO owner |
| D-3 | C01-C25 classes, verdicts and the finite SCOPED manifest | Ratified on the committed criteria file `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` (`e60b65b1dd54`); manifest sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af`, bindings re-verified; FA-G-05 stays an open II-W0-05 residual. Recorded in `II-W0-06_EQO_EC_OWNER_RECORD.md` (AM-13) | Operator, also acting as EQO / Enterprise Campaign owner |
| D-4 | Additive gate `GATE-INTELLIGENCE-CONSUME` for the 37 units | Ratified (AM-05, AM-07, AM-08) | Operator, also acting as SFX owner |
| D-4a | SFX-U01, SFX-U28, SFX-U32 (F-1) | Each whole unit takes the additive gate; no split (the accepted unit structure is unchanged) | Operator, also acting as SFX owner |
| D-4b | The 11 units with both `GATE-SEF-CONSUME` and the additive gate (F-2) | Both external gates apply, as independent edges | Operator, also acting as SFX owner and SEF owner |
| D-5 | SEF scoped consumption | Ratified (AM-06, AM-11): `GATE-INTELLIGENCE-CONSUME` plus independent SEF engineering; no `GATE-SEF-CONSUME`, no SFX node; independent SEF engineering has no Intelligence prerequisite | Operator, also acting as SEF owner |
| D-5a | `C-SEF-01` vs `C-SEF-01..03` (F-3); SEF-X in the SCENARIO-GATE set (F-4) | **F-4 adopted as recommended:** `SEF-X` stays in the set (the conservative reading the package and its DAG check keep). **F-3: PENDING — Operator acting as SEF owner.** Options: (a) `C-SEF-01` as the SEF master plan names it; (b) `C-SEF-01..03` as the cross-program record and the `GATE-SEF-CONSUME` row of the SFX roadmap name it. Recommendation: (b), the stricter and conservative reading. The package gave no value for F-3, so none is adopted here; neither text is edited because of F-3 and AM-11 does not depend on it. The orchestrator puts F-3 to the Operator in the G6 package | Operator, also acting as roadmap owner (F-4); F-3 not ratified |

> **F-3 resolution note (added 2026-12-13, history above kept):** Resolved 2026-12-13 by OD-II-W0-06-G6-CLOSURE-01: `C-SEF-01..03`. The PENDING state recorded above was true at the time of this decision. Record: [II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md](II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md).
| D-6 | II-FIND-12 wording | Ratified: AM-09 applied ("required, not only"; `SFX-W3` annotated as a historical wave label). AM-10 skipped; the handoff `SFX_IMPLEMENTATION_HANDOFF.md` is not edited | Operator, also acting as roadmap owner and SFX owner |
| D-7 | II-FIND-11 reconciliation of `T-IGX-070-C` | Ratified as a separate batch after D-1..D-6 (AM-12). **Follow-up batch: not executed here**; it is a second PR, with the six-point contract of the package (no backdating, both digests `5b15f41e` and `7c039ad2` stay visible, before and after blob recorded, no other ticket touched). `governance/tickets/T-IGX-070-C.md` is unchanged by this PR | Operator, also acting as governance owner and SFX owner |
| D-8 | Re-ratification of R4-R11 on the rebased texts | R4-R11 (resolutions of `T-IGX-079-F`, 2026-12-04) are re-ratified on the rebased texts of the package. No independent reader is named by the Operator; the independent G6 of II-W0-06 stays pending | Operator |
| D-9 | Executing the adoption | Executed by this change: AM-01..AM-09 and AM-11 applied in the owners' documents (section 4); AM-13 owner records created; the capability register row updated (section 6). Adoption did not wait for `ARCH-FREEZE` closure; S2 and `FOUNDATION-ACCEPTED` (II-W0-07) do | Operator, then each owner role as above |

## 4. Amendments applied

Each target carries an `## Amendment log` row (version A1, 2026-12-13) that references this record. The text of every amendment is applied as written in `II-W0-06_PROPOSED_AMENDMENTS.md`; the mechanical part (every `amend` block) was applied first, alone, in commit `10444da23a472695756e7743891badc9c8e213f1`, and the notes, the log rows and the prose of AM-07 were added after it.

| AM | Target | Result |
|---|---|---|
| AM-01..AM-06 | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | applied (row after `SCENARIO-GATE`, ledger row, header and `ARCH-FREEZE` and `SCENARIO-GATE` quantifiers, SFX and SEF dependency text) |
| AM-07 | `docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md` | applied: gate record sentence (block); section 3.2 row `GATE-INTELLIGENCE-CONSUME`; section 3.4 retitled with the adoption record; SC-10 set to `CLOSED_ON_ADOPTION` on this owner record. `GATE-SFX-FULL` untouched |
| AM-08 | same file | `GATE-INTELLIGENCE-CONSUME` appended to the `External gate` row of the 37 units SFX-U01..SFX-U37 (rule `WHEN GATE-SFX-ENTRY`, 37 rows; SFX-U38 unchanged); `Historical` rows not edited |
| AM-09 | `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md` | applied |
| AM-10 | `SFX_IMPLEMENTATION_HANDOFF.md` | skipped (optional, recommendation) |
| AM-11 | `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | applied |
| AM-12 | `governance/tickets/T-IGX-070-C.md` | **not applied**: follow-up batch (second PR) |
| AM-13 | new owner records | `II-W0-06_ARCH_FREEZE_OWNER_RECORD.md`, `II-W0-06_EQO_EC_OWNER_RECORD.md`; the AF and EQO documents are not edited |

Adoption consequences (factual updates of statements that said "not adopted / not a gate"; no other status is changed; each edited text references this record): the INTELLIGENCE-X row status cell of the global roadmap (`PLANNED / NOT_ADOPTED` to `PLANNED / ADOPTED (execution not started)`); the SFX roadmap section 3.3 row, the paragraph after it, section 3.4 and the `Resolving decision` cell of SC-10; `SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md` (R8 row, PROP-SFX-ROADMAP-01 row and the formal-adoption row), `SCENARIO_FACTORY_PROGRESS_REGISTER.md` (adoption note) and `SCENARIO_FACTORY_SOURCE_REGISTER.md` (the `T-IGX-079-F` row); capability register lines `Active batch` and `Ticket refs`.

Not edited: `INTELLIGENCE-X-MASTER-PLAN.md`, `SFX-MASTER-PLAN.md`, the R1/R2 records, the AF and EQO documents, the delivery specification. No historical approval, ledger status or digest binding is changed.

## 5. Digests and the DAG check

Source drift check before editing: the blob and sha256-16 of each of the four targets equalled the "before" of package section 5.2 (`450c54a22b19`, `43de946b31f2`, `17c47bb46341`, `2bb03394ad2f`); no drift.

Method: `II-W0-06_dag_check_amended.py.txt` (new; sha256 `73625290b72b657277e08429d5d77665fef6f63864960072207c489d833cd092`) first requires the sha256 of the unchanged `II-W0-06_dag_check.py.txt` to equal `7328217d106a37205f7310a63853c8ea7323eb307a52eefa6a85da229d87439f` (it stops otherwise) and loads its functions, so the figures of package section 4.2 and `--verify-record` stay valid. BEFORE graph: the five sources as git blobs at `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`. EXPECTED graph and texts: those blobs with the `amend` blocks applied in memory; the in-memory text of each target is written to `<dir>/in_memory/`. ACTUAL graph: the amended documents of this change. The check also requires that each amended document equals its in-memory text except in declared regions (the appended `## Amendment log` section, the AM-07 prose and section 3.4 / 3.3 / SC-10 consistency edits of the SFX roadmap, the status cell of the INTELLIGENCE-X row); any other difference fails the check (a one-character change in a target was shown to fail it). The original script cannot run on amended sources by design (it stops at `AM-02`, count 0).

Reproduction (from the repository root, base commit and working tree of this change, no other commit needed): `python -I docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_dag_check_amended.py.txt <dir>`. `--mechanical <REV>` is optional and only adds a comparison with the blobs of that commit (`10444da23a472695756e7743891badc9c8e213f1`, the commit that held the mechanical application alone); without it nothing depends on that commit. Result file: `II-W0-06_amended_check_result.json` (sha256 `c30717595bc34123cc53c988a74b756739f5ee3ae90b7c205f6602a9d4220970`; it records the in-memory and final blobs).

| Check | Result |
|---|---|
| Before graph | 280 nodes, 783 edges, acyclic |
| Actual after graph (parsed from the amended documents) | 305 nodes, 848 edges, acyclic |
| Actual equals the package after graph (expected) | true |
| Added edges / removed edges | 65 / 0; the added set equals the declared `edges` block of the package |
| Oracles (N-1..N-10, P-1..P-7) | all true |
| In-memory blob and sha256-16 equal package section 5.2 "after if applied" | true for all four documents |
| Differences final vs in-memory outside declared regions | none |
| `ok` | true |

Blobs (`git hash-object`, first 12 characters). "In-memory = package 5.2 after" is the text after applying the blocks to the base blobs (also the blob of commit `10444da23`); "Final" is the blob in this PR after the log rows, the AM-07 prose and the adoption consequences.

| Document | Base (before) | In-memory = package 5.2 after | Final in this PR |
|---|---|---|---|
| `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `450c54a22b19` | `ac920d25aae0` | `0b5dc048507e` |
| `SCENARIO_FACTORY_ROADMAP.md` | `43de946b31f2` | `4498dd4c0536` | `ecf3eeb085d9` |
| `SFX_WAVE6_ENTRY_DECISION_PACKET.md` | `17c47bb46341` | `a31984ec52e7` | `ca855dc93e37` |
| `ASF-SEF-MASTER-PLAN.md` | `2bb03394ad2f` | `1ad04b09f5f4` | `0064690520fb` |

## 6. Register and limits

- `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`: row II-W0-06 is `adopted, pending independent G6`; the row stays Open. `EXIT-W0` stays incomplete, `FOUNDATION-ACCEPTED` stays unsatisfied, `GATE-INTELLIGENCE-CONSUME` and every `GATE-II-*` stay `NOT_REACHED`.
- Pending: AM-12 (II-FIND-11, `T-IGX-070-C`) as a separate batch; independent G6 of II-W0-06; S2 evidence after `ARCH-FREEZE` closure; `FOUNDATION-ACCEPTED` (II-W0-07).
- Protected paths: `governance/merge_policy/protected_paths.yaml` was checked for every path changed here (documentation, records, a check script and a plan under `governance/tickets/plans/`); the paths are documentation, records, a check script and a plan under `governance/tickets/plans/`, plus `SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`, which the policy lists as an `elevated` decision register (check `decisions`: only execution status and notes of a made decision are agent-recorded). Its three edits are factual notes of the D-9 adoption (no decision is accepted, lowered or re-opened); the merge guard decides whether that check recognizes them.
