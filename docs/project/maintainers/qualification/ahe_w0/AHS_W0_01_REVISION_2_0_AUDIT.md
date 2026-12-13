# AHS-W0-01: independent architect audit of roadmap revision 2.0

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-01; contracts C-AUD, C-DEC, C-DOC; evidence V-AUD; H6, H7, H8).

Companion record: `AHS_W0_01_DECISION_PACKAGE.md` (dispositions C-1..C-8, acceptance options; every decision field PENDING).

## Revision and independence

- Audited revision: `origin/development` = `abe5e85afc7c00070da2d39d469d6832adc6b7b9` (branch `ahs-w0-01-rev2-audit`, created with `git checkout -b ahs-w0-01-rev2-audit origin/development` after `git fetch origin development`). All line numbers and counts below are at this SHA.
- Audited documents:
  - RM 2.0: `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (header: Revision 2.0, 463 lines; last changed by #1046 `3cc022498`, moved by #1344 `362395718`).
  - AHE-A: `docs/project/architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (header: **Revision 1.3**, 1097 lines; see F-1).
- Checked against: PS `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md`; AS `docs/project/architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md`; AHI-A `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md`; AHI-P `docs/project/maintainers/plans/ADAPTIVE_HARNESS_INTELLIGENCE.md`. Supporting reads: TR (`AHE_REQUIREMENTS_TRACEABILITY.md`), REG, HIST, `governance/tickets/plans/PLAN_T-IGX-105-A.md`, `coordination/adaptive-harness-evolution/`, `intergrax/runtime/adaptive/agent_design_search/contracts.py`.
- The auditor is an agent session (worktree agent `agent-ab7473c116dd682de`). It produced none of the audited documents, none of the checked sources, and wrote only the two files under `docs/project/maintainers/qualification/ahe_w0/`. Producer and auditor cannot be separated by git (one author account for every commit); "independent" here means: this file's own text says the auditor did not produce the audited material, and no producer authored this file. The auditor cannot attest what other agent sessions or the Operator did before this session started.
- This report records no acceptance, no disposition and no status change. Corrections belong to the document owners and are only proposed.

## Verdict

**RM 2.0: PASS_WITH_FINDINGS.** **AHE-A: PASS_WITH_FINDINGS.** No Critical or High finding. Three Medium or Low findings need an owner action before the document pair can be called consistent (F-1, F-3, F-4); none changes a requirement.

- RM 2.0 adds no requirement beyond the recorded sources, with the unmapped exceptions of F-2 and the authority gap of F-3.
- AHE-A has no revision 2.0. It is revision 1.3 and the audit treats it as the architecture in force (F-1).
- AHI-ADAS-00.1..00.6 remain satisfied (confirmation table below).

## H6: no revision 1.3 acceptance is cited as acceptance of 2.0

This audit does not cite OD-AHE-01 (2026-11-27), AHE-W0-IQ-01 (audited SHA `1d0181051fa034b5f45101755002e48f5dc35715`), AHE-G0 `ACCEPTED_WITH_HISTORICAL_WAIVER` or the AHE-A acceptance register as acceptance of RM 2.0. Each of them names revision 1.3 (RM line 12; AHE-A lines 14–22; REG §1 AHE-W0-01 "Revision 2.0 not audited"; REG §2 "revision 1.3"). They are read only as history. Whether a revision 1.3 record carries over to any 2.0 text is a decision for the deciding authority (decision package, D-ACC).

## Method

Own derivation, no reuse of earlier qualification verdicts:

- RM 2.0 read in full (463 lines); AHE-A read at the sections the RM cites (acceptance register, §5.2–§5.5, §5.10–§5.12, §5.17–§5.19, §5.24, §5.25, §5.28, §5.30, §5.31) and its 31-section index.
- RM 1.3 recovered with `git show 3cc022498^:<path>`; package table rows diffed against RM 2.0 (sorted `AHE-Wn-nn` rows).
- Counts recomputed: waves 9, packages 44 (3+5+5+4+5+5+6+6+5), gates 8, invariants 12 (verbatim equal to AHE-A §5.10), vectors 8 (AHE-A §5.3), W1 negative witnesses 10 (AHE-A §5.30).
- Per-phase obligation ids counted in AS §30 and PS (script-free `grep -c`), enum values read in `contracts.py` (`AgentCandidateStatus`, line 320), bundle fields read (`AgentCandidateEvidenceBundle`, line 1899).
- Link check: own throwaway script (not committed) over markdown links outside code fences in the audited and source documents; plus the repository doc-pair check.

## Per-section verdict: RM 2.0

| RM section | Verdict | Basis |
|---|---|---|
| Header, status, scope paragraph | PASS | States 2.0 awaits audit and that OD-AHE-01 and AHE-W0-IQ-01 do not extend to 2.0 (lines 4, 12). Architecture is named as revision 1.3 (line 5): honest, see F-1. |
| §1 Mission, §2.1 vectors, §2.2 lifecycle, §2.4 surfaces | PASS | Equal to AHE-A §5.1, §5.3, §5.4, §5.5 in substance (8 vectors, 16-step lifecycle with the same order, 7 admitted and 6 excluded surfaces). |
| §2.3 Five separate states | PASS_WITH_FINDINGS | F-2: no source section and no TR row; reads consistent with AHE-A §5.4 and §5.10 item 6. |
| §3 Exclusions | PASS | Matches AHE-A §5.2, §5.5, §5.10, §5.15; X-1/X-2 reading of AHI-ADAS-60 and 80 is consistent with PS (optional rows). |
| §4 Canonical sources | PASS | All links resolve; the files named in the last row exist (`PLAN_T-IGX-093-A.md`, `PLAN_T-IGX-105-A.md`, `coordination/adaptive-harness-evolution/0004-…`, `0005-…`). Defers contradictions to TR §9 (C-1..C-8) without resolving them: correct. |
| §5 Invariants | PASS | 12 invariants plus 9 supplementary rules; equal to AHE-A §5.10 and §5.4 rules. |
| §6 Responsibility boundaries | PASS | 11 rows; the 8 OD-AHE-02 domains of AHE-A §5.18 and the 12 owner concerns of §5.2 are covered. No row grants AHE a competing authority. |
| §7.1–§7.3 Scope, archive, execution and resources | PASS | Equal to AHE-A §5.22, §5.23, §5.25, §5.27; names `RunBudget` as per-execution only (AHE-A §5.25). |
| §7.4 Experience | PASS | Equal to AHE-A §5.8 field list (11 items). |
| §7.5 ADAS hooks and events | PASS_WITH_FINDINGS | F-5: delegates field lists to AS while AS §30 and PS number the 50.x tasks differently (C-1). |
| §7.6 Promotion integrity obligations | PASS | The three obligation ids exist in AHI-P (lines 123, 133, 143) and AHE-A §5.12. |
| §7.7 Qualification levels | PASS | Consistent with AHE-A §5.24 final paragraph (configuration-only is not AHI-ADAS-20). |
| §8 Program inventory | PASS | 44 packages, 9 waves, arithmetic correct. |
| §9 W0 | PASS | W0-01 acceptance row differs from 1.3 only by the dropped word "pending" (confirmed by diff); TR §8 states it. |
| §9 W1 | PASS | Binding detail equal to AHE-A §5.19, §5.24, §5.25, §5.28–§5.30; ten negatives, selection rules 1–8, two root executions, one candidate. Preserved AHE-0004/0005 behaviour traces to the two SPEC/REPORT files that exist. |
| §9 W2 | PASS_WITH_FINDINGS | F-3: D-1′ is binding in RM, but its only recorded adoption is a coordinating-session choice under a planning instruction that records "no authority". Limits (3 candidates, 4 roots, width 2, {1,2,4}) equal `PLAN_T-IGX-105-A.md` §1 and D-4. |
| §9 W3–W8 | PASS | Package rows identical to 1.3 (diff); binding detail refers to sources without numeric thresholds, as stated. W7 pilot is labelled proposal only. |
| §10 Dependencies | PASS | States the W2 staging of §14.1 correctly; authorizes nothing. |
| §11 Evidence requirements | PASS | Six statuses equal AHE-A §5.31. |
| §12 Wave exits | PASS | Extended only with items already in HIST (TR §8). Not independently re-derived for W3–W8 (no change from 1.3). |
| §13 Gates | PASS | 8 gates. Status deliberately absent (REG §2). |
| §14 Operator decisions | PASS_WITH_FINDINGS | §14.1 rows trace to HIST; F-3 applies to the W2 row. §14.2 reservations are consistent with H14. |
| §15 Closure | PASS | Restates §11–§13; no new criterion (TR §8). |

## Per-section verdict: AHE-A (revision 1.3 in force)

| AHE-A section | Verdict | Basis |
|---|---|---|
| Header and acceptance register | PASS_WITH_FINDINGS | F-1: revision 1.3, status `W0_CLOSED`, every record names 1.3; nothing in it covers 2.0 or states that the RM moved to 2.0. |
| §5.1–§5.5 | PASS | Match RM §1–§2 (see above). Ownership table complete (§5.2). |
| §5.6–§5.9 | PASS | Consistent with RM §7.3, §7.4, §9 W2–W5; no conflict with AS or PS found. |
| §5.10–§5.12 | PASS_WITH_FINDINGS | §5.11 repeats "ADAS remains a planned capability" next to the LAB-subset sentence: the C-6 wording, here consistent with AHI-A:758. Not a new contradiction. |
| §5.13–§5.16 | PASS | 23 reuse entries (AHE-R01..R23) present; pinned at `a4ff0130` (separate from the audited SHA). Existence of every anchor path at the audited SHA was not re-verified (not an RM claim). |
| §5.17 Contract vocabulary | PASS_WITH_FINDINGS | F-6 (Info): 16 of 17 names are in AS; `AgentDesignSearchPolicy` is in PS 40.3 and the code (`search_policy.py:48`), not in AS. |
| §5.18 Boundaries | PASS | Equal to RM §6; says no other program has signed (correct). |
| §5.19–§5.21, §5.24–§5.29 | PASS | W1 loop, gate list (12 rejections), limits, selection rules (8) coherent with RM §9 W1 and with `contracts.py` (`SearchSelectionOutcome` has exactly the three outcomes). |
| §5.22, §5.23 | PASS | Consistent with RM §7.1, §7.2. |
| §5.30 Witness | PASS | One positive path and exactly ten negatives; RM §9 states the same. |
| §5.31 Status vocabulary | PASS | Six statuses; RM §11 equal. |

## Findings

| ID | Severity | Where | Finding | Proposed owner action (not made here) |
|---|---|---|---|---|
| F-1 | Medium | AHE-A header and register; RM line 5; spec RC-3 | AHE-A is revision 1.3, status `W0_CLOSED`. RM 2.0 names it as "revision 1.3" and AWAITING AUDIT. The specification (RC-3) speaks of "roadmap and architecture revision 2.0"; no architecture 2.0 exists. A reader of AHE-A alone sees W0 closed and nothing about 2.0. | Architecture owner: add a one-line pointer in the AHE-A register that RM 2.0 is pending audit and that AHE-A §5.1–§5.31 is the unchanged architecture it references (status-only note, no revision bump, as done on 2026-12-04). Specification owner: correct RC-3 wording (see D-ACC note). |
| F-2 | Low | RM §2.3 vs §2.2; TR §2, §8 | "Five separate states" has no AHE-A section and no TR row; TR §8 says §2 adds nothing new. The text lists "selected candidate" as "not a lifecycle state" while §2.2 has "selection or abstention" as a lifecycle step (the intended meaning is: not a candidate status, cf. `SearchSelectionOutcome`). | RM owner: cite AHE-A §5.4 and §5.10 item 6 as the source of §2.3, add the TR row, reword "lifecycle state" to "candidate status". |
| F-3 | Medium | RM §9 W2 "Admitted surfaces (D-1′)", §14.1 last paragraph; HIST OP-5 row | RM makes D-1′ (`merge_strategy`, `max_parallel_nodes` ∈ {1,2,4}) a binding product limit. The Operator's D-1 named a prompt or instruction reference field. D-1′ was adopted by the coordinating session under OP-5, which HIST records as "Adopted defaults grant no authority" (HIST line 636; `PLAN_T-IGX-105-A.md` §1.3). RM §14.1 exempts D-1′ from that sentence without citing an Operator ratification. I found none in HIST, REG or TR. The Operator's 2026-12-07 "implement W2" (REG) is a sequencing answer, not a D-1′ ratification. | Operator: ratify or replace D-1′ in a recorded decision, or RM owner relabels D-1′ as an adopted planning default. Decision package item D-F3. |
| F-4 | Low | TR header line 8 (EP path) | TR names `governance/tickets/plans/AHE_ROADMAP_EXECUTION_PLAN.md`; that file is absent. It exists at `agent-env/plans/archive/AHE_ROADMAP_EXECUTION_PLAN.md`. TR is the mapping RM §4 relies on. | TR owner: correct the path. |
| F-5 | Low | RM §7.5 | Event fields and hook list are delegated to AS, while AS §30 lists 7 tasks for phase 50 and PS 50.1–50.8 lists 8 with its own event field list (PS 50.5). Which source prevails for fields is the C-1 question; RM is silent. | Follows decision C-1. |
| F-6 | Info | AHE-A §5.17 | `AgentDesignSearchPolicy` is called existing ADAS vocabulary but is absent from AS (PS 40.3 and `search_policy.py` have it). | AS owner may add it at the next AS edit. |

No finding challenges a numeric limit, a count or an exclusion of RM 2.0.

## Confirmation: AHI-ADAS-00.1..00.6 remain satisfied

PS lines 182–187 record all six as `Done`. Each acceptance text checked at `abe5e85af`:

| Obligation | Acceptance text (PS) | Evidence at the SHA | Result |
|---|---|---|---|
| 00.1 | Satellite exists and declares canonical AHI placement | AS exists (1849 lines); line 10 "Canonical placement: Tier-1 Adaptive Control Plane"; line 23 "does not create a new detached architecture layer" | SATISFIED |
| 00.2 | Hub links to satellite and states non-detached placement | AHI-A:377 links `satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` (target exists); AHI-A:375 and :65 describe ADAS as an AHI sub-capability; AHI-A:514 Tier-1 | SATISFIED |
| 00.3 | Plan hub lists phases AHI-ADAS-00 through AHI-ADAS-90 | AHI-P:102–111 list all ten phases | SATISFIED (the hub's own broken links, C-3, do not affect the listing) |
| 00.4 | ADR accepted; rejects separate layer and Tier-3-only | `ADR-ADAPT-002.md` exists; line 5 Status "Accepted"; lines 35, 36, 46 | SATISFIED |
| 00.5 | Satellite includes §13.0, §13.7, §19.1, §22.1 | AS lines 709, 902, 1204, 1305 | SATISFIED |
| 00.6 | This document exists and mirrors ADAS architecture phases | PS exists (546 lines); phases 00–90 present | SATISFIED at phase level; sub-identifier numbering differs from AS §30 (C-1: counts per phase AS/PS: 00 4/6, 50 7/8, 60 5/8, 70 6/12, 80 5/8, 90 6/10) |

Doc-pair check (`uv run python scripts/docs/check_docs_domain_pairs.py`): exit 0 ("OK (23 domain pairs; 8 feature pairs)") at the audited SHA, so the AHI architecture/plan pairing that 00.1–00.3 rely on is intact. The confirmation changes no PS status.

## Contradictions: audit evidence (dispositions are in the decision package)

All eight TR §9 entries still reproduce at the SHA, and the line numbers TR cites (AS:956, AS:1553, AS:1849, PS:58, PS:154, PS:279, AHI-A:758, AHI-A:827, HUB:94) still point at the described text.

| ID | Reproduced | Evidence |
|---|---|---|
| C-1 | Yes | AS:1553 gives PS authority only for phases 10–40; AS §30 has 4 ids for phase 00 (PS 6), 7 for 50 (PS 8), 5 for 60 (PS 8), 6 for 70 (PS 12), 5 for 80 (PS 8), 6 for 90 (PS 10); phase 00 task texts differ (AS 00.1 "Update AHI architecture", PS 00.1 "Add ADAS architecture satellite"). The 83 mandatory count (RM, spec 1.12) follows PS. |
| C-2 | Yes | PS:154 maps "Evidence bundle" to 10.8, 30.8, **70.6**; PS 70.6 is "Active registration mode A - registry pointer". |
| C-3 | Yes, wider | AHI-P (`plans/ADAPTIVE_HARNESS_INTELLIGENCE.md`): 15 link occurrences, 5 distinct targets do not resolve: `plan/satellites/…_implementation_history.md`, `plan/satellites/…_agent_design_search.md`, `plan/LLM_ADAPTERS.md`, `../../audit_results/AUDIT_PROTOCOL.md`, `../../audit_results/2026-08-18/ADAPTIVE_HARNESS_INTELLIGENCE.md`. TR names only line 94. |
| C-4 | Yes | AS:956 lifecycle ends `→ VERIFIED`; AS §13.4 enum and `AgentCandidateStatus` in code have 11 values with no `VERIFIED` (`DRAFT … ARCHIVED`). |
| C-5 | Partly | AS:1849 row 5 "Architecture audit before runtime implementation: **Next**"; PS:58 "Historical … does not assert that it was passed". The AHE-A leg named in TR was not found: no pre-implementation-audit sentence in AHE-A at this SHA. |
| C-6 | Yes | AHI-A:827 "ADAS planned state" in preserved invariants; AHI-A:758, :237, :373 say LAB configuration-only subset integrated, not accepted. AHE-A §5.11 carries both phrases in one paragraph. |
| C-7 | Yes | PS §9 (line 528–546): enterprise-ready "only when AHI-ADAS-10 through 70 are complete" (includes optional 60) and "AHI-ADAS-90 required before claiming production enterprise readiness"; RM §3 excludes 60 as mandatory; RM §15 and §9 W6 require 90 for the claim. |
| C-8 | Yes | PS:279 (row 30.8) says "no objective or dataset digest"; `AgentCandidateEvidenceBundle` has `objective_digest` and `dataset_content_digest` (`contracts.py:1952–1953`), validated at 2007, 2030, 2058. |

## Checks run

| Check | Result |
|---|---|
| `git fetch origin development`; `git rev-parse HEAD` | `abe5e85afc7c00070da2d39d469d6832adc6b7b9` |
| Throwaway markdown link check over RM, AHE-A, AHI-A, AS, PS, ADR, REG, HIST, TR | RM, AHE-A, AS, PS, ADR, REG, HIST, TR: 0 broken; AHI-P: 15 occurrences (C-3). Script not committed |
| `uv run python scripts/docs/check_docs_domain_pairs.py` | exit 0 |
| Link check and doc-pair check on the two new files | recorded in the PR description |

## Limits of this audit

- Document audit only: no runtime behaviour was executed and no obligation status was re-observed (that is AHS-W0-02).
- AHE-A §5.6–§5.9, §5.13–§5.16 and §5.20–§5.23, §5.26, §5.27 were read for conflict with RM, AS, PS and AHI-A, not line-checked against code.
- W3–W8 binding detail is unchanged from 1.3 by diff and was not re-derived from the sources.
