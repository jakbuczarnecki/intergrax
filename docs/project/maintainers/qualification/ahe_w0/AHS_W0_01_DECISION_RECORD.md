# AHS-W0-01: decision record (revision 2.0 acceptance D-ACC and contradictions C-1..C-8)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-01; contract C-DEC; evidence V-DEC; H6, H14).

This file records the Operator's decision on `AHS_W0_01_DECISION_PACKAGE.md`. It edits no other document. The corrections it names are made by the document owners in a separate change (goal item AHS-W0-01-CORR).

## Binding

- Decision package and audit, merged in PR #1770: `origin/development` = `b3896bc050bf0183f0df432b8b1db65825550501`. Inputs (same directory): `AHS_W0_01_DECISION_PACKAGE.md`, `AHS_W0_01_REVISION_2_0_AUDIT.md`.
- Audited revision named in the audit: `abe5e85afc7c00070da2d39d469d6832adc6b7b9`. All audit line numbers are at that SHA.
- Date of decision: 2026-12-13.

## Decision

- Deciding authority: the Operator (also the certification authority per the AHE execution register).
- The Operator's words, verbatim, in chat on 2026-12-13, answering the decision package: "Accept recommendations".
- Effect: for D-ACC and for each of C-1..C-8 the option the package marks as "Recommendation" is chosen. Nothing beyond the package's recommendations is decided.

## D-ACC: acceptance of revision 2.0

Chosen: option 2, "Accept with named corrections". Roadmap revision 2.0 (`plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`) and AHE-A revision 1.3 (the architecture in force, unchanged normative §5.1-§5.31) are accepted in the stated scope: documentation acceptance only; no product, production, promotion or certification authority; no extension of OD-AHE-01..08 or OD-AHE-W2 (RM §14.1).

Named corrections, each by its document owner, none made by this record:

| Correction | Finding | Content (as the package and audit name it) | Owner |
|---|---|---|---|
| N-1 | F-1 | AHE-A status note pointing to RM 2.0 pending audit (status-only note, no revision bump); specification RC-3 wording corrected (no architecture 2.0 exists) | Architecture owner (AHE-A note); specification owner (RC-3) |
| N-2 | F-3 | Operator ratification of D-1', or relabel D-1' as an adopted planning default | Operator (ratification) or RM owner (relabel) |
| N-3 | F-2 | RM §2.3 source citation, TR row, "lifecycle state" wording | RM / TR owners |
| N-4 | F-4 | TR execution-plan path (`governance/tickets/plans/AHE_ROADMAP_EXECUTION_PLAN.md` is absent; file is at `agent-env/plans/archive/AHE_ROADMAP_EXECUTION_PLAN.md`) | TR owner |
| N-5 | - | The C-1..C-8 corrections chosen below | Owners per row |

F-3 (D-1' authority gap): the package recommends one of two paths, Operator ratification of D-1' in a recorded decision, or relabelling D-1' as an adopted planning default by the RM owner. The Operator's answer "Accept recommendations" accepts that recommendation as the required correction. This record does not itself ratify D-1', does not replace it, and grants no extra authorization; the gap stays open until one of the two paths is recorded.

Effect per the package: the acceptance becomes effective for the stated scope only after N-1..N-4 are recorded as done or waived by the Architect. AHS-W0-03 (AHE-G0 for revision 2.0) may start from this record without the corrections being merged, but its qualification report must name them.

H6: no decision of revision 1.3 (OD-AHE-01, AHE-W0-IQ-01, AHE-G0 `ACCEPTED_WITH_HISTORICAL_WAIVER`, the AHE-A acceptance register) is cited as acceptance of revision 2.0. This acceptance rests on the 2026-12-13 Operator answer alone.

## C-1..C-8 dispositions

| Id | Contradiction | Chosen disposition (package recommendation) | Owner |
|---|---|---|---|
| C-1 | AS §30 sub-identifiers differ from PS for phases 00 and 50-90 | Option 3, record precedence: PS ids are authoritative for every phase 00-90, AS §30 is descriptive; later correct AS (option 1) at the next AS edit | ADAS architecture owner |
| C-2 | PS:154 maps the evidence bundle to 70.6 (active registration mode A) | Option 1, correct PS:154 (replace 70.6 by the row that consumes the bundle, for example 70.1 or 70.2, as the PS owner decides) | PS owner |
| C-3 | AHI-P broken links (TR names line 94) | Option 1, correct all five link targets in AHI-P (widened from "line 94"); `satellites/...` for the two satellite files; audit-results targets resolve under `../../../audit_results/` (verify at edit time) | AHI plan owner |
| C-4 | AS:956 uses a `VERIFIED` state absent from the status enum | Option 3, record precedence: the §13.4 enum and code prevail, `VERIFIED` is not a status; later correct the AS diagram (option 1) at the next AS edit. No contract change | ADAS architecture owner |
| C-5 | Pre-implementation audit state differs (AS:1849, AHE-A, PS:58) | Option 1, correct AS:1849 (mark the item historical, as PS:58 does) | ADAS architecture owner |
| C-6 | AHI-A:827 "ADAS planned" vs AHI-A:758 LAB subset | Option 1, correct AHI-A:827 to the LAB-subset wording | AHI owner |
| C-7 | PS §9 requires phases 10-70 for enterprise readiness while 60 is optional | Option 3 for AHE, plus option 1 as the PS owner's follow-up: RM §3 and §15 govern AHE closure, PS §9 governs an ADAS enterprise-readiness claim and still lists 60. Phase 60 is not waived; any waiver is a separate Operator decision and is not made here | PS owner; Operator for any waiver |
| C-8 | PS:279 / PS 30.8 says the bundle has no objective or dataset digest; both are in code | Option 1, correct the PS 30.8 remark (text only; the status word is unchanged, any status change belongs to AHS-W0-02 evidence, H15) | PS owner |

Record location for all decisions above: this file. Decision date: 2026-12-13. Decided by: the Operator.

## Not decided here

- No document is edited by this record; the corrections are made in AHS-W0-01-CORR.
- No qualification status changes (H14). No waiver of phase 60. No ratification of D-1'.
