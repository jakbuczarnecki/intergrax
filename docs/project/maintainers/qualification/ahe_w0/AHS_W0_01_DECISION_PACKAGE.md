# AHS-W0-01: decision package (revision 2.0 acceptance and contradictions C-1..C-8)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-01; contract C-DEC; evidence V-DEC; H6, H14).

Audit: `AHS_W0_01_REVISION_2_0_AUDIT.md` (same directory), bound to `origin/development` = `abe5e85afc7c00070da2d39d469d6832adc6b7b9`.

## Status of this document

This is a proposal. The auditor records **no** acceptance, **no** disposition and **no** status change. Every decision field below is `PENDING` until the deciding authority writes it: the Operator for acceptance of revision 2.0 and for qualification statuses (H14), the Architect for architecture and plan wording, and the owner of each source document for the correction it names. The text a recommendation proposes is not made in any document by this task. No decision of revision 1.3 (OD-AHE-01, AHE-W0-IQ-01) is cited as a decision for 2.0 (H6).

Admissible options per contradiction (spec AHS-W0-01 Results): **correct** (the owner edits the document so the contradiction disappears), **accept as stated** (both texts stay, the difference is recorded as intended or immaterial), **record precedence** (both texts stay, a record names which source prevails and for what).

## Part 1: dispositions C-1..C-8

### C-1 AS §30 sub-identifiers differ from PS for phases 00 and 50–90

- Evidence: audit, contradictions table. Phase task counts AS/PS: 00 4/6, 50 7/8, 60 5/8, 70 6/12, 80 5/8, 90 6/10; AS:1553 makes PS authoritative only for 10–40; phase 00 texts differ.
- Options:
  1. Correct: replace AS §30 task lists for 00 and 50–90 by a pointer to PS §6 (as AS:1553 already does for 10–40).
  2. Accept as stated: leave both; ids are used only through PS.
  3. Record precedence: PS ids are authoritative for every phase 00–90; AS §30 is descriptive.
- Recommendation: option 3 now, option 1 at the next AS edit. The 83-obligation count, TR, the specification Appendix A and all AHS tasks already use PS ids, so precedence is the existing practice made explicit.
- Consequence: option 3 closes F-5 (event field source for 50.x stays AS §13 contracts and PS ids) at no document cost; option 2 leaves two numbering schemes live; option 1 edits AS (owner: ADAS architecture owner).
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-2 PS:154 maps the evidence bundle to 70.6, which is active registration mode A

- Evidence: PS:154 lists 10.8, 30.8, 70.6; PS 70.6 "Active registration mode A - registry pointer"; PS 70.1/70.2/70.5 are the promotion-request, gate and approval rows that carry bundle content.
- Options: (1) correct PS:154 (replace 70.6 by the row that consumes the bundle, for example 70.1 or 70.2, as the PS owner decides); (2) accept as stated (70.6 consumes the bundle when it writes the registry pointer); (3) record precedence (the row text, not the mapping table, defines scope).
- Recommendation: option 1. The mapping table is the only place that links the bundle to 70.6, and a wrong anchor misdirects W6 evidence work. Option 3 is acceptable as an interim.
- Consequence: option 1 is a one-cell PS edit by the PS owner; no obligation text or status changes. Options 2 and 3 leave a misleading table row that AHS-W6 tasks must read around.
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-3 AHI-P contains broken links (TR names line 94)

- Evidence: 15 occurrences, 5 distinct unresolved targets (`plan/satellites/…_implementation_history.md`, `plan/satellites/…_agent_design_search.md`, `plan/LLM_ADAPTERS.md`, `../../audit_results/AUDIT_PROTOCOL.md`, `../../audit_results/2026-08-18/ADAPTIVE_HARNESS_INTELLIGENCE.md`). The defect is wider than TR states.
- Options: (1) correct all five targets in AHI-P; (2) accept as stated (record only); (3) record precedence (not applicable: a link is not a content conflict).
- Recommendation: option 1, widened from "line 94" to the five targets. Targets: `satellites/…` for the two satellite files; the audit-results targets resolve under `../../../audit_results/` (verify at edit time).
- Consequence: option 1 is a documentation-only edit by the AHI plan owner; it does not touch AHI-ADAS-00.3 (the phase list is intact). Option 2 leaves the hub's detailed-plan link unusable.
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-4 AS:956 lifecycle uses a `VERIFIED` state absent from the status enum

- Evidence: AS:956 diagram ends `→ VERIFIED`; AS §13.4 and `AgentCandidateStatus` (`contracts.py:320`) have 11 values, none `VERIFIED`. RM §7.2 retains canonical status values; PS 70.10 treats verification as a loop outcome.
- Options: (1) correct the AS diagram (show verification as a post-promotion record, not a candidate status); (2) accept as stated (the diagram is conceptual); (3) record precedence (the §13.4 enum and code prevail; `VERIFIED` is not a status); (4, out of option set, listed for completeness) add the value to the contract: this is a contract change and needs its own decision with a compatibility analysis. The auditor does not propose it.
- Recommendation: option 3 now with option 1 at the next AS edit.
- Consequence: no code or serialized record changes under 1 or 3. Adding a status value would reopen W1 contract compatibility (RM §9 W1, §7.2).
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-5 Pre-implementation audit state differs (AS:1849, AHE-A, PS:58)

- Evidence: AS:1849 row 5 "Next"; PS:58 marks the gate historical and "does not assert that it was passed". The AHE-A leg is not reproduced at this SHA.
- Options: (1) correct AS:1849 (mark the item historical, as PS:58 does); (2) accept as stated; (3) record precedence (PS:58 wording; the gate is historical and not claimed).
- Recommendation: option 1. The "Next" label is stale since AHI-ADAS-10 code is merged; PS already carries the honest wording. Interim option 3.
- Consequence: option 1 is a one-cell AS edit. Leaving "Next" invites a reader to treat a Phase 10 audit as pending work and could be mistaken for an open gate.
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-6 AHI-A:827 "ADAS planned" versus AHI-A:758 LAB subset

- Evidence: AHI-A:827 "ADAS planned state" (preserved invariants); AHI-A:758, :237, :373 and AHE-A §5.11 state a LAB configuration-only subset is integrated, not accepted, not wired as production runtime.
- Options: (1) correct AHI-A:827 to the LAB-subset wording; (2) accept as stated ("planned" refers to the production capability); (3) record precedence (AHI-A:758 and AHE-A §5.11 prevail for implementation state; REG for current state).
- Recommendation: option 1 (one phrase, AHI owner). Option 2 is defensible because AHI-A:237 and :399 already say "Not shipped" with the same qualifier.
- Consequence: low risk either way; the exposure is a consumer reading "planned" as "no code".
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-7 PS §9 requires phases 10–70 for enterprise readiness while 60 is optional

- Evidence: PS §9 lines 528–546; RM §3 (60 and 80 not mandatory), RM §9 W6 and §15 (AHI-ADAS-90 required for the claim); spec RC-7 and exclusion X-1.
- Options: (1) correct PS §9 ("10 through 70, excluding the optional 60"); (2) accept as stated and record that an enterprise-readiness claim must either deliver 60 or have the Operator waive it; (3) record precedence (RM §3 and §15 govern AHE closure; PS §9 governs an ADAS enterprise-readiness claim and still lists 60).
- Recommendation: option 3 for AHE, plus option 1 as the PS owner's follow-up. This keeps spec X-1 intact (60 never mandatory for AHE closure) and prevents an AHE closure from implying the ADAS PS §9 claim. Waiving 60 for an ADAS enterprise claim is an Operator decision and is not proposed here.
- Consequence: under option 3 AHE closure claims no enterprise readiness without AHI-ADAS-90 (RM §15, RC-7). Under option 2 a later claim needs a new Operator waiver record.
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

### C-8 PS:279 says the bundle has no objective or dataset digest; both are in code

- Evidence: `AgentCandidateEvidenceBundle` (`contracts.py:1899`) has `objective_digest` (:1952) and `dataset_content_digest` (:1953), validated at :2007, :2030, :2058. PS 30.8 still reads "PARTIALLY_SATISFIED (no objective or dataset digest) / acceptance PENDING".
- Options: (1) correct the PS 30.8 parenthesis (a status-text edit; the status word stays unless the register owner changes it by evidence, H15); (2) accept as stated (the row text is a historical baseline remark); (3) record precedence (code at a dated SHA prevails over row remarks).
- Recommendation: option 1, text only: the remark no longer matches code, and RM §7.2 and AHE-A §5.22 rely on digests. Changing the status itself belongs to AHS-W0-02 evidence, not to this decision.
- Consequence: option 1 removes a stale negative claim without changing 30.8 acceptance. Options 2 and 3 keep a claim that an independent reader proves false in one grep.
- Decision: PENDING. Decided by: PENDING. Date: PENDING. Record location: PENDING.

## Part 2: acceptance of revision 2.0 (D-ACC)

Subject: RM 2.0 (`plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`) and AHE-A (revision 1.3, which is the architecture in force; F-1). The task wording in the specification (RC-3) speaks of "architecture revision 2.0"; none exists, so the decision should name AHE-A "revision 1.3, unchanged normative §5.1–§5.31" explicitly.

Options:

1. **Accept** revision 2.0 as it stands at the audited SHA. The three open findings (F-1, F-3, F-4) stay open as recorded residuals.
2. **Accept with named corrections.** Corrections, each by its document owner, none made by this task:
   - N-1 (F-1): AHE-A status note pointing to RM 2.0 pending audit; specification RC-3 wording.
   - N-2 (F-3): Operator ratification of D-1′, or relabel as an adopted planning default.
   - N-3 (F-2): RM §2.3 source citation, TR row, "lifecycle state" wording.
   - N-4 (F-4): TR execution-plan path.
   - N-5: the C-1..C-8 corrections chosen in Part 1.
3. **Reject** revision 2.0 and return it to its owner.

Recommendation: option 2. There is no Critical or High finding and no requirement is wrong; the open points are an authority record (F-3), a status note (F-1) and wording. Option 1 leaves the D-1′ authority gap and the architecture-status ambiguity unrecorded. Option 3 is not supported by the audit.

Consequence: under option 2 the acceptance becomes effective for the stated scope only after N-1..N-4 are recorded as done or waived by the Architect; AHS-W0-03 (AHE-G0 for revision 2.0) may start from the acceptance record and does not need the corrections to be merged, but its qualification report must name them. Under option 1 AHS-W0-03 inherits F-1 and F-3 as open items. Under option 3 AHS-W0-02 and AHS-W0-03 wait for a corrected 2.0.

Scope limits of whichever option is chosen: documentation acceptance only; no product, production, promotion or certification authority; no extension of OD-AHE-01..08 or OD-AHE-W2 (RM §14.1).

- Decision: PENDING. Decided by: PENDING (Operator; Architect for the named corrections). Date: PENDING. Bound SHA of the decision: PENDING. Record location: PENDING.

## Part 3: consequence summary for the deciding authority

| Item | Recommended | Open owner | Effect on later tasks |
|---|---|---|---|
| D-ACC | accept with named corrections | Operator, Architect | AHS-W0-02 and AHS-W0-03 start from the record |
| C-1 | record precedence (PS ids), later correct AS | ADAS architecture owner | none |
| C-2 | correct PS:154 | PS owner | AHS-W6 evidence mapping |
| C-3 | correct five link targets | AHI plan owner | none |
| C-4 | record precedence (enum), later correct AS | ADAS architecture owner | none |
| C-5 | correct AS:1849 | ADAS architecture owner | none |
| C-6 | correct AHI-A:827 | AHI owner | none |
| C-7 | record precedence plus PS follow-up | PS owner; Operator for any waiver | AHE closure wording (RC-7) |
| C-8 | correct PS 30.8 remark | PS owner | AHS-W0-02 observation |

Every row in this table is a proposal. Nothing in it is decided.
