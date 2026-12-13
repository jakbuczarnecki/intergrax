# AHS-W0-03: documentation qualification of revision 2.0 for AHE-G0

Decision record (AHE-G0 accepted for revision 2.0): `AHS_W0_03_AHE_G0_DECISION_RECORD.md`.

Addendum (N-3 done, RC-3 open, deciders): `AHS_W0_03_ADDENDUM_N3_AND_DECIDERS.md`.

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-03; contracts C-AUD, C-DEC; evidence V-AUD, V-DEC, V-DOC; H6, H7, H10).

This report prepares the Operator's decision on AHE-G0 for revision 2.0. It records no acceptance, edits no register and changes no status (H14). The AHE-G0 acceptance is the Operator's reserved decision, made after this report.

## Binding

- Qualified SHA: `origin/development` = `4a71a3c88be8b3f030226f50059a9aebfe53311a` (includes PR #1773 merge `ae2ce3a502a78ccac0b937376231aa6efcae05e9` and PR #1776 merge `25c18d3023612945bc9a1022cf6e9bcefce5ea59`). Every statement below is about the files at that SHA.
- Scope: documentation only. No product code was read for a verdict and no test was run for this report.
- Documents qualified: roadmap revision 2.0 (RM, `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`) and AHE-A revision 1.3 (the architecture in force; no architecture 2.0 exists).
- Inputs: `AHS_W0_01_REVISION_2_0_AUDIT.md` (independent audit at `abe5e85afc7c`), `AHS_W0_01_DECISION_RECORD.md`, `AHS_W0_02_OWNERSHIP_TABLE.md`, `AHS_W0_02_ADAS_CODE_OBSERVATION.md`, `AHS_W0_02_DECISION_RECORD.md`.
- Independence: this report consolidates the audit, it does not replace it. The independence of the audit is as the audit states it (a separate agent session; one git author account, so producer and auditor cannot be separated by git). The author of this report produced none of the audited documents.

## 1. AHE-G0 definition

- RM §13: "Architecture and roadmap acceptance, Operator settlement, independent documentation qualification, historical publication waiver", wave W0.
- Specification (milestone table): AHE-G0(2.0) = "Architecture and roadmap revision 2.0 accepted in stated scope; cross-program boundaries accepted; independent documentation qualification of revision 2.0", decided by the Operator, Architect and program owners.
- Revision 1.3 subconditions (`AHE_HISTORICAL_RECORDS.md`, "AHE-G0 subconditions") are the seven items used as the checklist below; each is re-judged for revision 2.0 and none is carried over (H6).
- Current register value: `AHE-G0 | ACCEPTED_WITH_HISTORICAL_WAIVER (revision 1.3)` (`AHE_EXECUTION_REGISTER.md` §2). It is a revision 1.3 value and is not changed by this report.

## 2. Per-criterion verdict

Verdict words: MET (evidence recorded for revision 2.0), MET_WITH_CONDITION, PENDING (reserved to the Operator), NOT_APPLICABLE.

| # | Criterion | Verdict | Evidence at the qualified SHA |
|---|---|---|---|
| 1 | Architecture acceptance (revision 2.0 scope: AHE-A 1.3 unchanged §5.1-§5.31) | MET_WITH_CONDITION | Audit: AHE-A PASS_WITH_FINDINGS, no Critical or High finding. Operator decision D-ACC, option 2 "Accept with named corrections", 2026-12-13 (`AHS_W0_01_DECISION_RECORD.md`). Condition: the record makes the acceptance effective only after N-1..N-4 are done or waived by the Architect (section 3 below). |
| 2 | Roadmap acceptance (RM 2.0) | MET_WITH_CONDITION | Audit: RM 2.0 PASS_WITH_FINDINGS, adds no requirement beyond the recorded sources, apart from F-2 (unmapped wording) and F-3 (D-1' authority). D-ACC as in row 1. Same condition. |
| 3 | Cross-program boundaries accepted by their owners | MET_WITH_CONDITION | `AHS_W0_02_DECISION_RECORD.md`: 10 of 11 dependency rows ACCEPTED; row 11 (reference business scenario) ACCEPTED_WITH_CONDITION: the scenario and its owner are named at AHS-W8-04, and no task treats a specific scenario as accepted until then. Acceptance grants an owner and a deliverable, not existence, and no production, promotion or certification authority. |
| 4 | Independent documentation qualification of revision 2.0 | MET_WITH_CONDITION | The independent audit (criterion 1 and 2 evidence) plus this report. All 14 status proposals P-1..P-14 of the ADAS code observation are forwarded to register owners and none is adopted (H14); they do not affect this criterion. Condition: the findings still open in section 3. |
| 5 | Operator acceptance of AHE-G0 for revision 2.0 | PENDING | Not recorded. This is the Operator's reserved decision after this report. The D-ACC and AHS-W0-02 answers accept documents and owners; they do not accept AHE-G0 (`AHS_W0_02_DECISION_RECORD.md`, "AHS-W0-03 path"). |
| 6 | Historical publication finding F-AHE-01 (waiver) | MET (scope unchanged) | Section 4. |
| 7 | Settlement publication | NOT_APPLICABLE as carried over | The revision 1.3 value (AHE-W0-SETTLEMENT-01 @ `550b258bf8d524d907b7720da41ecac64a6bb1a5`) verifies the 1.3 publication only. For 2.0 the publication evidence is the merged PRs #1770, #1773, #1776 and the decision records. No revision 2.0 settlement record exists beyond them. |

Open items that affect how the Operator reads rows 1-4: RM header still reads "REVISION 2.0 AWAITING INDEPENDENT ARCHITECT AUDIT" (RM line 4), and the register still shows AHE-G0 as a revision 1.3 value. Both are status fields that change only after the Operator's decision (H14), by their owners. The audit's confirmation that AHI-ADAS-00.1..00.6 remain satisfied is unchanged.

## 3. Named corrections N-1..N-5 (`AHS_W0_01_DECISION_RECORD.md`)

Corrections were merged in PR #1773 (merge `ae2ce3a502a78ccac0b937376231aa6efcae05e9`, title "AHS-W0-01-CORR: accepted corrections F-1, F-3, F-4 and C-1..C-8"). Status below is read from the files at the qualified SHA.

| Id | Finding | Required content | Status at the SHA | Evidence |
|---|---|---|---|---|
| N-1 | F-1 | AHE-A status note pointing to RM 2.0 (no revision bump); specification RC-3 wording corrected | PARTIAL: AHE-A note DONE; RC-3 wording NOT DONE | AHE-A (`architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`) carries the "Status-only revision note (2026-12-13, AHS-W0-01, revision not bumped)". The specification is not in the PR #1773 file list; RC-3 still reads "Roadmap and architecture revision 2.0 ..." and the milestone table still says "architecture and roadmap revision 2.0". |
| N-2 | F-3 | Operator ratification of D-1', or relabel D-1' as an adopted planning default | DONE by relabel (path 2) | RM §9 W2 "Origin record": D-1' is an adopted planning default, origin the coordinating-session choice under OP-5, covered by the 2026-12-13 acceptance of revision 2.0 only as stated; no separate Operator ratification recorded. The relabel is the RM owner's; the D-ACC record itself does not ratify D-1'. |
| N-3 | F-2 | RM §2.3 source citation, TR row, "lifecycle state" wording | NOT DONE | PR #1773 does not name F-2. RM §2.3 item 2 still reads "a selection outcome, not a lifecycle state"; no TR row for §2.3 was added in the PR. |
| N-4 | F-4 | TR execution-plan path | DONE | TR abbreviation `EP` now names `agent-env/plans/archive/AHE_ROADMAP_EXECUTION_PLAN.md`. |
| N-5 | C-1..C-8 | The chosen dispositions | DONE in the documents the record names | C-1, C-4: precedence notes in the AS satellite. C-2: PS evidence-bundle row now 70.1 and 70.2. C-3: AHI-P link targets corrected. C-5: AS next-step row marked historical. C-6: AHI-A "ADAS LAB configuration-only subset integrated, not accepted, not wired as production runtime". C-7: precedence note in PS. C-8: PS 30.8 text corrected, status word unchanged. Follow-ups the record leaves to owners at the next edit (AS diagram, AS §30 pointer, PS §9 wording) are open by design. |

Net: N-2, N-4, N-5 done; N-1 half done; N-3 not done. Under the D-ACC record the acceptance is effective only when N-1..N-4 are recorded as done or waived by the Architect, so this is the principal condition below. (The decision record also says AHS-W0-03 may start without them merged, but this report must name them: it does.)

## 4. F-AHE-01 historical waiver

Finding: F-AHE-01 (repeated prohibited AI-tool attribution and violation of a publication stop condition). Disposition: HISTORICAL_NONCOMPLIANCE_ACCEPTED_BY_OPERATOR under OD-AHE-01; historical publication compliance FAIL, not relabeled; "Waiver exhausted: Yes, exactly three commits; no future-commit exception" (`AHE_HISTORICAL_RECORDS.md`, "Historical publication waiver"; register §"F-AHE-01").

The three commits:

| Commit | Historical publication compliance |
|---|---|
| `a4ff0130dbaf054bfdaeb8522644c2f8b39d28ac` | FAIL |
| `ae93859a5e9574b8402f681cb322c1d86be8f772` | FAIL |
| `8a4f962e25bd72ab0c183d0d25437f93a8c001d6` | FAIL |

Confirmation: no document at the qualified SHA widens the waiver. The traceability row reads "F-AHE-01 waiver | RM1.3 | §13 AHE-G0; archive | Operator | Original scope only | Not extended". The corrective publication evidence SHA `1d0181051fa034b5f45101755002e48f5dc35715` (metadata PASS) is a separate record, not a fourth waived commit. No history rewrite was authorized. Commits and PR text after those three, including the revision 2.0 work (PRs #1770-#1776), are fully subject to attribution and publication rules; this report does not rely on the waiver for any of them. Waiver scope unchanged: MET.

## 5. AHS-W0-02 owner acceptance as input

`AHS_W0_02_DECISION_RECORD.md` (Operator, 2026-12-13; Polish original "akceptuję wszystkie rekomendacje", English rendering labelled there): 11 dependency rows, each owner, deliverable and port accepted as written in the ownership table; row 11 accepted with the AHS-W8-04 condition; P-1..P-14 forwarded to register owners, none adopted; code citations bound to observation SHA `d977435723d787569f4cf8fb4230946a907b0a7f`. The table's "not yet existing" findings stand (83 obligations observed). This closes the "cross-program boundaries accepted" clause of AHE-G0(2.0) for the stated scope and creates no authority.

## 6. W1 contract binding (AHE-G1 input)

Every AHE-0004 R01-R04 and AHE-0005 R01-R06 row maps to at least one RM 2.0 requirement and at least one AHS-W1-01 witness: see `AHS_W0_03_W1_CONTRACT_MAPPING.md` (10 of 10 mapped; five flags there, led by AHE-0005 R04 certifier-argument rows and the missing AUD-08 witness). The mapping accepts nothing: the AHE-0004 and AHE-0005 reports remain PARTIAL in the register.

## 7. H6 statement

No decision of revision 1.3 is cited here as acceptance of revision 2.0: OD-AHE-01, AHE-W0-IQ-01, the AHE-G0 `ACCEPTED_WITH_HISTORICAL_WAIVER` value and the AHE-A acceptance register appear above only as historical facts or as the origin of the waiver. The revision 2.0 acceptances cited rest on the Operator's 2026-12-13 answers recorded in the two decision records.

## 8. Findings carried forward

| Id | Finding | Where handled |
|---|---|---|
| F-2 (N-3) | RM §2.3 source and wording, TR row | Open; owner action or Architect waiver (condition 1) |
| RC-3 (N-1) | Specification wording "architecture ... revision 2.0" | Open; specification owner or Architect waiver (condition 1) |
| Row 11 | Reference scenario not named | AHS-W8-04 |
| AS diagram, AS §30 pointer, PS §9 wording | Follow-ups left to the next edit of each document | Document owners |
| Phase 60 | Not waived; any waiver is a separate Operator decision | Not decided here |
| Status fields | RM header and register AHE-G0 value are revision 1.3 values | Update after the Operator's decision, by their owners |

## 9. Recommendation to the Operator

**Accept with conditions.**

- Basis: both documents audited with no Critical or High finding; the Operator already accepted revision 2.0 in stated scope (D-ACC) and the owners' rows (AHS-W0-02); the waiver is unchanged; the W1 contract rows all map.
- Conditions:
  1. N-3 (F-2) and the RC-3 half of N-1 are done, or the Architect records a waiver of each, before the acceptance is called effective (D-ACC rule). Both are low-severity wording corrections (audit F-2 Low; F-1 Medium only for the RC-3/AHE-A pointer, whose AHE-A half is done).
  2. Row 11 stays conditional: no task treats a business scenario as accepted until AHS-W8-04 names it.
  3. After the decision, the register and RM header record "AHE-G0 for revision 2.0" as a value of its own, separate from the revision 1.3 value (H6), and do not add authority beyond RM §14.1.
  4. Acceptance is documentation-only: no product, production, promotion or certification authority, and no AHE-G1 or later gate follows from it (RM §14.1; AHS-W1-01 and later tasks remain subject to their own evidence).
- Not recommended: "accept" without conditions (leaves N-3 and RC-3 unrecorded against the D-ACC rule). "Reject" has no basis in the evidence: no finding blocks acceptance.
- The decision is the Operator's. Until it is recorded, AHE-G0(2.0) is not accepted and AHS-W1-01 and AHS-W1-02 (which depend on AHS-W0-03) are not released by this report.
