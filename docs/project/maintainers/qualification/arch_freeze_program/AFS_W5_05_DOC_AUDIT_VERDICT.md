# AFS-W5-05 (PT-AUD-DOC) documentation audit verdict

- Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W5-05.
- Auditor: independent session; did not write the audited changes. Method: `agent-env/rules/intergrax-independent-audit.md`. This record is an agent audit, not a G6 or IIAC sign-off, and sets no status.
- Audited: PR #2131, merge `d23b1af339ee758b4e8e428cbe2cd4cf705dd7f2` (W5-03 = `51016f65e`, W5-04 = `4adf0d39e`). Read base: `029592f54` (development).
- Method: each hunk re-found by diff (`git diff 51016f65e^ 4adf0d39e`), new text compared with its cited evidence, with matrix Appendix B (`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` L629-L645) and register OD-AF-18, and with FCS `65f08e048` where the text names code. Hunk records: `continuation/W5_03_PT_D09_HUNK_RECORD.md`, `W5_04_PT_D10_HUNK_RECORD.md`.
- Limit: the checklist A-column texts are criteria (targets), not claims of current state; I checked them against Appendix B wording, not by running gates. No test was run.

## Overall verdict: PASS WITH FINDINGS

No hunk exceeds its evidence in a way that changes a status or adds a PASS. No hunk contradicts FCS code. Eight findings (2 Medium: F-01, F-07; 6 Low) are to be fixed before AFS-W5-06. None needs an Operator decision except F-06.

## Hunk verdicts

Roadmap (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, 7 git hunks, 7 statement edits):

| Hunk | Row | Verdict | Basis |
|---|---|---|---|
| L588 | R-09 EBH-6 "independent" dropped, note added | PASS (see F-06) | PASS record has "Recorded limitation: auditor identity" (dated 2026-12-12); new text does not exceed it |
| L596 | R-11 duplicate clause | PASS | clause count 2 to 1 on that line; no condition changed |
| L731 | R-02 SKILL-X status | PASS | OD-SKILLX-ACCEPT-2026-11-07 exists (`CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`); §3 row says "no such review artefact exists" |
| L847 | R-03a TOOL-LIFE-X status | PASS | AUD-TOOLLIFE2 / DS-3 verdict CONDITIONAL (`ECS-S5-42/.../RESULTS.md` L10); F-03 = "no external review artifact" (RESULTS L48) |
| L2051 | R-16 families/criteria | PASS | matrix header: 225 rows, 26 families; old figures kept as "at establishment" |
| L2075 | R-08 HARNESS-W4 annotation | PASS | finding f4 (A5-1.findings.jsonl): gate changed to "recovery denied without certified owner-loss authority", store tenant-scoped; code: `ExternalOperationCertifiedOwnerLossRequiredError` and `tenant_id` fields exist at FCS; "no status change" respected |
| L2272 | R-03b ledger TOOL-LIFE-X | PASS | same basis as R-03a |

Checklist (`PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`, 7 git hunks):

| Hunk / row | Verdict | Basis |
|---|---|---|
| L61 C-11 "new global FRZ PASS = 0" to "adds no PASS" | PASS, incomplete (F-05) | checklist holds 108 PASS rows; the changed sentence is now true |
| L68 C-01 SEC-05/06 off the live list | PASS with F-01 | Appendix B "not L66"; added sentence matches OD-AF-18 and Appendix B |
| L80 SEC-04 A and B | PASS | A = Appendix B "auth bypass = 0 in code and composition"; B = "live identity provider" |
| L81 SEC-05 A, B | PASS with F-02, F-04 | A matches Appendix B A (admission and isolation gates, logical egress deny-all, PHYSQ replay needs qualified Linux environment and authorisation); B matches Appendix B B and OD-AF-18; no PASS added |
| L82 SEC-06 A, B | PASS with F-02 | A = digest, attestation admission, plugin trust mandatory; B excludes plugin trust, as Appendix B and OD-AF-18 |
| L90 PRD-02 | PASS with F-02 | A = none, replaceability stays in RPL rows (Appendix B L636); RPL-01..03 rows exist (checklist L151-L153); B names X-1 |
| L91 PRD-03 A | PASS | verbatim Appendix B (fail closed in STRICT, negative test) |
| L93 PRD-08 A, B | PASS | A = "production-only bypass = 0 (gate)"; B = live environment verification |
| L99-L107 X-1/X-2 table | PASS with F-03 | X-1 rows and X-2 scope equal Appendix B and spec L60; "no tenant, fail-closed, contract or execution-protection obligation moves to B" equals Appendix B L631 |
| L229 C-07 SEC-05 note | PASS with F-01 | removes "PROD-Q still required"; adds no PASS |
| L230 C-08 SEC-06 note | PASS with F-01 | architecture part must PASS and stays OPEN; provider NOT_CLAIMED; plugin trust excluded from exclusion |

A/B split against Appendix B: PRD-01, PRD-02, PRD-03, PRD-08, SEC-04, SEC-05, SEC-06 all match the Appendix B A and B columns. The only non-literal items are the status cells (F-02). OD-AF-18 (A, frozen-scope exclusion, NOT_CLAIMED, architecture gates must PASS) is respected: no hunk waives an architecture gate.

## Findings

| Id | Severity | Finding | Fix |
|---|---|---|---|
| F-01 | Medium | Checklist L229/L230: the closing-stage column of FRZ-SEC-05 and FRZ-SEC-06 still reads "CTRL-X, PROD-Q" while the edited notes (C-07, C-08, X-2) say the provider part is not a PROD-Q obligation. One row says both. | State in the column which part PROD-Q does (architecture part has none under Path B; provider part: none, NOT_CLAIMED), or add a pointer to X-2 |
| F-02 | Low | Status cells use vocabulary the checklist does not allow: B status `NOT_CLAIMED` (SEC-05/06) and A status `n/a` (PRD-02). The new text itself says `NOT_CLAIMED` "is not an allowed row status". Appendix B expects `N/A WITH EVIDENCE` once a verdict exists. | Keep status OPEN in the cell; move `NOT_CLAIMED` into the text column; PRD-02 A: "none (no A part)" in the text, "OPEN" or "-" per allowed set |
| F-03 | Low | X-1 says the architecture part "is closed by AFS-W5-04". AFS-W5-04 only edited text; every A part stays OPEN. The wording comes from spec L60 and reads as a closure claim. | "defined by AFS-W5-04; must PASS" |
| F-04 | Low | SEC-05 A text "admission and isolation gates PASS ... logical egress deny-all PASS" sits in a row whose status is OPEN; it reads as a current result. Appendix B wording is the same but is a planning record. | "must PASS", with the gate names |
| F-05 | Low | C-11 changed one sentence. The same phrase "new global FRZ PASS = 0" remains at checklist L122, L231, L254, L277 and in the evidence log, with the same defect the C-11 rationale names (108 PASS rows exist). | Same reword at each remaining place, or one sentence recording that the phrase means "this amendment adds none" |
| F-06 | Low | R-09 is partial by design: the same EBH-6 row still says `CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)` and links `..._INDEPENDENT_AUDIT_PASS_RECORD.md`. Dropping the word in one clause leaves the row asserting independence; the status cell is an Operator-delegated qualification status (OD-EBH6-08), so the deferral is right, but no decision item records it. | Open an Operator decision item for the EBH-6 status wording; leave the cell |
| F-07 | Medium | No finding-id disposition. The map lists 34 PT-D09 ids (8 "not fixed", 6 "fixed in part or unconfirmed": A1-003, A1-013, A1-004, A2-011, A2-014, A2-039) and 11 checklist ids (A3-001, A3-002, A3-005, A3-006, A3-010, A3-015, A3-020, A3-024, A3-029, A1-008, A6-004). The two hunk records map rows R-/C-, not ids; the six unconfirmed roadmap ids and seven of the checklist ids (A3-006, A3-010, A3-020, A3-024, A3-029, A1-008, A6-004) have no recorded disposition. R-14 "not checked". | Add one table: id, text now, fixed / deferred (to whom) / not applicable |
| F-08 | Low | Hunk counting is not stated. The W5-04 record says "15 statement edits"; counting changed cells I get 19 (C-02 and C-03 each carry A, B and B status; PRD-02 carries A, A status, B). W5-03's 7 matches. | State the counting unit in the W5-04 record and recount |

Severity scale: Medium = the text of two places in the same document disagree, or the evidence of completeness is missing; Low = wording, vocabulary, or record hygiene. No High or Critical finding.

## Judgement on the three points

(a) The 88-hunk count is unreproducible. Sources: `WP12_DAG.md:135`, `WP12_TICKETS_DRAFT.md:94`, `PT-AUD-DOC_PREP.md:16`, "88 hunks (WP-9 change certification statements)". 36 + 20 = 56; the map (`W5_STATEMENT_HUNK_MAP.md` section 4) shows the 36 is also used for PT-D07, so 88 may be a WP-9 total across other documents. Independent re-count here: the diff of PR #2131 has 7 + 7 = 14 git hunks and 22 to 26 statement edits (7 roadmap; 15 per the record, 19 by my cell count). This is a plan-figure variance; it is not a defect of the changes. It is reported, not forced. The measured set is not shown complete against the plan's sources: the map itself lists its unchecked areas (roadmap §3 bodies and most of the §5 ledger, checklist evidence log, R-14), and the records carry no per-id disposition (F-07). Conclusion: complete for the rows the map found, completeness against the plan's finding lists not demonstrated.

(b) Deferral of R-01, R-04, R-07 and R-12 is correct. R-01 (entry-list wording of "independent exact-SHA evidence" for SKILL-X, TOOL-LIFE-X, DIST-SCALE-X), R-04 (TOOL-LIFE-X status cell qualifier) and R-07 (per-cell edits for 31 stages, asks for an artefact not supplied) each change the meaning of a gate or a qualification status; both are reserved decisions (core rule "Reserved: qualification statuses"). R-12 (TRACE-X child rows READY FOR AUDIT) is consistent with the EQOA-A1-010 note and belongs to the FCS re-measure gate. Residual risk: the contradictions behind R-01, R-04, R-07 stay in the roadmap with no open decision item (R-01 names finding A2-002 only). Recommend one Operator decision packet for R-01/R-04/R-07 and F-06; no change by the implementer.

(c) Stale references. Matrix Appendix B cites checklist L66 and L223. The live-scoped paragraph is at L68 and the SEC-06 row at L230 (L221 before W5-04, +9 lines from the X-1/X-2 table). Both were already off before W5-04 (L68 vs L66, L221 vs L223), so the staleness is not caused by W5-04, but W5-04 widened it. The matrix text is also stale in substance: L631 says the split is "not made here" and L640/L641 say the row text "needs a DOC_PATCH"; both are now done. Not a defect of the audited hunks (matrix not in scope). Assessment: Low, to be corrected in AFS-W5-06 (matrix re-render, PT-D11); cite by anchor text or heading, not line number.

## Method note and boundaries

- Evidence read: both hunk records, the map, the diff, matrix Appendix B, register OD-AF-18, spec AFS-W5-03..05 and X-1/X-2, PASS record limitation note, RESULTS.md (DS-3), finding f4 (A5-1), code at `65f08e048` for the owner-loss error and tenant fields.
- Not checked: the roadmap and checklist outside the changed hunks; the other 14 matrix Appendix B rows; the correctness of the Appendix B A-column targets themselves (not in scope).
- No status, row or PASS was changed by this record. G6, IIAC and program closure are not claimed.

## Fix disposition

Fix pass by the implementer after this verdict, branch `afs-w5-05/aud-doc-fix`. The verdict and findings above are unchanged. Edits are statement-level; no status cell, gate meaning or PASS changed. Roadmap files were not edited: no roadmap finding required it.

| Id | Disposition |
|---|---|
| F-01 | fixed: checklist closing-stage cells of `FRZ-SEC-05` and `FRZ-SEC-06` now read "CTRL-X (architecture part); no PROD-Q obligation, provider part `NOT_CLAIMED` (X-2)", as Appendix B (closing nodes for A) and OD-AF-18 |
| F-02 | fixed: B status of SEC-05 and SEC-06 is `OPEN`; `NOT_CLAIMED` moved into the B text column. PRD-02 A status is `-` (no A part), with the reason in the A text |
| F-03 | fixed: X-1 now says the architecture part "is defined by AFS-W5-04 and must PASS where it exists" |
| F-04 | fixed: SEC-05 A reads "must PASS" for the admission, isolation and logical egress gates; the same qualification applied to the SEC-06 A text, which had the same defect |
| F-05 | not reworded: the phrase "new global FRZ PASS = 0" (L122, L231, L254, L277 and 35 evidence-log entries, 39 places in all) is a per-record statement ("this wave adds none") and is still true there. The C-11 defect was a global reading. One sentence added after the C-11 sentence at the top of the Path B note: the phrase means the recorded wave or note adds no global PASS |
| F-06 | not decided: Operator decision item below |
| F-07 | fixed: finding-id disposition tables added to `continuation/W5_03_PT_D09_HUNK_RECORD.md` (six ids) and `continuation/W5_04_PT_D10_HUNK_RECORD.md` (eleven ids). Ids not re-measured are recorded as "deferred" to the AFS-W5-06 re-check, not as fixed |
| F-08 | fixed: the W5-04 record states the counting unit (changed cell or sentence) and the count, 19 |
| (c) L66/L223 | out of scope here; goes to AFS-W5-06 (matrix re-render, PT-D11; cite by anchor text, not line number) |

### Operator decision items (pending)

Not decided by the implementer; none is changed in the documents.

- F-06: EBH-6 status wording in the roadmap (the row still says `CLOSED — INDEPENDENTLY ACCEPTED (SCOPED)` and links the independent-audit PASS record; qualification status, OD-EBH6-08).
- R-01: roadmap ARCH-FREEZE entry list wording "independent exact-SHA evidence" for SKILL-X, TOOL-LIFE-X, DIST-SCALE-X (changes gate meaning; finding A2-002).
- R-04: TOOL-LIFE-X status cell qualifier (qualification status).
- R-07: per-cell edits for the 31 named stages (needs an Operator choice and an artefact not supplied).
- R-12: TRACE-X child rows READY FOR AUDIT; belongs to the FCS re-measure gate (listed so it is not lost; no decision needed before that gate).
