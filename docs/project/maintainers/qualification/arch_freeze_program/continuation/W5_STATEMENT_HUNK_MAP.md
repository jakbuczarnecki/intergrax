# W5 statement hunk map (roadmap, checklist, planned figures)

> **PREPARED DRAFT, nothing applied or accepted.** This file edits no roadmap, checklist, matrix or register. It is a measurement, not a verdict: no AUTHORIZE line, no claimed PASS, no acceptance on the Operator's behalf. Every proposed direction is a proposal for the deciding authority.

- Item: AFS-PREP-G1 (goal arch-freeze). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-03, AFS-W5-04, AFS-W5-05; row X-1).
- Measured at base SHA `736a978d77fd479d4a3f9b4332d1116a08555a4d` (`origin/development`). Line numbers are of that SHA and move with every edit to the two files.
- Method: grep, then ranged reads. Not read end to end (see "Not checked").
- Short names: roadmap = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (2465 lines); checklist = `docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` (626 lines); matrix = `docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`; register = `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/FINDINGS_REGISTER.md`.
- "Settle now" means the wording can be corrected from evidence that exists at the base. "Later gate" means the true state depends on an event not yet reached (FCS, W7 row verdicts, a re-audit, signed closure). "Operator" means a reserved decision (gate meaning, qualification status); the deciding authority must choose.

## 1. Headline

- Much of the older finding set is already fixed in the roadmap text on development (EC04 W4 and AFS-W2 edits). The register still shows those findings as OPEN (checked: A1-001, A1-002, A1-005, A1-006, A1-010, A1-014, A1-022, A5-005 all read `OPEN` in the register while the roadmap text carries the fix). The register is not a measure of what is left; the roadmap text is.
- Measured remaining roadmap hunks: 12 rows that exceed or contradict evidence plus 4 rows to confirm (section 2). That is well below the planned 36.
- Measured checklist hunks: 11 rows (section 3), partly because the A/B table already exists in the checklist. That is below the planned 20.
- 36 + 20 = 56, not 88. The 88 has no derivation anywhere in the repository (section 4).

## 2. Roadmap rows

Columns: id; line; quote (under 15 words); why it disagrees; evidence; direction; timing. Findings are `EQOA-` ids from the register.

### 2.1 Statements that exceed or contradict evidence

| Id | Line | Quote | Why it disagrees | Evidence | Proposed direction | Timing |
|---|---|---|---|---|---|---|
| R-01 | 582 | "`DIST-SCALE-X` = CLOSED (independent exact-SHA evidence" | The ARCH-FREEZE entry list says independent exact-SHA evidence for SKILL-X, TOOL-LIFE-X and DIST-SCALE-X. The roadmap itself says publication of AUD-SKILLX alone is not that evidence, and DIST-SCALE-X is operator scoped with no external audit. Finding A2-002 (BLOCKER, OWNER_DECISION). | roadmap L412 ("not independent exact-SHA evidence"); L572 and L2238 ("no external Protocol 03 audit in repo"); register A2-002 | Option 1: reword the entry condition to the basis that exists per stage (independently accepted scoped, operator scoped). Option 2: keep the condition and record it as unmet until a re-audit. The choice changes gate meaning. | Operator; truth of option 2 only after a later gate |
| R-02 | 717 | "external independent review; EC1–EC11 §3.0.4 scope" | The section status cites an external review. The §3 row at L570 says no such review artefact exists and replaces the claim with AUD-SKILLX PASS_SCOPED plus a conditional acceptance. Two statuses for one stage. | roadmap L570 ("no such review artefact exists in the repository"); L2236 | Copy the L570 basis (AUD-SKILLX PASS_SCOPED, OD-SKILLX-ACCEPT-2026-11-07, conditional on the QUAL-X regularisation) into L717 and drop "external". | Settle now |
| R-03 | 833 | "external independent review @ baseline SHA" | Same claim for TOOL-LIFE-X. The §3 row annotation at L571 says the only recorded acceptance is an external review with no artefact (audit finding F-03). | roadmap L571 annotation; L2237 | Align L833 with the L571 annotation. | Settle now |
| R-04 | 571, 2237 | "publication READY FOR INDEPENDENT PUBLICATION AUDIT" | The status cell reads `[x] CLOSED — INDEPENDENTLY ACCEPTED`. The annotation says AUD-TOOLLIFE returned CONDITIONAL / chain gate STOP (C-1 four red tests, C-2 F3 parent-cancel test) and a re-audit was authorised (OD-ROUTE-DS3-2026-11-07). The cell was left unchanged by that annotation ("no status change"). | roadmap L571 annotation; L2237; `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` (cited, not read) | Option 1: change the cell qualifier to the scoped basis that exists. Option 2: keep the cell and wait for the re-audit result. | Operator (cell change); re-audit result is a later gate |
| R-05 | 2013 | "INDEPENDENTLY ACCEPTED (SCOPED) @ G6 AUDIT" | ARCH-FREEZE wave 1 acceptance. Finding A2-015: the G6 report exists only under untracked `.tmp`. The ledger line cites the closure matrix but the audit record itself is not preserved. A2-014 (stale RFA wording) is fixed; A2-015 is not. | roadmap L2013; register A2-014, A2-015; `ARCH_FREEZE_INDEPENDENT_AUDIT_AND_CLOSURE_MATRIX.md` (cited, not read) | Either name the preserved audit artefact or say "scoped acceptance, audit artefact not preserved". | Settle now if the wording is chosen; artefact itself is a later gate |
| R-06 | 2021 | "Independently audited establishment of the enterprise-freeze control system" | Finding A1-021 and A2-015: an independent audit is claimed with no audit artefact. The row also pins a docs-only tree. | roadmap L2021; register A1-021 (category CAMPAIGN_B), A2-015 | Same as R-05: name the artefact or restate as an acceptance without a preserved audit. | Settle now (wording); artefact later |
| R-07 | 449-451, 2074-2079 and 160+ more | "independent exact-SHA audit accepted at" (L449 GOV-X1) | The roadmap adds a global caveat at L394-L397 (no independence implied for 31 named stages, DP-04/05/09) and leaves the cell wording as it was. The ledger still says "CLOSED / independently accepted" for HARNESS-W7 (L2075), HARNESS-W8 (L2076), CE-01 (L2078), HARNESS-FINAL (L2079). Measured: 163 occurrences of lower-case "independently accepted" and 37 of "INDEPENDENTLY ACCEPTED". A reader of one cell does not see the caveat. | roadmap L394-L397; L449-L451; L2075-L2079; register A2-008, A2-041, A2-048, A2-050 | Option 1: keep the single caveat (no per-cell edit). Option 2: edit the cells of the 31 named stages to "qualified CLOSED, no independence implied". The count of cells in option 2 is at most 31 stages, not 163 occurrences; the other occurrences belong to stages with independent artefacts. | Operator (DP-04/05/09 asks for artefact or audit that is not supplied) |
| R-08 | 446, 2045 | "HARNESS-W4 ... independent exact-SHA parent closure accepted" | Finding A5-004: TOOL-LIFE-X changed HARNESS-W4 gate semantics with no W4 annotation. Neither L446 nor L2045 mentions TOOL-LIFE-X (measured: 0 matches in both rows). | roadmap L446, L2045; register A5-004 | Add a one-line annotation to the W4 row and ledger row, no status change. | Settle now |
| R-09 | 574 | "independent Protocol 03 **B1–B6 PASS**" (EBH-6) | Finding A2-029: EBH-6 closure rests on an unnamed independent auditor. The DUP-X and ROADMAP-REPLAY-X rows name the auditor; the EBH-6 row (read to the status cell) does not. The record file named at L574 was not read. | roadmap L574, L575, L576; register A2-029 | Read `EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md`. If it names no auditor, state the independence basis as not recorded. | Settle now after the record is read |
| R-10 | 2238 | "**Next:** **`EBH-5`** = **READY FOR AUDIT**" | The DIST-SCALE-X ledger row names a successor state that is long past. L392 already says such text records the state at publication. | roadmap L392; L2238 | Option 1: leave (covered by the L392 note). Option 2: add "(state at publication)" to the cell. Low value. | Settle now |
| R-11 | 582 | "unresolved architecture debt inside frozen scope = 0; unresolved architecture debt inside frozen scope = 0" | The same clause is written twice in the ARCH-FREEZE mechanical entry list. Hygiene (A1-004 class). | roadmap L582 | Delete one copy. Do it in the same hunk as R-01. | Settle now |
| R-12 | 482, 491, 2110-2117 | "**READY FOR AUDIT** @ `5f348257e7ff506f57a2b8f381c131ee0e62599f`" (TRACE-X child) | Two TRACE-X child rows stay READY FOR AUDIT. L333-L335 (EQOA-A1-010) explains this: HIST04 PASS_SCOPED evidence does not replace signed closure, and ARCH-FREEZE counters treat them as open. The text is consistent. The statement stays true only until a signed closure or supersession is published. | roadmap L333-L335; register A1-010, A7-020 | No text change now. Re-measure at FCS: the row either stays open (an ARCH-FREEZE entry blocker) or is closed by signed publication. | Later gate |

### 2.2 Rows to confirm (not shown to disagree)

| Id | Line | Quote | Reason to look | Direction | Timing |
|---|---|---|---|---|---|
| R-13 | 578-581 | "INDEPENDENTLY AUDITED (INTERNAL AGENT CERTIFICATION)" | The label puts "independently" on an internal agent certification. It is defined by the IIAC protocol and carries PASS_SCOPED limits (OPEN-BP-01, F-W3-001, P8 findings). Finding A2-039 (wording drift for EVOL-X, ENT-AUDIT-X, MCP-SERVER-X) has no marker in the roadmap. Not shown to be wrong. | Auditor compares the label with `INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md` and the cell qualifiers. | Settle now (confirmation) |
| R-14 | 97 | "**PASS / CERTIFIED / CLOSED** — remains UCA-owned" (S24-GAP-02) | A certification claim about a stage owned elsewhere. Its evidence was not looked at. | Auditor decides whether the claim belongs in this file. | Not checked |
| R-15 | 561, 2200, 2207 | "**READY FOR AUDIT**" under PROD-Q children | Findings A1-003 and A1-013 listed READY FOR AUDIT rows under CLOSED parents. The parent PROD-Q is now OPEN for the live slice (L567, DP-41) and PROD-Q-R1-R7-Q is IN PROGRESS (L256), so the rows no longer sit under a CLOSED parent. | Confirm no READY FOR AUDIT row remains under a `[x] CLOSED` parent. | Settle now (confirmation) |
| R-16 | 2021 | "22 `FRZ-*` families / 168 initial OPEN criteria" | Historical count at the time of ENTERPRISE-FREEZE-CONTROL-01. Current: 225 rows in 26 families (matrix Appendix A headings; roadmap L240, L581, L1962 say "225 / 26"). Not a contradiction if read as history. | Confirm the row says "at establishment". | Settle now (confirmation) |

### 2.3 Findings already fixed in the roadmap text (no hunk)

Evidence is the roadmap line shown; each should be re-read by W5-05 before it is counted as fixed.

- A1-001 DIST-SCALE-X two statuses: L1045 and L572 now agree (CLOSED — OPERATOR SCOPED ACCEPTANCE).
- A1-002 PROD-Q three statuses: L567, L254-L258, L2229 agree (OPEN for the live slice, DP-41).
- A1-005 prose-only ids: taxonomy at L308-L318.
- A1-006 twelve-stage table/ledger divergence: table at L337-L354.
- A1-009 SCHED-01: L472 and L2077 both read scoped evidence only.
- A1-010 / A7-020 TRACE-X RFA rows: L333-L335 (kept as R-12 for the later gate).
- A1-014 PROD-Q subordinate ids: L321-L331.
- A1-019 EBH-6 ledger row: L2240 exists.
- A1-020 PDC-X "not started": the only "not started" hits are SFX and SEF rows (L583-L585, L1327, L1352, L2249-L2250); PDC-X is closed at L581.
- A1-022 placeholder row: grep for "Fill on closure" finds nothing.
- A1-023 / A2-010 AW-7C child chain: L2068 "SUBSUMED — LINEAGE ONLY".
- A1-024 GOV-X1-GR10 closure SHA: L2080 carries one.
- A2-011 docs-only SHAs: rule at L370; **not** re-measured per row.
- A2-018 SFX pre-freeze text: L1289 reads `SFX_PRE_FREEZE_DOCS_CLOSED` reached.
- A2-028 TOOL-LIFE-X P0 SHA: L2237 says "reconciled from erroneous `76a98cb3…`".
- A2-036 ENT-AUDIT-X pins: L579 marks the B6 pin "historical".
- A4-012 EBH-2A..2D: L406 (owned by the EBH-2* group, not separate stages).
- A5-005 stale cert SHAs: L2015-L2016 carry the marker.
- A5-008 Tier-0 to Tier-3 import: boundary-claim note at L400.
- A2-002 is **not** fixed (R-01).

## 3. Checklist rows

Checklist base facts (measured): 225 criterion rows in one block at L111-L335 under the header at L109; statuses 109 `OPEN`, 108 `PASS`, 8 off-vocabulary (6 `PASS — SCOPED`, 1 `PASS (EVOL-X SCOPED)`, 1 `PASS — COMPENSATING (SCOPED)`); 0 `BLOCKED`; 0 `N/A — WITH EVIDENCE`. These counts equal the matrix "Counts" table (matrix L255-L262).

Existing split at the base: the checklist already has a Path B scope table (L64-L66), a live-scoped list (L68), a rule (L70) and a per-row A/B table of 18 parent rows (L76-L95; rows REG-08, SEC-01, SEC-04, SEC-05, SEC-06, SEC-09, REL-03/05/08/09/10/11, PRD-02, PRD-03, PRD-04, PRD-08, PRD-11, PRD-12), with PRD-01 explained at L97 and the all-architecture list at L99. Matrix Appendix B (matrix L629-L645) is the target form. The 14-row chain of matrix L645 (PRD-04/11/12, REG-08, REL-03/05/08/09/10/11, SEC-01/05/06/09) is fully covered by the table. The 18 table rows are the 14 plus PRD-02, PRD-03, PRD-08, SEC-04.

The checklist contains no text for X-1 or X-2 and no `NOT_CLAIMED` or `OD-AF-18` (grep: one hit, L221, which names E2B/Modal/Daytona).

| Id | Line | Quote | Conflict with Appendix B / OD-AF-18 / X-1 | Options (not chosen) | Timing |
|---|---|---|---|---|---|
| C-01 | 68 | "`FRZ-SEC-01`/`05`/`06`/`09`" (live-scoped list) | Appendix B says SEC-05/06 are "not L66", "not Path B rows" (matrix L640, L641, L643). The checklist list names them as live sub-rows. The matrix cites L66, but at the base L66 is a table row and the list is L68, so the matrix reference is stale. | (a) Remove SEC-05/06 from the live list and keep them as architecture rows plus a provider exclusion. (b) Keep them as live sub-rows and amend Appendix B. (c) Keep both, with the provider part moved to an exclusion note. | Operator (gate meaning) |
| C-02 | 81 | "isolation of each production sandbox substrate or provider" | Appendix B: for the named providers E2B/Modal/Daytona the B part is `NOT_CLAIMED` and N/A WITH EVIDENCE. The table gives B status `OPEN` under `PROD-Q`. X-2 says frozen-scope exclusion; the admission and isolation gates must still PASS. `NOT_CLAIMED` is not in the checklist vocabulary (L26-L32). | (a) B status `N/A — WITH EVIDENCE` for the named-provider slice, needs an evidence file and a row verdict. (b) B stays `OPEN` with a note that the named providers are excluded. (c) Add `NOT_CLAIMED` to the vocabulary (a vocabulary change, reserved). | Operator; evidence file later |
| C-03 | 82 | "production trust qualification per provider" | Same as C-02, plus Appendix B (matrix L641) says the exclusion wording "must not cover plugin trust". The A text at L82 already covers plugin trust. | As C-02; whichever is chosen, keep plugin trust in A. | Operator |
| C-04 | 90 | "replaceability and qualification-gating mechanism" (PRD-02 A) | Appendix B gives PRD-02 no architecture part ("EBH-5/6 replaceability stays in the RPL rows", matrix L636). X-1 lists PRD-02 as a live part. The checklist table gives an A row and the main row text (L250) calls structural replaceability architecture-scoped. | (a) Delete the A row and point to the RPL rows. (b) Keep the A row and amend Appendix B and X-1. | Operator |
| C-05 | 80, 91, 93 | "production-bypass census and static gates" (PRD-08 A) | A-part wording differs from Appendix B: SEC-04 "auth bypass gates over the product graph" against "auth bypass = 0 in code and composition"; PRD-03 "fail-closed mechanism for unsupported configuration" against "fails closed in STRICT; negative test"; PRD-08 "census and static gates" against "production-only bypass = 0 (gate)". The Appendix B forms are measurable and name a negative test. | Align the checklist A text to Appendix B, or the reverse. Pure wording, but it changes what PASS needs. | Settle now after the Operator picks the form |
| C-06 | 219, 251, 256 | "remains **`OPEN`** until **`PROD-Q`** live gate" | The row notes of SEC-04, PRD-03 and PRD-08 carry Path B text that matches X-1. They also hold long scoped-evidence prose (D1/D1b, D4, P2, P3) that is historical, not PASS evidence. Needed hunk: none for X-1; optional trim. | Leave, or move the prose to the evidence log. | Settle now |
| C-07 | 220 | "global criterion remains OPEN — PROD-Q still required" | Matrix L640 names this text as needing a DOC_PATCH. With OD-AF-18 the sentence wrongly makes PROD-Q the owner of the provider part. | Reword to "architecture part PASS required; provider part per C-02". | After C-02 |
| C-08 | 221 | "production provider qualification remains OPEN (PROD-Q)" | Matrix L641 and L645 name this as the second DOC_PATCH (the matrix says "L223", stale; actual L221). | As C-07. | After C-02 |
| C-09 | 271, 276-280, 311, 323 | "PASS — SCOPED" (EVOL-01/06/08/09/10, FRZ-11), "PASS (EVOL-X SCOPED)" (EVOL-07), "PASS — COMPENSATING (SCOPED)" (AUD-10) | Eight off-vocabulary labels. Allowed statuses at L26-L32 are OPEN, PASS, BLOCKED, N/A — WITH EVIDENCE. Decision OD-AF-08 (matrix L243): the 8 become PASS with a linked limitation only after the independent W7 row verdict; AUD-10 stays non-PASS until PT-AUD-ENFA. Finding A3-001. | (a) Keep the labels until W7 (matrix path). (b) Normalise now to `PASS` plus a limitation column (violates OD-AF-08 timing). (c) For AUD-10, `OPEN` with the compensating evidence noted. | Later gate (W7 row verdicts, PT-AUD-ENFA); Operator for (b) |
| C-10 | new text | (none at base) | Spec W5-04 requires X-1 and X-2 recorded. The checklist has neither. | Add a short exclusions table matching spec X-1, X-2 (X-3 is PLG-02, outside W5-04). Location is the author's choice. | Settle now after C-01 to C-04 |
| C-11 | 63 | "**`new global FRZ PASS = 0`**" | The Path B note says no row changed to PASS, yet the checklist holds 108 PASS and 8 PASS-prefixed labels. True only as "this amendment adds none". The matrix and audit may read it as a total. | Reword to "this amendment adds no PASS". | Settle now |

Stale reference list for the matrix (matrix is in the PT-D10 write set, not edited here): matrix L631 and L643 cite "L66" (now L68), L641 and L645 cite "L223" (now L221), legend L240-§2.6 cites plan lines.

Findings seen fixed in the checklist: A3-001 sentence "FRZ-AUD-* remain OPEN" (L47 now conditional), A3-001 broken table (one block L111-L335), A3-002 (matrix status reconciliation, matrix L243), A3-005 (EVOL-09 closing stage wording at L279), A3-015 "GOV-X*" (0 hits). Not re-measured: A3-006 (24 PASS rows without SHA), A3-010 (Q2-D2), A3-020, A3-024 (REG-10), A3-029, A1-008, A6-004.

## 4. Planned figures 36, 20 and 88

| Figure | Source (file:line) | Measured | Reconciliation |
|---|---|---|---|
| 36 hunks, 27 certification statements (roadmap, PT-D09) | `WP12_DAG.md:129`; `WP12_TICKETS_DRAFT.md:42`; `continuation/w5/PT-D09_PREP.md:25` (ticked, scaffold `T-IGX-053-D`) | 12 rows needing change (R-01 to R-12), 4 to confirm (R-13 to R-16); about 19 of the 34 listed findings already fixed in the text | Not reproducible. Rows R-01..R-12 map to the findings A2-002, A2-015, A2-008/041/048, A5-004, A2-029, A1-004, A1-010, A1-021 and the TOOL-LIFE-X / SKILL-X wording. A hunk count depends on how edits are cut (one finding may need several hunks, R-01 and R-11 share one). "27 certification statements" has no list in the repository. Note: `ARCH_FREEZE_NODE_LEDGER.md:315` also says "36 hunks" but for PT-D07 (23 files), a different node; the equal number may be a copy. |
| 20 hunks (checklist, PT-D10) | `WP12_DAG.md:130`; `WP12_TICKETS_DRAFT.md:43`; `PT-D10_PREP.md:25` (unticked, "A-B split SEC-04/05/06") | 11 rows (C-01 to C-11) | Not reproducible. The A/B table already exists, so fewer hunks are needed than when 20 was planned. 20 could include one hunk per split row (18 table rows) plus the two SEC rows' text; that reading gives 20 only if the table were still to be written. A guess, not a finding. |
| 88 hunks (PT-AUD-DOC) | `WP12_DAG.md:135`; `WP12_TICKETS_DRAFT.md:94`; `PT-AUD-DOC_PREP.md:16` ("88 hunks (WP-9 change certification statements)") | 16 + 11 = 27 map rows | 36 + 20 = 56, not 88. The text says "across WP-9", so 88 is a WP-9 total that may include other documents (PT-D07 36 hunks, PT-D01 19 hunks in `WP12_TICKETS_DRAFT.md:10`). 36 + 20 + 19 + ... cannot be rebuilt from the repository. No match is forced. |

Findings the figures refer to: the PT-D09 list at `WP12_TICKETS_DRAFT.md:143` has 34 ids (the plan says "33 findings + 10 attached"; the 10 attached are not identified anywhere I read). The list is: A2-002, A5-008, A4-012, A1-009, A1-001, A1-002, A1-003, A1-004, A1-006, A1-010, A1-020, A2-008, A2-014, A2-015, A2-029, A2-041, A1-014, A1-023, A1-021, A7-020, A2-036, A1-013, A2-010, A2-048, A5-004, A1-005, A1-019, A1-024, A2-011, A2-018, A2-028, A2-039, A1-022, A5-005. For the checklist (PT-D10, "13 findings + 7 attached") the repository lists A3-001, A3-002, A3-005, A3-006, A3-010, A3-015, A3-020, A3-024, A3-029, A1-008 and A6-004 as checklist findings (11 found by search; 13 + 7 not reproduced).

Already fixed on development (text measured, section 2.3): A5-008, A4-012, A1-009, A1-001, A1-002, A1-006, A1-010, A7-020, A1-014, A1-020, A1-023, A2-010, A2-036, A1-005, A1-019, A1-024, A2-018, A2-028, A1-022, A5-005 (20 ids). Fixed in part or unconfirmed: A1-003, A1-013, A1-004, A2-011, A2-014, A2-039. Not fixed: A2-002, A2-015, A1-021, A2-008, A2-041, A2-048, A2-029, A5-004.

## 5. Review guide for the W5-05 auditor

Do not trust this map. Re-measure at the then-current SHA and treat each row as a claim to test.

1. Fix the base: record the SHA you read, and diff the two files against `736a978d77fd479d4a3f9b4332d1116a08555a4d` to see what moved. Re-find each line by quote, not by number.
2. Every hunk must change a statement toward the evidence, never past it. For each hunk: read the changed sentence, find the evidence file it cites, and open that file at that line. A SHA or "PASS" in the text must exist in an artefact in the repository (check with `git cat-file -e` and the cited record).
3. R-01 to R-04, R-07: open the audit record named for the stage. Confirm independence by auditor identity, protocol and artefact. If none, the new wording must not say "independent". Check the new wording appears in the section (§3.0.4, §3.0.5), the §3 row and the §5 ledger row, and that the three agree.
4. R-05, R-06: confirm an audit artefact exists in the repository (not `.tmp`). If not, the hunk must say so.
5. R-08, R-10, R-11: wording only. Confirm no status cell changed.
6. R-12 and R-15: count rows still `READY FOR AUDIT` under `[x] CLOSED` parents; the expected count is 0, and the two TRACE-X children must still be treated as open by the ARCH-FREEZE counter.
7. Checklist C-01 to C-04: compare each A and B cell with matrix Appendix B and the contract manifest exclusions (`NOT_CLAIMED`, X-2). Confirm: no tenant, fail-closed, contract or execution-protection obligation sits only on B; plugin trust stays in A; PRD-01 has no A part. Confirm a row N/A WITH EVIDENCE has an evidence file and a row verdict.
8. C-09: confirm no label is normalised to `PASS` before its W7 verdict, and AUD-10 is not `PASS`.
9. Count check after the edits: 225 rows; 0 rows lose or gain a status except by an Operator decision; statuses only in the allowed vocabulary unless the vocabulary change is itself decided. Run the same counts as section 3.
10. Check the author did not edit the register, matrix text beyond the listed stale references, or any file outside the write set (roadmap, checklist, matrix). Check no hunk is an acceptance on someone else's behalf.
11. Record per hunk: id, verdict, evidence read. A hunk with no evidence read is not reviewed.
12. Sampling: where this map says "not re-measured" or "not checked", the auditor reads the rows directly.

## 6. Not checked

- Roadmap: §1 L34-L107 except L97; §2.0 to §2.0.2 L127-L245 (read L246-L281 only); §2.3 to §2.5 L356-L387; the bodies of §3.0.1 to §3.0.10 and §3.1 to §3.x (L589-L1968) except L717, L833, L1043-L1050 and the greps above; §4 (L1970-L2002); §5 ledger L2003-L2260 except the rows quoted; §6 and trailing amendments (L2261-L2465), including the three "Cursor stage status" lines (L2400, L2431, L2459).
- Roadmap: the stage table L419-L588 was read as status cells for about 20 stages only. The 163 and 37 counts are text counts, not a per-stage check.
- Records cited by the roadmap were not opened (audit pass records, closure matrices, reconciliation documents, `CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, the IIAC protocol).
- Checklist: row evidence text of rows other than SEC-04/05/06, PRD-01/02/03/08 and the eight labels; the evidence log (L360 onward); the roadmap-stage linkage tables (L537 onward).
- The register status column was not updated and was not edited here.
