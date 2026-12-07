# Enterprise Campaign: closure criteria C01-C25

Requirement register of the [Enterprise Campaign roadmap](ENTERPRISE_CAMPAIGN_ROADMAP.md). It states what must be true; it does not state how work is organised or executed.

## Provenance

Recovered on 2026-12-07 from the EQO-CLOSURE v2 master plan, which was never committed to the repository (`eqo_closure_master_7499b85e.plan.md`, Polish, SHA-256 `a7b0c49d3bdd99dee863a304f26c853b07b0cbd1c26a2cbaf153c361c3511d5e`, sections 4 and 6). That file recorded that no independent review of it had been performed. The "Source wording" column is the literal criterion title; the "Met when" column restates the source's own reasons for not yet meeting it. This register is the repository copy: the external file is not needed to execute or close the campaign.

Statuses recorded in the source are historical and are not repeated here. The latest published status is in the [closure matrix](enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md).

Binding: the "Met when" column, the closure rule and the acceptance rules below. The Polish source wording is a historical title kept for traceability; words in it about publication mechanics (C21: commits and PR) add no condition beyond "Met when". "Independent" is a property of the evidence, not a way of organising work.

## Criteria

| ID | Source wording (Polish) | Met when |
|---|---|---|
| C01 | Rozliczenie findingów A | Every Campaign A finding ID (240: 239 open, 1 merged) has a disposition against current code. An open historical row is not by itself a present defect. |
| C02 | 51 findingów B | Each of the 51 Campaign B finding IDs has a disposition. |
| C03 | WB01-WB12 | All twelve Campaign B work areas are executed, not only registered. |
| C04 | Campaign C | Both Campaign C finding IDs are disposed and the required replay is executed. |
| C05 | EDER | All 1073 evidence-debt rows (1069 + 4) have a disposition; triage gate rules below. |
| C06 | FRZ | Every mandatory FRZ criterion has evidence on the current product and no architecture criterion required by N4 is open. A checklist row is not promoted without that evidence. |
| C07 | Brak nierozstrzygniętego BLOCKER w zakresie EQO | No unresolved BLOCKER-severity finding remains. A merge without a gate run does not remove a blocker. |
| C08 | Naruszenie krytycznego invariantu | Absence of a critical-invariant violation is verified on the qualified revision. Evidence from an unpublished local revision does not count. |
| C09 | Wymagane rekwalifikacje | All required requalifications are done. |
| C10 | Change-impact zmian produktu | Every product change between the audit baseline and the qualified revision has a change-impact classification. |
| C11 | Dowody na właściwym SHA | Evidence is bound to the revision it claims to qualify. |
| C12 | Brak nieautoryzowanych wyłączeń scope | No scope exclusion lacks authority, including later Campaign B, C and D scope. |
| C13 | Brak niejawnych odstępstw | No implicit deviation exists; verified. |
| C14 | Czerwone testy | No unexplained failing test. A known-red entry is not a waiver. |
| C15 | Brak nieautoryzowanego fallbacku w PRODUCT/STRICT | No unauthorized fallback in PRODUCT or STRICT modes; verified on the qualified revision. |
| C16 | Brak obcej władzy wykonania | No execution authority outside the platform's own; verified. |
| C17 | Tenant isolation | Tenant isolation is verified on the qualified revision. |
| C18 | Residua z właścicielem | Every residual has an owner; none is missing, unmapped, unresolved-shared or of unknown impact. |
| C19 | Audyt niezależny według IIAC | Independent audit under IIAC in force covers the delivered code, not only the Campaign A dossier. |
| C20 | Dossier odtwarzalne | Reproducible evidence dossiers exist for Campaigns A, B, C and D. |
| C21 | Commity i PR opublikowane | All qualified code and evidence is published on the integration branch. |
| C22 | Spójność z kanonem | Consistency with the canonical architecture documents is verified after the product changes. |
| C23 | Brak dublowania EQO i ARCH-FREEZE | Each functionality has one implementation owner across both roadmaps; verified. |
| C24 | Impact freeze rozliczony | No finding has unknown freeze impact; open BLOCKS impacts are not deferred past freeze. |
| C25 | Rekord zamknięcia EQO | The EQO closure record exists. |

**Closure rule.** The campaign's quality oversight is closed only when no mandatory criterion is `NOT_MET`, `BLOCKED` or `NOT_VERIFIED`, each with the evidence revision recorded; otherwise it is reported as not closed with the exact blockers. The source does not mark any criterion optional, so all 25 are mandatory. Partial evidence never meets a criterion.

## Acceptance rules carried with the criteria

### Finding disposition (C01-C04)

For C01-C04 an exact blocker is not a disposition: a finding is disposed only by a delivered fix, a completed requalification, a recorded owner decision that settles the finding (not one that defers or holds it), a written and justified "no action", or a limitation accepted by the Operator. A recorded blocker keeps the criterion unmet.

- Campaign B and C findings aside, every remaining open finding has a disposition. Disposition does not always require closure with evidence, but an accepted limitation needs an Operator decision. A defect never becomes a residual by silence.
- A finding marked for no further action carries a written reason why that is complete.
- Each of the 51 Campaign B IDs has exactly one owning work area:

| Area | Subject | Finding IDs (`EQOA-` prefix) |
|---|---|---|
| WB01 | Governance and execution authority | A1-021, A4-015, A4-044, A5-003, A7-030 |
| WB02 | Tenant isolation | A4-006, A4-027, A7-009, A7-028, A7-031, A8-006 |
| WB03 | Fail-closed | A4-026, A4-031, A4-037, A3-027 |
| WB04 | Security | A2-047, A7-013, A5-015 |
| WB05 | Architecture boundaries | A2-009, A4-007, A4-020, A3-011, A7-021 |
| WB06 | Configuration and neutrality | A4-025, A4-042, A5-002 |
| WB07 | Recovery and durable execution | A2-043, A2-049, A4-034, A4-045 |
| WB08 | Model, context, memory | no exclusive ID; reachability verdict on current memory and context code |
| WB09 | MCP, tools, skills | A2-027, A4-040 |
| WB10 | Trace and evidence (can a trace be fabricated now) | A2-019, A2-030, A5-012 |
| WB11 | Assurance engine, including skip/xfail and known-red accounting they point to | A6-007, A7-037, A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A7-003, A7-007 |
| WB12 | Cross-domain invariants | A3-019, A4-039, A4-047, A5-010, A8-020, A2-031 |

- Separately from the 51: A4-003 and A4-004 need a gate run; A2-001 and A2-002 need independent exact-SHA evidence for TOOL-LIFE-X, SKILL-X and DIST-SCALE-X; A0-007 closes only with IIAC in force; A5-007 closes with the ROADMAP-REPLAY-X counter; A3-012 closes with TENANT-X requalification; every known-red row has a root-cause class on a named revision; A1-017, A2-017, A3-021, A7-005 and A7-029 keep BLOCKS impact until verified.

### Drift classification (Campaign C)

Each of these 18 surfaces is classified `NO_PRODUCT_DELTA`, `TARGETED_REPLAY`, `FULL_REQUAL_REQUIRED` or `UNKNOWN` from the actual diff since its recorded revision: TOOL-LIFE-X, SKILL-X, DIST-SCALE-X, TENANT-X, CONFIG-X, GOV-X, CTRL-X, TRACE-X, STATE-X, DUP-X, COMPAT-X, EBH-5/6/7, ROADMAP-REPLAY-X, ENT-AUDIT-X, IIAC, MCP-SERVER-X, PDC-X, CODEOWNERS delta. Campaign C closes only when both its findings are disposed, no surface is `UNKNOWN`, and each full requalification has an evidence revision or an exact blocker. A requalification owned by another roadmap is reused, not repeated.

### Evidence-debt rows (C05)

- One register only. Reconciliation totals must equal 1073.
- A row is `TRIAGED` only with confirmed owner, rated severity, known impact, classified next track, non-template closure conditions and a decided independent-audit need. Otherwise it stays `INGESTED` with the reason recorded.
- Mechanical derivation (severity from the source finding, track from next action, changed or unchanged evidence paths) never closes a row by itself. A missing path is `UNKNOWN`, not current.
- Unknown impact cannot become an accepted exception. Confirming owners, new exceptions and a change to BLOCKS impact are Operator decisions.

### Defects, revision changes and final challenge

- A confirmed defect is closed only by: reproduction, severity, reachability, owner, fix, targeted regression, independent verification, requalification of the affected delta, and recorded evidence. There is no iteration limit after which a critical defect becomes a residual.
- When the qualified revision changes, evidence whose inputs intersect the semantic impact is `INVALIDATED` and rerun; unaffected evidence stays on its revision. A verdict is never carried to another revision.
- The final challenge (Campaign D) runs on the freeze candidate and confirms: all finding and evidence-debt dispositions exist, no BLOCKER is open, no unknown freeze impact remains, scope exclusions have authority, and every evidence revision is an ancestor of the candidate or explicitly invalidated. It may invalidate the candidate. It is not a predecessor of the freeze candidate or of ARCH-FREEZE closure being reachable.
