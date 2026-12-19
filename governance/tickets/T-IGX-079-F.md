# T-IGX-079-F — INTELLIGENCE-X W0-C roadmap dependency amendments (II-W0-06 preparation)

Mandate: governance/mandates/M-005.yaml
Implementer session: local_0708ea8e-38f1-40a6-b710-4c22011bacb4

## Scope

Documentary preparation and authorized adoption batch for package **II-W0-06 — Roadmap dependency amendments** per [PLAN_T-IGX-079-F.md](plans/PLAN_T-IGX-079-F.md), [INTELLIGENCE-X-MASTER-PLAN.md](plans/INTELLIGENCE-X-MASTER-PLAN.md) §4.1, §4.2, and consolidated proposal [`II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md).

**W0-B preservation:** W0-B evidence, qualification records, R2 approval residuals, and `T-IGX-079-E` lifecycle remain unchanged by this preparation batch.

**Baseline publication:** W0-C contract @ `55002824dd62cd97b15c964b522a834241b04447`; preparation commit `6cc868f43eebcdfb74fa7e48038c53fc83dd5383` preserved on `development` ancestry.

**Functional scope (when approved for execution):** finite Foundation acceptance binding; preservation of mandatory AF predicates and Path B; EQO applicability decisions supplied externally; global roadmap registration with explicit quantifier exclusions; versioned SFX and SEF dependency overlays; II-FIND-11 reconciliation under separate authority; II-FIND-12 authoritative predecessor reconciliation; source-pinned before/after dependency graph; independent cycle validation; canonical documentary qualification; independent review and formal G6; operator closure; execution register reconciliation.

**Draft status:** Plan digest approved by the Operator on 2026-12-04 (see the historical approval record below) after the owner acceptances of checkpoint II-W0-C-OWNER-ACCEPTANCES-01. Execution remains blocked while S2 (ARCH-FREEZE closure) and W0-B rows 1-3 are open, `GATE-II-ENTRY` is `NOT_REACHED` and FOUNDATION-ACCEPTED is not established. Undefined normative write-set, required authority, or EQO applicability blocks execution.

## Plan digest

Plan digest: c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0

Historical record, superseded by mandate M-005: "Approved - operator @ 2026-12-04T09:43:08+01:00"
(digest c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0; chat answer "Akceptuję automatycznie wszystkie rekomendowane opcje")

## Approval history

**Decision ID:** OD-II-W0-06-G6-CLOSURE-01 — APPROVED (2026-12-13; recorded from the Operator chat answer, not an independently verified submission timestamp). Transcription of the Operator decision under explicit Operator authorization; not approval by the implementing agent.

**Operator statement (chat, English rendering):** Question: "Do you accept the G6 decisions for IIS-W0-06 as recommended?" Answer: "Yes, as recommended." The five decisions are those of section 7 of `II-W0-06_G6_INDEPENDENT_AUDIT.md`, recorded in [II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md).

**Scope bound:** Formal documentary closure of II-W0-06 within the G6 audit [II-W0-06_G6_INDEPENDENT_AUDIT.md](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_G6_INDEPENDENT_AUDIT.md) (merge `009a57846ade4a7bb06009ac33d9c171110889ec`), lifecycle `plan_approved` → `closed` for T-IGX-079-F, F-3 resolved as `C-SEF-01..03`, and register reconciliation only. No EXIT-W0, FOUNDATION-ACCEPTED, gate opening, W1 or product change.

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

## Write set

Taken from PLAN_T-IGX-079-F "Post-approval execution write-set".

- `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md`
- `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`
- `governance/tickets/plans/SFX-MASTER-PLAN.md`
- `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md`
- `docs/project/maintainers/qualification/scenario_factory_x/SFX_WAVE6_ENTRY_DECISION_PACKET.md`
- `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`
- `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_FIND11_FIND12_RECONCILIATION_RECORD.md`
- `governance/tickets/T-IGX-079-F.md`

## Review

Independent G6 audit: [II-W0-06_G6_INDEPENDENT_AUDIT.md](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_G6_INDEPENDENT_AUDIT.md) (merge `009a57846ade4a7bb06009ac33d9c171110889ec`), verdict CONDITIONAL PASS, accepted by OD-II-W0-06-G6-CLOSURE-01. The audit also stands as the independent review of the content of the elevated register edits of PR #1872; the formal review record of that PR is missing and the Operator waived it (OD-II-W0-06-G6-CLOSURE-01, decision 3).

## Lifecycle state

closed

Closed under OD-II-W0-06-G6-CLOSURE-01 (2026-12-13), record [II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md](../../docs/project/maintainers/qualification/intelligence_x/w0/II-W0-06_OPERATOR_G6_CLOSURE_DECISION.md). II-W0-06 is closed within its documentary scope; adoption `OD-II-W0-06-ADOPTION-01` (package `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`, adoption `5525623eacb33ec87faa4d0bf4c05fd70b48a408`, AM-12 `55eff1a9b4053c8dabbeaa4dfbe451c90406a2ef`). EXIT-W0 stays incomplete (IIS-W0-07 and IIS-W0-08 open); no gate opened; `FOUNDATION-ACCEPTED` not claimed.

## Checkpoint

**II-W0-C-M005-BINDING-PROPOSAL-01 (2026-12-07):** Proposed reading of the S2 / gate block of this ticket (U-01) and of the FOUNDATION-ACCEPTED record location (U-10): decisions D5 and D7 of [INTELLIGENCE_X_MANDATE_AUTHORIZATION_RECORD.md](../../docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_MANDATE_AUTHORIZATION_RECORD.md). In force only after the Operator merges the publication of M-005. This note records no approval and changes no digest, approval, write set or lifecycle state.

**II-W0-C-OWNER-ACCEPTANCES-01 (2026-12-04):** Affected-owner acceptances of proposal §9.5 rows 4-11 and Operator digest approval recorded. **Operator chat statements (exact, 2026-12-04):** earlier „Ja pełnię wszystkie role, przygotuj briefy”; then, at 2026-12-04T09:43:08+01:00, „Akceptuję automatycznie wszystkie rekomendowane opcje. Możesz to oznaczyć jako moją akceptację wszystkich wymaganych zgód.” **Interpretation:** the Operator, declaring that they hold all domain roles named in R0, adopted the proposed statements R0 and R4-R11 verbatim as their owner acceptances; each acceptance carries the scope limits stated in its brief ("not accepted" parts). Source of the statements: owner acceptance briefs (session artifact `.tmp/session/II-ORCH-20261204/079F/OWNER_ACCEPTANCE_BRIEFS.md`, not a tracked record). Accepted statements (verbatim, Polish):

- R0 (role declaration): „Oświadczam, że pełnię role: EQO owner, ARCH-FREEZE/AF owner, governance, Roadmap authority, SFX owner i SEF owner dla akceptacji §9.5 wierszy 4–11 propozycji II-W0-06; nie dotyczy wierszy 1–3 (W0-B).”
- R4 (EQO C01-C25 and SFX sources): „Jako EQO owner i governance akceptuję wiązanie źródeł z P §5, §6.0.2 i §6.4 `source_bindings` oraz wejść SFX z §7.1, bez wnioskowania o zastosowalności.”
- R5 (SCOPED_FOUNDATION_ACCEPTANCE, S1): „Jako Operator, ARCH-FREEZE/AF owner i EQO owner zatwierdzam `SCOPED_FOUNDATION_ACCEPTANCE` jako definicję S1 według manifestu v1.2 z P §6.4 i grup FA-G-01, 03, 04 z §6.5; bez S2/S3 i bez spełnienia kryteriów.”
- R6 (EQO C01-C25 applicability): „Jako EQO owner akceptuję klasyfikację C01–C25 z P §6.0.2 wiersz po wierszu (10 REQUIRED, 12 SCOPED, 2 INHERITED, C25 NO_ADDITIONAL_GATE); status macierzy ≠ spełnienie.”
- R7 (INTELLIGENCE-X in the global roadmap): „Jako Roadmap authority i ARCH-FREEZE owner akceptuję rejestrację INTELLIGENCE-X w globalnej roadmapie wraz z wykluczeniami W0C-D-AF-EXCL i W0C-D-SCEN-EXCL; edycja normatywna po zatwierdzeniu planu, bez usuwania poprzedników.”
- R8 (SFX overlay): „Jako SFX owner akceptuję addytywną regułę P §2: `SFX-P5+` wymaga istniejących predykatów `GATE-SFX-ENTRY` oraz `GATE-INTELLIGENCE-CONSUME`; R1/R2 bez zmian.”
- R9 (SEF overlay): „Jako SEF owner akceptuję P §3: zakresowa konsumpcja Intelligence wymaga `GATE-INTELLIGENCE-CONSUME`, niezależna inżynieria SEF nie; OD-SEF-02 opcja 3 bez zmian.”
- R10 (II-FIND-11, T-IGX-070-C digests): „Jako SFX owner i governance akceptuję kontrakt uzgodnienia II-FIND-11 z P §7.1 (6 punktów, bez antydatowania); zmiana `T-IGX-070-C` tylko osobnym, autoryzowanym batchem.”
- R11 (II-FIND-12, READINESS vs quantifier): „Jako Roadmap authority i SFX owner akceptuję doprecyzowanie II-FIND-12 z P §7.2: SCENARIO-READINESS-X jest wymaganym, nie jedynym poprzednikiem; zbiór poprzedników bez zmian.”

**Caveats and limits:** (1) R0 independence risk: the same person gives the direction, the owner acceptances and `Approved:`; independence comes only from the later formal G6 / independent audit, which this record does not replace. (2) R4: the witness script `.tmp/session/ii-w0-c-finite/manifest_witness_1_2.py` is not present locally; per the proposal the published JSON is treated as authoritative, and the reproduction is not repeated here. (3) R10 accepts the contract only and does not modify `T-IGX-070-C`. (4) R5 and R6 do not accept S2/S3, opening of `GATE-II-ENTRY` or satisfaction of any criterion. **Digest approval:** this satisfies the condition of II-W0-C-OPERATOR-CONDITIONAL-DIGEST-APPROVAL-01; the `Approved:` line binds plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0` (unchanged). Lifecycle `plan_pending` -> `plan_approved`. **Still open:** S2 (ARCH-FREEZE closure), W0-B rows 1-3; `GATE-II-ENTRY` `NOT_REACHED`; FOUNDATION-ACCEPTED not established.

**II-W0-C-OPERATOR-CONDITIONAL-DIGEST-APPROVAL-01 (2026-12-04):** The Operator approved plan digest `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`, conditional on the affected-owner acceptances per proposal §9.5 rows 5–11 and the EQO classification acceptance (plan preconditions (a)–(b)). **Question (exact):** „Czy po uzyskaniu akceptacji właścicieli (§9.5, wiersze 5–11) zatwierdzasz digest `c89c189c…` planu PLAN_T-IGX-079-F?” **Operator statement (exact):** „Tak, zatwierdzam”. Source: Operator chat @ 2026-12-04. The approval line is deferred until the rows 5–11 owner acceptances and the EQO acceptance are recorded; it must then bind this same digest, or approval must be re-requested if the plan changes. No owner acceptance is obtained or claimed. Lifecycle `plan_pending`. Not executable.

**II-W0-C-PLAN-CORRECTION-BEFORE-APPROVAL-01 (2026-12-04):** Operator decision "fix first": PLAN_T-IGX-079-F corrected before digest approval. Four corrections: (1) §9.1 → §9.5 rows 5–11 (affected-owner acceptances); (2) authority order aligned with proposal §9.0.1 (owner acceptance before plan/Operator approval; Operator approval does not substitute for owner acceptance); (3) write-set row 7 added for the II-FIND-11/II-FIND-12 reconciliation record (ticket row renumbered to 8); (4) rows 2–4 (protected roadmap/master plans) formally authorized amendment per master plan line 450 (competent owner acceptance as the authorizing evidence). The review premise of a master-plan edit was not confirmed: the master plan is not in the write-set. Old plan digest `23a1c98dbc9ae0baa6a0d8e4c652943910642f70b983b5710497e24c51f7b5ff`; new plan digest `717351f6df53e1703787efbfefc8687cb71e24fd4bada1d8a2966fcaebff7ddf`. Proposal line ~1121 still cites the old digest (later rebind). Lifecycle `plan_pending`; no `Approved:` line; no owner acceptance obtained or claimed. Follow-up (T10 review): wording aligned; digest `717351f6df53e1703787efbfefc8687cb71e24fd4bada1d8a2966fcaebff7ddf` → `c89c189c543164a4270392d86386fb39ff552fb0b4af1d0af21673d20a7086f0`.

**II-W0-CROSS-ROADMAP-DEPENDENCY-RESOLUTION-01 (2026-11-30):** Cross-program dependency settlement @ preparation baseline `e9b638517076c70cfae381b65cd7b9102d7f4f86`. Record-only reconciliation per proposal §9.1.1; R2 digest `3cbe9efab492e966ea6a6ed137a13bba26c79fb54f555c215612e03b831eda4d`; **no** global PASS on W0B-R-*; Foundation S1 mechanically settled (manifest v1.2, §6.3–§6.5, §9.2–§9.3); **S2 not established**; `GATE-II-ENTRY` `NOT_REACHED`. Preconditions A–G: A satisfied; **B partial** (S1 mechanical settlement). Lifecycle **`plan_pending`**. Terminal: `W0_CROSS_ROADMAP_DEPENDENCIES_RESOLVED_S1_DEFINITION_READY_FOR_PLAN_APPROVAL`.

**II-W0-CONSOLIDATED-AUTHORITY-RESOLUTION-01 (2026-11-29):** Delta 1.4 — Operator decision `OD-II-W0-C-SCOPED-ADOPTION-01` recorded (architectural direction only). **Operator statement (exact):** „Zatwierdzam OD-II-W0-C-SCOPED-ADOPTION-01 dokładnie w przedstawionym zakresie. Autoryzuję skonsolidowane rozliczenie właściwych akceptacji domenowych i zależności W0-B/W0-C, z zachowaniem wszystkich wymienionych warunków i ograniczeń.” **Source:** Operator chat @ 2026-11-29. **Preconditions A–G:** A satisfied; B–G unresolved. Lifecycle **`plan_pending`**; plan blob/digest unchanged.

**II-W0-FINAL-AUTHORITY-AND-DEPENDENCY-SETTLEMENT-01 (2026-11-29):** Delta 1.3 — §6.5 foundation authority residual joins (manifest v1.2); §9 four-group authority packet (A–D); W0-B dispositions from `T-IGX-079-E` (no W0-B re-qualification); manifest witness `manifest_witness_1_2.py` recovered; P01/P03 PASS; P02 exit 1 expected; `plan_pending`; plan blob/digest unchanged.

**II-W0-C-FINAL-MANIFEST-REPRODUCIBILITY-AND-CONVERGENCE-01 (2026-11-29):** Delta 1.2 manifest reproducibility — C07 membership=2, C04/C20/C21 source_records, dual membership/unique accounting, independent mechanical witness in `.tmp/session/ii-w0-c-finite/`; `plan_pending`.

**II-W0-C-FINAL-REQUIREMENT-CONVERGENCE-01 (2026-11-29):** Reconciled §6.4 manifest bindings, EDER `reg_id`, C07 severity/impact split, membership accounting; P02 exit 1 expected; P03 ticket-only exit 0; foreign `development` commits preserved; `plan_pending`.

**II-W0-C-FINITE-BINDING-AND-AUTHORIZATION-READINESS-01 (2026-11-28):** Orchestrator EQO classification (10 REQUIRED / 12 SCOPED / 2 INHERITED / 1 NO_ADDITIONAL_GATE); per-row Foundation binding records; SFX approval reconciliation contract; finalized execution write-set and documentary oracles in plan. Finite SCOPED manifest §6.4; exact post-approval write-set; DAG contract §8.5; Group A/B authority packet §9.2–§9.3. Terminal preparation target `W0_C_FINITE_BINDING_AND_EXACT_EXECUTION_PLAN_PUBLISHED_FOR_COMPETENT_AUTHORITY`. No adoption execution; no `Approved:` line.

**II-W0-C-M005-MIGRATION-01 (T-IGX-240-A):** ticket migrated to M-005. U-02: the affected-owner acceptances are recorded
in checkpoint II-W0-C-OWNER-ACCEPTANCES-01 of this ticket and that record holds; the pending status header of the
W0-06 proposal predates it and is reconciled by II-W0-06 execution.

**II-W0-06-G6-CLOSURE-01 (2026-12-13):** Operator OD-II-W0-06-G6-CLOSURE-01 accepts the G6 CONDITIONAL PASS for II-W0-06; F-3 resolved as `C-SEF-01..03`; the missing formal review record of PR #1872 is waived (the audit stands as the content review); lifecycle set to `closed`. Register reconciled: W0 formal package closures 6/6, total 6/69. `EXIT-W0` incomplete (IIS-W0-07 and IIS-W0-08 open); no gate opened; `FOUNDATION-ACCEPTED` not claimed. History above preserved.
