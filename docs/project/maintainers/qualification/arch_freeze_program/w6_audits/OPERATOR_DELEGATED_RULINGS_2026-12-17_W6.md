# Operator delegated rulings on W6 audit findings, 2026-12-17 (rewrite 2026-12-18)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (stage W6; items AFS-W6-01, AFS-W6-03, AFS-W6-08).

This record replaces the first version of the file (PR #2167, head `a8fabdd4`), which the review failed: it called the HIST-85 bar "met", omitted the AI-auditor independence ruling and the open C-4 condition, and cited the 1 h WL-7 run as a ceiling although the audit found it invalid.

## Delegation

The Operator gave two chat lines, verbatim:

1. 2026-12-17: "wybierz autonomicznie wszystkie rekomendowne opcje" (English gloss: "choose all the recommended options autonomously").
2. 2026-12-18: "kontynuuj autonomicznie roadmaope" (English gloss: "continue the roadmap autonomously"; the word is spelled as the Operator wrote it).

They were given in reply to the orchestrator's explicit, item-specific question, quoted in full (English gloss of the orchestrator's text):

> "1. W6-08: threshold 31/34 is not met (25/34). Recommendation: explicitly waive the threshold, on the basis that all 9 disagreements are baseline defects already tracked in CODE_FIX/C2; alternative ENT-AUDIT-X stays NOT CLOSED until repairs. 2. W6-03 TOOL-LIFE-X: the 'audit as artifact' option for F-03 requires the Operator ruling that an AI auditor session satisfies RM@499 independence. Recommendation: yes; the missing C-4 L2 inventory entry is then done as ordinary docs work. 3. W6-03 DIST-SCALE-X: the audit found even the WL-7 1 h evidence invalid (environment mismatch, non-WL-7 workload); rows 4,5,8,10,11,12,16 need RabbitMQ/Docker, forbidden by the environment freeze. Options: (a) narrow the scope to the ceiling the audit accepted (a requirement change) - recommended; (b) allow Docker/RabbitMQ for physical runs only; (c) leave NOT CLOSED, blocking M3."

The two chat lines are delegations to choose the recommended options. They do not by themselves record an acceptance.

Basis of each ruling: R-W6-08, R-W6-03-F03 and R-W6-03-DSX answer items 1, 2 and 3 of the quoted question. R-W6-03-F04 and R-W6-01-A6 were NOT part of that three-item question; they were among the recommended options the orchestrator offered on 2026-12-17, which the delegation "wybierz autonomicznie wszystkie rekomendowne opcje" answered, so they rest on that delegation alone. The Operator's merge of this PR is the item-specific acceptance for them, as for the others.

## Accepting authority

This record becomes the Operator's explicit, item-specific decision only by the Operator's merge of this PR. That merge is the acceptance; no other acceptance is claimed. Until the merge no ruling below is in force.

This record does not itself change any verdict. The independent auditor applies the rulings in an addendum to the affected verdicts; only that addendum changes a verdict status.

## Rulings

### R-W6-08 (waiver of the HIST-85 31/34 bar)

- Question: `AFS_W6_08_INDEPENDENT_VERDICT.md` (PR #2165) finds the HIST-85 sample FAIL: 25 of 34 rows agreed against the bar of 31 (line 12; section 4.4). Even counting only the seven disagreements with product-code defects at the base it is 27 of 34. Does ENT-AUDIT-X close?
- Ruling: the 31/34 bar is **explicitly waived**. It is not ruled met; the sample result stays FAIL (25/34).
  - Sample: 34 rows, 25 agreed, 9 disagreements: BND-05, CTR-01, CTR-02, CTR-06, PLG-01, REL-07, REL-09, REL-10, TYP-01.
  - Basis: every disagreement is a defect present at baseline `ba07ebaa3` and already tracked, none is new: D-01 BND-05 (WP-4 CODE_FIX T-IGX-043-H); D-02 CTR-01 (T-IGX-051-D); D-03 CTR-02 and CTR-06 (WP-4 CODE_FIX, `images_loader.py` `import ollama`); D-04 PLG-01 (T-IGX-043-J); D-05 REL-07 and REL-09 and D-06 REL-07 and REL-10 (T-IGX-043-B, A4-035/A4-036); D-07 TYP-01 (Appendix C2, DP-36, T-IGX-051-G). See verdict section 4.3.
  - Not covered by the waiver: no other HIST-85 candidate was re-judged. The 10 agreed pass candidates and the 15 agreed gap rows were judged only in the sample; the remaining pass candidates of the matrix are not re-judged. The verdict's DFC-W6-08-1 (re-judge the 19 matrix pass candidates in full, or treat them as gap rows, before any promotion that cites HIST-85) stays open, and HIST-85 alone cannot support any promotion.
  - Residual risk: the VALID_SCOPED_PASS_CANDIDATE class disagrees with code at its own baseline on 9 of 19 sampled rows (47 percent); unsampled pass candidates may hide further baseline defects. The defects themselves stay unrepaired until their CODE_FIX rows are executed.
  - The ENT-AUDIT CHANGED-SINCE rerun with extras, PASS 31/31 (verdict section 4.5), is unaffected.
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md` (PR #2165).
- Consequence: W6-08 ENT-AUDIT-X NOT CLOSED may be applied as CLOSED by the auditor addendum, recorded as closed by waiver of the HIST-85 bar, not as a met bar. The addendum states the residual risk above.

### R-W6-03-F03 (independent review artifact and AI-auditor independence)

- Question: `AFS_W6_03_INDEPENDENT_VERDICT.md` (PR #2162) line 68 offers option (a) for F-03: accept the W6-03 record plus DS-3 as the independent review artifact for the code-level criteria, which "requires ruling that an AI auditor session satisfies RM@499 independence". Line 20 states that whether an AI session satisfies RM@499 / Q2 independence is an Operator matter.
- Ruling: (1) option (a) is chosen: the W6-03 audit plus DS-3 is accepted as the independent review artifact for the code-level criteria of TOOL-LIFE-X. (2) The explicit ruling is made that an AI auditor session, distinct from planner, implementer, executor and signer as stated in verdict line 19, satisfies RM@499 independence for this purpose.
- Open condition (not met by this record): verdict line 73 requires C-4 item (2), the entry of `test_tools_side_effect_safety.py` in the L2 inventory. This PR adds that entry (section 5a of `TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md`); it counts as recorded only once this PR is merged and the auditor confirms it in the addendum.
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` lines 19, 20, 68, 73; DS-3 `enterprise_campaign/ECS-S5-42/ds3_audit_20261214/RESULTS.md`.
- Consequence: TOOL-LIFE-X may become CLOSED only after the C-4 item (2) entry is recorded and the F-04 ruling below is in force, both confirmed in the auditor addendum. Until then it stays CONDITIONAL.

### R-W6-03-F04 (OD-EC7 narrowing of criteria 7/8)

- Question: is the narrowing of TOOL-LIFE-X exit criteria 7 and 8 via OD-EC7 approved?
- Basis note: not part of the quoted three-item question; rests on the 2026-12-17 delegation alone, accepted item-specifically only by the Operator's merge of this PR.
- Ruling: approved (unchanged from the first version).
- Evidence: `docs/project/maintainers/qualification/TOOL_LIFE_X_R4_OD_EC7_RECORD.md`.
- Consequence: removes the F-04 condition for TOOL-LIFE-X; together with R-W6-03-F03 and the C-4 entry it is the basis for CLOSED in the auditor addendum.

### R-W6-03-DSX (DIST-SCALE-X scope narrowed; requirement change)

- Question: `AFS_W6_03_INDEPENDENT_VERDICT.md` rates DIST-SCALE-X NOT CLOSED (line 12): the WL-7 1 h evidence is invalid (manifest environment mismatch F1; harness not the locked WL-7 workload F2), and the RabbitMQ / Celery / Docker rows need infrastructure that the environment freeze forbids. What scope is claimed?
- Ruling: the DIST-SCALE-X freeze claim is narrowed (a requirement change) to the ceiling the audit independently accepted, with the checklist rows as the verdict states them (lines 92-107):
  - SCOPED (inside the ceiling, out of profile): rows 6, 7, 9, 13.
  - NOT PROVEN, recorded as NOT PROVEN and excluded from the DIST-SCALE-X freeze claim, not claimed as passed: rows 4, 5, 8, 10, 11, 12, 16. Row 11 includes WL-7 at any duration and the 14400 s soak.
  - Reason: the environment freeze forbids Docker and RabbitMQ, which these rows require.
  - This record does not say the WL-7 1 h evidence is valid; the audit found it invalid, and that finding stands. The earlier ruling that treated 1 h as the ceiling is withdrawn.
  - The remaining rows keep the verdict's own final status and nothing here upgrades them: row 1 (harness) and row 2 (adapters) NOT PROVEN, row 3 SCOPED (out of profile), rows 14 and 15 documentary only. Rows 1 and 2 are therefore likewise outside the freeze claim as NOT PROVEN.
- Evidence: `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md` (PR #2162), lines 12, 92-107, 129 (DFC-W6-03-4).
- Consequence: the auditor addendum may set DIST-SCALE-X to CLOSED at the narrowed scope only; the claim never covers the NOT PROVEN rows. DFC-W6-03-4 (parent closure still reads rows 11 and 16 as PASS (SCOPED)) needs a correction record and stays open.

### R-W6-01-A6 (unchanged)

- Question: how is the A6-006 semantic run, which needs vendor keys, handled in the omega run set?
- Basis note: not part of the quoted three-item question; rests on the 2026-12-17 delegation alone, accepted item-specifically only by the Operator's merge of this PR.
- Ruling: A6-006 is formally excluded from the W6-01 omega run set at this freeze (scope exclusion, not a PASS); the rest of omega W00..W35 is prepared by an executor with a preregistered manifest/charter and runners, heavy cases run in Operator mode or CI heavy profiles.
- Evidence: AFS-W6-01 omega run set (manifest and charter to be produced by the executor under W6-01).
- Consequence: W6-01 scope excludes A6-006; the exclusion is never claimed as a PASS.

## Status

No verdict, register row or decision register entry is changed by this file. Statuses change only through the independent auditor's addendum after the Operator's merge of this PR.

## Ratification

- PR #2167, which added this record, was merged as `43ae4352431c3e70bc481f72202edc28151197d4` by the orchestrator's automated publish-run path on the Operator's account. It was not a deliberate Operator merge, so this record's own acceptance condition (acceptance only by the Operator's merge of the PR) was not met by that merge.
- The Operator ratified it in chat on 2026-12-18, verbatim: "Ratyfikuję #2167" (English gloss: "I ratify #2167").
- The rulings above are accepted from the ratification on (2026-12-18), not from the merge. The rulings themselves are unchanged. As before, this record does not change any verdict; the independent auditor applies the rulings in an addendum.
