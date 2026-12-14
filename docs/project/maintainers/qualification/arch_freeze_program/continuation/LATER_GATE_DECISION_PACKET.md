# ARCH-FREEZE later-gate decision packet (PREPARED DRAFT)

> **Status: PREPARED DRAFT. Nothing in this file is decided, signed, accepted or recorded.** It grants nothing, sets no SHA-ladder rung and changes no register. The Operator (or the repository owner for the GitHub ruleset) decides; a decision exists only when written into the named record by that authority (I-9, contract C-DEC). Prepared 2026-12-14 on `development` @ `1725ee5aa`; G2 is not set. Item AFS-PREP-D.

Scope: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) (the spec; task text is referenced, not restated). Register: [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) (`REG`).

## 1. Triage

| Class | Decisions |
|---|---|
| Can be answered now | D12 KR-21 wording; D13 stale "UNSIGNED" status of the authorization record; S0 scope of the 2026-12-13 blanket order |
| Conditional pre-approval possible (rule now, binding SHA and signature after evidence) | D1 OD-AF-12 (commission only); D3 ruleset for `main`; D4 Path-B flags (rule); D5 post-freeze policy; D8 OD-AF-16b; D11a EDER D-0170/D-0172 |
| Only after evidence | D2 FCS; D6 OD-AF-14 / M3; D7 ENTRY; D9 OD-AF-15; D10 OD-ARCH-FREEZE-01; D11b EDER D-0173; D14 FRZ-FRZ, FORMAL_CLOSURE_PUBLICATION, CLOSED |

## 2. Facts that bound every decision (current sources)

- Authority text `governance/mandates/M-002.yaml` named by `REG:229` no longer exists (retired in #1345, `cd6ee42f7`). The register rule stays: "Since OD-AF-M002 (2026-12-06) no delegate signs ARCH-FREEZE work" (`REG:18`). Current rules: core Delivery/Autonomy and spec I-9.
- Reserved to the Operator, unchanged: "Roadmap decisions OD-AF-12, FCS, OD-AF-14/M3, ENTRY, OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01/DS-ADM" (`REG:243`); E-14: "FCS, M3, FRZ-FRZ, CLOSED: Operator. ENTRY and DS-ADM stay Operator" (`REG:142`); every GitHub setting or ruleset (`REG:246`).
- No agent signs (`REG:18`); the implementer or auditor of the work never settles its rung (E-14).
- Stale claims in older preps, corrected here (not edited there): `RB2_FCS_PREP.md` uses the train `arch-freeze/fc-train` and OD-AF-22 (superseded; development is the train, `REG:103`); `M3_PREP_CHECKLIST.md` M3P-2 says OD-AF-17 OPEN (decided option A, `REG:97`), "product tree = FCS" (spec I-3/N2: = G2) and "governance/tickets frozen" (tickets retired, #1345); `W5_PREP_DOSSIER.md` lists PT-S05 (WITHDRAWN, AF-SPEC-C1, spec `:823`) and the "20 green runs" idea (replaced by AF-SPEC-C4); `W7_ENTRY_PREP_DOSSIER.md` and `W7_DS_ADM_PREP_DOSSIER.md` assume ticket and delegate lines; `REG:39` says the OD-AF-16a delegation file is unpublished, but `iiac_evidence/ENT-AUDIT-X/operator_decisions/ENT_AUDIT_X_O1_SIGNING_DELEGATION_RECORD.md` exists (W5-12 must check it).
- Draft-text conventions: `<SHA>`, `<date>`, `<signature>` are blanks. No line in this file is a guard approval line.

## S0. Scope of the 2026-12-13 blanket order (answer now)

- **Question:** does "For all decisions choose the recommended answers autonomously without my participation" (`REG:359`) cover the rung and reserved decisions below?
- **Already settled?** Partly. That order lists transcribed rows AF-PKG2-* only; it names no rung. The same register keeps the rungs reserved after it (`REG:243-257`), and I-9 forbids inferring them. The 2026-12-04 delegation likewise: "Excluded from standing delegation: always-Operator items (G2, FCS, M3, ENTRY, FRZ-FRZ)" (`AF_STANDING_SIGNING_DELEGATION_RECORD.md:17`, superseded).
- **Options:** (a) rungs need an explicit per-rung Operator record; (b) the Operator extends the blanket order to named rungs in a new dated line.
- **Recommendation:** (a) for FCS, M3, ENTRY, FRZ-FRZ, CLOSED, OD-AF-15, OD-ARCH-FREEZE-01; (b) is acceptable for D4, D5, D8, D11a, D12, D13 (content decisions with evidence-checkable predicates).
- **Consequence:** (a) costs one short Operator line per rung; (b) removes interruptions but each use must quote the extending line.
- **Pre-approval / signer / record:** now; Operator; new row in `REG`. Draft: `S0 decided <date>: option <a|b>; named decisions: <list>; Operator <signature>`.

## D1. OD-AF-12 - RB-2 activation (AFS-W4-02, gate: IIAC IN_FORCE bound to G2)

- **Question:** activate IIAC policy `IIAC-2026-11-05.1` bound to the G2 SHA, with a certifier distinct from the activation delegate.
- **Settled?** Partly, only as history. `REG:96`: "Not yet decided". The delegation `operator_decisions/DELEGATION-ARCH-FREEZE-RB2-DEV-MAIN-2026-11-23.md:26` excludes "FRZ promotion, ARCH-FREEZE CLOSED, FCS, G2/M3 closure lines" and bound an older development tree; it does not bind G2.
- **Options:** (a) Operator writes the activation line personally after the audit; (b) Operator commissions an activation delegate by a new dated delegation, the line follows the validator grammar; (c) defer (G2 stays unbound, W4E and later blocked).
- **Recommendation:** (b) if the current validator accepts a delegate line, else (a). Check the grammar first: `ent_audit_x/IIAC_ACT_N11_RECOVERY_BATCH.md:73` says "Gate rejects delegate-only lines" while the 2026-11-23 delegation allows them.
- **Consequence:** (a)/(b) enable R and FCS; (c) stops the critical path. A wrong binding SHA invalidates the activation (return to W4).
- **Prerequisite predicate:** G2 set; AFS-W4-01 (PT-Q02) PASS at G2; manifest verdict PASS by a certifier distinct from the delegate; role-separation and manifest validators exit 0; `git diff G2 R` empty of product paths. Advance: only the commission (b), not the line (timestamp and G2 SHA needed).
- **Signer / record:** Operator (or named delegate under b); operator decision file `IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_*.md` (file named in the PT-Q03 handoff) plus a `REG` row.
- **Draft:** `OD-AF-12: option <a|b>; G2 = <SHA>; audit record <path>@<SHA>; certifier <id>; activation delegate <id or none>; decided <date>; Operator <signature>.` (the activation line is written only by the validator grammar, with its own timestamp).

## D2. FCS - product-freeze confirmation (AFS-W4-04)

- **Question:** confirm the product freeze at the FCS SHA.
- **Settled?** No. `REG:142`/`REG:247` keep FCS with the Operator; AF-SPEC-C5 only defines evidence ("`governance-fast` green in a CI run at the FCS SHA").
- **Options:** (a) confirm; (b) refuse and return to W3/W4 (new G2); (c) wait.
- **Recommendation:** (a) only when every predicate below holds; otherwise (c).
- **Consequence:** (a) starts W4E and W5 and fixes held paths = G2 (I-3); (b) re-runs G2, R, RB-2.
- **Prerequisite predicate (after evidence only):** IIAC validator IN_FORCE exit 0; checkpoint verification green with tested tree = FCS tree; held paths = G2; no EXPECTED-RED-UNTIL row of the known-red register unFIXED; D1 recorded. No advance approval (it would infer unmet evidence, I-9).
- **Signer / record:** Operator; ladder row in [`ARCH_FREEZE_SHA_LADDER.md`](../../ARCH_FREEZE_SHA_LADDER.md) plus `REG` row.
- **Draft:** `FCS = <SHA> (ancestor of development); evidence: validator <run>, checkpoint <run>, held-path diff <record>; decided <date>; Operator <signature>.`

## D3. GitHub ruleset 'Protect main' - add `boundary-gates` (AFS-W4E-03, repository owner)

- **Question:** add the required check `boundary-gates / boundary-gates` to the ruleset (id 20844442 per AF-SPEC-C3), no bypass actor.
- **Settled?** Partly. AF-SPEC-C3 settled: no GitHub-required checks on `development`, `main` restrictive, no settings change by agents (`REG:331-333`; spec `:115`). The change itself is not decided; `REG:246` reserves every ruleset to the Operator; `OPERATOR_DECISIONS_2026-12-04.md:36`: "changing GitHub rulesets is human".
- **Options:** (a) add it after the predicate; (b) leave it out (N10 and FRZ-AUD-10 LIVE then cannot be claimed); (c) add more checks (outside AF-SPEC-C3).
- **Recommendation:** (a). The workflow `.github/workflows/boundary-gates.yml` already runs on pull requests to `main` and `development`; merge policy lists it as required.
- **Consequence:** (a) a red boundary check blocks merges to `main`; a wrong check name blocks all merges to `main` (verify the exact name first).
- **Prerequisite predicate:** FCS recorded; PT-G01 gates green at FCS; DP-10 fixes landed; `boundary-gates` seen reporting on a PR to `main`; AFS-W4E-01 enforcement record. Advance: conditional pre-approval of (a) with that predicate is possible; the setting change is made by the owner afterwards, then the settings snapshot is taken.
- **Signer / record:** repository owner (settings change); `REG` row plus settings-API snapshot (trial records for W4E-04).
- **Draft:** `Ruleset <id>: add required check "boundary-gates / boundary-gates"; bypass actors: none; condition met at <SHA>/<run>; changed <date>; snapshot <path>; owner <signature>.`

## D4. Path-B flags on the 20 architecture rows (AFS-W5-02, PT-PB)

- **Question:** re-flag or ratify each row's Path-B flag.
- **Settled?** Partly. DS-4 DP-34/35 and OD-REM-06 classify Path B as live scope only (`REG:75`, `REG:91`); OD-AF-18 settles FRZ-SEC-05/06 as `NOT_CLAIMED` (`REG:40`). No per-row ratification exists; the roadmap row says "NOT delegated" (`w5/PT-PB_PREP.md`, AR Operator personally).
- **Options:** (a) ratify all 20 as architecture-scoped, keep only X-1 rows (PRD-01/02/03/08, SEC-04) on Path B; (b) per-row list by the Operator; (c) leave flags (W5-04 and W7-15 blocked).
- **Recommendation:** (a) with the spec acceptance rule "no tenant, fail-closed, contract or execution-protection row on Path B".
- **Consequence:** (a) fixes the A/B split used by W5-04, W7-15, W7-19; a wrong flag hides an open row.
- **Prerequisite predicate:** FCS; the per-row evidence table at the FCS SHA. Advance: the rule (exclusions list) may be pre-approved now; the per-row record only after the table.
- **Signer / record:** Operator (gate-meaning change); `REG` row plus per-row flag record in the Path-B checklist cells.
- **Draft:** `Path-B rule accepted <date>; per-row record <path>@<SHA> lists rows <ids>; no tenant/fail-closed/contract/execution-protection row flagged B; Operator <signature>.`

## D5. Post-freeze policy activation (AFS-W5-07, PFP-ACTIVATE)

- **Question:** activate the post-freeze policy (versioning, deprecation, migration, requalification triggers, escalation) and rebaseline the guard matrix.
- **Settled?** No (C-DEC, N11 inputs open). Carrier for FRZ-FRZ-10 is allocated by the orchestrator, not decided (`REG:166`).
- **Options:** (a) activate the drafted text unchanged; (b) amend first; (c) defer to W8-01 (then W8-01 cannot verify).
- **Recommendation:** (a) once N11 inputs are complete.
- **Consequence:** (a) after M3 only the EBH-7 allowlist applies; W8-01 verifies; late change returns to W5.
- **Prerequisite predicate:** FCS; policy text and matrix referencing AFS-W3G-01/02 present; before AFS-W7-01. Advance: pre-approval of the final text is possible once the text is frozen.
- **Signer / record:** Operator; `REG` row plus the policy document.
- **Draft:** `Post-freeze policy <path>@<SHA> activated <date>; guard matrix <path>@<SHA>; Operator <signature>.`

## D6. OD-AF-14 - M3 confirmation (AFS-W6-12)

- **Question:** confirm M3 (= FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; product tree = G2).
- **Settled?** No. `REG:98`: "Not yet decided." OD-AF-17 (baseline path) is settled: option A (`REG:97`); OD-AF-06 option A and OD-AF-18 are decided (`REG:37`, `REG:40`).
- **Options:** (a) confirm; (b) refuse (back to W6); (c) wait.
- **Recommendation:** (a) only on the predicate.
- **Consequence:** (a) opens W7 and freezes test and gate paths to the EBH-7 allowlist (N2); (b) re-runs the EBH-7 pin.
- **Prerequisite predicate (after evidence only):** AFS-W6-11 PASS (EBH-7 pin and independent B6); M3 an ancestor of `development`; product tree = G2; `executable_identity_violations` empty; W5-12 rows unchanged.
- **Signer / record:** Operator; ladder row M3 plus `REG` row.
- **Draft:** `M3 = <SHA> = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA; B6 verdict <path>@<SHA>; confirmed <date>; Operator <signature>.`

## D7. ENTRY - L499 check (AFS-W7-22)

- **Question:** record the ladder row ENTRY after the L499 roadmap check.
- **Settled?** No. Note: spec ladder table says ENTRY "recorded"; `REG:142` and `REG:149` keep it with the Operator; treat it as an Operator rung.
- **Options:** (a) record; (b) refuse; (c) wait.
- **Recommendation:** (a) when the check passes.
- **Consequence:** (a) starts W8; premature ENTRY invalidates W8 records.
- **Prerequisite predicate (after evidence only):** AFS-W7-21 PASS; W7 family promotions complete; L499 check PASS.
- **Signer / record:** Operator; ladder row ENTRY plus `REG` row.
- **Draft:** `ENTRY = <SHA>; L499 check <record>@<SHA> PASS; recorded <date>; Operator <signature>.`

## D8. OD-AF-16b - post-freeze baseline promotion and section 16 handoff (AFS-W8-02; or W8-05)

- **Question:** promote the post-freeze ENT baseline from the FREEZE bundle at M3 and accept the ECAP section 16 handoff.
- **Settled?** Partly. File location is settled by OD-AF-17 option A (`REG:97`); the promotion and handoff are "Not yet decided" (`REG:100`).
- **Options:** (a) promote and accept; (b) promote, handoff later; (c) none.
- **Recommendation:** (a) after digests verify.
- **Consequence:** baseline JSON changes only through the allowlist (I-5).
- **Prerequisite predicate:** AFS-W8-01 PASS; bundle digests verify; baseline JSON changed only via allowlist. Advance: pre-approval of the method (A) now; the row only after the bundle.
- **Signer / record:** Operator; `REG` row (spec N12).
- **Draft:** `OD-AF-16b: option <a|b|c>; baseline <path>@<SHA> digest <sha256>; handoff <path>; decided <date>; Operator <signature>.`

## D9. OD-AF-15 - closure text and FRZ promotions (AFS-W8-05)

- **Question:** accept the closure text and the FRZ promotions.
- **Settled?** No (`REG:99`). Promotions are never inferred (I-9).
- **Options:** (a) accept as presented; (b) accept with named exceptions; (c) refuse.
- **Recommendation:** (a) after W8-03 and W8-04 PASS.
- **Consequence:** (a) enables closure publication; promotions change FRZ rows only with evidence.
- **Prerequisite predicate (after evidence only):** AFS-W8-03 5/5 rows PASS and 12/12 ECAP section 15 items; AFS-W8-04 dossier references N1-N12.
- **Signer / record:** Operator; `REG` row.
- **Draft:** `OD-AF-15: closure text <path>@<SHA> accepted; promotions <ids>; exceptions <list or none>; <date>; Operator <signature>.`

## D10. OD-ARCH-FREEZE-01 - admission (AFS-W8-05, DS-ADM)

- **Question:** admit the freeze (ECAP section 15).
- **Settled?** No: "ARCH-FREEZE entry is **not authorized**" (`REG:32`); DS-ADM stays open (`REG:294`).
- **Options:** (a) admit; (b) refuse; (c) wait.
- **Recommendation:** (a) only after D6, D7, D9 and W8-03.
- **Consequence:** (a) allows FORMAL_CLOSURE_PUBLICATION; no second admission without W8-INDEP-CONFIRM.
- **Prerequisite predicate (after evidence only):** admission dossier (W8-04), independent confirmation (W8-03), ENTRY recorded.
- **Signer / record:** Operator; `REG` row `OD-ARCH-FREEZE-01` (change status OPEN).
- **Draft:** `OD-ARCH-FREEZE-01: admitted at <SHA>; dossier <path>@<SHA>; <date>; Operator <signature>.`

## D11. EDER D-0170, D-0172, D-0173 (AFS-W8-05)

- **Question:** disposition of the three EDER admission-path rows.
- **Settled?** Partly. AF-PKG2-EDER accepts the recommended resolution of each triage row, with any verification still required (`REG:378`). Recommendation: D-0170 and D-0172 "record FIXED" (`eder_triage/EDER_TRIAGE_OPERATOR_LIST.md:51,53`; verification CONFIRMED in `EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md:121-122`); D-0173 is the admission itself, "accepted residual 'decided at AFS-W8'" (`EDER_TRIAGE_OPERATOR_LIST.md:54`).
- **Options:** D-0170/0172: record FIXED at W8 (recommended) or keep open. D-0173: exclude from the EDER freeze condition until W8, then follow D10.
- **Consequence:** wrong disposition leaves N7 unmet.
- **Predicate and advance:** D11a (D-0170/0172): the specification places recording in W8; the verification already exists, so pre-approval is possible; the EDER row is edited only at W8. D11b (D-0173): only with D10.
- **Signer / record:** Operator; EDER rows plus `REG` row.
- **Draft:** `EDER-D-0170 FIXED, D-0172 FIXED, D-0173 <disposition>; evidence <paths>@<SHA>; <date>; Operator <signature>.`

## D12. KR-21 name wording (known-red register; answer now)

- **Question:** KR-21 names `duckdb`, `anthropic`, `langchain_core`, `fastmcp`, `celery` but not `google.genai` (extra `llm-gemini`), seen as skips in R24 (`AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md:98,234`); the register text still says "env_proof: QUOTED" (`KNOWN_RED_REGISTER.md:40`) while the JSON says PROVEN-ENV (`:93`).
- **Settled?** Ordered, not made: "the KR-21 wording ... The known-red register is not edited here" (`REG:376`).
- **Options:** (a) add `google.genai` (extra `llm-gemini`) and align the proof wording to PROVEN-ENV; (b) leave the name list.
- **Recommendation:** (a): skips must never read as passes.
- **Consequence:** class change KR to OUT or a status change is reserved (`REG:251`); this is wording only, class stays ENV.
- **Predicate / signer / record:** none beyond the evidence cited; Operator confirms; edit of `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` in a docs PR; `REG` row.
- **Draft:** `KR-21 wording: add "google.genai (llm-gemini)"; proof wording "PROVEN-ENV"; class unchanged (ENV); <date>; Operator <signature>.`

## D13. `AF_EXECUTION_AUTHORIZATION_RECORD.md` shows "Status: UNSIGNED" (answer now)

- **Facts:** line 5 says UNSIGNED, but the signature block (`:185`) carries an operator-delegate line dated 2026-12-06 (added by `46b164220`); the record is SUPERSEDED and "grants nothing" (`:3`; `REG:238`). Its status line is stale, not a missing signature.
- **Options:** (a) Operator orders a docs-only status correction ("signed as operator-delegate 2026-12-06; superseded; grants nothing"); (b) leave it.
- **Recommendation:** (a). Signing it now would be wrong: it is superseded and the mandate it relied on is retired.
- **Consequence:** (b) leaves a contradictory record that an audit may flag.
- **Signer / record:** Operator orders; any docs PR edits the status line; no new signature.
- **Draft:** `D13: correct the status line of AF_EXECUTION_AUTHORIZATION_RECORD.md to "SIGNED (operator-delegate, 2026-12-06), SUPERSEDED"; no new grant; <date>; Operator <signature>.`

## D14. Other reserved items found in W4-W8

- **FRZ-FRZ, FORMAL_CLOSURE_PUBLICATION, CLOSED** (spec ladder table; AFS-W8-06): Operator rungs (`REG:142`); only after D9, D10 and W8-08 inputs; draft `<rung> = <SHA>; evidence <path>; <date>; Operator <signature>`.
- **AFS-W5-12 (OD-AF-06, 16a, 18):** decided rows (`REG:37,39,40`); needs only a check that each is unchanged; OD-AF-16a delegation file location per the stale-claims list.
- **AFS-W5-04 (checklist A/B split, protected file, C-DEC):** follows D4; protected-path Operator merge.
- **AFS-W7-05 label normalization:** settled by OD-AF-08 (`REG:38`), after the independent W7 row verdict.
- **Settings S01-S03 (AFS-W2-10):** repository-owner steps, unchanged by this packet.
