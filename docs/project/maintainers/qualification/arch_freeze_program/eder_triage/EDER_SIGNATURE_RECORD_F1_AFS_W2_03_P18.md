# EDER signature record F1: Closed stages whose audit or run evidence is not checkable, partly present (group F1)

Status: DECIDED BY THE OPERATOR IN CHAT (F1); EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997. Operator's words, 2026-12-14 (English rendering by the recording session; the Polish original is in the session transcript): "I accept the documented historical limitations as named residual risks, without recognising missing evidence as PASS. All mandatory qualifications following from the Delivery Specification must be performed." and, on the form: "Bring these decisions to formal completion. If they need my signature or an Operator-tier merge, prepare one collective PR." 

Effect: this record takes effect only by the Operator's own merge of PR #1997. The register rows of this record are changed only by that PR; until it is merged nothing here is applied. No signature line is filled in on the Operator's behalf. A refusal is possible: ask to drop the rows of this record from the PR, and they stay as they are.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Seventeen of the eighteen listed stage closures whose test results are text only, whose auditor is not named, or whose log is untracked. The acceptance is only 'closed without checkable evidence': it does not say the stages are fixed or independently verified.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: closure without checkable evidence; never a fix). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: closure without checkable evidence (never a fix).
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Audit reports exist on the tree for some stages (QUAL-X-P0, QUAL-X, SKILL-X); an auditor identity exists for DUP-X. Where a log is missing the row says so.
- Review trigger: An independent audit report or an exact-SHA run log is committed, or a stage fails its tests.
- If the Operator refuses: The 18 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Named residual risk, and what is not accepted (P27)

- The 17 rows below are accepted as NAMED residual risks of historical stages. Missing evidence is not a PASS: nothing in this record says that a stage passed, is fixed, or is independently verified, and no row is promoted.
- The acceptance replaces no qualification. The mandatory qualifications that follow from `ARCH_FREEZE_DELIVERY_SPECIFICATION.md` stay required and are not waived; the table maps each row to the task that still has to run. The specification's wording is the owner of that list; this table only points to it by family and stage.
- Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions of every row are unchanged.
- LEFT OUT of this acceptance: `EDER-D-0740`. Its own text rests on a live defect: the STATE-X suite does not collect at the current tree (checked on 2026-12-14: `uv run pytest tests/qualification/state_x/test_state_x_final_parent.py --collect-only` ends with a collection error in `_build_closed_world_inventory`: unclassified durable mechanism `class:intergrax/runtime/adaptive/agent_design_search/pairwise_comparison.py::PairwiseUsageLedger`). The row `EDER-D-0742` (red gate, owner AFS-W2-08-P54) stays TRIAGED and open. Accepting D-0740 would hide a red gate and a mandatory re-run, so it stays TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) and unchanged.

### Mapping to the mandatory qualification

| Row | Owner stage | Mandatory qualification of the specification that still has to run (task id) | Replaced by this acceptance |
|---|---|---|---|
| `EDER-D-0731` | HARNESS | AFS-W6-05, AFS-W6-07, AFS-W7-05 (HRN family); AFS-W7-02 FREEZE run | No |
| `EDER-D-0741` | STATE-X | AFS-W6-05 (STATE-X requalified, PASS); AFS-W6-07; AFS-W7-05 (STA, REC) | No |
| `EDER-D-0743` | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-05 (CFG family) | No |
| `EDER-D-0744` | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-05 (CFG family) | No |
| `EDER-D-0745` | CONFIG-X | AFS-W6-05, AFS-W6-07, AFS-W7-05 (CFG family) | No |
| `EDER-D-0752` | COMPAT-X | AFS-W7-07 (CMP-REVAL); AFS-W7-05 (CMP family) | No |
| `EDER-D-0755` | QUAL-X | AFS-W7-16 (FRZ-REG-01..10 promotion); AFS-W6-07 (ENT-AUDIT-X Population E, REG) | No |
| `EDER-D-0758` | DOMAIN:SKILLS | AFS-W6-13 (SKILL-X predecessor closure, N3, independent V-AUD) | No |
| `EDER-D-0761` | DOMAIN:SKILLS | AFS-W6-13 (SKILL-X predecessor closure, N3, independent V-AUD) | No |
| `EDER-D-0763` | EBH-5 | AFS-W7-09 (FRZ-CTR rows) and AFS-W7-14 (FRZ-PLG rows), promotion at M3 with EBH-5 as owner | No |
| `EDER-D-0767` | DUP-X | AFS-W6-04 (DUP-X verdict, counter 0, independent); AFS-W6-13 | No |
| `EDER-D-0768` | DUP-X | AFS-W6-04 (DUP-X verdict, counter 0, independent); AFS-W6-13 | No |
| `EDER-D-0774` | EVOL-X | AFS-W7-05 (EVOL-01..10 re-acceptance at M3); AFS-W6-13 | No |
| `EDER-D-0776` | EVOL-X | AFS-W7-05 (EVOL-01..10 re-acceptance at M3); AFS-W6-13 | No |
| `EDER-D-0782` | ENT-AUDIT-X | AFS-W6-08 (ENT-AUDIT runs, HIST-85 re-judging, independent V-AUD); AFS-W6-13 | No |
| `EDER-D-0783` | PRE-ENT | AFS-W6-13 (predecessor closure verification, N3, 10/10 CLOSED with RM@499 independence) | No |
| `EDER-D-0786` | PRE-ENT | AFS-W6-13 (predecessor closure verification, N3, 10/10 CLOSED with RM@499 independence) | No |

## Rows (18 listed, 17 accepted; EDER-D-0740 left out, see above)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0731"></a>`EDER-D-0731` | Text-only test evidence | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md@fc279448f reports results as text; no tracked HARNESS-FINAL log or JUnit at 3f799c13e. No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit paths and git grep by stage name and SHA). | CONDITIONS / LOW | HARNESS (CONFIRMED) |
| <a id="eder-d-0740"></a>`EDER-D-0740` | Not re-executed by EQOA-A (E4 only by parent) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> NOT ACCEPTED (left out by P27: live defect D-0742) | STATE-X tests at bd54941d9: no tracked run by a party other than the parent. The current suite does not even collect (see D-0742, LIVE DEFECT). No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit paths and git grep by stage name and SHA). | CONDITIONS / LOW | STATE-X (CONFIRMED) |
| <a id="eder-d-0741"></a>`EDER-D-0741` | Auditor identity not stated | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md@fc279448f has 0 lines naming an auditor, session or independence basis; no audit record is tracked. | CONDITIONS / LOW | STATE-X (CONFIRMED) |
| <a id="eder-d-0743"></a>`EDER-D-0743` | Closed-world scope only; FRZ-CFG-05 is not a global literal/secret audit | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:112@fc279448f FRZ-CFG-05 PASS via the CONFIG-X closed-world tests only (59 passed @fc279448f); the matrix text of FRZ-CFG-05 (:442) is not a global literal or secret scan, so the outside-the-closed-world gap stays. Row source is the untracked ws:A2/cert... | CONDITIONS / INFO | CONFIG-X (CONFIRMED) |
| <a id="eder-d-0744"></a>`EDER-D-0744` | Test results (24/97 passed) and pyright log live only under untracked .tmp | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | No tracked log of the 24/97 test result or of the pyright run of CONFIG-X; the current config_x files pass (59 passed @fc279448f, a different count) and pyright on execution_bound_integration_resolution.py still shows 3 errors (D-0747). No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/ju... | CONDITIONS / LOW | CONFIG-X (CONFIRMED) |
| <a id="eder-d-0745"></a>`EDER-D-0745` | Independence unattributed (no auditor or OD record) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CONFIG_X_CONFIGURATION_PROVIDER_VENDOR_ACTIVATION_CERTIFICATION.md@fc279448f has 0 lines naming an auditor or session; no OD or audit record attributing the independence is tracked. | CONDITIONS / LOW | CONFIG-X (CONFIRMED) |
| <a id="eder-d-0752"></a>`EDER-D-0752` | Independence unattributed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:3,:7@fc279448f says "independent exact-SHA audit" at 0612c2a7 (the row names 84b8739b8) and has 0 lines naming an auditor; no audit or OD record attributes the independence. | CONDITIONS / LOW | COMPAT-X (CONFIRMED) |
| <a id="eder-d-0755"></a>`EDER-D-0755` | Independent audit artefacts (AUD-QUALX, delegation record) are gitignored session files, not verifiable from the repo | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | narrowed: AUD-QUALX artefacts are now tracked (iiac_evidence/QUAL-X/audit/AUD-QUALX, published c1aed64e9, 2026-11-16); the delegation record stays gitignored (CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7) | CONDITIONS / LOW | QUAL-X (CONFIRMED) |
| <a id="eder-d-0758"></a>`EDER-D-0758` | Acceptance conditional on QUAL-X regularisation (OD-ROUTE-DS5); void if QUAL-X audit reopened | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2234@fc279448f the QUAL-X ledger row cites OD-QUALX-ACCEPT-2026-11-07 (operator-delegate). The condition is met by a delegated signature only (see F2b D-0661); the row does not name the voiding event (QUAL-X audit reopened), and D-0665 is not closed. Row s... | CONDITIONS / INFO | DOMAIN:SKILLS (CONFIRMED) |
| <a id="eder-d-0761"></a>`EDER-D-0761` | Audit artefacts and delegation record untracked; delegated acceptance not IIAC-recognised | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | narrowed: AUD-SKILLX artefacts are now tracked (iiac_evidence/SKILL-X/audit/AUD-SKILLX, c1aed64e9); the delegation record stays gitignored (CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7) | CONDITIONS / LOW | DOMAIN:SKILLS (CONFIRMED) |
| <a id="eder-d-0763"></a>`EDER-D-0763` | Independence is an external model session (ChatGPT); no auditor transcript or independent re-execution log is in the repo | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_5_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:7@fc279448f auditor "ChatGPT (external independent review)"; no audit transcript or independent re-execution log is tracked in the repository. No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit... | CONDITIONS / LOW | EBH-5 (CONFIRMED) |
| <a id="eder-d-0767"></a>`EDER-D-0767` | External auditor performed log inspection only; no independent pytest re-execution | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:12,:25@db1b95e58 auditor identity is stated (ChatGPT, external review), and the record says "Independent pytest re-execution @ baseline: Not performed"; log inspection only (:26). | CONDITIONS / LOW | DUP-X (CONFIRMED) |
| <a id="eder-d-0768"></a>`EDER-D-0768` | Evidence bundle and logs (.tmp/proof/...) are gitignored and absent at baseline | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:15@fc279448f names the evidence bundle at .tmp/proof/dup-x-b6-independent-evidence-bundle/ (gitignored, not on the tree). | CONDITIONS / LOW | DUP-X (CONFIRMED) |
| <a id="eder-d-0774"></a>`EDER-D-0774` | TES 3c4a641b is not the final tree: B-4 fix fdb1e7a6 re-audited by separate delta manifest; 240 product paths changed since TES | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/iiac_evidence/EVOL-X/b4_delta_reaudit/EVOL_X_W4_01_REAUDIT_ROUND5_DOSSIER.md:3-5@fc279448f an independent delta re-audit of fdb1e7a62 (auditor session recorded, PARTIAL, no blocking finding) is committed; it is not at the current SHA (the tree has moved), so the condition (re-audit or delt... | CONDITIONS / LOW | EVOL-X (CONFIRMED) |
| <a id="eder-d-0776"></a>`EDER-D-0776` | Auditor evidence content (290/290, CI run) documented but not re-read by A2 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/iiac_evidence/EVOL-X/audit/IIAC_EVOL_X_INDEPENDENT_AUDIT_DOSSIER.md:15-16 and iiac_evidence/EVOL-X/audit/evidence/logs/ci_run_41337077334_log_excerpt.txt@fc279448f the 290/290 result and a CI run excerpt are committed; a non-author re-read against the log is not recorded. | CONDITIONS / LOW | EVOL-X (CONFIRMED) |
| <a id="eder-d-0782"></a>`EDER-D-0782` | Runner outputs (85/85/0, Matrix C 75/75) not replayed by A2 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ent_audit_x/ENT_AUDIT_X_B6_FORMAL_ACCEPTANCE_PACKAGE_DRAFT.md:72 and ent_audit_x/b6_independent_handoff/qualification_at_89c76eb7b.../l3-cli-full/@fc279448f the 85-outcome file is committed under the independent handoff; a non-author replay at an exact SHA with a linked log is not recorded... | CONDITIONS / LOW | ENT-AUDIT-X (CONFIRMED) |
| <a id="eder-d-0783"></a>`EDER-D-0783` | Campaign process closure only; ALL_PRE_ENT_PREDECESSORS_INDEPENDENTLY_CERTIFIED not claimed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2253@fc279448f reads "ALL_PRE_ENT_PREDECESSORS_INDEPENDENTLY_CERTIFIED not claimed"; the limit is stated on the tree. | CONDITIONS / INFO | PRE-ENT (CONFIRMED) |
| <a id="eder-d-0786"></a>`EDER-D-0786` | Supporting audit log not committed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/pre_ent_enterprise_certification/PRE_ENT_WAVE6_CROSS_AUDIT_REPORT.md:79-80,:159@fc279448f the audit log is a scratch file (D:\Projekty\_wt\...\w6-cross-audit\...), "Tracked: No"; the report cites "41 passed" only. | CONDITIONS / LOW | PRE-ENT (CONFIRMED) |

## Operator decision

This record has no signature line. The Operator's decision is quoted in the status above (F1). It takes effect only by the Operator's own merge of PR #1997 (Operator tier: the register edit to EXCEPTION_ACCEPTED is outside the agent allowlist of the merge guard). The register edit is `apply_eder_operator_decisions_p27.py`; the edit list is `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`.

## Identifier annex

| Row | Origin id | Entry id |
|---|---|---|
| `EDER-D-0731` | G4-0383 | A2-LIM-0384 |
| `EDER-D-0741` | G4-0393 | A2-LIM-0394 |
| `EDER-D-0743` | G4-0398 | A2-LIM-0399 |
| `EDER-D-0744` | G4-0399 | A2-LIM-0400 |
| `EDER-D-0745` | G4-0400 | A2-LIM-0401 |
| `EDER-D-0752` | G4-0407 | A2-LIM-0408 |
| `EDER-D-0755` | G4-0420 | A2-LIM-0421 |
| `EDER-D-0758` | G4-0423 | A2-LIM-0424 |
| `EDER-D-0761` | G4-0426 | A2-LIM-0427 |
| `EDER-D-0763` | G4-0438 | A2-LIM-0439 |
| `EDER-D-0767` | G4-0447 | A2-LIM-0448 |
| `EDER-D-0768` | G4-0448 | A2-LIM-0449 |
| `EDER-D-0774` | G4-0463 | A2-LIM-0464 |
| `EDER-D-0776` | G4-0465 | A2-LIM-0466 |
| `EDER-D-0782` | G4-0471 | A2-LIM-0472 |
| `EDER-D-0783` | G4-0496 | A2-LIM-0497 |
| `EDER-D-0786` | G4-0499 | A2-LIM-0500 |
| `EDER-D-0740` | G4-0392 | A2-LIM-0393 |
