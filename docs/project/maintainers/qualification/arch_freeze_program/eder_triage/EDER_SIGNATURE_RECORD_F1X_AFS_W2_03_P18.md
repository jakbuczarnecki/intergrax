# EDER signature record F1X: Closed stages with no audit report on the tree (group F1-X)

Status: DECIDED BY THE OPERATOR IN CHAT (F1X); EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997. Operator's words, 2026-12-14 (English rendering by the recording session; the Polish original is in the session transcript): "I accept the documented historical limitations as named residual risks, without recognising missing evidence as PASS. All mandatory qualifications following from the Delivery Specification must be performed." and, on the form: "Bring these decisions to formal completion. If they need my signature or an Operator-tier merge, prepare one collective PR." 

Effect: this record takes effect only by the Operator's own merge of PR #1997. The register rows of this record are changed only by that PR; until it is merged nothing here is applied. No signature line is filled in on the Operator's behalf. A refusal is possible: ask to drop the rows of this record from the PR, and they stay as they are.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Nineteen rows of six stage families (HARNESS-W5/W6, INT-EXTCOMP-X, S24-GAP-04, GOV-X2, CTRL-X, HARNESS-RESIDUAL) that stay CLOSED in the roadmap while no audit report of them is on the tree. The acceptance is only 'closed without checkable evidence' and a named residual; it is not an audit and not a fix.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: closure without a checkable audit; never a fix). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: closure without checkable evidence (never a fix).
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: None beyond the stage's own text-only results (INT-EXTCOMP-X files pass: 114 passed on the checked tree, run by the implementer). An independent audit per stage is the way to remove the residual.
- Review trigger: An independent audit report or an exact-SHA run log for a stage is committed, or a stage fails its tests.
- If the Operator refuses: The 19 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Named residual risk, and what is not accepted (P27)

- The 19 rows below are accepted as NAMED residual risks of historical stages. Missing evidence is not a PASS: nothing in this record says that a stage passed, is fixed, or is independently verified, and no row is promoted.
- The acceptance replaces no qualification. The mandatory qualifications that follow from `ARCH_FREEZE_DELIVERY_SPECIFICATION.md` stay required and are not waived; the table maps each row to the task that still has to run. The specification's wording is the owner of that list; this table only points to it by family and stage.
- Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions of every row are unchanged.

### Mapping to the mandatory qualification

| Row | Owner stage | Mandatory qualification of the specification that still has to run (task id) | Replaced by this acceptance |
|---|---|---|---|
| `EDER-D-0709` | DOMAIN:OBSERVABILITY | AFS-W6-05 (OBS family requalification); AFS-W7-02 FREEZE run | No |
| `EDER-D-0710` | DOMAIN:OBSERVABILITY | AFS-W6-05 (OBS family requalification); AFS-W7-02 FREEZE run | No |
| `EDER-D-0712` | HARNESS | AFS-W6-05, AFS-W6-07, AFS-W7-05 (HRN family); AFS-W7-02 FREEZE run | No |
| `EDER-D-0713` | HARNESS | AFS-W6-05, AFS-W6-07, AFS-W7-05 (HRN family); AFS-W7-02 FREEZE run | No |
| `EDER-D-0715` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0716` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0717` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0718` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0719` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0720` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0721` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0722` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0723` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0724` | DOMAIN:INTEGRATIONS | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0726` | DOMAIN:CONTEXT-ENGINEERING | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0727` | DOMAIN:CONTEXT-ENGINEERING | none stage-specific: the specification has no task that qualifies this historical stage; only the family-level suites of AFS-W6-07 and the FREEZE run AFS-W7-02 cover the shipped code it touched | No |
| `EDER-D-0733` | DOMAIN:GOVERNANCE | AFS-W6-05, AFS-W6-07, AFS-W7-05 (GOV family) | No |
| `EDER-D-0735` | DOMAIN:GOVERNANCE | AFS-W6-05, AFS-W6-07, AFS-W7-05 (GOV family) | No |
| `EDER-D-0738` | CTRL-X | AFS-W6-05, AFS-W6-07, AFS-W7-05 (CTL family) | No |

## Rows (19)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0709"></a>`EDER-D-0709` | Independent audit asserted in the record header; no audit report or auditor identity | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W5_PARENT_RECERTIFICATION.md:164@db1b95e58 EQO-A note: the record names no auditor session, audit report or audit SHA; no tracked audit report, auditor identity or audit log names the SHA 5a87046ba (git grep of the SHA over the tree lists only the road... | CONDITIONS / LOW | DOMAIN:OBSERVABILITY (CONFIRMED) |
| <a id="eder-d-0710"></a>`EDER-D-0710` | Replay logs in gitignored .tmp (not in repo) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W5_PARENT_RECERTIFICATION.md:119,:167@db1b95e58 custody copies iiac_evidence/EQO-A-DBC-HELD/logs/harness-w5-r1/v11-batch-a.log and v12-batch-b.log (106 passed) are now tracked, but the same note says it does not establish that they are the runs behind... | CONDITIONS / LOW | DOMAIN:OBSERVABILITY (CONFIRMED) |
| <a id="eder-d-0712"></a>`EDER-D-0712` | Independent audit asserted in the record; no audit report or auditor identity | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ENTERPRISE_RUNTIME_INTELLIGENCE_W6_PARENT_RECERTIFICATION.md:97@db1b95e58 no tracked audit report, auditor identity or audit log names the SHA 846af28cd (git grep of the SHA over the tree lists only the roadmap, matrices, the stage record and stage documents; none of them is an audit repor... | CONDITIONS / LOW | HARNESS (CONFIRMED) |
| <a id="eder-d-0713"></a>`EDER-D-0713` | Record omits the test results that the roadmap quotes | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ENTERPRISE_RUNTIME_INTELLIGENCE_W6_PARENT_RECERTIFICATION.md:99@db1b95e58 EQO-A gap note: the record has no run counts, command, run SHA or log reference; the roadmap counts (10/10, 52/52) are unreproduced. | CONDITIONS / LOW | HARNESS (CONFIRMED) |
| <a id="eder-d-0715"></a>`EDER-D-0715` | Independence basis and audit report not in repo | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md:55@db1b95e58 INT-EXTCOMP-X is shown CLOSED / independently accepted; no tracked audit report, auditor identity or audit log names the SHA 234d3c03d (git grep of the SHA over the tree lists only the roadmap, matrices, the stage record and stage do... | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0716"></a>`EDER-D-0716` | Tests not re-executed (parent does E4) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | tests/qualification/external_contract_compatibility and tests/unit/integrations/test_external_contract_compatibility_*.py (5 files): 114 passed @fc279448f. This is the stage test result at the current SHA, not at 234d3c03d, and not by a party other than the implementer; no committed log exists. No tracked log or JUnit of this s... | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0717"></a>`EDER-D-0717` | No stored CERT run log | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | No tracked CERT run log of INT-EXTCOMP-X or S24-GAP-04 at 234d3c03d (git ls-files .log/.xml, git grep of 234d3c03d); roadmap row :450 quotes counts only. The stage files pass now (114 passed @fc279448f). | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0718"></a>`EDER-D-0718` | Ledger-only acceptance | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md:56@db1b95e58 "Independent exact-SHA audit accepted" is quoted, no tracked audit report, auditor identity or audit log names the SHA 0323272989 (git grep of the SHA over the tree lists only the roadmap, matrices, the stage record and stage documen... | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0719"></a>`EDER-D-0719` | Checkbox misuse already raised mechanically by parent | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2048@fc279448f the S24-GAP-04-P1-R1 ledger row says "Independent exact-SHA audit accepted" and links no audit record. | CONDITIONS / INFO | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0720"></a>`EDER-D-0720` | Parent reconciliation of child results | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2049@fc279448f reads "CLOSED / parent reconciliation ... Not S24-GAP-04-CERT closure. Not INT-EXTCOMP-X parent closure": the scope limit is stated on the tree. | CONDITIONS / INFO | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0721"></a>`EDER-D-0721` | Child verification belongs to child batches | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2049@fc279448f (parent reconciliation of independently accepted children R1, R1-R1, R2, R2-R1); verification of each child belongs to the child rows (:2048, :2050 ff.), so a child defect is not detected by the parent. | CONDITIONS / INFO | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0722"></a>`EDER-D-0722` | Tests not executed by auditor | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | tests/qualification/external_contract_compatibility and the four unit files: 114 passed @fc279448f; no tracked run by the auditor or a non-author at 234d3c03d. No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit paths and git grep by stage name and SHA). | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0723"></a>`EDER-D-0723` | No stored run log | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | No tracked S24-GAP-04-CERT run log at an exact SHA; the counts in roadmap :455 are unreproduced from a log. Current stage files pass (114 passed @fc279448f). | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0724"></a>`EDER-D-0724` | Audit report not in repo | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md:55@db1b95e58 no tracked audit report, auditor identity or audit log names the SHA 234d3c03d (git grep of the SHA over the tree lists only the roadmap, matrices, the stage record and stage documents; none of them is an audit report); no S24-GAP-04... | CONDITIONS / LOW | DOMAIN:INTEGRATIONS (CONFIRMED) |
| <a id="eder-d-0726"></a>`EDER-D-0726` | Audit artifact external; independence basis not formalised | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md:6@db1b95e58 names INDEPENDENTLY_AUDITED_HEAD a8d47a639 but the document has 0 lines naming an auditor or session; the audit artefact is not tracked. Closure rests on an audit that cannot be checked from the tree; accepting this row wou... | CONDITIONS / LOW | DOMAIN:CONTEXT-ENGINEERING (CONFIRMED) |
| <a id="eder-d-0727"></a>`EDER-D-0727` | Test results are textual counts, no log/digest in repo | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md@fc279448f states test results as text; no tracked log or JUnit with a digest exists for it. No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit paths and git grep by stage name and SHA). | CONDITIONS / LOW | DOMAIN:CONTEXT-ENGINEERING (CONFIRMED) |
| <a id="eder-d-0733"></a>`EDER-D-0733` | Auditor identity not stated | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/GOV_X2_GOVERNANCE_EXECUTION_E2E_CERTIFICATION.md:19,:196@db1b95e58 "Independent audit result ACCEPTED / CLOSED" and an audit at 4b3a79120 are quoted; 0 lines name an auditor; no tracked audit report, auditor identity or audit log names the SHA b233c61b1 (git grep of the SHA over the tree l... | CONDITIONS / LOW | DOMAIN:GOVERNANCE (CONFIRMED) |
| <a id="eder-d-0735"></a>`EDER-D-0735` | Text-only test evidence | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/GOV_X2_GOVERNANCE_EXECUTION_E2E_CERTIFICATION.md@fc279448f reports results as text; no tracked GOV-X2 log or JUnit at b233c61b1. No tracked log or JUnit of this stage at the cited SHA found (git ls-files over .log/.xml/junit paths and git grep by stage name and SHA). | CONDITIONS / LOW | DOMAIN:GOVERNANCE (CONFIRMED) |
| <a id="eder-d-0738"></a>`EDER-D-0738` | Auditor identity not stated | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md:3@db1b95e58 names an independent audit at 318a4d835, 0 lines name an auditor or session; no audit report tracked. Closure rests on an audit that cannot be checked from the tree; accepting this row would mean accepting a closure without a c... | CONDITIONS / LOW | CTRL-X (CONFIRMED) |

## Operator decision

This record has no signature line. The Operator's decision is quoted in the status above (F1X). It takes effect only by the Operator's own merge of PR #1997 (Operator tier: the register edit to EXCEPTION_ACCEPTED is outside the agent allowlist of the merge guard). The register edit is `apply_eder_operator_decisions_p27.py`; the edit list is `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`.

## Identifier annex

| Row | Origin id | Entry id |
|---|---|---|
| `EDER-D-0709` | G4-0334 | A2-LIM-0335 |
| `EDER-D-0710` | G4-0335 | A2-LIM-0336 |
| `EDER-D-0712` | G4-0337 | A2-LIM-0338 |
| `EDER-D-0713` | G4-0338 | A2-LIM-0339 |
| `EDER-D-0715` | G4-0344 | A2-LIM-0345 |
| `EDER-D-0716` | G4-0345 | A2-LIM-0346 |
| `EDER-D-0717` | G4-0346 | A2-LIM-0347 |
| `EDER-D-0718` | G4-0347 | A2-LIM-0348 |
| `EDER-D-0719` | G4-0348 | A2-LIM-0349 |
| `EDER-D-0720` | G4-0349 | A2-LIM-0350 |
| `EDER-D-0721` | G4-0350 | A2-LIM-0351 |
| `EDER-D-0722` | G4-0351 | A2-LIM-0352 |
| `EDER-D-0723` | G4-0352 | A2-LIM-0353 |
| `EDER-D-0724` | G4-0353 | A2-LIM-0354 |
| `EDER-D-0726` | G4-0378 | A2-LIM-0379 |
| `EDER-D-0727` | G4-0379 | A2-LIM-0380 |
| `EDER-D-0733` | G4-0385 | A2-LIM-0386 |
| `EDER-D-0735` | G4-0387 | A2-LIM-0388 |
| `EDER-D-0738` | G4-0390 | A2-LIM-0391 |
