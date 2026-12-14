# EDER signature record RATIFY: Ratification by name of delegated campaign decisions (D-0661..D-0671, D-0673..D-0677)

Status: DECIDED BY THE OPERATOR IN CHAT (RATIFY); EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997. Operator's words, 2026-12-14 (English rendering by the recording session; the Polish original is in the session transcript): "prepare a ratification by name of the 16 decisions after confirming their scope and original conditions." and, on the form: "Bring these decisions to formal completion. If they need my signature or an Operator-tier merge, prepare one collective PR." 

Effect: this record takes effect only by the Operator's own merge of PR #1997. The register rows of this record are changed only by that PR; until it is merged nothing here is applied. No signature line is filled in on the Operator's behalf. A refusal is possible: ask to drop the rows of this record from the PR, and they stay as they are.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Sixteen campaign decisions were signed by a delegated session (operator-delegate) whose only authority is a gitignored record; no tracked record names the Operator. The Operator's merge of PR #1997 ratifies them by name as the Operator's own decisions and accepts them as stated residuals.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: the delegated decision, ratified by the Operator by name). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Ratification by name closes the authority gap that IIAC Amendment 01 leaves (the delegation is process_enforced). The decision texts were re-read in the tracked records.
- Review trigger: A cited decision is amended, a stage is requalified, or the delegation record is tracked and contradicts the ratified text.
- If the Operator refuses: The 16 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed) on an authority nobody can check from the tree.

## Rows (16)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0661"></a>`EDER-D-0661` | QUAL-X Population A independent acceptance (scoped), delegated signature SIGN-1 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:18 and :76@db1b95e58 OD-QUALX-ACCEPT SIGNED 2026-11-07T18:20:51+01:00; AUD-QUALX artefacts tracked (c1aed64e9). Delegated: signer is the SIGN-1 (QUAL-X) designated signing session ("operator-delegate" line), authority is the delegation record... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0662"></a>`EDER-D-0662` | QUAL-X-P0 separate verification accepted (not absorbed), SIGN-1 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:19 and :105@db1b95e58 OD-QUALXP0-VERIFIED SIGNED, separate verification; audit report iiac_evidence/QUAL-X-P0/audit/AUD-QUALXP0/AUDIT_REPORT.md tracked. Delegated: signer is the SIGN-1 (QUAL-X) designated signing session ("operator-delegate"... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0663"></a>`EDER-D-0663` | SKILL-X parent acceptance, SIGNED_WITH_CONDITIONS (conditional on QUAL-X regularisation) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:20, :173 and :190@db1b95e58 OD-SKILLX-ACCEPT SIGNED_WITH_CONDITIONS (conditional on QUAL-X regularisation); AUD-SKILLX artefacts tracked (c1aed64e9). Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" li... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0664"></a>`EDER-D-0664` | Route decisions DS-0..DS-4 (SIGN-5), aggregate index row; no roadmap edit | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:21 index and :241-:373 signed lines@db1b95e58: OD-ROUTE-DS0..DS4 SIGNED 2026-11-07T18:24:31+01:00. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0665"></a>`EDER-D-0665` | DS-5 QUAL-X predecessor deviation regularisation (SKILL-X entered before QUAL-X acceptance), conditional | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:22 and :351@db1b95e58 OD-ROUTE-DS5 SIGNED_WITH_CONDITIONS (effective only once OD-QUALX-ACCEPT is recorded in the repository; it is, :76). Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authorit... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0666"></a>`EDER-D-0666` | SSOT patch 07: eight TRACE-X rows recorded as lineage only (SIGN-5 D1) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:23 and :373@db1b95e58: OD-SSOT-D1 SIGNED, eight TRACE-X rows as lineage only. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0667"></a>`EDER-D-0667` | SSOT D2: exact-SHA audits for L395/L404; absorption not adopted; patch 10 not applied | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:24 and :395@db1b95e58: OD-SSOT-D2 SIGNED, exact-SHA audits, absorption not adopted, patch 10 not applied. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0668"></a>`EDER-D-0668` | SSOT D3: operator-scoped acceptance only (PROD-Q-P0 row precedent L466); audit obligation stays attached | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:25 and :417@db1b95e58 OD-SSOT-D3 SIGNED, operator-scoped acceptance only; the audit obligation stays attached. Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authority is the delegation record i... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0669"></a>`EDER-D-0669` | OD-SKILLX-A: accept EC9 catalog-witness supply-chain model and no full GOV-X2 replay (EC2) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:146 and :159@db1b95e58 OD-SKILLX-A accept (recommended option); same fact as D-0760: no per-certification GOV-X2 replay. Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), authority is the delegat... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0670"></a>`EDER-D-0670` | OD-SKILLX-B: no original external SKILL-X review artefact; AUD-SKILLX serves as re-acceptance | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:147 and :160@db1b95e58 OD-SKILLX-B accept; AUD-SKILLX serves as re-acceptance; the audit artefacts are tracked (c1aed64e9), no original external SKILL-X review artefact exists. Delegated: signer is the SIGN-2 (SKILL-X) designated signing sess... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0671"></a>`EDER-D-0671` | F-03: SKILL-X L2 replay record debt (ROADMAP-REPLAY-X L2 row 222 has no SKILL-X run/log) accepted | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:148 and :161@db1b95e58 F-03 accepted as record debt (recommended option); the document states the L2 gap is a missing record, not a defect. Delegated: signer is the SIGN-2 (SKILL-X) designated signing session ("operator-delegate" line), autho... | CONDITIONS / LOW | OPERATOR (CONFIRMED) |
| <a id="eder-d-0673"></a>`EDER-D-0673` | Route decision DS-0 (wording tightened, not widened) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:208 and :241@db1b95e58: OD-ROUTE-DS0 SIGNED, wording tightened not widened. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 st... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0674"></a>`EDER-D-0674` | DS-1: ratifies AUD-QUALX audit as performed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:209 and :263@db1b95e58: OD-ROUTE-DS1 ratifies AUD-QUALX as performed; AUD-QUALX artefacts are now tracked (c1aed64e9). Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitign... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0675"></a>`EDER-D-0675` | DS-2: ratifies AUD-SKILLX audit as performed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:210 and :285@db1b95e58: OD-ROUTE-DS2 ratifies AUD-SKILLX as performed; AUD-SKILLX artefacts are now tracked (c1aed64e9). Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (giti... | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0676"></a>`EDER-D-0676` | DS-3: TOOL-LIFE-X neither accepted nor waived; re-audit authorised after correctives C-1/C-2 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:211 and :307@db1b95e58 OD-ROUTE-DS3 TOOL-LIFE-X neither accepted nor waived, re-audit authorised after correctives C-1/C-2. Delegated: signer is the SIGN-5 (route) designated signing session ("operator-delegate" line), authority is the delega... | CONDITIONS / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0677"></a>`EDER-D-0677` | DS-4: WL-7 wording judged not to be a waiver | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:212 and :329@db1b95e58: OD-ROUTE-DS4 judges WL-7 wording not a waiver. Signer: the SIGN-5 designated signing session, line "operator-delegate"; authority is the delegation record in .tmp (gitignored); HIST04_EARLY_AUTHORITY_NOTE.md:10 states... | NONE / INFO | OPERATOR (CONFIRMED) |

## Ratification by name: scope, original conditions and their state (P27)

- The Operator asked for a ratification by name of the 16 decisions to be PREPARED after confirming their scope and original conditions. Each decision was re-read in `docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md` (signed by `operator-delegate`, process_enforced, not a cryptographic signature, not recognised by IIAC). The ratification takes effect only by the Operator's own merge of PR #1997; a refusal is possible by asking to drop these rows.
- Ratification adds nothing and removes nothing: every scope limit, condition and not-granted statement of the signed texts stands as signed. A condition that is not met, or not checkable, is ratified only WITH that condition still standing (D-0663 and D-0665 are SIGNED_WITH_CONDITIONS; D-0668 keeps its audit obligation; D-0676 says TOOL-LIFE-X is neither accepted nor waived).
- Re-read result: no decision is contradicted by the facts found at the current tree, so no row is left out. The signer of the original records is the delegate; the Operator's ratification does not turn them into independent audits.
- D-0669, D-0670 and D-0671 are sub-decisions inside the one SKILL-X record and have no signature line of their own (the signed record says so); their conditions are those of D-0663.

| Decision (row) | Exact scope | Original conditions, verbatim from the signed text | Condition met / not met / not checkable |
|---|---|---|---|
| <a id="eder-d-0661"></a>`EDER-D-0661` (OD-QUALX-ACCEPT-2026-11-07) | Independent acceptance of the QUAL-X formal closure, Population A only, at ACCEPTANCE_SHA d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce | &gt; limited to Population A.<br>&gt; NOT accepted by this decision: global FRZ-REG-01..10 PASS, PROD-Q Dimension B, Population E / ENT-AUDIT-X, ARCH-FREEZE, any FRZ promotion, any product/test state after d9ea0d6e8, and the operator's original Path B decision message (A1, recorded NOT_REPRODUCED by the auditor). FRZ-REG-01..10 remain OPEN. | MET (limits): d9ea0d6e8 is an ancestor of the current tree and FRZ-REG-01..10 are OPEN in the specification's row table (no promotion). NOT CHECKABLE: the AUD-QUALX report, the 630-passed replay log and the delegation record are gitignored (decision record section 0). |
| <a id="eder-d-0662"></a>`EDER-D-0662` (OD-QUALXP0-VERIFIED-2026-11-07) | QUAL-X-P0 (commit a70b68cf947b77de58bce8df0863d3114991cbd9) accepted as independently verified separately, PASS_SCOPED | &gt; is accepted as INDEPENDENTLY VERIFIED SEPARATELY (not absorbed into OD-QUALX-ACCEPT-2026-11-07).<br>&gt; Acknowledged: F-01 (P0's own gate "independent audit before P1" was bypassed; not retroactively repairable).<br>&gt; NOT covered: any FRZ-REG-01..10 promotion, QUAL-X beyond Population A, PROD-Q Dimension B, repair of the chaos script, Q05 test_npsc*, AW-7C PHYSQ, Q09/Q10 historical batches and the bulk of the governance/tenant_x/state_x/trace_x trees. | MET (limits): a70b68cf9 is an ancestor of the current tree; no FRZ-REG promotion exists. NOT CHECKABLE: the AUD-QUALXP0 report and findings (untracked); the F-00 erratum (three gates RED at the P0 tree, later green) was not re-run here. F-01 stays acknowledged, not waived. |
| <a id="eder-d-0663"></a>`EDER-D-0663` (OD-SKILLX-ACCEPT-2026-11-07) | SKILL-X closed and independently accepted for roadmap EC1-EC11, scoped (EC9 catalog-witness, no full GOV-X2 replay EC2, structural-only registry-less recovery, install/bind/enable), on AUD-SKILLX at 552e379845a9512c275f3ebe520ac51767c97cf8; outcome SIGNED_WITH_CONDITIONS | &gt; Condition: this acceptance is conditional on the QUAL-X predecessor regularisation (decided by SIGN-5, DS-5). This record does not decide DS-5. If the QUAL-X regularisation is not completed, this acceptance does not stand.<br>&gt; F-04: roadmap scope note REQUIRED — SKILL-X lifecycle certification covers install/bind/enable only; disable/remove/upgrade are unsupported and untested.<br>&gt; Not granted: no FRZ-* promotion; TOOL-LIFE-X not CLOSED; PROD-Q Dimension B remains open. | Condition 1 (regularisation): MET as to the recording (OD-QUALX-ACCEPT-2026-11-07 is recorded in the tracked decision record, commit 9d0fc1ca1, an ancestor of the current tree; no tracked withdrawal found); NOT CHECKABLE as to the audit behind it (AUD-QUALX untracked). F-04 scope note: MET (the roadmap SKILL-X row carries the install/bind/enable scope text). Not granted: MET (no FRZ promotion; TOOL-LIFE-X not accepted by this record). The condition keeps standing; it is not discharged by this ratification. |
| <a id="eder-d-0664"></a>`EDER-D-0664` (OD-ROUTE-DS0) | Aggregate index row of the route decisions DS-0..DS-4 (SIGN-5); no roadmap edit. Its conditions are those of the five detail decisions (D-0673..D-0677) | &gt; This decision does not extend IIAC to any stage (DS-9 is not decided), does not accept or close any stage, and does not promote any FRZ-* row. | MET: the DS-0..DS-4 texts accept, close and promote nothing (see the detail rows below); no tracked file was changed by them. |
| <a id="eder-d-0665"></a>`EDER-D-0665` (OD-ROUTE-DS5-2026-11-07) | DS-5: the QUAL-X to SKILL-X predecessor deviation is recorded, not waived, and regularised by the DS-1 audit with effect only from the recording of OD-QUALX-ACCEPT; outcome SIGNED_WITH_CONDITIONS | &gt; The deviation is recorded as such and is not waived.<br>&gt; It is regularised by the QUAL-X audit ratified in OD-ROUTE-DS1-2026-11-07 (PASS_SCOPED), with effect only from the recording in the repository of the QUAL-X Population A acceptance OD-QUALX-ACCEPT-2026-11-07. Until that acceptance is recorded, and if it is later withdrawn or the QUAL-X audit is reopened, the independent acceptance of SKILL-X, TOOL-LIFE-X and DIST-SCALE-X is conditional on it.<br>&gt; This decision rewrites no historical record or verdict, promotes no FRZ-* row and closes no stage. | MET as to the recording (tracked at commit 9d0fc1ca1, an ancestor); NOT MET / still standing as to the conditionality: the acceptance of SKILL-X, TOOL-LIFE-X and DIST-SCALE-X stays conditional on OD-QUALX-ACCEPT; no tracked withdrawal or reopening was found; the audit itself is NOT CHECKABLE (untracked). The ratification keeps every condition standing. |
| <a id="eder-d-0666"></a>`EDER-D-0666` (OD-SSOT-D1-2026-11-07) | Eight stale TRACE-X child rows adopted as 'SUPERSEDED - LINEAGE ONLY' (label decision only) | &gt; Adoption is a label decision only: no audit verdict is created, no parent status is changed and no FRZ-* row is promoted.<br>&gt; The statement that the parents were independently accepted rests on repository text; the underlying GitHub audit artefacts are not in the repository. | MET: the label text `SUPERSEDED - LINEAGE ONLY` is not applied to the roadmap (the child rows still read BLOCKED / SUPERSEDED BY CHILD), no verdict or promotion was created. NOT CHECKABLE: the GitHub audit artefacts of the parents (not in the repository). |
| <a id="eder-d-0667"></a>`EDER-D-0667` (OD-SSOT-D2-2026-11-07) | Closure by absorption not adopted; independent exact-SHA audits ordered for the two READY FOR AUDIT TRACE-X rows; patch 10 not applied | &gt; Closure-by-absorption is not adopted as a closure mode.<br>&gt; Until each audit passes, the row stays '[ ] READY FOR AUDIT', SSOT patch 10 must not be applied, and nothing about their closure is adopted. | MET: patch 10's closure mode text appears only in the decision records, not in the roadmap; both rows still read READY FOR AUDIT in the roadmap. Fact for the record: the ECS-S4-02 audit report (`enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md`) records the audits at a3ca48420: row A ACCEPTED, row B ACCEPTED SCOPED (PASS_SCOPED; Redis variants unverified). This ratification adds no closure. |
| <a id="eder-d-0668"></a>`EDER-D-0668` (OD-SSOT-D3-2026-11-07) | PROD-Q-P0-R1 chain row (roadmap L474): operator-scoped acceptance only; the independent audit obligation stays open | &gt; This is not an independent audit and must not be presented as an audit PASS or as independently accepted, and it is not counted as independently audited evidence for any FRZ-* promotion. The independent exact-SHA audit obligation stays open and visibly attached to: the PROD-Q-P0 closure record (roadmap L466); the lock 0046075484cd85da9a220f6f537c48ad94dd8078; the post-lock corrective ddc8704457192aafffdd32ca8d65e258db2679e0 (READY FOR AUDIT, not superseded; the B6 replay ran on a tree that includes it and its log records no git SHA); and L474 itself. | MET (obligation open): the roadmap row still reads READY FOR AUDIT and the scoped label is not applied; the lock 0046075484 and ddc870445 are ancestors of the current tree. The audit obligation is NOT discharged by this ratification and stays attached. NOT CHECKABLE: the B6 replay log (records no SHA). |
| <a id="eder-d-0669"></a>`EDER-D-0669` (OD-SKILLX-A) | OD-SKILLX-A: EC9 reclassification (catalog-witness model) and EC2 no-full-GOV-X2 scope, a sub-decision inside the SKILL-X record | &gt; - OD-SKILLX-A: ACCEPTED — EC9 reclassification (optional signing out of §3.0.4; catalog-witness model) and EC2 no-full-GOV-X2 scope.<br>&gt; 6. Sub-decision outcomes are part of the signed text above. I wrote no separate signature lines for OD-SKILLX-A, OD-SKILLX-B, F-03 or F-04.<br>&gt; Condition: this acceptance is conditional on the QUAL-X predecessor regularisation (decided by SIGN-5, DS-5). This record does not decide DS-5. If the QUAL-X regularisation is not completed, this acceptance does not stand. | Inherits the status of D-0663: regularisation MET as to the recording, NOT CHECKABLE as to the audit; the condition keeps standing. The sub-decision has no signature line of its own (stated in the signed record). |
| <a id="eder-d-0670"></a>`EDER-D-0670` (OD-SKILLX-B) | OD-SKILLX-B: no original external SKILL-X review artefact exists; AUD-SKILLX serves as the re-acceptance, a sub-decision inside the SKILL-X record | &gt; - OD-SKILLX-B: ACCEPTED — no original external review artefact exists in the repository (verified at 76a98cb3f3e4576ab694f03a5b3e270eb7694f9e); the AUD-SKILLX audit of 552e379845a9512c275f3ebe520ac51767c97cf8 serves as the re-acceptance.<br>&gt; 6. Sub-decision outcomes are part of the signed text above. I wrote no separate signature lines for OD-SKILLX-A, OD-SKILLX-B, F-03 or F-04. | Inherits the status of D-0663. MET: no external review artefact is in the repository (the roadmap's closure-basis note calls the 'independently accepted' wording historical). NOT CHECKABLE: the AUD-SKILLX report (untracked). The condition of D-0663 keeps standing. |
| <a id="eder-d-0671"></a>`EDER-D-0671` (F-03) | F-03: SKILL-X L2 replay record debt accepted (ROADMAP-REPLAY-X L2 row 222 has no SKILL-X run/log); a sub-decision inside the SKILL-X record | &gt; - F-03: ACCEPTED as record debt — ROADMAP-REPLAY-X L2 row 222 has no SKILL-X run/log; no targeted L2 entry ordered.<br>&gt; 6. Sub-decision outcomes are part of the signed text above. I wrote no separate signature lines for OD-SKILLX-A, OD-SKILLX-B, F-03 or F-04. | MET as to what is accepted (a record debt, not a run): the register row's own closure_condition (an L2 replay at an exact SHA with the log committed) stays unmet and in force. No SKILL-X L2 run is claimed. The condition of D-0663 keeps standing. |
| <a id="eder-d-0673"></a>`EDER-D-0673` (OD-ROUTE-DS0-2026-11-07) | DS-0: the route for non-IIAC stages (QUAL-X, SKILL-X, TOOL-LIFE-X, DIST-SCALE-X) is an independent exact-SHA audit in the manner of Protocol 03 | &gt; IIAC remains limited to EVOL-X and ENT-AUDIT-X. No change is made to the IIAC protocol, its verifiers, its activation gate, its trust anchor or its impact matrix.<br>&gt; This decision does not extend IIAC to any stage (DS-9 is not decided), does not accept or close any stage, and does not promote any FRZ-* row. | MET: the decision is text only; it changed no tracked file, accepted no stage and promoted no row. |
| <a id="eder-d-0674"></a>`EDER-D-0674` (OD-ROUTE-DS1-2026-11-07) | DS-1(a): the AUD-QUALX audit (41 modules, 630 passed, one invocation) is ratified as performed; the audit route only | &gt; Scope is Population A only; FRZ-REG-01..10 and PROD-Q Dimension B remain OPEN regardless of the verdict.<br>&gt; This ratification concerns the audit route only. It is not the acceptance of QUAL-X (decided separately as OD-QUALX-ACCEPT-2026-11-07), it does not cover QUAL-X-P0 (decided separately), and it does not close audit findings F-01..F-07. | MET (limits): FRZ-REG-01..10 are OPEN; no finding was closed by it. NOT CHECKABLE: the audit report and replay (untracked). |
| <a id="eder-d-0675"></a>`EDER-D-0675` (OD-ROUTE-DS2-2026-11-07) | DS-2(a): the AUD-SKILLX audit at 552e379 (117 passed, PASS_SCOPED) is ratified as the independent audit for SKILL-X; the audit route only | &gt; No artefact of the external independent review on which SKILL-X acceptance baseline 552e379845a9512c275f3ebe520ac51767c97cf8 is claimed to rest has been supplied, and none is to be reconstructed or paraphrased; if the operator supplies it later it is archived verbatim and does not alter this decision.<br>&gt; This ratification concerns the audit route only. It is not the acceptance of SKILL-X (decided separately as OD-SKILLX-ACCEPT-2026-11-07) and it does not validate the original 'independently accepted' label of 2026-10-23, which remains unevidenced. | MET: no reconstructed external review artefact exists in the repository; the original label stays unevidenced. NOT CHECKABLE: the AUD-SKILLX report (untracked). |
| <a id="eder-d-0676"></a>`EDER-D-0676` (OD-ROUTE-DS3-2026-11-07) | DS-3: TOOL-LIFE-X is neither accepted nor waived; a re-audit is authorised only after the C-1 and C-2 correctives land and a post-correction SHA is pinned | &gt; TOOL-LIFE-X is neither accepted nor waived.<br>&gt; A new independent exact-SHA re-audit of TOOL-LIFE-X is authorised, to start only after the corrective tickets for C-1 and C-2 have landed and an exact post-correction SHA is pinned, by an auditor session that is not the implementer of those corrections and not the original closer.<br>&gt; No part of C-1, C-2, the absence of an external review artefact (finding F-03) or the narrowing of exit criteria 7/8 (finding F-04) is waived by this decision. No roadmap label is changed by it; how the existing 'CLOSED - INDEPENDENTLY ACCEPTED' label is treated while the audit verdict is CONDITIONAL is not decided here. | MET (neither accepted nor waived stands): no accepting or waiving text exists; the roadmap label is unchanged. The re-audit has NOT yet run (specification task AFS-W6-03). Fact checked 2026-12-14: `tests/unit/runtime/tools/test_tools_side_effect_safety.py` (C-1 file) passes at the current tree (38 passed); C-2 was not run; no post-correction SHA is pinned in a tracked record. This ratification waives neither C-1 nor C-2 and does not accept TOOL-LIFE-X. |
| <a id="eder-d-0677"></a>`EDER-D-0677` (OD-ROUTE-DS4-2026-11-07) | DS-4(a): an independent audit of DIST-SCALE-X is authorised at 1786a7fc762360dfa90c9ac7eddf2ae30c0c4327; the 14400 s soak is neither executed nor waived (WL-7) | &gt; It does not waive the 14400 s requirement.<br>&gt; Without a proven 14400 s run no verdict stronger than AUDIT PASS (scoped) is possible.<br>&gt; This decision does not accept DIST-SCALE-X, does not decide DS-6, and promotes no FRZ-* row. | MET: the 14400 s run is not proven and not waived; nothing is accepted or promoted. The audit has NOT yet run (specification task AFS-W6-03, scoped ceiling without the 14400 s soak). 1786a7fc7 is an ancestor of the current tree. |

## Signed texts, verbatim (source of the table above)

### Signed text for D-0661

```text
OD-QUALX-ACCEPT-2026-11-07
Independent acceptance of the QUAL-X formal closure "QUAL-X CLOSED - POPULATION A ONLY" (formal closure commit 0d52df6e0da10bb1ec36bcb113b54a4866b9b76f; evidence authority ACCEPTANCE_SHA d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce), limited to Population A.
Basis: AUD-QUALX AUDIT_REPORT.md (verdict PASS_SCOPED, sha256 3661a2cd4281b6c89407afcf703e35df1b232ae804c6a49d29a0f994df4f3a4f), FINDINGS.json F-01..F-07 (sha256 89687115902c6d3cd2f10df49152f2286d7f711bde65849b67345163b2678dbb), exact-SHA replay at d9ea0d6e8: 630 passed, 0 failed, 0 skipped (log sha256 b566d6b6ce8a8833ebbebe34ab8c414124efe9f46ade5e472405ffbec8227725), re-verified structurally by the signing session.
NOT accepted by this decision: global FRZ-REG-01..10 PASS, PROD-Q Dimension B, Population E / ENT-AUDIT-X, ARCH-FREEZE, any FRZ promotion, any product/test state after d9ea0d6e8, and the operator's original Path B decision message (A1, recorded NOT_REPRODUCED by the auditor). FRZ-REG-01..10 remain OPEN.
Also recorded: (1) the self-adjudicated A1-A5 table in the closure commit is superseded by this audit (F-01); (2) the stale in-document status text and the "32 modules" count (F-04, F-06) are corrected in a later doc revision (deferred, not performed by this decision); (3) QUAL-X-P0 is NOT absorbed by this decision (see OD-QUALXP0-VERIFIED-2026-11-07).
```

### Signed text for D-0662

```text
OD-QUALXP0-VERIFIED-2026-11-07
QUAL-X-P0 (enterprise qualification baseline & gate inventory + Path B stage-row reconciliation; commit a70b68cf947b77de58bce8df0863d3114991cbd9, parent 497af3cdbc9d8102b95975fda362a91e25ff2b29) is accepted as INDEPENDENTLY VERIFIED SEPARATELY (not absorbed into OD-QUALX-ACCEPT-2026-11-07).
Scope: exactly as in AUD-QUALXP0 AUDITOR_PASS_RECORD_DRAFT.md (sha256 cf213d0339a8a177896eccead3490823cf21e2405c0682344922948db20d807a), verdict PASS_SCOPED: inventory content / SHAs / counts, Path B text reconciliation, non-closure and no-FRZ-promotion claims; bounded replay 202 passed / 3 failed / 2 skipped at a70b68cf9 plus 2 scripts (AUDIT_REPORT.md sha256 149647a7ea9b719ee17d17c2f9797d8aeffb25f1d2cb9df07c68b0cd4f40a574; FINDINGS.json sha256 4a2b46a87c1426271e463e3091fa4f39e361f9b09fa00e6321f2a6eaa126ab18).
Erratum accepted: F-00 (three Q01/Q03-cited gates were RED on the P0 tree: test_ebh_2a_public_contract_boundary_gate, test_ebh_2i_final_rescan_gate, test_hardening_3_layer_boundary_gate; the P0 "DIRECT" labels for Q01/Q03 are NOT accepted as true at the P0 tree; remediated by later commits, green at d9ea0d6e8); F-02 (scripts/maintenance/check_architecture_boundary_chaos.py cited in Q01 is non-functional at P0 and at base); F-03 (Q03 path is tests/unit/runtime/architecture/test_ebh_2f_r2_integration_plugin_contract_typing_gate.py).
Acknowledged: F-01 (P0's own gate "independent audit before P1" was bypassed; not retroactively repairable).
NOT covered: any FRZ-REG-01..10 promotion, QUAL-X beyond Population A, PROD-Q Dimension B, repair of the chaos script, Q05 test_npsc*, AW-7C PHYSQ, Q09/Q10 historical batches and the bulk of the governance/tenant_x/state_x/trace_x trees.
```

### Signed text for D-0663, D-0669, D-0670, D-0671

```text
# SIGNED_DECISIONS - SIGN-1_QUALX (agent sign_qualx, session ec974642-7d45-42d7-a69c-28374140189a)

Signed in the operator's name as designated signing session (IIAC Amendment 01); delegation record sha256 `5264bca38037664e5cfb03cf847305648c5611ea44ca37427406426c7321bdab` verified before signing. Only the two listed decisions are signed. Signing time 2026-11-07T18:20:51+01:00.
Worktree HEAD `b288ba756ef736f3d372832d8e684dbb19901ca4` (clean); campaign base `2f6664d53e3fcd1cb6010e33506e2d22201dc9f3` is an ancestor of HEAD.

## Decision 1 - OD-QUALX-ACCEPT-2026-11-07 - SIGNED

Exact text signed (file `texts/OD-QUALX-ACCEPT-2026-11-07.txt`, sha256 `16861352602eefd242b143b19a0bee15d083f8f9f27b7dae8a9c4299ea704f47`):

```text
OD-QUALX-ACCEPT-2026-11-07
Independent acceptance of the QUAL-X formal closure "QUAL-X CLOSED - POPULATION A ONLY" (formal closure commit 0d52df6e0da10bb1ec36bcb113b54a4866b9b76f; evidence authority ACCEPTANCE_SHA d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce), limited to Population A.
Basis: AUD-QUALX AUDIT_REPORT.md (verdict PASS_SCOPED, sha256 3661a2cd4281b6c89407afcf703e35df1b232ae804c6a49d29a0f994df4f3a4f), FINDINGS.json F-01..F-07 (sha256 89687115902c6d3cd2f10df49152f2286d7f711bde65849b67345163b2678dbb), exact-SHA replay at d9ea0d6e8: 630 passed, 0 failed, 0 skipped (log sha256 b566d6b6ce8a8833ebbebe34ab8c414124efe9f46ade5e472405ffbec8227725), re-verified structurally by the signing session.
NOT accepted by this decision: global FRZ-REG-01..10 PASS, PROD-Q Dimension B, Population E / ENT-AUDIT-X, ARCH-FREEZE, any FRZ promotion, any product/test state after d9ea0d6e8, and the operator's original Path B decision message (A1, recorded NOT_REPRODUCED by the auditor). FRZ-REG-01..10 remain OPEN.
Also recorded: (1) the self-adjudicated A1-A5 table in the closure commit is superseded by this audit (F-01); (2) the stale in-document status text and the "32 modules" count (F-04, F-06) are corrected in a later doc revision (deferred, not performed by this decision); (3) QUAL-X-P0 is NOT absorbed by this decision (see OD-QUALXP0-VERIFIED-2026-11-07).
```

Evidence I verified myself (git at exact SHAs unless noted):
- d9ea0d6e8, 4c5faa89a, 0d52df6e0, 9a175177 resolve as commits; all are ancestors of base and of HEAD. Chain d9ea -> 4c5f -> 0d52 (`0d52^` = 4c5f, `4c5f^` = d9ea): 4c5f is the parent of 0d52 (F-07 confirmed).
- `git diff --name-status d9ea..0d52` = 3 `.md` files (roadmap, FRZ checklist, QUAL-X inventory); d9ea..4c5f = 2 `.md`; the non-`.md` diff d9ea..0d52 is empty and no `tests/` or `intergrax/` path changed. The tested tree equals the closure tree.
- 9a175177..d9ea changed 7 product files under `intergrax/runtime/` (events/store.py, execution/debug_lab_nexus_loop.py, execution/host_observability_composition.py, nexus/nexus_loop.py, nexus/observability_wiring.py, nexus/orchestration/task_events.py, observability/journal_export.py): the F-03 gap is real, the 535/535 attestation did not cover d9ea, and the 630 replay is the operative evidence. uv.lock/pyproject unchanged 9a17..d9ea; the CRLF-form sha256 of the d9ea uv.lock = `0ab9b58d92cb...a7b6` (matches the attested value; the LF form `fffcc162...` explains the F-04 "hash form" difference).
- All 41 targets in `AUD-QUALX/logs/targets.txt` exist at d9ea0d6e8; the P5 manifest SSOT `tests/qualification/qual_x/_p5_freeze_selection_catalog.py` with `qual_x_p5_dimension_a_pytest_module_targets()` exists there.
- `pytest-d9ea.log` (sha256 b566d6b6...): "collected 630 items", rootdir = scratch worktree at d9ea, last line "630 passed in 1080.39s"; no skip/fail/warning/error lines (grep count 0). Internally consistent. I did not rerun the 18-minute suite: the claim could be checked structurally, and the process-budget rule says to rerun only when it cannot.
- A4: `git grep RuntimeEventPersistence d9ea0d6e8 -- intergrax/runtime/execution` = no match; the gate test name exists in the d9ea tree.
- FRZ-REG-01..10: all ten rows OPEN at d9ea0d6e8 and at HEAD. No promotion.
- Roadmap at HEAD: L480 QUAL-X `[x] CLOSED - POPULATION A ONLY (formal closure publication READY FOR INDEPENDENT AUDIT on GitHub)`; L2057 says the same; L479 QUAL-X-P0 `[ ] READY FOR AUDIT`; L2055 "Independent audit: pending on P0 commit SHA". One git identity (jakbuczarnecki) authored every QUAL-X commit a70b..base that I listed (30), consistent with F-01.
- Not reproducible by me, and stated as limits in the signed text: the operator's original Path B message (A1); the raw 9a175177 logs; Dimension B and Populations B-E.
- The product tree changed after d9ea (214 files under intergrax/agents/applications d9ea..HEAD); the acceptance is bound to d9ea0d6e8 and is not carried forward.

Outcome: SIGNED. Rationale: F-01 (self-adjudication) and F-03 (evidence gap) are closed in substance by the exact-SHA replay; the remaining findings are LOW/INFO documentation items and none is blocking.

Signature lines (copy verbatim):

```text
Approved OD-QUALX-ACCEPT-2026-11-07: operator-delegate @ 2026-11-07T18:20:51+01:00
Delegation: .tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md@sha256:5264bca38037664e5cfb03cf847305648c5611ea44ca37427406426c7321bdab
```

## Decision 2 - OD-QUALXP0-VERIFIED-2026-11-07 - SIGNED

Exact text signed (file `texts/OD-QUALXP0-VERIFIED-2026-11-07.txt`, sha256 `4ca3aa913899c63856425803ffdc48b199d57d1025d5eeb77ca0d49a12a38210`):

```text
OD-QUALXP0-VERIFIED-2026-11-07
QUAL-X-P0 (enterprise qualification baseline & gate inventory + Path B stage-row reconciliation; commit a70b68cf947b77de58bce8df0863d3114991cbd9, parent 497af3cdbc9d8102b95975fda362a91e25ff2b29) is accepted as INDEPENDENTLY VERIFIED SEPARATELY (not absorbed into OD-QUALX-ACCEPT-2026-11-07).
Scope: exactly as in AUD-QUALXP0 AUDITOR_PASS_RECORD_DRAFT.md (sha256 cf213d0339a8a177896eccead3490823cf21e2405c0682344922948db20d807a), verdict PASS_SCOPED: inventory content / SHAs / counts, Path B text reconciliation, non-closure and no-FRZ-promotion claims; bounded replay 202 passed / 3 failed / 2 skipped at a70b68cf9 plus 2 scripts (AUDIT_REPORT.md sha256 149647a7ea9b719ee17d17c2f9797d8aeffb25f1d2cb9df07c68b0cd4f40a574; FINDINGS.json sha256 4a2b46a87c1426271e463e3091fa4f39e361f9b09fa00e6321f2a6eaa126ab18).
Erratum accepted: F-00 (three Q01/Q03-cited gates were RED on the P0 tree: test_ebh_2a_public_contract_boundary_gate, test_ebh_2i_final_rescan_gate, test_hardening_3_layer_boundary_gate; the P0 "DIRECT" labels for Q01/Q03 are NOT accepted as true at the P0 tree; remediated by later commits, green at d9ea0d6e8); F-02 (scripts/maintenance/check_architecture_boundary_chaos.py cited in Q01 is non-functional at P0 and at base); F-03 (Q03 path is tests/unit/runtime/architecture/test_ebh_2f_r2_integration_plugin_contract_typing_gate.py).
Acknowledged: F-01 (P0's own gate "independent audit before P1" was bypassed; not retroactively repairable).
NOT covered: any FRZ-REG-01..10 promotion, QUAL-X beyond Population A, PROD-Q Dimension B, repair of the chaos script, Q05 test_npsc*, AW-7C PHYSQ, Q09/Q10 historical batches and the bulk of the governance/tenant_x/state_x/trace_x trees.
```

Evidence I verified myself:
- a70b68cf9 is a commit with parent 497af3cdb and is an ancestor of base. `git show --stat`: 2 files only (roadmap +14/-6, inventory +179), production delta 0, author jakbuczarnecki, 2026-10-22 15:30:23.
- F-00: at a70b68cf9, `intergrax/contracts/governed_external_work_create_follow_on.py:29` and `intergrax/contracts/governed_external_work_provider_invocation_identity.py:7` import `intergrax.runtime.attestation.canonical_json`, and `intergrax/contracts/tools/qualified_tool_invocation.py:17` imports `intergrax.tools.invocation_wiring`. At d9ea0d6e8 none of these imports is present (grep empty). `pytest-p0.log` (sha256 9e0a0a7a...) ends "3 failed, 202 passed, 2 skipped"; the three FAILED node ids are the ones named in F-00; the 2 skips are platform-conditional.
- F-02: `scripts/maintenance/check_architecture_boundary_chaos.py` joins `REPO_ROOT / "scripts" / <child>`; `scripts/check_intergrax_no_applications_imports.py` does not exist (only `scripts/maintenance/...`); the file is unchanged a70b..base and base..HEAD; the P0 chaos log shows "can't open file ...scripts\check_intergrax_no_applications_imports.py".
- F-01: the audit record states P1 started 10 minutes after P0 and a single git identity; I found no waiver/absorption text. The process gate cannot be repaired retroactively, so it is acknowledged and not waived.
- Overlap with AUD-QUALX: that audit did not audit P0 prose/matrix, so "verified separately, not absorbed" is the correct choice. The auditor advised against absorption, and I agree because P0's own baseline gates were red at its tree.

Outcome: SIGNED (separate verification, scoped, with erratum). Not absorbed.

Signature lines (copy verbatim):

```text
Approved OD-QUALXP0-VERIFIED-2026-11-07: operator-delegate @ 2026-11-07T18:20:51+01:00
Delegation: .tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md@sha256:5264bca38037664e5cfb03cf847305648c5611ea44ca37427406426c7321bdab
```

## Proposed publication text (PROPOSAL ONLY - not applied)

File `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (line numbers as of HEAD b288ba756). Each OLD string occurs exactly once in the file and on the stated line. An authorized publisher applies these after review.

1. L479 (QUAL-X-P0 status cell)
   - OLD: `[ ] **READY FOR AUDIT**`
   - NEW: `[x] **INDEPENDENTLY VERIFIED - SCOPED** (not a stage closure; PASS_SCOPED AUD-QUALXP0 @ a70b68cf947b77de58bce8df0863d3114991cbd9; accepted as separate verification by OD-QUALXP0-VERIFIED-2026-11-07, operator-delegate; erratum F-00 / F-02 / F-03, F-01 acknowledged; no FRZ promotion)`
2. L480 (QUAL-X status cell)
   - OLD: `(formal closure publication **READY FOR INDEPENDENT AUDIT** on GitHub)`
   - NEW: `(formal closure **INDEPENDENTLY ACCEPTED - POPULATION A ONLY** by OD-QUALX-ACCEPT-2026-11-07, operator-delegate, on AUD-QUALX PASS_SCOPED @ ACCEPTANCE_SHA d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce; global **FRZ-REG-01..10**, **PROD-Q** Dimension **B**, Population **E** / **ENT-AUDIT-X** remain **OPEN**)`
3. L2055 (QUAL-X-P0 ledger row)
   - OLD: `**Independent audit:** pending on P0 commit SHA.`
   - NEW: `**Independent audit:** AUD-QUALXP0 PASS_SCOPED on a70b68cf947b77de58bce8df0863d3114991cbd9, accepted as separate verification (not absorbed) by OD-QUALXP0-VERIFIED-2026-11-07 (operator-delegate); erratum F-00 (Q01/Q03 gates red at the P0 tree, remediated later), F-02 (chaos script non-functional), F-03 (Q03 path); F-01 (audit-before-P1 gate bypassed) acknowledged.`
4. L2057 (QUAL-X ledger row)
   - OLD: `**Independent audit:** formal closure commit **READY FOR INDEPENDENT AUDIT** on GitHub.`
   - NEW: `**Independent audit:** AUD-QUALX PASS_SCOPED @ d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce (630 passed); accepted for Population A only by OD-QUALX-ACCEPT-2026-11-07 (operator-delegate); the self-adjudicated A1-A5 table is superseded by that audit (F-01).`
   - The later sentence on that row ("SKILL-X: predecessor satisfied on publication - not entered until independent acceptance of closure commit") is historical; reconcile it only per the SKILL-X acceptance record, not by these decisions.
5. Inventory doc `docs/project/maintainers/qualification/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md`: add under the P0 header: `Independent verification: AUD-QUALXP0 PASS_SCOPED (see roadmap L479). Erratum: Q01/Q03 gates red at a70b68cf9 (F-00); chaos script non-functional (F-02); Q03 path is tests/unit/runtime/architecture/test_ebh_2f_r2_integration_plugin_contract_typing_gate.py (F-03).` Deferred doc fixes F-04 ("32 modules" -> 35 per the P5 manifest at d9ea0d6e8) and F-06 (stale "READY FOR AUDIT" body text) go in the same revision.
6. Do NOT change any FRZ-REG-01..10 status and do NOT mark any stage CLOSED through this publication.
```

### Signed text for D-0664, D-0673

```text
Decision OD-ROUTE-DS0-2026-11-07 (DS-0, route for non-IIAC stages).
For the stages QUAL-X, SKILL-X, TOOL-LIFE-X and DIST-SCALE-X, which are outside the scope of IIAC policy IIAC-2026-11-05.1 (EVOL-X and ENT-AUDIT-X only), independent acceptance under roadmap section 2.3 is to be obtained through an independent exact-SHA audit in the manner of Protocol 03: a separate auditor session that is not the implementer and not the original closer; an audit package; an auditor pass/findings record; and an operator closure-signature record. IIAC remains limited to EVOL-X and ENT-AUDIT-X. No change is made to the IIAC protocol, its verifiers, its activation gate, its trust anchor or its impact matrix.
This decision does not extend IIAC to any stage (DS-9 is not decided), does not accept or close any stage, and does not promote any FRZ-* row. Where an operator closure-signature record under this route is written by a designated signing session under IIAC Amendment 01, it uses the process-enforced `operator-delegate` form with its Delegation line; that form is not a cryptographic signature and no IIAC verifier recognises it.
```

### Signed text for D-0665

```text
Decision OD-ROUTE-DS5-2026-11-07 (DS-5(a), QUAL-X -> SKILL-X predecessor deviation).
The roadmap L480 condition 'SKILL-X not entered until independent acceptance of the QUAL-X formal closure commit' was not met when SKILL-X Batch E, acceptance baseline 552e379845a9512c275f3ebe520ac51767c97cf8 and publication 76a98cb3f3e4576ab694f03a5b3e270eb7694f9e were produced on 2026-10-23 (QUAL-X formal closure 0d52df6e0da10bb1ec36bcb113b54a4866b9b76f was committed at 10:52, the SKILL-X baseline and publication later that day at 16:46 and 16:51, with no independent QUAL-X acceptance at that time). The deviation is recorded as such and is not waived.
It is regularised by the QUAL-X audit ratified in OD-ROUTE-DS1-2026-11-07 (PASS_SCOPED), with effect only from the recording in the repository of the QUAL-X Population A acceptance OD-QUALX-ACCEPT-2026-11-07. Until that acceptance is recorded, and if it is later withdrawn or the QUAL-X audit is reopened, the independent acceptance of SKILL-X, TOOL-LIFE-X and DIST-SCALE-X is conditional on it.
This decision rewrites no historical record or verdict, promotes no FRZ-* row and closes no stage.
```

### Signed text for D-0666

```text
Decision OD-SSOT-D1-2026-11-07 (D-1, TRACE-X supersession).
The supersession of eight stale TRACE-X child rows of the roadmap is adopted as 'SUPERSEDED - LINEAGE ONLY' (historical rows; not CLOSED; not accepted on their own): TRACE-X-P5-R2-P3-R1-R1-R1-R1 (L392), TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1 (L393), TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1 (L394), TRACE-X-P5-R2-P4-R1 (L399), TRACE-X-P5-R2-P4-R1-R1 (L400), TRACE-X-P5-R2-P4-R1-R1-R1 (L401), TRACE-X-P5-R2-P4-R1-R1-R1-R1 (L402), TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1 (L403).
Basis: the parents TRACE-X-P5-R2-P3 (P3-R2 b7efe6b980ba010572f9acc68f8d3db4493733e8 with correction 5a361688e78928d23b6e8ffa161bcaf41b4c6ad3) and TRACE-X-P5-R2-P4 / P4-R2 (25df09093bf4d7103f0bf66780ae794d52a7f929) are recorded as closed and independently accepted with unresolved blockers 12-23 and 24-35 equal to 0, and their qualification documents declare the rejected child rows lineage evidence only. The wording is that of SSOT patch 07 as corrected by STALE-REVIEW P-1 and P-3. The two READY FOR AUDIT rows L395 and L404 are excluded (see OD-SSOT-D2-2026-11-07).
Adoption is a label decision only: no audit verdict is created, no parent status is changed and no FRZ-* row is promoted. Publication is by the authorised integration owner, reviewed by a session other than the author of the patch. The statement that the parents were independently accepted rests on repository text; the underlying GitHub audit artefacts are not in the repository.
```

### Signed text for D-0667

```text
Decision OD-SSOT-D2-2026-11-07 (D-2, the two READY FOR AUDIT TRACE-X rows).
Closure-by-absorption is not adopted as a closure mode. Roadmap sections 2.2 and 2.3 define CLOSED only through independent exact-SHA audit; no record defines or accepts an 'absorbed' closure; the repository holds no standalone audit verdict for these two design rows and does not show which audit accepted design locks 24-31.
Independent exact-SHA audits are ordered instead, for exactly two rows: (1) TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1 (roadmap L395; design commit 215f82f855bd6ed5316c1c23f8d35ff076be3526; the roadmap row cites 5f348257e7ff506f57a2b8f381c131ee0e62599f, the START_HEAD of that design); (2) TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1 (roadmap L404; fcfd59e3727163a9e67d61498a293e6002d41159). The auditor pins the exact SHA to be audited. Each audit is by a session that is not the implementer of the TRACE-X P3/P4 chain, makes no product edits, and may be limited to the row's qualification document and its named gate tests (both rows record production delta 0), with at most one bounded pytest invocation at a time under the heavy-test mutex.
Until each audit passes, the row stays '[ ] READY FOR AUDIT', SSOT patch 10 must not be applied, and nothing about their closure is adopted. SSOT patch 07 (OD-SSOT-D1-2026-11-07) does not depend on patch 10.
```

### Signed text for D-0668

```text
Decision OD-SSOT-D3-2026-11-07 (D-3, PROD-Q-P0-R1-R1-R1-R1-R1-R1-R1-R1, roadmap L474).
Recorded as an operator-scoped acceptance only: the mechanical composition-ownership and authoritative-gate lock 0046075484cd85da9a220f6f537c48ad94dd8078, which is the implementation evidence of this row, is covered by the operator B6 scoped closure of PROD-Q-P0 (PROD-Q-P0-B6-FORMAL-CLOSURE, 2026-10-21, execution SHA 8b3db6763e4b5ee1d6b3815c4b7f601152169afe; replay 438 collected, 436 passed, 2 skipped). The PROD-Q qualification ledger already maps the lock to this row as accepted under that B6, and the operator closure of 2026-11-02 reaffirms PROD-Q-P0. The row may therefore be labelled '[x] CLOSED - OPERATOR ACCEPTED (scoped)' with the wording of SSOT patch 09.
This is not an independent audit and must not be presented as an audit PASS or as independently accepted, and it is not counted as independently audited evidence for any FRZ-* promotion. The independent exact-SHA audit obligation stays open and visibly attached to: the PROD-Q-P0 closure record (roadmap L466); the lock 0046075484cd85da9a220f6f537c48ad94dd8078; the post-lock corrective ddc8704457192aafffdd32ca8d65e258db2679e0 (READY FOR AUDIT, not superseded; the B6 replay ran on a tree that includes it and its log records no git SHA); and L474 itself.
Not decided here: the disposition of ddc87044 (D-6), DS-7, the other unchecked REJECTED rows (D-5), and any FRZ-PRD-* promotion.
```

### Signed text for D-0674

```text
Decision OD-ROUTE-DS1-2026-11-07 (DS-1(a), QUAL-X Population A audit).
The independent exact-SHA audit of the QUAL-X Population A formal closure (acceptance SHA d9ea0d6e87b939e4cefb9971c6bbd4fbcaecc0ce; conditional publication commit 4c5faa89aad381e293da2210ec3e83566c3a8473; formal closure commit 0d52df6e0da10bb1ec36bcb113b54a4866b9b76f), already performed on 2026-11-07 by auditor session aud_qualx (verdict PASS_SCOPED; report .tmp/session/cert-campaign/AUD-QUALX/AUDIT_REPORT.md), is ratified as the audit contemplated by DS-1(a). Its single bounded pytest replay at d9ea0d6e8 (41 modules, 630 passed, one invocation) is authorised retroactively as performed, and no further replay is authorised by this decision.
Scope is Population A only; FRZ-REG-01..10 and PROD-Q Dimension B remain OPEN regardless of the verdict.
This ratification concerns the audit route only. It is not the acceptance of QUAL-X (decided separately as OD-QUALX-ACCEPT-2026-11-07), it does not cover QUAL-X-P0 (decided separately), and it does not close audit findings F-01..F-07.
```

### Signed text for D-0675

```text
Decision OD-ROUTE-DS2-2026-11-07 (DS-2(a), SKILL-X audit).
No artefact of the external independent review on which SKILL-X acceptance baseline 552e379845a9512c275f3ebe520ac51767c97cf8 is claimed to rest has been supplied, and none is to be reconstructed or paraphrased; if the operator supplies it later it is archived verbatim and does not alter this decision.
In its place, the independent exact-SHA audit already performed on 2026-11-07 by auditor session aud_skillx at that baseline (verdict PASS_SCOPED; 117 passed in one invocation; publication commit 76a98cb3f3e4576ab694f03a5b3e270eb7694f9e compared with the baseline as documentation-only with no FRZ promotion; report .tmp/session/cert-campaign/AUD-SKILLX/AUDIT_REPORT.md) is ratified as the independent audit for SKILL-X. Its single bounded pytest replay is authorised retroactively as performed, and no further replay is authorised by this decision.
This ratification concerns the audit route only. It is not the acceptance of SKILL-X (decided separately as OD-SKILLX-ACCEPT-2026-11-07) and it does not validate the original 'independently accepted' label of 2026-10-23, which remains unevidenced.
```

### Signed text for D-0676

```text
Decision OD-ROUTE-DS3-2026-11-07 (DS-3, TOOL-LIFE-X re-audit).
TOOL-LIFE-X is neither accepted nor waived. The independent exact-SHA audit by auditor session aud_toollife at baseline 1548640708c850b3fbfca3f2db0e5ecfee4274dd returned CONDITIONAL / chain gate STOP with conditions C-1 (four red tests in tests/unit/runtime/tools/test_tools_side_effect_safety.py) and C-2 (test_f3_streamable_http_parent_cancel_during_catalog_child fails in module order).
A new independent exact-SHA re-audit of TOOL-LIFE-X is authorised, to start only after the corrective tickets for C-1 and C-2 have landed and an exact post-correction SHA is pinned, by an auditor session that is not the implementer of those corrections and not the original closer. The re-audit covers at least conditions C-1 and C-2 and the F8 inventory at the new SHA, and confirms the classification of the citation of 76a98cb3f3e4576ab694f03a5b3e270eb7694f9e as the TOOL-LIFE-X P0 SHA (audit finding F-05: documentation slip). Any pytest replay is one invocation at a time under the heavy-test mutex.
No part of C-1, C-2, the absence of an external review artefact (finding F-03) or the narrowing of exit criteria 7/8 (finding F-04) is waived by this decision. No roadmap label is changed by it; how the existing 'CLOSED - INDEPENDENTLY ACCEPTED' label is treated while the audit verdict is CONDITIONAL is not decided here.
```

### Signed text for D-0677

```text
Decision OD-ROUTE-DS4-2026-11-07 (DS-4(a), DIST-SCALE-X audit; WL-7).
An independent exact-SHA audit of DIST-SCALE-X per DIST_SCALE_X_L9_AUDITOR_CHECKLIST.md is authorised at AUDIT_BASELINE_SHA 1786a7fc762360dfa90c9ac7eddf2ae30c0c4327 (operator scoped acceptance baseline df485a962688c4fdc4c4e95fea4005d614578c2d), by an auditor session that is not the implementer and not the session of the original operator-scoped closure.
WL-7: the 14400 s soak is not executed under this decision (the Docker engine is unavailable on the designated machine and the C10/C15 operator freeze applies). This decision grants no C10/C15 exception, no Docker use, and no pytest beyond one bounded invocation at a time under the heavy-test mutex. It does not waive the 14400 s requirement. It does not create, re-adopt, ratify or extend the existing records DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md and DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md: they stay exactly as they are, and 14400 s stays NOT PROVEN. The auditor rules independently on whether the recorded 3600 s substitute (run wl07-soak-c8e86ebef60e) satisfies L9 rows 11 and 16 and records any finding, including a finding that it does not; what that finding means for acceptance is reserved to the acceptance decision. Without a proven 14400 s run no verdict stronger than AUDIT PASS (scoped) is possible.
This decision does not accept DIST-SCALE-X, does not decide DS-6, and promotes no FRZ-* row.
```


## Operator decision

This record has no signature line. The Operator's decision is quoted in the status above (RATIFY). It takes effect only by the Operator's own merge of PR #1997 (Operator tier: the register edit to EXCEPTION_ACCEPTED is outside the agent allowlist of the merge guard). The register edit is `apply_eder_operator_decisions_p27.py`; the edit list is `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`.

## Identifier annex

| Row | Origin id | Entry id |
|---|---|---|
| `EDER-D-0661` | G3-0000 | OD-QUALX-ACCEPT-2026-11-07 |
| `EDER-D-0662` | G3-0001 | OD-QUALXP0-VERIFIED-2026-11-07 |
| `EDER-D-0663` | G3-0002 | OD-SKILLX-ACCEPT-2026-11-07 |
| `EDER-D-0664` | G3-0003 | OD-ROUTE-DS0 |
| `EDER-D-0665` | G3-0004 | OD-ROUTE-DS5-2026-11-07 |
| `EDER-D-0666` | G3-0005 | OD-SSOT-D1-2026-11-07 |
| `EDER-D-0667` | G3-0006 | OD-SSOT-D2-2026-11-07 |
| `EDER-D-0668` | G3-0007 | OD-SSOT-D3-2026-11-07 |
| `EDER-D-0669` | G3-0010 | OD-SKILLX-A |
| `EDER-D-0670` | G3-0011 | OD-SKILLX-B |
| `EDER-D-0671` | G3-0012 | F-03 |
| `EDER-D-0673` | G3-0014 | OD-ROUTE-DS0-2026-11-07 |
| `EDER-D-0674` | G3-0015 | OD-ROUTE-DS1-2026-11-07 |
| `EDER-D-0675` | G3-0016 | OD-ROUTE-DS2-2026-11-07 |
| `EDER-D-0676` | G3-0017 | OD-ROUTE-DS3-2026-11-07 |
| `EDER-D-0677` | G3-0018 | OD-ROUTE-DS4-2026-11-07 |
