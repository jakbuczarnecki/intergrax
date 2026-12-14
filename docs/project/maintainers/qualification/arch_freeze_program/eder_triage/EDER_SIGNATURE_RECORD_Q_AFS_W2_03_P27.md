# EDER decision record Q1-Q3: D-0005 and F-0067 accepted; D-0364 and D-0371 left out (AFS-W2-03-P27)

Status: DECIDED BY THE OPERATOR IN CHAT (Q1-Q3); EFFECTIVE ONLY BY THE OPERATOR'S OWN MERGE OF PR #1997. Operator's words, 2026-12-14 (English rendering by the recording session; the Polish original is in the session transcript): "I approve points 1-4 as recommended, continue autonomously." and, on the form: "Bring these decisions to formal completion. If they need my signature or an Operator-tier merge, prepare one collective PR." The decision and its exact limits are recorded in EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md (exists at 0f87e79c0332c7134a6492b402ba0cbe6b279fa4); this record turns the rows that can be accepted into register rows.

Effect: this record takes effect only by the Operator's own merge of PR #1997. The register rows of this record are changed only by that PR; until it is merged nothing here is applied. No signature line is filled in on the Operator's behalf. A refusal is possible: ask to drop the rows of this record from the PR, and they stay as they are.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P27). Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W2-03. Source decision: `EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md`. F-0116 (Q4) is NOT part of this record or this PR.

## Terms

- Resulting register state of the two accepted rows: EXCEPTION_ACCEPTED (scoped, limits below). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are.
- Review trigger and limits: see each row.
- If the Operator refuses: ask to drop the rows of this record from the PR; they stay TRIAGED.

## Rows

| Row | Decision (P26) | Exact limits, NOT accepted | State now -> after |
|---|---|---|---|
| <a id="eder-d-0005"></a>`EDER-D-0005` (FRZ-DEBT-03, temporary compatibility seam = 0) | Do not require removal of the 169 inventoried shims; AFS-W3-15 stands as written (inventory and block new). | The 169 shims are not declared removed and not declared "not temporary"; FRZ-DEBT-03 is NOT declared met at 0; no new shims are permitted and the block-new gate stays mandatory; no claim about final acceptance (AFS-W7-10). The row's closure_condition (count 0) is not rewritten. | TRIAGED (VERIFICATION_PENDING) -> EXCEPTION_ACCEPTED; impact BLOCKS, severity INFO unchanged |
| <a id="eder-f-0067"></a>`EDER-F-0067` (IIAC role separation) | Accept `process_enforced` independence as an explicit limitation; no mechanical enforcement (T-ENF-5) required before G2. | Independence is NOT mechanically proven; authorship is not verified by script; no claim that the T-ENF-5 / IIAC-GOV-2 scripts are done. Permanence is not stated: any later change is a new Operator decision. | TRIAGED (FIX_PENDING_AFTER_PDC) -> EXCEPTION_ACCEPTED; impact CONDITIONS, severity MEDIUM unchanged |

## Left out of this PR (reported)

| Row | P26 statement | Why it is not in the register edit |
|---|---|---|
| <a id="eder-d-0364"></a>`EDER-D-0364` (contractor CREATE path, history continuity composition) | Keep the CREATE path scoped with the explicit statement: live qualification NOT QUALIFIED. No code before G2; Decision 03 stays NOT IMPLEMENTED; no anchor backend or trust domain chosen. | The row is INGESTED / TRIAGE_PENDING with impact UNKNOWN, severity UNRATED, no confirmed owner. An accepted exception needs a known impact (register contract), and setting impact or severity is a triage decision outside this PR. It stays unchanged. |
| <a id="eder-d-0371"></a>`EDER-D-0371` (governed provider dispatch gate without history-continuity predicate) | As D-0364. | Same state (INGESTED, impact UNKNOWN, severity UNRATED). It stays unchanged. |

The statement for both rows stands as an Operator decision of record in the P26 file, and is repeated here so the label travels with this PR: **the contractor CREATE path is NOT QUALIFIED (live qualification not done)**; it is not claimed qualified, live-qualified or history-continuity-guarded; the scoped label must stay visible wherever the path is described. Decision 03 stays NOT IMPLEMENTED. This statement does not change the register rows.

## Operator decision

This record has no signature line. The Operator's decision is quoted in the status above (Q1-Q3). It takes effect only by the Operator's own merge of PR #1997 (Operator tier: the register edit to EXCEPTION_ACCEPTED is outside the agent allowlist of the merge guard). The register edit is `apply_eder_operator_decisions_p27.py`; the edit list is `EDER_REGISTER_EDITS_AFS_W2_03_P27.jsonl`.

## Identifier annex

| Row | Origin id | Entry id |
|---|---|---|
| `EDER-D-0005` | G1a-0005 | FRZ-DEBT-03 |
| `EDER-F-0067` | EQOA-A2-038 |  |
| `EDER-D-0364` | G4-0190 | A1-OB-0191 |
| `EDER-D-0371` | G4-0197 | A1-OB-0198 |
