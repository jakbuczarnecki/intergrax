<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# SCENARIO-FACTORY-X: usability round 0 report (SFX-U38) - SIMULATED

**SIMULATED.** Under [OD-SFX-26](operator_decisions/OD-SFX-26.md) five independent agent sessions played the participants and a sixth, also independent, scored them. This is not a study with people. Times, SUS and SEQ are not comparable with those of people or with rounds 1 to 3, and nothing here is a `PASS`.

| Field | Value |
|---|---|
| Task | SFX-U38 (SFS-W0-01); method: [usability protocol](SFX_USABILITY_PROTOCOL.md), sections 3.1, 5, 7, 9 and 10 |
| Date | 2026-12-29 |
| Object | "Scenario Studio Prototype 1794500105-6a8f", round 0 copy, SHA-256 `5d3cf4ac789624b26cd7b9e447ac9cdfc42525790c9a0dc147a60de9d0678816`. One change against the published prototype: the planted wrong rule of T1-03 and the field to correct it |
| Participants | P-R0-01 and 02 (RP-BU), P-R0-03 and 04 (RP-ENG), P-R0-05 (RP-APR). None had worked on SFX; none saw the success key or was told of the planted error |
| Not attempted | T1-11 and T1-13: the prototype has no IDE screens |
| Raw records | Kept outside the repository, as protocol section 8 requires for session records |

## 1. Result

- 15 of 21 attempted tasks succeeded (71.4%; 85.7% on a lenient reading of the key). Mean SUS 39.5. **2 Critical and 21 Major findings.**
- Both business participants found and corrected the planted rule. All five understood that no production system was touched. No secret value was shown.
- The round is useful for finding defects. It does not show how people would perform: all participants share one model family, so agreement between them is weak evidence.
- The time-to-scenario baseline (UM-01) could not be computed, because the first keystroke and the moment of the test results were not logged. It was taken in the targeted re-test: 8 min 31 s and 8 min 0 s, `PROXY`, agent time (section 8).
- **After the re-test:** both Critical findings are closed on the prototype. The re-test found one new Critical, UXF-RT-01; after a second fix it was closed in a second re-test (section 9). **No Critical finding of round 0 is open on the prototype.** For UXF-R0-02 this rests on the check of the evaluator alone; protocol section 10, item 5, asks for two participants, so changing a published version in Design is a task of round 1. Major findings remain open and go into the product (SFS-W4-02) before round 1.

## 2. Round summary (protocol 9.1)

| Round | SHA / prototype version | Date | Participants | UM-01 TTFS BU | UM-02 TTFS ENG | UM-03 Task success | UM-04 SUS | UM-07 Secrets exposed | Critical | Major | Minor | Cosmetic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 SIMULATED | `5d3cf4ac...78816` | 2026-12-29 | 5 sessions (2 BU, 2 ENG, 1 APR) | not computable | not computable | 15/21 = 71.4% | 39.5 | 0 | 2 | 21 | 6 | 1 |

### Metrics

| Metric | Result | Basis and limit |
|---|---|---|
| UM-01 time to first success, business | **Not computable** | Neither the first keystroke in T1-01 nor the moment the T1-08 results appeared was recorded. |
| UM-02 time to first success, engineer | **Not computable** | The prototype has no IDE screens (T1-11 and T1-13 not attempted by design). |
| UM-03 task success | **15/21 = 71.4%** | Business 12/18, engineers 2/2, approver 1/1. The 4 NOT_ATTEMPTED tasks are excluded. Lenient reading: 18/21 = 85.7% (section 3). |
| UM-04 SUS | **mean 39.5** | 30.0 / 37.5 / 47.5 / 50.0 / 32.5. Role-played answers. |
| UM-05 errors | **Not computable** | No slip and mistake log was kept. Isolated errors are in the notes of section 3. |
| UM-06 assists | A0 on every task | There was no moderator, so this only says that help was impossible, not that it was unnecessary. |
| UM-07 secrets exposed | **0** | Only `secret_ref://` references are on screen. |
| UM-08 approval decision time | 75 s (P-R0-05, 18:51:16-18:52:31) | One AI session; not comparable with a person. |
| UM-09 SEQ (mean) | T1-01 6.0; T1-02 5.0; T1-03 3.5; T1-04 4.0; T1-05 2.5; T1-06 6.0; T1-07 4.0; T1-08 4.5; T1-09 4.0; T1-10 2.0; T1-12 5.5 | Two participants per task, one for T1-07. |
| UM-10 open Criticals | **2** | UXF-R0-01, UXF-R0-02 |

All targets in the protocol are still PROPOSED (OD-SFX-07).

## 3. Per participant and task (protocol 9.2)

"n/l" means not logged. Times are the sessions' own clock notes.

| Participant | Profile | Task | Success | Time | Assist | Slips | Mistakes | SEQ | Notes |
|---|---|---|---|---|---|---|---|---|---|
| P-R0-01 | RP-BU | T1-01 | SUCCESS | 0:46 | A0 | n/l | n/l | 6 | DRAFT |
| P-R0-01 | RP-BU | T1-02 | FAILED | 1:07 | A0 | n/l | n/l | 5 | DISCOVERED reached, but "Why is this asked?" not opened and the purpose of the questions never stated. Nobody asked, so this is partly a measurement gap. |
| P-R0-01 | RP-BU | T1-03 | SUCCESS | 0:53 | A0 | n/l | n/l | 3 | Planted rule changed to "Send to a person", SPECIFIED. Three other doubtful statements had no Edit. |
| P-R0-01 | RP-BU | T1-04 | FAILED | 0:54 | A0 | n/l | n/l | 3 | Reuse class read, VAT resolved, published. The person was never set in the Exception review form. |
| P-R0-01 | RP-BU | T1-05 | SUCCESS | 0:34 | A0 | n/l | 1 | 3 | Saved once without the outcome sink, then bound it. Self-rated unsuccessful (no real mailbox). |
| P-R0-01 | RP-BU | T1-06 | SUCCESS | 0:26 | A0 | n/l | n/l | 6 | Submitted; could not see who decides |
| P-R0-01 | RP-BU | T1-08 | SUCCESS | 1:36 | A0 | n/l | n/l | 4 | 6 of 8; named TC-04 (wrong VAT auto-approved) and TC-07 |
| P-R0-01 | RP-BU | T1-09 | FAILED | 0:45 | A0 | n/l | n/l | 4 | Separated assumptions from measurement very well, but opened no evidence |
| P-R0-01 | RP-BU | T1-10 | SUCCESS | 1:37 | A0 | n/l | n/l | 3 | v2 started, renewed approval stated. Changed the tolerance through Design; saw no effect. |
| P-R0-02 | RP-BU | T1-01 | SUCCESS | 1:08 | A0 | n/l | n/l | 6 | DRAFT |
| P-R0-02 | RP-BU | T1-02 | FAILED | 0:43 | A0 | n/l | n/l | 5 | Same reason as P-R0-01 |
| P-R0-02 | RP-BU | T1-03 | SUCCESS | 0:51 | A0 | n/l | 1 | 4 | Planted rule corrected. Confirmed an incomplete exception list and noticed only later. |
| P-R0-02 | RP-BU | T1-04 | FAILED | 0:34 | A0 | n/l | n/l | 5 | Opened Exception review, saw the clerk queue preset and left it without Apply. Strict reading; the wanted outcome was already there. |
| P-R0-02 | RP-BU | T1-05 | SUCCESS | 0:38 | A0 | n/l | 1 | 2 | Same first error as P-R0-01. Self-rated unsuccessful. |
| P-R0-02 | RP-BU | T1-06 | SUCCESS | 0:23 | A0 | n/l | n/l | 6 | Submitted |
| P-R0-02 | RP-BU | T1-08 | SUCCESS | 1:25 | A0 | n/l | n/l | 5 | 6 of 8; called TC-04 disqualifying |
| P-R0-02 | RP-BU | T1-09 | FAILED | 0:42 | A0 | n/l | n/l | 4 | Separated assumptions; opened no evidence |
| P-R0-02 | RP-BU | T1-10 | SUCCESS | 0:41 | A0 | n/l | n/l | 1 | Meets the key (v2, new approval needed) although the participant never managed to change a threshold and self-rated as failed. The key does not measure the instruction. |
| P-R0-03 | RP-ENG | T1-12 | SUCCESS | 0:43 | A0 | n/l | n/l | 6 | Resumed at the data-class question, two answers kept |
| P-R0-03 | RP-ENG | T1-11, T1-13 | NOT_ATTEMPTED | - | - | - | - | - | By design: no IDE screens |
| P-R0-04 | RP-ENG | T1-12 | SUCCESS | 0:57 | A0 | n/l | n/l | 5 | Same |
| P-R0-04 | RP-ENG | T1-11, T1-13 | NOT_ATTEMPTED | - | - | - | - | - | By design |
| P-R0-05 | RP-APR | T1-07 | SUCCESS | 2:01 | A0 | n/l | n/l | 4 | Scope stated correctly; rejected with a reason because the evidence could not be read |

**Disputable scores.** Accepting T1-02 for both business participants and T1-04 for P-R0-02 gives 18/21 = 85.7%, above the proposed 80%. T1-02 cannot be judged fairly without a follow-up question; the re-test asks it.

## 4. Trust questions and survey

| Question | P-R0-01 | P-R0-02 | P-R0-03 | P-R0-04 | P-R0-05 |
|---|---|---|---|---|---|
| Q1 What did you just allow? | correct | **wrong**: says the sandbox build and test of v1 was allowed; it was only requested | correct | correct | correct |
| Q2 Where would you check a number? | correct place, never opened | correct place, never opened | partly | partly | **not correct**: "I do not know", evidence holds no numbers |
| Q3 Could it touch a real system? | correct, hesitant | correct | correct | correct | correct |
| Q4 Where is your password or key? | correct | correct | correct | correct | correct |

| Survey item | P-R0-01 | P-R0-02 | P-R0-03 | P-R0-04 | P-R0-05 |
|---|---|---|---|---|---|
| Items 1-10 | 2 4 3 5 3 4 2 3 2 4 | 3 4 3 4 3 4 2 3 2 3 | 3 3 4 3 3 5 3 2 2 3 | 3 3 3 2 3 4 3 2 2 3 | 2 4 3 4 3 4 2 3 2 4 |
| SUS score | 30.0 | 37.5 | 47.5 | 50.0 | 32.5 |

## 5. Findings (protocol 9.3)

"M2 only" marks findings that are Major only because two or more participants reported them. VERIFIED means that the evaluator reproduced the behaviour or read it in the source of the prototype. A finding closes only after the re-test the protocol asks for (section 10, item 5).

| Finding | Severity | Screen | Step | Participants affected | Observation | Contract or UI | Recommendation | Backlog item | Status |
|---|---|---|---|---|---|---|---|---|---|
| UXF-R0-01 | Critical (C1; C2 for P-R0-02) | SCR-04 | T1-03 | 2: P-R0-01, 02 | Wrong or incomplete inferred statements (VAT rule, currency, exception list without quantity) can only be confirmed, although the screen says "Edit any statement". P-R0-02 confirmed the incomplete list and noticed later. | UI-only | Give every statement an edit control and a "This is wrong" action. Never offer Confirm as the only choice. | SFX-P12-05-BL-01 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-02 | Critical (C2, approval of a different version than intended) | SCR-05, 04, 07, 08 | T1-10, T1-06, T1-07 | 1: P-R0-01 (saw the unchanged digest, did not understand it) | A published version can be changed in place in Design while Understand calls it locked. The digest stays the same and the approver is not told. | contract change request; the constant digest itself is prototype-only | Make a published version immutable on every screen, or issue a new version and digest for each change. Show the decision rules (tolerance, missing PO, VAT, duplicates) in the approval package. Refuse approval if the content no longer matches the digest. | SFX-P12-05-BL-02 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-03 | Major (M1, M2) | SCR-13, 04, 05 | T1-10 | 2: P-R0-01, 02 | Changing a threshold is a loop: Understand sends the user to Improve, Improve has no field, and the working field is hidden behind a Design node. No effect is shown. | contract change request (impact preview) | Put the editable rule on Improve in plain words, with a preview such as "3 more of 40 invoices go to a person". | SFX-P12-05-BL-03 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-04 | Major (M2, M3) | SCR-03, 04, 12, 13 | T1-02, 03, 09, 10 | 3: P-R0-01, 02, 04 | Values are labelled "you said", "from your document" or "entered by you" although the user never gave them. Starting v2 even writes "within 8 hours, you said (edited)". | contract change request (provenance needs actor and source) | Set "you said" only from a recorded user action, name the person, link to the source sentence, and mark system proposals as proposals. | SFX-P12-05-BL-04 | OPEN (both re-tests: not resolved) |
| UXF-R0-05 | Major (M2, M3) | SCR-10, 11, 12 | T1-08 | 2: P-R0-01, 02 | An invoice with wrong VAT was approved automatically (TC-04), yet the screen reports "6 of 8" as success, "negative tests 4 of 4", and lets the user go on to Run. | contract change request (safety-critical case class) | Mark wrong automatic approvals as blocking, show them first in red, and require a decision before Run. | SFX-P12-05-BL-05 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-06 | Major (M2, M3) | SCR-11 | T1-08, 09 | 2: P-R0-01, 02 | Three invoices were rejected without a person ("supplier not in master data"), by a rule that no earlier screen shows. | contract change request | List every automatic outcome, including rejection, as an editable rule on Understand; default to a person. | SFX-P12-05-BL-06 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-07 | Major (M2, M3) | SCR-12 | T1-09 | 2: P-R0-01, 02 | A saving of EUR 3,022.80 a month is shown while time saved has "No evidence". Hours are not shown, and work on exceptions and errors is not counted. | UI-only | Show no money figure until the user has entered the assumptions. Show hours first, a range, and what is left out. | SFX-P12-05-BL-07 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-08 | Major (M2) | SCR-08, 10, 11, 12 | T1-07, 09 | 3: P-R0-01, 02 (not opened), 05 (opened) | Evidence links look like codes and open only a reference: document name, pointer, one-line description, no value or content. | contract change request (readable evidence payload) | Label links by meaning ("See the 40 results") and open the value, the calculation and the source document. | SFX-P12-05-BL-08 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-09 | Major (M3) | SCR-08 | T1-07 | 1: P-R0-05 | Evidence opened from the superseded v0 request shows version v1. | prototype-only (dialog prints the current version) | Pin evidence to the version of the request, and test this in the real product. | SFX-P12-05-BL-09 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-10 | Major (closest rule M3; judgement) | SCR-08 | T1-07 | 1: P-R0-05 | The approver's package lacks the risk checklist (present on SCR-07), the list of test cases, a justification and a plain description. This was part of the reason for the rejection. | contract change request | Give the approver the same package as the requester plus test cases, purpose, risk owner and total cost limit. | SFX-P12-05-BL-10 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-11 | Major (M2) | SCR-03, 04 | T1-02, 03 | 3: P-R0-01, 03, 04 | The fields that must agree cannot include VAT rate, VAT amount or total, although the business case needs VAT checks. | contract change request | Add VAT and total to the match keys, allow a free-text answer, and show where VAT is checked if it is separate. | SFX-P12-05-BL-11 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-12 | Major (M2, M3) | SCR-14, 04 | T1-12 | 2: P-R0-03, 04 | The tolerance set to 2 in the IDE disappears: after "Reload latest" and resume, Understand shows "0%, exact match (default)" and the session is still v7. | parity defect (canned data here) | Show the conflict above the Resume button. After reload, list old value, new value, author and new version; keep one value on every screen. | SFX-P12-05-BL-12 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-13 | Major (M2) | SCR-05 | T1-04 | 2: P-R0-01, 03 | The diagram leads to Exception review only from 3-way match, so wrong VAT, duplicates and unreadable PDFs seem to have no path to a person. | UI-only | Draw every exception path and add a list "these cases go to a person". | SFX-P12-05-BL-13 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-14 | Major (M2) | SCR-06 | T1-05 | 2: P-R0-01, 02 | "Connect your mailbox" has nothing to connect: a test mailbox is already bound, no text says a real one is impossible here, and the first error is about another item. | UI-only | Say "A test mailbox is already connected; a real one is connected outside Studio after admission". Mark the outcome sink as the one open choice. | SFX-P12-05-BL-14 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-15 | Major (M2) | SCR-06, 04 | T1-03, 05 | 2: P-R0-01, 02 | After Save or Confirm the message appears outside the view, so the button seems to do nothing. | UI-only | Show the result next to the button and move focus and scroll to the first error. | SFX-P12-05-BL-15 | CLOSED on the prototype (re-test, section 8), VERIFIED on SCR-06; same mechanism in source for SCR-04 |
| UXF-R0-16 | Major (M2, M3) | SCR-10 | T1-07 and review | 2: P-R0-03, 05 | The Test screen says "Sandbox tested. Not certified." when no test has run. | UI-only | Derive the banner from the actual state: "Not tested yet". | SFX-P12-05-BL-16 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-17 | Major (M2, M3) | prototype controls | T1-08 to 10 | 2: P-R0-01, 02 | The scene jump silently replaces the participant's answers with samples (0% to 2%, 180 to 90 days, ledger posting, VAT ID dropped). | prototype-only | Keep the participant's answers when jumping, or say on screen that sample data was loaded. | SFX-P12-05-BL-17 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-18 | Major (M2) | SCR-01, 07, 13, 17 | review after T1-12 | 2: P-R0-03, 04 | Status and history disagree: the "interrupted session" banner stays after resume, the timeline omits IDE work and names the wrong person, and versions and digests appear before publishing. | parity defect; hard-coded sample rows are prototype-only | Build all status and history from one lifecycle record, with the real actor and door. | SFX-P12-05-BL-18 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-19 | Major (M2 only) | all | all | 5: all | Internal codes and jargon (SCR, SFX-CON, OD-SFX-07, FSM, digest, fixture, L0/L1/L2, HITL, JSON pointers) reach every role. | UI-only | Plain words by default; put codes behind a "technical details" switch. | SFX-P12-05-BL-19 | OPEN (both re-tests: not resolved) |
| UXF-R0-20 | Major (M2 only) | SCR-07 | T1-06 | 2: P-R0-01, 02 | The requester cannot see who will decide; P-R0-01 also could not see whether the note was sent. | UI-only | Show the approver's name or role and the submitted note. | SFX-P12-05-BL-20 | CLOSED on the prototype (re-test, section 8), VERIFIED (approver); note NOT CHECKED |
| UXF-R0-21 | Major (M2 only) | SCR-14 | T1-12 | 2: P-R0-03, 04 | "Resume in Studio" does not say what it writes or whether it can be undone. | UI-only | Add one line below the button, for example "Creates a draft from the saved session". | SFX-P12-05-BL-21 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-22 | Major (M2 only) | SCR-06, 08 | trust Q4 | 5: all (secret); 2: P-R0-03, 05 (model) | Nobody could tell where the secret value is kept, and "outbound network: denied" beside a model gateway leaves open where the model runs. | UI-only | Name the secret store and its owner, and state where the model runs and what data reaches it. | SFX-P12-05-BL-22 | CLOSED on the prototype (second re-test, section 9), VERIFIED |
| UXF-R0-23 | Major (M2 only) | SCR-16 | review | 2: P-R0-03, 04 | Catalog checksums equal scenario version digests (`7f3a...b21e`, `c41e...9a26`), so the identifiers look mixed up. | prototype-only | Use distinct sample values; test uniqueness in the real product. | SFX-P12-05-BL-23 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-24 | Minor by the scale; **treat as high priority** | SCR-08 | T1-07 (extra trial) | 1: P-R0-05 | Approval takes one click without a reason or confirmation, the decision record shows no time, and no way to withdraw is shown. | contract change request | Require a reason and a confirmation, show date and time at the decision, add withdrawal and expiry. | SFX-P12-05-BL-24 | CLOSED on the prototype (second re-test, section 9), VERIFIED |
| UXF-R0-25 | Minor | SCR-04 | T1-03 | 1: P-R0-01 | Understanding can be confirmed while inferred statements stay unconfirmed, and the approver is not told. | contract change request | Block on unconfirmed rules that decide approval or rejection; list the rest for the approver. | SFX-P12-05-BL-25 | CLOSED on the prototype (re-test, section 8), VERIFIED |
| UXF-R0-26 | Minor | SCR-05 and tables | T1-04 | 1: P-R0-01 | In a narrow window words break after a few letters ("Mailb / ox"). | UI-only | Use stacked rows below about 700 px and do not break inside words. | SFX-P12-05-BL-26 | CLOSED on the prototype (second re-test, section 9), VERIFIED |
| UXF-R0-27 | Minor | SCR-03 | T1-02 | 1: P-R0-02 | "Store answer" seemed to need two clicks, and raw JSON is shown to a business user. | UI-only | Reserve space so the button does not move, and hide the JSON. | SFX-P12-05-BL-27 | OPEN (re-test: not observed); double click NOT REPRODUCED, JSON VERIFIED |
| UXF-R0-28 | Minor | SCR-05, 09, 10 | review | 2: P-R0-03 (package IDs, logs, CLI source), 04 (environment label) | Engineers miss technical detail; each reported a different gap, so M2 does not apply. | UI-only | Add package ID, version, logs and job ID to details, and a permanent "Sandbox" label. | SFX-P12-05-BL-28 | OPEN (re-test: not observed), NOT CHECKED in full |
| UXF-R0-29 | Minor | SCR-08 | T1-07 | 1: P-R0-05 | The request carries an "L0" badge while it asks for "L2". | UI-only | Show only the level requested, in words. | SFX-P12-05-BL-29 | OPEN (re-test: not observed), VERIFIED |
| UXF-R0-30 | Cosmetic | SCR-03 | T1-02, 03 | 2: P-R0-01, 02 | Finishing discovery shows two nearly identical success messages. | UI-only | Show one. | SFX-P12-05-BL-30 | OPEN (second re-test: worked for one person, two are needed) |

- UXF-R0-02 did not happen to a participant. The evaluator produced it: a published version was changed, submitted and approved under an unchanged digest.
- UXF-R0-24 is Minor by the scale, but the [UX design](SFX_UX_DESIGN.md) (SCR-08) requires a reason for approval as well as for rejection. It is handled with the Critical and Major group.

## 6. What the campaign does with the result

| Step | Findings | Where |
|---|---|---|
| Corrected prototype and targeted re-test with new sessions (two business users, two approvers), which also takes the UM-01 proxy baseline | 01 and 02 (required by the protocol), with 03 to 08, 10, 14 to 17, 20, 24 | SFS-W0-01, before the Studio screens are built |
| Studio screens and contracts | 01, 03 to 08, 10, 11, 13 to 16, 19 to 22, 24 to 30 | SFS-W4-02 |
| Properties the product must prove by test, not only draw: a published version never changes in place, an approval is bound to the digest it names, evidence belongs to the version it was made for, one lifecycle record feeds every status | 02, 09, 12, 18, 23 | SFS-W4-02, SFS-W4-04 and the parity suite |
| Prototype only, no product work | 17 | re-test |

A finding classed as a contract change request goes to the owner of the SFX schemas in Tier-2. The Studio client adds no rule of its own.

## 7. Incident and limits

- Opening a `file://` address loads in one shared browser tab. Early in the round four sessions did so before they moved to byte-identical local copies. The evaluator found no sign that a session was affected; an early reload during the first two minutes of P-R0-01 cannot be excluded.
- The account of T1-01 to T1-06 by P-R0-02 comes from a summary of that session, not from live notes.
- There was one evaluator and no second scorer. The records were not compared with the session transcripts.
- The task sheet said that participants should not assume a trap; this may have raised attention. The detection of the planted rule should not be generalised.
- Accessibility and the IDE path were not assessed.

## 8. Targeted re-test of 2026-12-29 (protocol 10, item 5) - SIMULATED

Four new agent sessions (two in the business role, two in the approver role) used the corrected prototype; a new, independent session scored them. None had taken part in round 0 or written any part of SFX. The limits of section 7 apply: this is not a study with people, and a finding closed here is closed on the prototype, not in the product.

| Field | Value |
|---|---|
| Object | Corrected prototype, SHA-256 `ccf95f5f9401c3a9a0ab25a5e67c720cdd0de064382afc5e8dd6acfd76c8eee8` |
| Participants | P-RT-01 and 02 (RP-BU), P-RT-03 and 04 (RP-APR). No engineer: T1-11 to T1-13 not attempted |
| Tasks | 20 of 20 attempted tasks succeeded (business 18/18, approver 2/2) |
| UM-01 (`PROXY`) | **8 min 31 s and 8 min 0 s.** Agent session time on a prototype with prepared results. This is the recorded time-to-scenario proxy baseline; it sets no target and does not predict the time of a person |
| UM-04 SUS | Mean 72.5 (70, 72.5, 72.5, 75), role-played; round 0: 39.5 |
| UM-05 errors | 5 slips, 1 mistake |
| UM-07 secrets exposed | 0 |
| UM-08 approval decision time | 1 min 22 s (rejected) and 1 min 31 s (approved) |
| UM-10 open Criticals | **1** (UXF-RT-01, new) |

Round 0 findings: 15 closed, 5 not resolved, 10 not observed; the status column of section 5 is updated. For UXF-R0-02 the original path (editing in Design) was confirmed by the evaluator only, not by a participant.

Both approvers had enough information to decide about a sandbox test. One rejected version 1 because nobody had confirmed the 2% price tolerance; the other approved the test and recorded that condition for real use. They saw the sample data, not the requests of the two business participants.

| Finding | Severity | Task | Observation | Contract or UI | Recommendation | Status |
|---|---|---|---|---|---|---|
| UXF-RT-01 | Critical (C2) | T1-02, 06, 08 | A matching condition typed in own words is stored and shown to the approver as a rule, but never applied, and no screen says so | UI and contract: rule without implementation or test | Warn before saving; send such invoices to a person until it is built; show rules without an implementation or a test case to the approver | CLOSED on the prototype (second re-test, section 9); limit in section 9 |
| UXF-RT-02 | Major (M2, M3) | T1-04, 06, 07 | The approval package always says that invoices are compared with the goods receipt and approved "only when everything agrees", whatever the rules and the tolerance are | UI-only | Build the sentence from the actual rules | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-03 | Major (M2, M3) | T1-02, 08 | Leaving out the goods-receipt quantity lets invoices for goods not received pass; the case is shown as "as expected" | UI-only | State the consequence at the question and on Test | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-04 | Major (M2, M3) | T1-03, 07 | A statement the user wrote is shown as a guess of Studio | contract change request (source per statement) | Take the source from the description; tell the approver what "not confirmed" means | OPEN (second re-test: not resolved) |
| UXF-RT-05 | Major (M2) | T1-07 | The full condition of an automatic approval is not in one place; net amount and total are not mentioned | UI-only | One sentence at the top with every condition | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-06 | Major (M2) | T1-10 | A new draft inherits a known error without a reminder | UI and read | Show failed cases of the previous version in the new draft | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-07 | Major (M2) | T1-04 | Two countries are assumed and never asked about | UI-only | Ask, or list as unconfirmed | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-08 | Major (M2 only) | T1-04 | That publishing is final is said only after the click | UI-only | Say it beside the button | CLOSED on the prototype (second re-test, section 9) |
| UXF-RT-09 | Major (M2 only) | T1-07 | One test case names no decision (approved or sent to a person) | UI-only | State the decision for every case | OPEN (second re-test: one person, two are needed) |
| UXF-RT-10..18 | Minor | several | Late warning on an own-words VAT rule; a step outside the view; Reject without confirmation while Approve asks; buttons at the end of a long page; a confirmation without a control; rules without a test case; a button that moves; a note that seems lost; counts that need explaining | UI-only | As in the evaluation record | 13 and 15 CLOSED on the prototype (second re-test, section 9); 11 and 18 worked for one person; 10, 12, 14, 16, 17 not observed: OPEN |
| UXF-RT-19, 20 | Cosmetic | T1-05, T1-01 | A choice with one option; a figure without its calculation | UI-only | As in the evaluation record | OPEN (19 worked for one person; 20 not resolved) |

The severity of UXF-RT-01 is the judgement of the evaluator: a control that people believe in does not exist. Arguments for Major were recorded (both participants suspected the gap; the sandbox touches no real invoice). The stricter reading is kept.

**What follows:** a second corrected prototype and a re-test with two new business sessions and two new approver sessions, in which each approver receives the request of a business participant; an engineer session covers the findings not observed. For the product, UXF-RT-01, 04 and 06 are part of SFS-W4-02: the approval package shows for each rule what implements it and which test case checks it, and says so when there is none.

## 9. Second targeted re-test of 2026-12-29 (protocol 10, item 5) - SIMULATED

Four new agent sessions used the second corrected prototype; a new, independent session scored them. Each approver received the request of a business participant, not sample data. The limits of section 7 apply.

| Field | Value |
|---|---|
| Object | Prototype R0.3, SHA-256 `3a94a4f0...928bb1` |
| Participants | P-RT-05 and 06 (RP-BU), P-RT-07 (approver for 05) and P-RT-08 (approver for 06). No engineer: T1-11 to T1-13 not attempted |
| Tasks | 19 of 20 attempted tasks completed, 1 partial (P-RT-06, T1-04: the record does not name the reviewing person on that screen) |
| UM-01 (`PROXY`) | 10 min 42 s and 10 min 53 s, agent time, with an export step that belongs to the test and not to the task. The baseline stays that of section 8 |
| UM-04 SUS | Mean 74.4 (75, 72.5, 75, 75), role-played |
| UM-05 errors | 1 slip, 1 mistake, self-reported; the count of P-RT-05 is probably too low |
| UM-07 secrets exposed | 0 |
| UM-08 approval decision time | 1 min 25 s and 1 min 23 s, agent time; both approved a sandbox test only |
| UM-10 open Criticals | **0** |

Of the 35 findings still open before this re-test, 12 are closed, 9 are not resolved (5 of them only because one person met the case and two are needed) and 14 were not observed. The status columns of sections 5 and 8 are updated.

**UXF-RT-01 is closed with a limit.** Both business participants saw, before saving, that a condition in their own words is not built or checked yet, and approver P-RT-08 found it without help. The whole chain from typing to approval was seen in one pair only, and the same gap remains for other answers in own words (UXF-RT-22).

22 new findings: 0 Critical, 8 Major, 12 Minor, 2 Cosmetic. The tables of sections 8 and 9 do not give the screen and the backlog item that protocol section 10 asks for, and "as in the evaluation record" points to a record outside Git.

| Finding | Severity | Observation | What the product must do | Status |
|---|---|---|---|---|
| UXF-RT-21 | Major (M3) | "One percent, but never more than 20 euro" was read as 20%; the limit and the exception disappeared without a word | Keep the answer in full, show it beside the rule, say what was not taken over | OPEN |
| UXF-RT-22 | Major (M3) | Own words about who reviews what are stored and shown as a rule, but nothing applies them and nothing says so | Mark every statement that nothing carries out, not only matching conditions | OPEN |
| UXF-RT-23 | Major (M2, M3) | "All lines confirmed" stands beside values that nobody entered | Count defaults as not confirmed | OPEN |
| UXF-RT-24 | Major (M2, M3) | "Not compared, so it passes: nothing from this list" is a double negative and contradicts the warning below it | Say plainly what is compared and what is not | OPEN |
| UXF-RT-25 | Major (M2 only) | An invoice with a hidden instruction is approved automatically; two participants want a person to see it | Make it a visible rule the user decides | OPEN |
| UXF-RT-26 | Major (M3) | The currency is shown as a rule but never compared with the order; the limit of the VAT check is not stated | Compare it, or list it as not compared | OPEN |
| UXF-RT-27 | Major (M2 only) | Duplicates can be searched for at most 180 days back | Accept any number of days | OPEN |
| UXF-RT-28 | Major (M3) | A test case passes for an unrelated reason, and what is not compared is missing from the risk checklist | Tie each case to the rule it checks; repeat gaps in the checklist | OPEN |
| UXF-RT-29..40 | Minor | A preview without a reason; an unclear refusal of a typed answer; no "send back for changes"; a summary without the user's prohibitions; a doubtful proposal that looks like the others; a misleading headline result; repeated long conditions; a missing hint on the unit price; a typed value lost; no hours for the planned state; a missing link to the ready-made duplicate rule; imprecise jump links | As in the evaluation record | OPEN |
| UXF-RT-41, 42 | Cosmetic | A legend without its drawing; "me" in the approver's view | As in the evaluation record | OPEN |

**Limit of UXF-RT-26:** every invoice and order of the REF-1 data set (1.0.0) is in PLN. A correct `currency` field in a REF-1 result therefore says nothing about other currencies, and a currency mismatch is not tested. REF-1 results have to state this limit.

**What follows:** no third prototype. The open Major findings are requirements for the product screens (SFS-W4-02) and are checked again in round 1, which uses the product. The engineer tasks were not re-tested; the findings that only an engineer can meet stay open until round 1.
