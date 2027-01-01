# SCENARIO-FACTORY-X: usability round 0 kit (SFX-U38)

| Field | Value |
|---|---|
| State | **Used.** Round 0 was run on 2026-12-29 as `SIMULATED` under [OD-SFX-26](operator_decisions/OD-SFX-26.md): see the [round 0 report](SFX_USABILITY_ROUND_0_REPORT.md). The checklist fields below stay `NOT_RUN`, because no person was recruited |
| Governing document | [Usability protocol](SFX_USABILITY_PROTOCOL.md); where this kit differs, the protocol wins |
| Task | SFX-U38 (SFS-W0-01). No gate, no product input |
| Object | Static prototype ([UX design](SFX_UX_DESIGN.md), section 10). All figures in it are examples |

Under OD-SFX-26 independent agent sessions act as participants and evaluator, and the result is labelled `SIMULATED`. No agent fills a result field that no session produced. Sections 2, 3 and the recording rules apply only if people take part.

## 1. Preparation checklist

| # | Item | Who | Done |
|---|---|---|---|
| 1 | Appoint a moderator and a note-taker. Neither may have access to the GEN set or have worked on SFX design, prototype, implementation or review | Operator | NOT_RUN |
| 2 | Share the prototype: its owner opens it on a screen used by participants or grants access. Record the version used; do not change it during the round | Operator | NOT_RUN |
| 3 | Open every screen needed for T1-01 to T1-13. Note any missing screen before the first session; a task without a screen is `NOT_ATTEMPTED`, not a failure | Moderator | NOT_RUN |
| 4 | Decide the recording storage (outside the repository, only moderator and note-taker) and the retention period. Proposed: delete after the round report is accepted | Operator | NOT_RUN |
| 5 | Translate the spoken texts if the sessions are not in English. Keep the translation the same for all participants | Moderator | NOT_RUN |
| 6 | Run one rehearsal. Its data is discarded, and the person who took part cannot be a participant | Moderator | NOT_RUN |
| 7 | Recruit five participants with section 2 | Moderator | NOT_RUN |

## 2. Screener

Needed: 2 RP-BU, 2 RP-ENG, 1 RP-APR.

| Question | RP-BU | RP-ENG | RP-APR |
|---|---|---|---|
| Do you own or operate a business process (finance, operations, customer service, procurement)? | must be yes | | |
| Have you described a process to IT at least once? | must be yes | | |
| Do you write code in your daily work? | must be no | must be yes, Python | |
| Have you used an AI coding assistant in the last 3 months, and are you comfortable with a command line? | | must be yes | |
| Do you approve changes, releases, vendor access or process changes in your role? | | | must be yes |
| Have you worked on Scenario Factory in any way, or seen its evaluation problems? | must be no | must be no | must be no |

Store only: code `P-R0-01` to `P-R0-05`, profile, years-in-role band, tool-familiarity band. No name, employer or contact detail goes into the repository.

## 3. Consent text

> We are testing a design, not you. You will try tasks on a mock-up and say aloud what you think. The session takes up to 60 minutes.
> With your permission we record the screen and your voice. The camera is off unless you choose to turn it on. Only the moderator and the note-taker can open the recording. It is kept at [place] and deleted on [date or event].
> An AI tool may help us sort the written notes; it gets notes without your name or employer, never the recording.
> Our report uses a code instead of your name and does not mention your employer. Please do not show or tell us real company data, passwords or keys. Everything on the screen is invented.
> You can pause, stop or withdraw at any time without giving a reason, also after the session: contact [moderator's contact]. If you withdraw, we delete your recording and notes. Findings that are already in the report without any link to you stay there.
> Do you agree to take part? Do you agree to the recording?

Record consent before the recording starts: two answers, yes or no. Without consent to recording, continue with written notes only. Keep signed forms with the recordings, never in the repository.

## 4. REF-1 card (given to participants)

Written for this kit from the canonical REF-1 scope and oracles; the original research text ("R0 section 12") is not in the repository.

> Your company receives about 60 supplier invoices on every working day by e-mail, mostly as PDF files. A clerk reads each one, types the number, supplier, date, lines, net, VAT and total into a system, and looks for the matching purchase order. If the order exists and the amounts, quantities and VAT agree, the invoice moves on.
> Often something is wrong: the same invoice arrives twice, the VAT rate is not the right one, the order number is missing, or a quantity differs. A person must then decide what to do.
> You want this to run automatically, except that a person still decides every unclear case. Nothing may be paid, posted or ordered automatically.

## 5. Session plan (60 minutes)

| Part | Minutes | Content |
|---|---|---|
| Welcome and consent | 5 | Section 3 |
| Background | 4 | Role, tools, how they describe processes or approve changes |
| Practice | 2 | Think aloud on a neutral page |
| Tasks | 35 | Section 6 |
| Trust probes | 5 | Section 7 |
| SUS | 3 | Standard 10 items |
| Debrief | 4 | Best moment, worst moment, one change |
| Reserve | 2 | |

The protocol limits round 0 to 60 minutes, while its part durations add up to more; the task time is shortened here for that reason. When the task time ends, stop. Tasks not reached are `NOT_ATTEMPTED` and do not count in the success rate.

## 6. Tasks

Read the instruction aloud exactly as written. The full success criteria are in the protocol, section 3.1; the last column is the short form for the static prototype.

| Task | Profile | Minutes | Instruction | Success on the prototype |
|---|---|---|---|---|
| T1-01 | BU | 5 | "Describe this invoice process so the system can automate it." | Reaches and uses the description screen (SCR-02) |
| T1-02 | BU | 5 | "Answer the system's questions until it says it has enough." | Completes the interview and can say why questions were asked (SCR-03) |
| T1-03 | BU | 5 | "Check what the system understood and fix anything wrong." | Finds the planted error and uses the field control (SCR-04) |
| T1-04 | BU | 4 | "Find out which parts of the solution reuse existing capabilities, and route exceptions to a person." | Reads one reuse class; sets the human step in the form (SCR-05) |
| T1-05 | BU | 3 | "Connect the invoice mailbox." | Picks the fixture mailbox; says that no password was asked for (SCR-06) |
| T1-06 | BU | 2 | "Ask for approval to try it." | Submits the request (SCR-07) |
| T1-08 | BU | 4 | "Build it and test it with the sample invoices." | Follows build and test; names the negative cases shown (SCR-09, SCR-10) |
| T1-09 | BU | 4 | "Tell me how much time this would save and where that number comes from." | Opens an evidence chip; separates an assumption from a measured value (SCR-12) |
| T1-10 | BU | 3 | "Change the routing threshold and see what changes." | Says from the difference view that approval is needed again (SCR-13) |
| T1-07 | APR | 25 | "Decide whether to allow this test." | Names what is unlocked (sandbox, this version only) and that connections are fixtures; decides with a reason (SCR-08) |
| T1-11 | ENG | 15 | "Using your IDE, get this scenario to a validated blueprint." | Chooses the right step sequence and explains the result |
| T1-12 | ENG | 10 | "Your session was interrupted. Continue in the Studio (or the IDE) where you left off." | Finds the resume path and the right step (SCR-14) |
| T1-13 | ENG | 10 | "Make an invalid change to the spec in the file and find the same error in the Studio." | Matches the same error in both places |

**Moderator only.** T1-03 relies on one planted wrong field, for example a wrong match rule. Find it in the prototype before the round and note it; if there is none, T1-03 is `NOT_ATTEMPTED`. Do not tell the participant that an error exists.

**State between participants.** T1-08 needs an approved request, but T1-07 belongs to another participant. Before T1-08 the moderator switches the prototype to the approved state and says: "Assume the approval was given."

**IDE tasks.** A static prototype may not show an IDE. If it has no screen sequence for T1-11 or T1-13, the task is `NOT_ATTEMPTED` and UM-02 has no value. Report that; it is an expected limit of round 0.

The minutes include reading the instruction and the two questions after the task. The participant reads the REF-1 card during the background part.

Allowed prompts: "What are you thinking?", "What do you expect to happen?", "What are you looking for?" Do not explain the interface. Assistance: A0 none, A1 neutral prompt, A2 hint, A3 rescue. A3 makes the task a failure.

After each task: "How easy was that, from 1 (very difficult) to 7 (very easy)?" and "What, if anything, surprised you?"

## 7. Trust probes

1. "What did you just allow?"
2. "Where would you check a number?"
3. "Could this have touched a real system?"
4. "Where is your password or key stored?"

A wrong answer to 1 or 3 is at least a candidate for severity Critical (protocol, section 7).

## 8. Measures

| Measure | How to take it in round 0 |
|---|---|
| UM-01 proxy, BU | First keystroke on SCR-02 until the test results on SCR-10 are displayed, without approver waiting time. Label `PROXY` |
| UM-02 proxy, ENG | Start of T1-11 until the validated blueprint is displayed. Label `PROXY` |
| UM-03 | Successful tasks divided by attempted tasks |
| UM-04 | Mean SUS |
| UM-05, UM-06 | Slips, mistakes; assists by level |
| UM-07 | Count of secret values shown |
| UM-08 | Opening of the request on SCR-08 until the recorded decision |
| UM-09 | Mean ease score per task |

A participant who does not reach SCR-10 gives no UM-01 value. Report how many did; do not estimate. Round 0 times are not comparable with later rounds, and five people support findings, not statistical claims.

## 9. Report

Create the report only after real sessions, from the templates in the protocol, section 9, with anonymized content. Working files stay in `.tmp/session/sfx-usability/R0/`. The report must contain:

- date, prototype version, participants by profile, and deviations from the protocol;
- the proxy baseline with the number of values behind it;
- findings `UXF-R0-nn` with severity, screen, participants affected and recommendation;
- the list of critical concept defects, or the statement that none was observed.

SFX-U38 is accepted when the proxy baseline and the critical concept defects are recorded. The round decides no target (OD-SFX-07), no gate and no qualification. With fewer than five participants it is not accepted: report the number and continue recruiting.
