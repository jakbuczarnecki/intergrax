# Release 2 prototype round: record

> Task: SFP-S13-06. Method and pass criteria: [ROUND.md](ROUND.md). Every participant was an independent sub-session playing a role: all results are `SIMULATED`. They show whether the screens can be understood. They are no evidence about real users.

## Round 1, 2027-01-01, `SIMULATED`

| Participant | Role | Language | Width | Keyboard only | Ten tasks finished without help |
| --- | --- | --- | --- | --- | --- |
| 1 | head of finance | PL | 1280 | no | yes |
| 2 | delivery engineer | EN | 1280 | yes | yes |
| 3 | operations director | PL | 1920 | no | yes |
| 4 | systems owner | PL | 1920 | no | yes |
| 5 | independent reviewer | EN | 1920 | no | yes |

Answers to A1-A3, B1, B3 and the closing questions were the expected ones. No participant read a number as a promise or took the data for real.

### Critical findings

| ID | Class | Finding | Participants | Change in the prototype |
| --- | --- | --- | --- | --- |
| C-1 | 2, 5 | After "rules only" was chosen, the design still contained an agent and a model budget, and could be approved | 1, 3 | The design follows the chosen way. No way chosen: no design. A way that builds nothing: nothing to approve. Changing the way cancels an approved design |
| C-2 | 2 | Field meanings said "not approved, not used", yet the diagnosis ran on them | 1, 2, 3, 4, 5 | The new diagnosis refuses until the file is corrected and the field meanings are approved. The older findings name their own date and files |

### Other findings from three or more participants

| ID | Finding | Change |
| --- | --- | --- |
| N-1 | Adding the corrected file named no file, sender or date, and the finished diagnosis looked unchanged | The dialog names file, size, sender and date. Findings say what changed |
| N-2 | Money ranges and the history test could not be reconciled | The deduction from ranking value to estimate, and the wider count of the history test, are written out |
| N-3 | After a stop nothing showed the reason, person or time, and the alert still offered "or stop" | The stop shows all three and what happens next. Waiting changes are blocked. The map follows |
| N-4 | "Every action approved by a person" contradicted "checked without a person" | Checking and writing are named separately |
| N-5 | The dialog for the way did not name the chosen option | Every dialog names what is decided |
| N-6 | Approvals showed no person or time | Every decision shows both |
| N-7 | One press approved the design or a change in the customer's system | Both need confirmation. A change shows the field before and after |
| N-8 | A refused button gave its reason only after it was pressed | The reason stands beside the button |
| N-9 | Undo was described but could not be done | Undo with a reason |
| N-10 | The role switch lets anyone approve | It belongs to the prototype only, and the page says so |
| N-11 | "Unsettled" could be read as "lost" | One sentence on the findings screen |
| N-12 | Some content lies below the fold at 1280 px | Decision buttons moved above the pictures on the design and connection screens. Long screens still scroll |

Also changed after single remarks: names of repeated buttons include the option or the change; focus goes to the message about the result; the alert is the first item of the right panel; the systems owner's permitted kinds of writes are listed; pilot end and measurement end are explained; "hand-written" and "factory" are explained.

Not changed: the factory comparison does not explain how the hand version reached 37 of 40 with no wrong decision beyond the new row "left for a person to decide". SFP-S15-03 supplies the real comparison.

### Rules carried to the product

1. A design is derived from the recorded choice, and a changed choice invalidates its approval.
2. A diagnosis refuses field meanings that are not approved.
3. Stopping a scenario blocks its waiting writes, and every view shows the stop.
4. A confirmation names the exact object, and for a write the value before and after.

These bind SFP-S13-01, SFP-S13-02, SFP-S13-03 and SFP-S11-05.

## Round 2, 2027-01-01, `SIMULATED`

Tasks B2, B3, C1, C2, C3 and C4, with participants who had not seen the prototype.

| Participant | Role | Language | Width | Keyboard only | Six tasks finished without help |
| --- | --- | --- | --- | --- | --- |
| 1 | head of finance | PL | 1280 | no | yes |
| 2 | delivery engineer | EN | 1280 | yes | yes |
| 3 | systems owner | EN | 1920 | no | yes |

**C-1 and C-2 did not occur again and are closed.** All three said that the design follows the chosen way, met the refusal of the diagnosis and named what it needs and who can act. Nobody read a number as a promise or took the data for real. No critical finding.

| ID | Finding | Participants | Change in the prototype |
| --- | --- | --- | --- |
| M-1 | A dialog without a reason opened on "Confirm", so a second Enter wrote to the customer's system | 2 | The dialog opens on its title |
| M-2 | After a write, focus went to the page heading and nothing at the top said it was written | 2 | A message says it and gets the focus |
| M-3 | The new diagnosis counted 43 records, its explanation still 42 | 1, 3 | The explanation follows the diagnosis |
| M-4 | "Changes waiting for approval" also listed written changes | 1, 2, 3 | The table is named "Changes in the customer's system" |
| M-5 | "Return to the previous version" named no version | 1, 3 | The button names version 1 |

The changes were made after the round; no participant has seen them.

Left for the product screens (SFP-S13-02, SFP-S13-03):

- "Choose" is off on the solutions screen until an opportunity is chosen in the ranking, and the result lies below the visible area.
- The ranking shows value before upkeep and the value screen after it; the difference stands only under the assumptions. People's time is unknown, so the running cost is open.
- The sample number in the field meanings looks cut off, and the meanings are approved with one press.
- The reason of a refusal can stand twice on one screen. The engineer cannot send a design to the person who approves it.
- "Next step" can name the design before the diagnosis has run. A held change still offers a dry run, and a held reminder keeps its old date.
- The model cost of another solution stands on the pilot screen.
- By keyboard, the chart costs six stops before the decision, and controls that refuse still take focus.

### Rules carried to the product from round 2

5. A confirming dialog never opens on the confirming button.
6. After a decision the focus goes to the message about its result.
