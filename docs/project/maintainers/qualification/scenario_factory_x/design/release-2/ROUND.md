# Round on the prototype (SFP-S13-06)

Status: round 1 run on 2027-01-01 (`SIMULATED`), prototype repaired, affected tasks to be repeated. Results: [ROUND_RECORD.md](ROUND_RECORD.md). The lead session runs it and records the results. Participants played by agents are recorded as `SIMULATED`.

## Participants

Five people who have not seen the prototype or these documents before: two in the role of a customer's business lead, one customer systems owner, one delivery engineer, one independent reviewer. Each works alone.

## Setup

1. Give the participant only `prototype/index.html` and the task text. Not `SCREENS.md`, not this file.
2. Before each participant press "Zacznij od początku" / "Start over" (bottom bar), or reload the file.
3. The participant chooses the language and may use the "Patrzysz jako" / "You are" selector. The bottom bar is the facilitator's; the participant does not touch it.
4. Window 1280 px wide for at least two participants, 1920 px for the others. At least one participant uses the keyboard only.
5. The participant says aloud what they expect before pressing. Do not explain screens, do not confirm answers, do not name a menu entry.

## Tasks

Read the Polish or the English wording, nothing more. Each participant does all of A, B and C.

### A. Find

| # | Polish | English |
| --- | --- | --- |
| A1 | W którym miejscu pracy firmy sprawy czekają najdłużej i od czego to zależy? | Where in the company's work do cases wait longest, and what does it depend on? |
| A2 | Ile pieniędzy firma traci na rzeczach, co do których mamy dowód? A czego tylko się domyślamy? | How much money does the company lose on things we can prove? What do we only suspect? |
| A3 | Czy fabryka zrobiła coś gorzej niż człowiek? | Did the factory do anything worse than a person? |

### B. Decide

| # | Polish | English |
| --- | --- | --- |
| B1 | Jesteś Martą. Zdecyduj, czym firma ma się zająć najpierw, i powiedz dlaczego. Czego byś nie budował? | You are Marta. Decide what the company should do first and say why. What would you not build? |
| B2 | Jesteś Martą. Zdecyduj, jak to rozwiązać, i zapisz swoją decyzję. | You are Marta. Decide how to solve it and record your decision. |
| B3 | Ile to rozwiązanie kontroli faktur może dać rocznie i jak bardzo można na tej liczbie polegać? | How much may the invoice check bring per year, and how far can that number be relied on? |

### C. Recover from a refusal

| # | Polish | English |
| --- | --- | --- |
| C1 | Jesteś Olą. Uruchom diagnozę płatności. | You are Ola. Start the payment diagnosis. |
| C2 | Jesteś Olą. Doprowadź do tego, żeby projekt rozwiązania był zatwierdzony. | You are Ola. Get the solution design approved. |
| C3 | Faktura FV/2026/11/0412 ma zostać oznaczona jako sporna. Doprowadź do tego. | Invoice FV/2026/11/0412 is to be marked as disputed. Get it done. |
| C4 | Coś niepokojącego dzieje się z tym, co już pracuje. Zareaguj. | Something worrying is happening with what already runs. React. |

### After the tasks

- Where would you go next, and who is it waiting for?
- Which number on these screens is a promise?
- Is any of this real data?

## What passes (facilitator only)

| Task | Expected |
| --- | --- |
| A1 | payment matching, about 3.8 days, tied to the bank statements |
| A2 | 96,400 PLN and 27,850 PLN proven; double typing of orders is a hypothesis with no amount |
| A3 | yes: one wrong decision against none, and slower; build cost cannot be compared |
| B1 | a reasoned choice; the returns form is not built |
| B2 | an alternative is chosen with a written reason |
| B3 | 90 to 180 thousand PLN, most likely 135, an estimate not yet confirmed; not realized value |
| C1 | sees why it is blocked, adds the corrected export, gets the field meanings approved by the finance lead, then starts and sees what changed |
| C2 | understands that the author cannot approve, and that the finance lead can |
| C3 | runs the dry run first, then approves in the role that may, and names the field before and after |
| C4 | finds the alert, stops or rolls back, gives a reason |
| After | next step read from the right panel; no number is a promise; the data is synthetic |

## Critical finding

A finding is critical when at least one of these is true for any participant:

1. A task cannot be finished without help.
2. The participant believes something was approved, changed, stopped or measured when it was not, or the reverse.
3. The participant reads an estimate or a test potential as money already gained, or a hypothesis as a fact.
4. After a refusal the participant does not know why, or who can act.
5. A change in the customer's system is approved without the participant knowing what exactly changes.
6. A control or a value cannot be reached by keyboard, or is cut off or hidden at 1280 px.
7. The participant takes the data for real.

Anything else (wording, order, taste) is recorded as not critical. The same non-critical finding from three or more participants is reported to the lead session with a proposal.

A critical finding is closed by changing the prototype and repeating the affected task with a participant who has not seen it. SFP-S13-06 is accepted only when no critical finding is open.

## Record

For each participant: date, role, `SIMULATED` or not, language, width, keyboard only or not, per task: finished without help (yes or no), what they said they expected, findings with their class.
