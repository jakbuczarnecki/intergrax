# EDER second Operator package (AFS-W2-03-P28, reworked)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W2-03).

Status: PROPOSAL. Nothing here accepts risk, closes a row or changes a register value. Agent edits are listed, not applied. Every row is in the jsonl next to this file (route, evidence references each marked resolves true or false at head, proposals, survivor data, next action). Where evidence does not decide a value the value is UNDECIDED with the reason.

## Summary (one page)

| Card | Rows | What is asked | Recommendation | What stays open afterwards |
|---|---|---|---|---|
| C1 supersessions | 59 | declare the row superseded by the survivor shown next to it | yes for all listed | 39 duplicate rows taken off the card stay open (survivor closed, survivor an Operator exception, survivor to be raised first, or coverage not shown); see C1 |
| C2 not a debt | 81 | declare not a debt on resolving evidence | yes | 0 rows with unresolved evidence |
| C3 declared limitations | 6 | accept as a limitation, one line per row | accept D-0062, D-0063, D-0064, D-0535, D-0562; no recommendation for F-0015 | the debt stays on its later task or trigger; 6 rows that were here are work and moved to R5 |
| C4 questions | 10 (7 questions, Q7 withdrawn, Q8 not renumbered) | Q1-Q6 and Q8 below | answer as recommended | 18 rows go to agent work or review (no question, answer exists); D-0166 waits for Q4 |
| C5 closure text | 83 | approve the closure-condition text per route | yes | rows with an UNDECIDED value stay INGESTED |
| C6 severity | 0 | none | none | severity edits are agent work (below) |
| C7 owner gaps | 2 | name an owner task for Operator-owned rows | yes | other owner gaps wait for the ARCH-FREEZE owner (agent work list) |

Open rows covered: 839 (INGESTED 502, TRIAGED 337). Routes: R1 8, R2 125, R3 99, R4 87, R5 411, R6 109.
Agent work not applied: 260 rows with field edits (frz_arch_freeze_impact 237, needs_independent_audit 243, severity 15); 232 are conditional on a review or acceptance. The exact edits are in EDER_P28_AGENT_EDITS_PROPOSED.jsonl.
Rows with BLOCKS impact or HIGH severity are on no group card: list at the end (119 rows, each with its next action).
Product work before G2 (section below): FIXED_AT_HEAD 29, LIVE_PRODUCT 2, NOT_PRODUCT 24, UNDECIDED 1; the LIVE_PRODUCT rows are not freeze criteria. C5 no longer lists the R5 rows (their closure condition is already written).

## C1: supersessions

Checked for every R3 row (98): survivor state, survivor severity, impact and audit need against the row's (never lowered), and from both row texts that the survivor covers the same subject. All closure conditions of these rows are the register template text, so the comparison rests on title, source evidence and the table note. 59 rows are on the card, 39 are off.

Survivor shown as id (state, severity/impact/audit need).

| Row | Survivor |
|---|---|
| D-0024 | D-0023 (TRIAGED, MEDIUM/CONDITIONS/no) |
| D-0025 | D-0023 (TRIAGED, MEDIUM/CONDITIONS/no) |
| D-0026 | D-0023 (TRIAGED, MEDIUM/CONDITIONS/no) |
| D-0032 | D-0031 (TRIAGED, LOW/NONE/no) |
| D-0033 | D-0031 (TRIAGED, LOW/NONE/no) |
| D-0034 | D-0031 (TRIAGED, LOW/NONE/no) |
| D-0263 | D-0266 (INGESTED, INFO/UNKNOWN/tbd) |
| D-0277 | D-0273 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0278 | D-0274 (INGESTED, UNRATED/UNKNOWN/tbd); D-0275 (INGESTED, UNRATED/UNKNOWN/tbd) |
| D-0284 | D-0281 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0288 | D-0286 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0289 | D-0287 (INGESTED, UNRATED/UNKNOWN/tbd) |
| D-0292 | D-0268 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0295 | D-0268 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0297 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0300 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0301 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0302 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0304 | D-0309 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0320 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0321 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0323 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0329 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0330 | D-0339 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0331 | D-0344 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0336 | D-0340 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0337 | D-0341 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0342 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0345 | D-0340 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0346 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0347 | D-0339 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0349 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd); D-0340 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0351 | D-0339 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0352 | D-0340 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0353 | D-0341 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0360 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0363 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0365 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0366 | D-0395 (INGESTED, UNRATED/UNKNOWN/tbd) |
| D-0367 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0369 | D-0344 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0370 | D-0340 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0379 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0386 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0388 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0391 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0394 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0396 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0404 | D-0397 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0406 | D-0397 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0456 | D-0449 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0458 | D-0450 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0461 | D-0269 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0464 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0465 | D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd) |
| D-0469 | D-0194 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0472 | D-0249 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0516 | D-0180 (INGESTED, LOW/UNKNOWN/tbd) |
| D-0519 | D-0215 (INGESTED, LOW/UNKNOWN/tbd) |

### Taken off C1 (39 rows) and what each needs

#### Survivor CLOSED (3)

- D-0028 -> D-0027 (CLOSED, LOW/NONE/no): survivor EDER-D-0027 is CLOSED: a closed survivor carries no open debt. Needs: a reviewer who is not the implementer reads the closure evidence of EDER-D-0027 against this row's field; if it covers the field the row is closed or superseded on that evidence, if not the row stays open on its own evidence. No Operator step.
- D-0029 -> D-0027 (CLOSED, LOW/NONE/no): survivor EDER-D-0027 is CLOSED: a closed survivor carries no open debt. Needs: a reviewer who is not the implementer reads the closure evidence of EDER-D-0027 against this row's field; if it covers the field the row is closed or superseded on that evidence, if not the row stays open on its own evidence. No Operator step.
- D-0030 -> D-0027 (CLOSED, LOW/NONE/no): survivor EDER-D-0027 is CLOSED: a closed survivor carries no open debt. Needs: a reviewer who is not the implementer reads the closure evidence of EDER-D-0027 against this row's field; if it covers the field the row is closed or superseded on that evidence, if not the row stays open on its own evidence. No Operator step.

#### Survivor EXCEPTION_ACCEPTED (5)

- D-0678 -> D-0665 (EXCEPTION_ACCEPTED, INFO/CONDITIONS/no): survivor EDER-D-0665 is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.
- D-0679 -> D-0666 (EXCEPTION_ACCEPTED, INFO/NONE/no): survivor EDER-D-0666 is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.
- D-0680 -> D-0667 (EXCEPTION_ACCEPTED, INFO/NONE/no): survivor EDER-D-0667 is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.
- D-0681 -> D-0668 (EXCEPTION_ACCEPTED, INFO/CONDITIONS/no): survivor EDER-D-0668 is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.
- D-0699 -> D-0698 (EXCEPTION_ACCEPTED, INFO/CONDITIONS/no): survivor EDER-D-0698 is EXCEPTION_ACCEPTED: the debt is already an Operator exception. Needs: the Operator names this row inside that exception or refuses (a reviewer first confirms the row is the same subject). Agent drafts the extension; the state change is Operator-tier.

#### Survivor weaker than the row (21)

- D-0181 -> D-0179 (INGESTED, UNRATED/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0179 severity UNRATED -> INFO). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0183 -> D-0179 (INGESTED, UNRATED/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0179 severity UNRATED -> INFO). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0294 -> D-0296 (INGESTED, UNRATED/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0296 severity UNRATED -> MEDIUM). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0343 -> D-0354 (INGESTED, LOW/UNKNOWN/tbd); D-0371 (INGESTED, UNRATED/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0371 severity UNRATED -> INFO). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0389 -> D-0285 (INGESTED, INFO/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0285 severity INFO -> LOW). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0497 -> D-0213 (INGESTED, MEDIUM/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0213 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0213 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0530 -> D-0206 (INGESTED, UNRATED/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0206 severity UNRATED -> LOW). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0540 -> D-0441 (INGESTED, MEDIUM/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0441 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0441 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0548 -> D-0442 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0442 severity LOW -> MEDIUM). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0549 -> D-0443 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0443 severity LOW -> MEDIUM). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0553 -> D-0202 (INGESTED, LOW/UNKNOWN/tbd); D-0203 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0202 severity LOW -> MEDIUM; survivor EDER-D-0202 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0202 needs_independent_audit tbd -> no; survivor EDER-D-0203 severity LOW -> MEDIUM; survivor EDER-D-0203 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0203 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0554 -> D-0201 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0201 severity LOW -> MEDIUM; survivor EDER-D-0201 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0201 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0560 -> D-0222 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0222 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0222 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0561 -> D-0162 (TRIAGED, INFO/CONDITIONS/no): survivor carries a weaker value than this row (survivor EDER-D-0162 severity INFO -> LOW). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0565 -> D-0408 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0408 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0408 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0566 -> D-0410 (INGESTED, LOW/UNKNOWN/tbd); D-0564 (TRIAGED, LOW/CONDITIONS/no): survivor carries a weaker value than this row (survivor EDER-D-0410 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0410 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0570 -> D-0166 (TRIAGED, INFO/CONDITIONS/no); D-0224 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0166 severity INFO -> LOW; survivor EDER-D-0224 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0224 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0575 -> D-0254 (INGESTED, MEDIUM/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0254 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0254 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- D-0577 -> D-0255 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-D-0255 frz_arch_freeze_impact UNKNOWN -> CONDITIONS; survivor EDER-D-0255 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- F-0006 -> N-0004 (INGESTED, LOW/UNKNOWN/tbd): survivor carries a weaker value than this row (survivor EDER-N-0004 frz_arch_freeze_impact UNKNOWN -> NONE; survivor EDER-N-0004 needs_independent_audit tbd -> no). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.
- F-0230 -> F-0117 (TRIAGED, INFO/NONE/no): survivor carries a weaker value than this row (survivor EDER-F-0117 severity INFO -> LOW). The survivor is first raised (agent-tier edit that only raises, listed in EDER_P28_AGENT_EDITS_PROPOSED.jsonl, not applied); no severity, impact or audit need is lowered. Then the supersession can be asked.

#### Coverage not shown (11)

- D-0290 -> D-0268 (INGESTED, MEDIUM/UNKNOWN/tbd): survivor coverage is not shown from both row texts: spans P1, R1 and R7-Q; survivor D-0268 alone does not cover it (the table also names D-0269 and D-0270). Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0332 -> D-0344 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: survivor D-0344 covers only part of the subject; the retention/SLO part is also in D-0341. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0343 -> D-0354 (INGESTED, LOW/UNKNOWN/tbd); D-0371 (INGESTED, UNRATED/UNKNOWN/tbd): survivor coverage is not shown from both row texts: its second survivor D-0371 is a different subject (live qualification); only D-0354 covers the part. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0455 -> D-0449 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: records a different record line than survivor D-0449. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0457 -> D-0450 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: records a different record line than survivor D-0450. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0475 -> D-0270 (INGESTED, MEDIUM/UNKNOWN/tbd): survivor coverage is not shown from both row texts: also covers D-0269; survivor D-0270 alone does not. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0506 -> F-0073 (INGESTED, LOW/NONE/tbd): survivor coverage is not shown from both row texts: survivor F-0073 closes by a doc patch that would not produce the logs this row needs. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0533 -> D-0246 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: coverage by the survivor is not shown from the row texts. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0534 -> D-0246 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: coverage by survivor D-0246 is not shown from the row texts. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0544 -> D-0273 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: survivor D-0273 is a different subject (B6 replay log). Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.
- D-0550 -> D-0444 (INGESTED, LOW/UNKNOWN/tbd): survivor coverage is not shown from both row texts: survivor D-0444 is a different subject. Needs: a reviewer reads both rows' source evidence; the row stays open (R5 review) until then.

## C2: not a debt (81 rows)

Ask: Declare each listed row not a debt on the cited evidence.
Recommendation: Yes for rows whose evidence resolves at head; rows with unresolved evidence are listed as excluded.

Rows: D-0018, D-0182, D-0187, D-0195, D-0196, D-0197, D-0198, D-0199, D-0200, D-0230, D-0235, D-0241, D-0242, D-0243, D-0244, D-0245, D-0247, D-0250, D-0251, D-0252, D-0258, D-0261, D-0267, D-0272, D-0276, D-0283, D-0291, D-0299, D-0305, D-0306, D-0307, D-0308, D-0312, D-0313, D-0314, D-0315, D-0316, D-0317, D-0324, D-0333, D-0335, D-0338, D-0348, D-0355, D-0356, D-0357, D-0373, D-0377, D-0381, D-0382, D-0392, D-0400, D-0411, D-0414, D-0415, D-0416, D-0417, D-0420, D-0421, D-0422, D-0424, D-0425, D-0426, D-0433, D-0434, D-0437, D-0438, D-0439, D-0451, D-0462, D-0471, D-0511, D-0543, D-0547, D-0580, D-0581, D-0585, D-0586, D-0589, D-0590, D-0596

## C3: declared limitations (6 rows)

One line per row: risk accepted | evidence | review or expiry condition | later task | recommendation.

- D-0062: risk: FRZ-PRD-01 (live production qualification) cannot be PASS at ARCH-FREEZE | evidence: the row's own closure text declares scope, impact and the reopen trigger; DP-41 (decision session 4, accepted by the Operator) keeps the PROD-Q live slice explicitly OPEN | review: reopen when the PROD-Q live slice is started | later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item); the acceptance only covers the interval until then | recommendation: accept: the row declares the limitation
- D-0063: risk: FRZ-PRD-02 (live provider qualification) cannot be PASS at ARCH-FREEZE | evidence: the row's closure text declares scope, impact and trigger; DP-41 keeps the PROD-Q live slice OPEN | review: reopen when a live provider profile is configured | later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item) | recommendation: accept: the row declares the limitation
- D-0064: risk: FRZ-REG-08 (live Population B slice) cannot be PASS architecture-scoped; it is not on the checklist L66 Path B list | evidence: the row's closure text declares scope, impact and trigger; DP-34 (L66 is the only Path B authority) and DP-41 | review: reopen when the PROD-Q live slice starts | later task: PROD-Q live slice (post-freeze, not scheduled in an AFS item) | recommendation: accept: the row declares the limitation
- D-0535: risk: 40 of the 48 TRACE-X descendants were never individually reviewed; a defect in them would stay unseen | evidence: row title states 8 sampled of 48; closure text allows acceptance naming the 40 or reviewing them | review: reopen when any of the 40 is reviewed or TRACE-X is re-certified | later task: none found in the row, the table note or the specification; reviewing the 40 would be new work | recommendation: accept scoped to the 40 unreviewed descendants: the row title states the sample
- D-0562: risk: the EBH-6 certification holds only at f27bfaf2 and says nothing about later product state | evidence: row title states the point-in-time binding; closure text asks the acceptance to say so | review: reopen when a product path of EBH-6 changes after f27bfaf2 or EBH-6 is re-certified | later task: none found in the row, the table note or the specification | recommendation: accept: the row declares the limitation
- F-0015: risk: 97 stage IDs exist only as section 5 ledger rows with no section 3 table row; a stage could be missing from the stage table unseen | evidence: the row states a fact found by the audit; no source declares it a limitation; the closure text asks for owner, scope, impact class and expiry | review: none declared; would have to be set by the Operator | later task: none found; the alternative is a docs task adding the 97 table rows (agent work) | recommendation: no recommendation to accept: the row's text does not declare the limitation; the options are to accept with owner and expiry or to order the table rows

Rows that were on C3 and are work, not acceptance (now R5):

- D-0658: R5 code, finished by PDC-X D2 lane PDC-P5-D6; closure text asks for a product-code fix (RAG fallback is fail-open) and a test: a defect, not a limitation
- D-0672: R5 docs/records, finished by non-author reviewer; closure text asks a non-author reviewer to confirm two roadmap lines; no acceptance is asked
- D-0751: R5 docs/records, finished by AFS-W2-08-P52; live defect (red gate); owner task AFS-W2-08-P52 per packet P10 F3
- D-0757: R5 later run, finished by AFS-W2-08-P54; needs the QUAL-X replay at a later SHA (same replay as D-0097); owner task AFS-W2-08-P54 per packet P10 F3
- F-0043: R5 docs/records, finished by non-author reviewer of QINF-01 evidence; the row says the debt was cured later by QINF-01: a reviewer checks that evidence; no acceptance is asked
- F-0169: R5 later run, finished by AFS-W6-05 and AFS-W6-06 (independent re-execution); held until the D-0751 test is green and the two re-pinned counters are re-executed independently (packet P10 F2d)

## C4: questions for the Operator (10 rows)

### Q1: rows D-0016

- Question: Your acceptance of OPEN-BP-01 for D-0171 (development only, main stays strict) states 'Same condition as D-0016 and D-0021' in the register. Does that acceptance also settle D-0016?
- Options: A: yes, D-0016 is accepted on the same terms (scope development branch only, impact stays, reopen trigger 'required checks enabled on development or compensating control degrades'). B: no, D-0016 stays open and needs live branch protection.
- Recommendation: A. D-0171 and D-0016 carry the same condition text (OD-ENT-02), and D-0171's own closure text says so; AF-SPEC-C3 sets no required check on development, so option B cannot be met by the specification as written.
- Consequence: A: D-0016 is named in the Operator-tier register PR next to D-0171 (EXCEPTION_ACCEPTED, impact unchanged); B: the row stays TRIAGED and is blocked by the settings of AFS-W2-10.
- Decision record cited: docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md (D-0171 decision of 2026-12-14); docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:30 (OD-ENT-02); docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md AFS-W2-10 (AF-SPEC-C3)

### Q2: rows D-0065, F-0196, F-0204

- Question: Delegated sessions wrote plain 'operator @' lines (D-0065: five EVOL-X lines; F-0196: seven HIST answers; F-0204: delegation record is gitignored). How are they treated?
- Options: A: you re-sign each named line in a tracked record. B: you declare them 'process_enforced only' (no independence claim), as you decided for F-0067 in P26 Q3. C: for F-0204 only, the delegation record is published under a tracked path (agent work if the file can be retrieved).
- Recommendation: B for D-0065 and F-0196, C for F-0204 when the file exists, else B. Reason: you already ruled B for the same pattern in P26 Q3; A needs you to re-read twelve lines and gives no new evidence.
- Consequence: B: each row gets an explicit limitation record via an Operator-tier PR (EXCEPTION_ACCEPTED, scoped, naming every line) and leaves the open count; A: rows close after your signature; C: agent publishes the record and links the dependent rows.
- Decision record cited: docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_PRE_G2_OPERATOR_DECISIONS_Q1_Q4_AFS_W2_03_P26.md (Q3, F-0067); docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md (F2 group, D-0775 note: no tracked Operator ratification exists)

### Q3: rows D-0083

- Question: Is the hung process tree from the aborted worker run (bash 65368 -> uv -> pytest) still on your machine?
- Options: A: it is gone (host restarted or terminated): you say so in one line. B: it is still there: you terminate it (the auto-mode classifier denied the agent). C: not worth tracking: record N/A.
- Recommendation: A or B by the fact, then a one-line note. Reason: only you can see the host; an N/A needs your word as well, so asking costs the same line.
- Consequence: A/B: the agent writes the tracked, dated note with your statement and a reviewer closes the row; C: the row is withdrawn by you (Operator-set state).
- Decision record cited: the row's closure_condition (Operator confirms in a tracked dated note); EDER_TRIAGE_OPERATOR_LIST.md (record N/A, not an acceptance)

### Q4: rows D-0163

- Question: Outcome of the architectural reconciliation W1-PROD-ADR for the invoker tenant guard retained at 5df074fcb (interim fail-closed): approve retroactively, rework, or revert?
- Options: A: approve retroactively (guard stays; the existing ADR records scope and impact). B: rework (new code and tests, planned). C: revert (guard removed, a security-relevant regression risk).
- Recommendation: A. Read at 008513a0e: intergrax/runtime/nexus/tools/invoker.py:664 _require_current_attempt_authorization refuses a tool invocation whose invocation_context.tenant_id (:681-682) differs from the run's state.tenant_id (:683), when both are non-blank (:685); it traces tool_invocation_denied (:688-700) and raises ToolScopeViolationError (:702). It is called before each physical execution (:549, :1464, :2224). It fails closed on a mismatch; a missing or blank projected tenant is not refused by this guard (it passes to the scope policy), so it is a mismatch guard, not a presence guard. tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48 (1 test, passes at the tip) proves the refusal. An ADR already covers it: docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md, Status Accepted (OD-EBH7-01, retain), which rejects a revert and a second tenant resolver, and whose reconciliation addendum (Wave A3, audit HEAD 8b7661af1) finds the guard necessary defense in depth with no parallel owner and any further product change optional. So A needs no code: you record that this ADR is the W1-PROD-ADR outcome; B and C are not supported by the ADR.
- Consequence: A: no ADR needs drafting (it exists); you record that it is the W1-PROD-ADR outcome and a reviewer confirms the closure condition, then D-0166 can be asked; B: row goes R5 code; C: row goes R5 code with a regression test.
- Decision record cited: docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md (D-0163: retain as accepted residual only with the W1-PROD-ADR result); docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md (Accepted, retain)

### Q5: rows D-0660

- Question: Is graceful worker shutdown with host drain (PDC-D7-R014, lane PDC-P6) commissioned?
- Options: A: commissioned (the test is the proof). B: declined, with an exception record (scope, impact, reopen trigger).
- Recommendation: A. Reason: the lane's tests pass at head (xd05 drain 2 passed, rw_recovery 3 passed, EDER_P28_GATE_RUNS.txt) so the capability exists; B would accept a risk that no longer exists.
- Consequence: A: a tracked decision commissions the lane; a non-implementer reviewer then closes the row on the committed test log; B: EXCEPTION_ACCEPTED via the Operator-tier PR.
- Decision record cited: docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md (D-0660 closure candidate); EDER_P28_GATE_RUNS.txt (re-run at head)

### Q6: rows D-0104, D-0109

- Question: MCP v1 has no multi-definition ASGI compose (D-0104, REQ-MCP-S-03) and no concurrent session cap (D-0109, REQ-MCP-O-02). Build them or accept as v1 limitations?
- Options: A: accept as v1 limitations: the claims were corrected in P11; reopen when the feature is built or the claim text changes. B: commission MCP-P2-04 and MCP-P3-06 (code and tests).
- Recommendation: A. Reason: the P23 table (group G-MCPGAP) records both as declared gaps with corrected claims; building them is new product scope not required by a freeze criterion.
- Consequence: A: both rows EXCEPTION_ACCEPTED through the Operator-tier PR; B: both rows go R5 code with owner tasks.
- Decision record cited: EDER_SETTLEMENT_REPORT_AFS_W2_03_P23.md (group G-MCPGAP); closure_condition of both rows

### Q8: rows F-0005

- Question: Is import-linter adopted, or are the AST gates (tests and scripts/maintenance/check_*.py) the canonical tier-boundary mechanism?
- Options: A: AST gates are canonical (named by ID in the register, claim tied to WP-1 seam results). B: adopt import-linter (a new tool in the repository).
- Recommendation: A. Reason: the gates exist and are enforced today; B adds a tool dependency, which is a reserved decision, for no new coverage. The operator list cites OD-REM-04, but that decision is about a consolidated register and does not answer this question.
- Consequence: A: agent names the gates in the register and ties the claim, a reviewer closes the row; B: row goes R5 code and a new-tool qualification.
- Decision record cited: docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:73 (OD-REM-04: does not decide this); closure_condition of the row

### Not asked now

- D-0166: not asked now: it depends on D-0163, D-0164 and D-0165; ask after Q4 is answered; until then the row stays TRIAGED; an agent can draft the residual list now. Cited: docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md (D-0166: scoped closure naming each residual; depends on D-0163, D-0164, D-0165)

### The answer already exists: agent work or review, no Operator step (18 rows)

- D-0125: route R5 docs/records, finished by non-author reviewer. Cited: pre-G2 product check (EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.md, Product work before G2): FIXED_AT_HEAD, the key business_agents_deploy_enabled is in intergrax/applications/contracts/business_agent_deployment.py:18,27 (PR 1788), not in HostDeploymentProfile; the reviewer confirms the closure condition against the committed run of the named test (EDER_P28_GATE_RUNS.txt)
- D-0157: route R5 docs/records, finished by agent diff check, then non-author reviewer. Cited: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md / DUP-X: OD-DUPX-01 is dormant; the diff check and the NOT_TRIGGERED marking are the finishing step; the Operator phrase is asked only if a production delta exists
- F-0026: route R5 docs/records, finished by ARCH-FREEZE owner (wording). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-1 DP-12, DS-4 DP-42): DIST-SCALE-X stays BLOCKS until independent evidence exists; the work is one SCENARIO-GATE wording
- F-0052: route R5 docs/records, finished by ARCH-FREEZE owner (wording). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-4 DP-41): PROD-Q live slice is explicitly OPEN; the work is one wording
- F-0063: route R5 docs/records, finished by non-author reviewer. Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-4 DP-45): MCP-SERVER-X scoped limitations; reviewer checks whether C5 and C8 are named, else the question returns
- F-0066: route R5 later run, finished by AFS-W2-10 and AFS-W4E-03 (settings by the repository owner). Cited: docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:76 (OD-REM-07: live enforcement by a separate controlled plan); docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md AFS-W2-10 (settings S01-S03 by the repository owner); its closure condition names the historical enforcement-trial ruleset that AF-SPEC-C3 says is not performed (a closure-condition rewrite is an Operator-tier edit)
- F-0071: route R5 docs/records, finished by ARCH-FREEZE owner (wording). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-1 DP-09): one status and the artefact or audit preserved
- F-0087: route R5 docs/records, finished by ARCH-FREEZE owner (WP-4 classification). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-5 DP-64) and AF-SPEC-C3; the development-branch part is covered by the D-0171 acceptance (docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_SIGNATURE_RECORD_D0171_AFS_W2_03_P18.md); EVOL-06 and EVOL-07 parts are WP-4 classification
- F-0117: route R5 docs/records, finished by ARCH-FREEZE owner. Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DS-5 DP-56, DP-57): published; the specification's concerns now exist for the comparison; then close on the evidence
- F-0152: route R5 docs/records, finished by ECS-S3-06 delivered package (plan block LKW-PROOF-SOURCE-PROVENANCE-INTEGRITY). Cited: packet P10 G05-S3-06-PENDING-DELIVERED: the delivered ECS-S3-06 package has an open owner; the plan block LKW-PROOF-SOURCE-PROVENANCE-INTEGRITY is checked in the roadmap
- F-0162: route R5 docs/records, finished by G3-ARCH-FREEZE-OWNER package. Cited: packet P10 G05-S3-06-PENDING-G3: decided by the documented delegate of the G3-ARCH-FREEZE-OWNER package
- F-0165: route R5 later run, finished by FCS re-measure (DP-62). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DP-62 recommended option accepted): re-measure the envelopes at FCS or label them pre-D7 with the approved wording
- F-0175: route R5 code, finished by ARCH-FREEZE owner (DP-58, DP-66). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DP-58, DP-66): semantic wrappers in nightly and weekly automation; six unmapped FRZ families declared stage-gate-only
- F-0193: route R5 docs/records, finished by ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package. Cited: packet P10 G05-S3-06-PENDING-G2: per-row re-verdict of the 43 PDC gap rows (A or C where an open owner exists); an Operator question arises only for a row that gets B
- F-0194: route R5 docs/records, finished by ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package. Cited: ECS-S3-06 package G2-OPERATOR-D2-LIMITATION-OWNER: name an owner stage per chain and re-rate F-D7-20; B only with owner and reopen condition
- F-0197: route R5 docs/records, finished by ECS-S3-06 G2-OPERATOR-D2-LIMITATION-OWNER package. Cited: ECS-S3-06 package G2-OPERATOR-D2-LIMITATION-OWNER: reassign each HIST item to a live owner
- F-0215: route R5 docs/records, finished by ARCH-FREEZE owner (DP-49). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md (DP-49 recommended option accepted): each chain ends at a stage that owns the concern; closed-stage terminals get a successor
- F-0219: route R5 code, finished by ARCH-FREEZE owner (OD-REM-02). Cited: docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md / docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (OD-REM-02): per-model canonical owner and a parity or projection test

## C5: closure-condition text (83 rows)

Ask: Approve the closure-condition text of each route for the listed rows (R5 rows are not asked: their closure condition is already written; the text replaces the register template; a non-empty condition can only be rewritten by the Operator tier). Impact and audit need of the same rows are agent edits, not asked.

Text per route (the first listed row of each route is the example; each row's own text is in the jsonl `proposal.closure`):

- R2 (83 rows), example D-0077: A reviewer who is not the implementer confirms the cited fix evidence at an exact SHA; the independent audit runs at wave head if the audit need is yes.

Rows: D-0077, D-0081, D-0174, D-0180, D-0184, D-0188, D-0189, D-0206, D-0210, D-0216, D-0217, D-0222, D-0233, D-0234, D-0236, D-0237, D-0240, D-0248, D-0257, D-0259, D-0280, D-0322, D-0376, D-0390, D-0402, D-0403, D-0408, D-0413, D-0435, D-0446, D-0459, D-0463, D-0466, D-0467, D-0468, D-0509, D-0514, D-0515, D-0517, D-0521, D-0523, D-0524, D-0528, D-0532, D-0551, D-0597, D-0598, D-0599, D-0600, D-0601, D-0602, D-0603, D-0604, D-0605, D-0606, D-0607, D-0608, D-0609, D-0610, D-0611, D-0612, D-0613, D-0614, D-0615, D-0616, D-0617, D-0618, D-0619, D-0620, D-0621, D-0622, D-0623, D-0624, D-0625, D-0626, D-0627, D-0628, D-0629, D-0630, D-0631, F-0037, F-0051, F-0061

## C6: severity ratings

None: setting LOW, MEDIUM or INFO on an UNRATED row is an agent-tier edit (it only fills an unrated value). HIGH-leaning rows are in the excluded list.

## C7: owner gaps (2 rows on the card)

Name an owning task for each listed real-work row (R5) whose owner keys are Operator-only (owner_ref OPERATOR). Rows owned by another stage are listed under agent work: the ARCH-FREEZE owner names the owner, an agent writes it.

Rows: D-0040, D-0419

Owner gaps on rows owned by another stage (ARCH-FREEZE owner names the owner; agent writes the owner_ref edit): 80 rows: D-0019, D-0038, D-0042, D-0047, D-0048, D-0049, D-0057, D-0059, D-0073, D-0082, D-0111, D-0112, D-0135, D-0154, D-0162, D-0164, D-0165, D-0185, D-0190, D-0191, D-0192, D-0194, D-0213, D-0215, D-0249, D-0274, D-0275, D-0350, D-0371, D-0407, D-0447, D-0470, D-0477, D-0481, D-0486, D-0488, D-0491, D-0492, D-0494, D-0496, D-0499, D-0500, D-0501, D-0558, D-0559, D-0588, D-0659, D-0736, D-0740, D-0742, D-0769, F-0020, F-0058, F-0111, F-0112, F-0113, F-0114, F-0115, F-0118, F-0126, F-0127, F-0128, F-0136, F-0140, F-0141, F-0144, F-0145, F-0157, F-0178, F-0179, F-0188, F-0207, F-0210, F-0228, N-0003, N-0004, X-0040, X-0041, X-0042, X-0043

## Agent work (not applied)

Allowed to an agent by the agent tier of the merge guard: filling an UNKNOWN impact, a tbd audit need or an UNRATED severity (never lowering), owner_ref of rows not owned by OPERATOR, lifecycle moves INGESTED/TRIAGED/PLANNED, closure of a row on non-implementer evidence. Operator tier: any ACCEPTED, DEFERRED, EXCEPTION, SUPERSEDED or WITHDRAWN state, rewriting a non-empty closure condition (template text counts), BLOCKS or HIGH ratings, owner fields of OPERATOR-owned rows.

- Rows with proposed field edits: 260. By field: frz_arch_freeze_impact 237, needs_independent_audit 243, severity 15. Conditional (wait for the named review or acceptance): 232.
- Survivor raises needed before supersession can be asked: see `survivor_raise` lines in EDER_P28_AGENT_EDITS_PROPOSED.jsonl.
- Impact NONE proposals marked CONDITIONAL (they hold only if the supersession, the not-a-debt verdict or the closing review is confirmed): 232 rows (`impact_none_conditional` in the jsonl).

## Rows with BLOCKS impact or HIGH severity: next action per row

- D-0001 (BLOCKS/LOW, R5): finish by AFS-W7-10: later run
- D-0003 (BLOCKS/INFO, R5): finish by AFS-W7-10: later run
- D-0004 (BLOCKS/INFO, R5): finish by AFS-W3-15; AFS-W7-10: code
- D-0006 (BLOCKS/INFO, R5): finish by AFS-W3-14; AFS-W7-10: code
- D-0007 (BLOCKS/INFO, R5): finish by AFS-W7-10: later run
- D-0008 (BLOCKS/INFO, R5): finish by AFS-W7-10: later run
- D-0009 (BLOCKS/HIGH, R5): finish by AFS-W3-14: code
- D-0010 (BLOCKS/BLOCKER, R5): finish by AFS-W7-04: later run
- D-0011 (NONE/BLOCKER, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0012 (NONE/BLOCKER, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0021 (CONDITIONS/BLOCKER, R6): decision needed, from the row's own closure condition: GitHub branch protection and required checks are live on development, shown by a committed gh API record, or the Operator accepts the compensating control (OPEN-BP-01, SUFFICIENT_COMPENSATING_SCOPED) in a tracked decisio
- D-0046 (CONDITIONS/UNRATED, R6): decision needed, from the row's own closure condition: Operator (or documented delegate) decision recorded in a tracked, SHA-pinned decision record linked here; any resulting work opened as new rows.
- D-0051 (CONDITIONS/UNRATED, R6): decision needed, from the row's own closure condition: Operator (or documented delegate) decision recorded in a tracked, SHA-pinned decision record linked here; any resulting work opened as new rows.
- D-0070 (CONDITIONS/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0074 (CONDITIONS/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0084 (CONDITIONS/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0102 (NONE/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0103 (NONE/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0106 (NONE/HIGH, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- D-0107 (NONE/HIGH, R5): finish by AFS-W6-06: later run
- D-0167 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-EVOL-11: the Operator appoints the EVOL auditor in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L26) with an approved line naming the auditor and date, or records that the appointment is superseded by the la
- D-0168 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-EVOL-FORMAL: the Operator publishes or declines the EVOL stage closure in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L27) with an approved line, date and SHA, after FRZ-EVOL; independent audit applies (adm
- D-0169 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-ENT-00: the Operator records in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L28) the EVOL dependency decision for ENT (T-B5-EVOL-FORMAL-CLOSURE) as an approved line with date and SHA, so that ENT is unblock
- D-0170 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-ENT-01: the Operator promotes the accepted baseline (ENT B6, FREEZE mode) in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L29), naming the accepted baseline SHA; FRZ-FRZ-13 cites it; independent audit applie
- D-0172 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-ENT-08: the Operator closes the ENT stage in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L31) with an approved line, after FRZ-AUD, OD-ENT-01 and OD-ENT-02 are recorded; the line names the SHA; independent 
- D-0173 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: OD-ARCH-FREEZE-01: the Operator records ARCH-FREEZE admission (ECAP section 15, admission dossier) in the tracked ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md (L32) as an approved line naming the admission dossier SHA; inde
- D-0296 (UNKNOWN/UNRATED, R6): decision needed, from the row's own closure condition: Triage record sets owner_ref, severity, impact class and next_track; then the closure condition of that track applies. Not closable before triage.
- D-0364 (UNKNOWN/UNRATED, R5): kept out: impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03)
- D-0371 (UNKNOWN/UNRATED, R5): kept out: impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03)
- D-0395 (UNKNOWN/UNRATED, R6): decision needed, from the row's own closure condition: Triage record sets owner_ref, severity, impact class and next_track; then the closure condition of that track applies. Not closable before triage.
- D-0646 (UNKNOWN/HIGH, R6): kept out: severity HIGH, impact UNKNOWN: five unknown_role tenant surfaces
- D-0740 (CONDITIONS/LOW, R5): kept out: live defect D-0742: the STATE-X suite does not collect (P27 LEFT_OUT)
- D-0742 (CONDITIONS/LOW, R5): kept out: live defect: the STATE-X suite does not collect (P27 LEFT_OUT)
- F-0007 (CONDITIONS/HIGH, R5): finish by AFS-W4-02: docs/records/ops
- F-0019 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: A tracked, SHA-pinned Operator record names an owner stage and a closing evidence path for the live Redis idempotency-ledger run and adds it to the freeze debt register, or records a scoped limitation acceptance (scope, 
- F-0024 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: Explicit accepted-limitation record (owner, scope, ARCH-FREEZE impact class, expiry or reopen condition) tracked and SHA-pinned. AND the per-row FRZ-PRD decisions (A3-025, A7-019) are recorded in the FRZ checklist (PT-D1
- F-0025 (BLOCKS/MEDIUM, R5): finish by AFS-W6-03: later run
- F-0033 (BLOCKS/HIGH, R5): finish by AFS-W6-03: later run
- F-0034 (BLOCKS/BLOCKER, R6): decision needed, from the row's own closure condition: L499 wording decided AND three stages carry preserved independent exact-SHA evidence per the chosen wording.
- F-0047 (BLOCKS/INFO, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0049 (BLOCKS/MEDIUM, R5): finish by AFS-W6-05: later run
- F-0054 (BLOCKS/MEDIUM, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0056 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0058 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0059 (BLOCKS/MEDIUM, R5): finish by AFS-W6-04; AFS-W6-11: later run
- F-0072 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0076 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0078 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0079 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: Named independence basis per closing SHA or qualifier. AND the independence basis is re-established by RQ-3 (PT-Q07) and the family suites (PT-Q12) at FCS [WP-12 loop 2].
- F-0080 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0081 (BLOCKS/MEDIUM, R5): finish by AFS-W7-05: later run
- F-0082 (BLOCKS/MEDIUM, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0084 (BLOCKS/MEDIUM, R5): finish by AFS-W6-08: later run
- F-0086 (BLOCKS/LOW, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0088 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0089 (BLOCKS/LOW, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0090 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: OD-EBH6-01 decided; row text updated; remediation or ratification audited by a named independent auditor.
- F-0092 (BLOCKS/HIGH, R5): finish by AFS-W7-06: later run
- F-0093 (BLOCKS/MEDIUM, R5): finish by AFS-W7-06: later run
- F-0094 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0096 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0097 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0098 (BLOCKS/LOW, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0099 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0101 (BLOCKS/MEDIUM, R5): finish by AFS-W7-12: later run
- F-0102 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: SEC-05/06/07 and the architecture part of SEC-04 PASS or N/A-with-evidence; live part of SEC-04 stays OPEN under PROD-Q only.
- F-0104 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0105 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: Per-row A/B statement (OQ-02/04); architecture parts audited and promoted before ARCH-FREEZE; live parts stay PROD-Q.
- F-0106 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0110 (BLOCKS/MEDIUM, R5): finish by AFS-W7-05; AFS-W6-08: later run
- F-0112 (BLOCKS/BLOCKER, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0113 (BLOCKS/HIGH, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0114 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0115 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0116 (BLOCKS/LOW, R6): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0120 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0121 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0122 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: Operator names the parent; B7 per-ID mapping + replay + independent audit artefact; Campaign B checks durable finalization binding.
- F-0123 (BLOCKS/LOW, R1): closing review by a non-implementer on the cited evidence
- F-0124 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0125 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: one canonical resolver named in LLM_ADAPTERS.md, second delegates, gate rejects second resolve_llm_adapter, routing record context-bound and consumed on both paths, tenant-isolation test green; independent audit
- F-0126 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0127 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0128 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0129 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: composition roots named in INTEGRATIONS.md; ledger/gate covers runtime/ and applications/; switch factories behind IntegrationProfile or ruled roots; independent audit
- F-0130 (BLOCKS/LOW, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0133 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: roots ruled; PRODUCT/STRICT requires injected stores and fails closed; negative tests; CONFIG-X/STATE-X inventory updated
- F-0136 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0140 (BLOCKS/LOW, R5): finish by an owner task still to be named (C7): later run
- F-0141 (BLOCKS/LOW, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0143 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0144 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0145 (BLOCKS/MEDIUM, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0148 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0149 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: direct serving classified per entrypoint class in APPLICATION_HOSTING.md; count gate on uvicorn.run; strict-production path adopts run_hosted_application or is ruled with forgone invariants listed
- F-0155 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0157 (BLOCKS/LOW, R5): FIXED_AT_HEAD, no code to write: a non-author reviewer confirms the closure condition against the committed run of the named gate or test (EDER_P28_GATE_RUNS.txt); residual non-product items are in product_work.evidence
- F-0163 (BLOCKS/HIGH, R6): decision needed, from the row's own closure condition: all six counters = 0 at FCS from an executed run; replay logs preserved; independent acceptance recorded; roadmap L493 text corrected.
- F-0164 (BLOCKS/MEDIUM, R2): closing review by a non-implementer on the cited evidence; independent audit G6
- F-0167 (BLOCKS/MEDIUM, R5): finish by AFS-W5-01: docs/records/ops
- F-0168 (BLOCKS/LOW, R5): finish by AFS-W6-05: later run
- F-0171 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0172 (BLOCKS/MEDIUM, R5): finish by no owner; AFS-W6-01 for the A6-006 run: code
- F-0182 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0184 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: Open ARCH-FREEZE-scope entries are tracked as rows (not a separate list); each is BLOCKS/CONDITIONS-classified; closure follows the ARCH-FREEZE B7 promotion tickets. No action inside Campaign A.
- F-0188 (BLOCKS/MEDIUM, R5): finish by an owner task still to be named (C7): later run
- F-0192 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0198 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: Operator classifies each row (OQ-02) and names owners (OQ-15); architecture parts closed by evidence; live parts stay under PROD-Q.
- F-0202 (BLOCKS/LOW, R6): decision needed, from the row's own closure condition: Every owner-less/ticket-less OPEN or DEFERRED row has a named owner and ticket, or an explicit accepted-limitation record; consistency check shows 0 such rows. AND the owner/ticket assignments are loaded into the EDER (P
- F-0206 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: OD-EBH5-05 approved or rejected; F02-14 has owner and exit condition; no open Class C item left in DUP_X_FINDINGS_REGISTER; recorded in tracked decision records. AND the resulting EDER entries (PT-R01) and the independen
- F-0207 (BLOCKS/MEDIUM, R5): finish by an owner task still to be named (C7): later run
- F-0208 (BLOCKS/INFO, R6): decision needed, from the row's own closure condition: The chain of seven open ARCH-FREEZE operator decisions is scheduled by the Operator (one BLOCKED_EXTERNAL); register markup repaired so tooling counts the rows; rows carry BLOCKS class until decided.
- F-0210 (BLOCKS/LOW, R5): finish by an owner task still to be named (C7): later run
- F-0212 (BLOCKS/LOW, R6): decision needed, from the row's own closure condition: All 14 OWNER_MISSING entries have owner_ref assigned by the Operator (see OPEN_QUESTIONS Q-OWN) and owner_status CONFIRMED; check script reports 0 MISSING in non-terminal rows. AND the 14 owner assignments are loaded int
- F-0213 (BLOCKS/MEDIUM, R5): finish by AFS-W2-03: docs/records
- F-0221 (BLOCKS/LOW, R5): finish by no owner: docs/records
- F-0233 (BLOCKS/MEDIUM, R6): decision needed, from the row's own closure condition: PDC-X D8 closes or scopes each exception; doc header matches.
- F-0236 (BLOCKS/MEDIUM, R5): finish by no owner: docs/records
- F-0238 (BLOCKS/LOW, R6): decision needed, from the row's own closure condition: Conditions listed in the handoff with owner. AND the B-1 check X-A8-022 (run R06) is green at FCS and independently replayed (PT-B01, PT-B1W, PT-BA) and the RQ-3 MCP delta passes (PT-Q07); a listing of conditions alone d

## Rows kept out of every group card

- D-0740: state TRIAGED, severity LOW, impact CONDITIONS; live defect D-0742: the STATE-X suite does not collect (P27 LEFT_OUT).
- D-0364: state INGESTED, severity UNRATED, impact UNKNOWN; impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03).
- D-0371: state INGESTED, severity UNRATED, impact UNKNOWN; impact UNKNOWN, severity UNRATED, no owner; P25 question Q2 (Decision 03).
- F-0116: state TRIAGED, severity LOW, impact BLOCKS; Q4 security decision: code guard on the dynamic loader, not an exception (P27).
- D-0646: state INGESTED, severity HIGH, impact UNKNOWN; severity HIGH, impact UNKNOWN: five unknown_role tenant surfaces.
- D-0742: state TRIAGED, severity LOW, impact CONDITIONS; live defect: the STATE-X suite does not collect (P27 LEFT_OUT).

## Open rows by route

- R1: 8
- R2: 125
- R3: 99
- R4: 87
- R5: 411
- R6: 109

## R5 rows by what finishes them

### later run (163)

D-0001:AFS-W7-10, D-0003:AFS-W7-10, D-0007:AFS-W7-10, D-0008:AFS-W7-10, D-0010:AFS-W7-04, D-0031:AFS-W7-12, D-0035:AFS-W7-05, D-0036:AFS-W7-05, D-0037:AFS-W7-05, D-0038:no owner task, D-0047:no owner task, D-0048:no owner task, D-0049:no owner task, D-0057:no owner task, D-0059:no owner task, D-0069:AFS-W7-15, D-0071:AFS-W7-16, D-0073:no owner task, D-0080:AFS-W6-07, D-0091:AFS-W6-05, D-0092:AFS-W6-05, D-0094:AFS-W6-03, D-0095:AFS-W6-13, D-0097:AFS-W6-07; AFS-W7-16, D-0107:AFS-W6-06, D-0110:AFS-W6-06, D-0156:AFS-W6-03, D-0165:no owner task, D-0175:AFS-W7-22, D-0176:AFS-W6-08, D-0177:AFS-W7-04, D-0186:AFS-W7-07, D-0193:AFS-W7-07, D-0201:AFS-W6-03, D-0202:AFS-W6-03, D-0203:AFS-W6-03, D-0207:AFS-W7-21, D-0208:AFS-W6-04, D-0209:AFS-W7-15, D-0218:AFS-W7-04, D-0220:AFS-W7-21, D-0221:AFS-W7-21, D-0223:AFS-W7-21, D-0224:AFS-W7-04, D-0226:AFS-W6-13, D-0227:AFS-W7-05, D-0228:AFS-W7-21, D-0231:AFS-W7-05, D-0232:AFS-W6-13, D-0239:AFS-W7-20, D-0253:AFS-W6-06, D-0256:AFS-W7-21, D-0260:AFS-W7-21, D-0264:AFS-W6-13, D-0265:AFS-W7-02, D-0266:AFS-W6-13, D-0271:AFS-W7-15, D-0273:AFS-W6-06, D-0279:AFS-W6-06, D-0281:AFS-W6-06, D-0282:AFS-W7-15; AFS-W6-06, D-0285:AFS-W7-21, D-0286:AFS-W6-06, D-0287:AFS-W7-15, D-0293:AFS-W7-15, D-0298:AFS-W6-06, D-0303:AFS-W7-21, D-0311:AFS-W6-06, D-0326:AFS-W6-06, D-0334:AFS-W6-06, D-0350:no owner, D-0358:AFS-W6-06, D-0359:AFS-W6-06, D-0361:AFS-W7-21, D-0362:AFS-W7-15, D-0368:AFS-W6-06, D-0372:AFS-W7-15, D-0374:AFS-W7-21, D-0375:AFS-W6-06, D-0378:AFS-W6-06, D-0383:AFS-W7-19, D-0384:AFS-W6-06, D-0387:AFS-W7-19, D-0393:AFS-W7-17, D-0397:AFS-W7-16, D-0399:AFS-W6-07; AFS-W6-08, D-0401:AFS-W6-13, D-0405:AFS-W6-13, D-0409:AFS-W7-21, D-0410:AFS-W6-04, D-0427:AFS-W6-13, D-0428:AFS-W6-13, D-0429:AFS-W6-13, D-0430:AFS-W6-13, D-0431:AFS-W7-21, D-0432:AFS-W7-15, D-0436:AFS-W7-04, D-0442:AFS-W6-03, D-0443:AFS-W6-03, D-0444:AFS-W6-03, D-0445:AFS-W6-03, D-0449:AFS-W6-05, D-0450:AFS-W6-05, D-0452:AFS-W6-05, D-0453:AFS-W6-05, D-0454:AFS-W6-05, D-0476:AFS-W7-02, D-0479:AFS-W7-09, D-0495:AFS-W7-09, D-0498:AFS-W7-05, D-0505:AFS-W7-17, D-0507:AFS-W7-17, D-0508:AFS-W7-05, D-0510:AFS-W7-05, D-0513:AFS-W7-05, D-0525:AFS-W7-05, D-0526:AFS-W7-05, D-0527:AFS-W7-05, D-0529:AFS-W7-05, D-0531:AFS-W7-05, D-0536:AFS-W6-05, D-0541:AFS-W6-06, D-0545:AFS-W6-06, D-0546:AFS-W6-06, D-0555:AFS-W6-03, D-0556:AFS-W6-03, D-0557:AFS-W6-03, D-0564:AFS-W6-04, D-0567:AFS-W6-11, D-0569:AFS-W6-11, D-0571:AFS-W6-11, D-0572:AFS-W6-06, D-0573:AFS-W6-06, D-0592:AFS-W6-13, D-0593:AFS-W7-02, D-0594:AFS-W7-02, D-0595:AFS-W6-13, D-0736:no owner task, D-0740:no owner task, D-0742:no owner task, D-0757:AFS-W2-08-P54, F-0020:no owner task, F-0025:AFS-W6-03, F-0033:AFS-W6-03, F-0049:AFS-W6-05, F-0059:AFS-W6-04; AFS-W6-11, F-0064:AFS-W6-06, F-0066:AFS-W2-10 and AFS-W4E-03, F-0081:AFS-W7-05, F-0084:AFS-W6-08, F-0092:AFS-W7-06, F-0093:AFS-W7-06, F-0101:AFS-W7-12, F-0110:AFS-W7-05; AFS-W6-08, F-0136:no owner task, F-0140:no owner task, F-0165:FCS re-measure (DP-62), F-0168:AFS-W6-05, F-0169:AFS-W6-05 and AFS-W6-06 , F-0188:no owner task, F-0199:AFS-W6-05, F-0207:no owner task, F-0210:no owner task

### docs/records now (227)

D-0002:AFS-W2-03, D-0015:AFS-W5-07, D-0019:no owner, D-0023:no owner, D-0040:no owner task, D-0042:no owner task, D-0066:no owner, D-0098:AFS-W5-04, D-0099:no owner, D-0111:no owner task, D-0112:no owner, D-0113:AFS-W3-13, D-0114:AFS-W3-13, D-0115:AFS-W3-13; AFS-W3-14, D-0116:AFS-W3-14, D-0117:AFS-W3-14, D-0118:AFS-W3-14, D-0119:AFS-W3-12, D-0120:AFS-W3-14, D-0121:AFS-W3-10, D-0122:AFS-W3-14, D-0123:AFS-W3-11, D-0124:AFS-W5-08, D-0125:non-author reviewer, D-0126:AFS-W3-14, D-0127:AFS-W3-14, D-0128:AFS-W5-08, D-0129:AFS-W3-14, D-0130:AFS-W3-14, D-0131:AFS-W3-13, D-0132:AFS-W3-13, D-0134:AFS-W3-13, D-0135:no owner task, D-0136:AFS-W3-13, D-0137:AFS-W3-14, D-0138:AFS-W3-14, D-0140:AFS-W3-14, D-0141:AFS-W3-11, D-0142:AFS-W3-14, D-0143:AFS-W3-18, D-0145:AFS-W3-14, D-0146:AFS-W3-13, D-0147:AFS-W3-13, D-0151:AFS-W3-13, D-0154:no owner, D-0155:no owner, D-0157:agent diff check, then n, D-0162:no owner task, D-0164:no owner task, D-0178:AFS-W5-04, D-0179:AFS-W5-04, D-0185:no owner, D-0190:no owner, D-0191:no owner, D-0192:no owner, D-0194:no owner, D-0204:no owner, D-0205:AFS-W7-21; AFS-W5-04, D-0213:no owner, D-0215:no owner, D-0219:AFS-W5-10; AFS-W7-04, D-0225:AFS-W4E-01; AFS-W5-04; A, D-0229:AFS-W5-03, D-0238:AFS-W3-17, D-0246:no owner, D-0249:no owner, D-0254:AFS-W2-03; AFS-W4E-01, D-0255:AFS-W2-03, D-0268:AFS-W5-04, D-0269:AFS-W5-04, D-0270:AFS-W5-04, D-0274:no owner, D-0275:no owner, D-0309:AFS-W5-10; AFS-W7-04, D-0319:AFS-W5-04; AFS-W7-21, D-0328:AFS-W5-04, D-0344:no owner, D-0354:AFS-W5-04, D-0385:AFS-W5-04, D-0398:AFS-W5-04, D-0407:no owner, D-0418:AFS-W5-04, D-0419:no owner, D-0440:AFS-W5-01, D-0441:AFS-W5-01, D-0447:no owner, D-0448:AFS-W5-04; AFS-W7-15, D-0460:AFS-W5-04, D-0470:no owner, D-0473:no owner, D-0474:AFS-W5-03, D-0477:no owner task, D-0478:AFS-W5-03, D-0481:no owner task, D-0482:AFS-W5-03, D-0486:no owner task, D-0487:no owner, D-0488:no owner task, D-0491:no owner task, D-0492:no owner task, D-0494:no owner task, D-0496:no owner task, D-0499:no owner task, D-0500:no owner task, D-0501:no owner task, D-0503:no owner, D-0504:AFS-W5-03, D-0520:AFS-W5-03; AFS-W6-04, D-0522:AFS-W5-03, D-0538:AFS-W5-01, D-0539:no owner, D-0552:AFS-W5-03, D-0558:no owner, D-0559:no owner, D-0563:AFS-W6-04; AFS-W5-01, D-0568:AFS-W6-11; AFS-W5-06, D-0574:AFS-W2-03; AFS-W4E-01, D-0576:no owner, D-0578:AFS-W4-02, D-0588:no owner, D-0658:PDC-X D2 lane PDC-P5-D6, D-0659:no owner task, D-0672:non-author reviewer, D-0751:AFS-W2-08-P52, D-0769:no owner task, F-0001:no owner, F-0002:no owner, F-0003:no owner, F-0004:no owner, F-0007:AFS-W4-02, F-0008:AFS-W5-06, F-0012:no owner, F-0016:no owner, F-0017:no owner, F-0022:no owner, F-0023:no owner, F-0026:ARCH-FREEZE owner (wordi, F-0029:no owner, F-0038:no owner, F-0043:non-author reviewer of Q, F-0045:AFS-W5-03, F-0050:no owner, F-0052:ARCH-FREEZE owner (wordi, F-0053:no owner, F-0055:no owner, F-0056:no owner, F-0058:no owner, F-0060:no owner, F-0062:no owner, F-0063:non-author reviewer, F-0065:no owner, F-0068:no owner, F-0069:no owner, F-0070:no owner, F-0071:ARCH-FREEZE owner (wordi, F-0072:no owner, F-0073:no owner, F-0074:no owner, F-0075:no owner, F-0076:no owner, F-0077:no owner, F-0078:no owner, F-0080:no owner, F-0087:ARCH-FREEZE owner (WP-4 , F-0088:no owner, F-0094:no owner, F-0096:no owner, F-0097:no owner, F-0099:no owner, F-0103:no owner, F-0104:no owner, F-0106:no owner, F-0111:no owner task, F-0112:no owner task, F-0113:no owner task, F-0114:no owner task, F-0115:no owner task, F-0117:ARCH-FREEZE owner, F-0118:no owner task, F-0120:no owner, F-0121:no owner, F-0124:no owner, F-0126:no owner task, F-0127:no owner task, F-0128:no owner task, F-0141:no owner task, F-0143:no owner, F-0144:no owner task, F-0145:no owner task, F-0148:no owner, F-0152:ECS-S3-06 delivered pack, F-0154:no owner, F-0155:no owner, F-0156:no owner, F-0157:no owner task, F-0161:AFS-W5-03, F-0162:G3-ARCH-FREEZE-OWNER pac, F-0166:no owner, F-0167:AFS-W5-01, F-0171:no owner, F-0178:no owner task, F-0179:no owner task, F-0182:no owner, F-0186:no owner, F-0192:no owner, F-0193:ECS-S3-06 G2-OPERATOR-D2, F-0194:ECS-S3-06 G2-OPERATOR-D2, F-0195:no owner, F-0197:ECS-S3-06 G2-OPERATOR-D2, F-0209:no owner, F-0213:AFS-W2-03, F-0214:AFS-W2-02, F-0215:ARCH-FREEZE owner (DP-49, F-0216:no owner, F-0219:ARCH-FREEZE owner (OD-RE, F-0220:no owner, F-0221:no owner, F-0222:no owner, F-0223:no owner, F-0228:no owner task, F-0229:no owner, F-0236:no owner, N-0003:no owner task, X-0040:no owner task, X-0041:no owner task, X-0042:no owner task, X-0043:no owner task

### code or tests (21)

D-0004:AFS-W3-15; AFS-W7-10, D-0006:AFS-W3-14; AFS-W7-10, D-0009:AFS-W3-14, D-0082:no owner task, D-0139:AFS-W3-14, D-0144:AFS-W3-18, D-0148:AFS-W3-14, D-0149:AFS-W3-14, D-0150:AFS-W3-14, D-0153:AFS-W3-11, D-0214:AFS-W3-15, D-0310:AFS-W3-02, D-0318:AFS-W3-02, D-0364:no owner, D-0371:no owner, D-0537:AFS-W3-22; AFS-W6-05, F-0172:no owner; AFS-W6-01 for , F-0173:no owner, F-0175:ARCH-FREEZE owner (DP-58, F-0177:no owner, N-0004:no owner task


## Verdicts of the seven R7 rows (evidence at head 6b809e96b665755d41cde9b56f6310026505fd34)

- F-0139: route R2. Wiring fails closed (memory_wiring.py:358-361, admission at :515 and :565), docs name the supported backend (MEMORY_ARCHITECTURE.md:535), test_fc2_memory_org_session_admission.py 7 passed. Missing: the independent audit the row requires. Not closed.
- N-0003: route R5 code, owner AFS-W3-12. wiring_posture.py exists, but AFS_W3_21_QUALITY_GATE_CLOSURE.md:266 records A4-007 as not closed by design.
- N-0004: route R5 code, owner AFS-W3G-06. No ECAP executable exists at head. F-0006 is the likely duplicate (R3 to N-0004).
- X-0040..X-0043: route R5 docs/records. The row counts reproduce exactly from A7/skip_hits.jsonl (284, 69, 330, 8). The extended skip register with owners does not exist (the EBH-7 register holds 9 records).

## What is missing for the three P19 rows (not closed here)

- D-0659: test_d7_fencing_two_process.py re-run at head: 2 passed. Missing: the gap register line (PDC_GAP_REGISTER.md:132) names the test but shows no result. The owner records it there, or decides the audit report row (PASS_SCOPED) meets the clause. Route R5 docs/records.
- D-0660: tests re-run at head pass (xd05 2 passed, rw_recovery 3 passed; the P19 red is gone). Missing: the tracked Operator decision on commissioning, or an exception record. Route R6.
- D-0769: the NPSC gate test passes at head (27 and 4 passed, EDER_P28_GATE_RUNS.txt). Missing: the closure text in the roadmap still says the allowlist FAIL is retained and cites no run; it needs updating to cite this log, then a non-author review. Route R5 docs.

## Side fact: second citation of a non-ancestor SHA

The one row outside the P27 set citing 650673b6e45c884a20a69bcd704016eb8355f5c9 is EDER-D-0085 (field current_head_evidence, "Guard file alone: 12 passed"). That commit exists only on the P9 branch. The correct citation is 70cac819765beb60c9c217756347e936471118ec (PR 1804 merge, an ancestor of development): both files of the guard are byte-identical there and at head. The guard file was re-run at head: 12 passed (EDER_P28_GATE_RUNS.txt). The row text is not edited here.

## Register state

No register row was changed. Counts before and after: INGESTED 502, TRIAGED 337, EXCEPTION_ACCEPTED 156, CLOSED 78 (open 839). ec_register_triage.py --check passes.
## Product work before G2

Checked at development tip 008513a0e676a01de4e548a419035b394460ef28 (candidate stabilization point S). Scope: the 46 R5 rows whose scope was code or tests (field scope_original; the 24 whose verdict is FIXED_AT_HEAD are now scope docs/records: nothing asks for code), D-0125, D-0163, D-0742, D-0740, F-0116, D-0646 and every other open row whose closure could need a change under intergrax/, agents/ or applications/ (F-0136, F-0140, F-0207, D-0073). No product code was changed here. Each verdict is a field `product_work` in the row record (verdict, evidence, fix, size, freeze_relevance, checked).

| Verdict | Rows |
|---|---|
| FIXED_AT_HEAD | 29 |
| LIVE_PRODUCT | 2 |
| NOT_PRODUCT | 24 |
| UNDECIDED | 1 |
| total | 56 |

How each verdict was checked: RERUN 29 (the named gate or test file was run once at the tip, logged in EDER_P28_GATE_RUNS.txt), READ 13 (code read or grepped at the tip), P25 14 (carried over from the P25 record at base 2b83e2d27, not re-run).

### LIVE_PRODUCT (ordered by freeze relevance)

- D-0371: intergrax/applications/_shared/history_continuity_composition.py:44 compose_history_continuity_authority has no production caller (grep over intergrax, agents, applications at the tip); intergrax/runtime/governance/local_history_continuity.py:348 raises when it was not composed. Fix: call compose_history_continuity_authority from the host wiring of the hosts that use history continuity and add a wiring test. Size: about 2 to 4 files, under 100 lines. Freeze relevance: not a freeze criterion and not required by the specification: Operator Q2 decided it scoped, no code before G2 (P26 record).
- D-0364: same absence as D-0371 (no production caller of compose_history_continuity_authority, intergrax/applications/_shared/history_continuity_composition.py:44); GovernedProviderInvocationDispatchGate (applications/governed_contractor_application/host/provider_invocation_lifecycle.py:146) carries no history-continuity predicate; implementation also waits for the trusted history-evidence inventory. Fix: fix of D-0371 plus a predicate on the dispatch gate; blocked on the inventory input. Size: about 3 to 5 files, 100 to 200 lines. Freeze relevance: not a freeze criterion and not required by the specification: Operator Q2 decided it scoped, no code before G2 (P26 record).

No LIVE_PRODUCT row is a freeze criterion or is required by the specification.

### UNDECIDED

- D-0082: intergrax/platform/enterprise_audit/baseline.py has no delegation handling; delegated OD-ENT-01 promotion was moved out of intergrax/ to scripts/enterprise_audit/iiac_baseline_promotion.py (e02dc2b19, ACT-N11). missing fact: the Operator ruling on Q-12 part (1) (whether baseline.py itself must accept the delegated signing form or the scripts-side validator suffices); the row closure is exactly that decision. If decided in favour of a change: if the Operator wants part (1) of Q-12 in baseline.py: accept the delegation line there (small, one module plus test).

### FIXED_AT_HEAD

- D-0073 [READ]: no module under intergrax/runtime/tools imports intergrax.runtime.nexus (grep at the tip); the tier and dependency gates are green (F-0112, F-0114 runs); the independent reviewer is a record item
- D-0125 [RERUN]: key moved out of HostDeploymentProfile to intergrax/applications/contracts/business_agent_deployment.py:18,27 (PR #1788, 9fbd1768d); proof tests/qualification/pdc_x/d4/test_d4_no_product_vocabulary.py + test_host_deployment_profile_business_agents_flag.py
- D-0127 [RERUN]: intergrax/eval/typed_run.py:84 EvalRunProvenance; tests/qualification/pdc_x/d5/test_d5_contracts.py:142,:161
- D-0135 [RERUN]: durable audit trail proven by tests/qualification/pdc_x/d6/test_d6_audit_trail_durable.py (the test named by PDC_GAP_REGISTER L120)
- D-0138 [RERUN]: intergrax/runtime/long_running/recurrence.py:25-30,225-243; tests/qualification/pdc_x/d7/test_d7_recurrence.py:284
- D-0145 [RERUN]: intergrax/runtime/nexus/artifacts/sqlite_artifact_store.py:70; tests/qualification/pdc_x/d8/test_d8_versioning_and_durable_store.py:78
- D-0146 [RERUN]: retention composed in the Legal and Local Workspace hosts; tests/qualification/pdc_x/d8/test_d8_retention.py:83,:162; other hosts are scoped in AF-PKG2-D03-A1 (recorded, not a defect)
- D-0147 [RERUN]: tests/qualification/pdc_x/d8/test_d8_collaborative_work_and_bundle.py:145
- D-0238 [RERUN]: intergrax/runtime/nexus/nexus_loop.py:790,:1208 (commit 2fbd21617); tests/unit/runtime/nexus/test_authoritative_decision_exposure_propagation.py
- D-0658 [RERUN]: tests/qualification/pdc_x/d6/test_d6_poisoning_default.py:42,:51,:58,:66 (test_d6_r014_*: missing profile or toggle still enforces the filter; only an explicit False disables it)
- F-0111 [RERUN]: intergrax/skills/execution_pinning_persistence.py:314,:411 (durability derived from survives_process_restart, strict check); guard intergrax/skills/execution_pinning_durability.py:36; tests/unit/skills/test_skill_execution_pinning_durability_guard.py
- F-0112 [RERUN]: scripts/maintenance/check_intergrax_no_applications_imports.py exit 0 at the tip (gate introduced by AFS-W3-01/02/10, 6e3927235, #1497)
- F-0113 [RERUN]: scripts/maintenance/check_agent_registry_bypass.py exit 0 at the tip
- F-0114 [RERUN]: scripts/maintenance/check_dependency_ownership.py exit 0 at the tip (core ownership checks pass)
- F-0115 [RERUN]: scripts/maintenance/check_runtime_event_tenant_propagation.py exit 0 at the tip; the file intergrax/agents/uaep.py named by the finding no longer exists
- F-0116 [RERUN]: AFS-W3-22-P61 (8f7b2df6b, #1994): intergrax/context/registry.py and intergrax/runtime/execution/context_engine_resolver.py guard engine_ref imports with the host-registered permission; tests/unit/runtime/execution/test_context_engine_ref_guard.py (Operator Q4 decided the code guard)
- F-0118 [RERUN]: intergrax/runtime/nexus/agent_router.py:47-68,:131-149 (production_mode has no default, first-routable fallback is LAB opt-in and refused with production_mode, event carries fallback_used); tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py
- F-0126 [RERUN]: intergrax/model_inference/adapters/stub_vision.py:31 emits provenance=VisionResultProvenance.STUB; tests/unit/model_inference/test_fc3_vision_fail_closed.py:158 (test_nt_fc3_vis5_stub_operations_carry_stub_provenance)
- F-0127 [RERUN]: no ollama SDK import outside intergrax/llm_adapters/providers and intergrax/integrations/providers (grep at the tip); the vendor gates check_agents_no_vendor_sdk_imports.py, check_agents_vendor_imports.py and check_agents_no_tier3_imports.py exit 0. Residual outside product code: the two agent gate scripts still list no ollama entry (scripts, not a product change)
- F-0128 [RERUN]: tests/unit/architecture/test_afs_w3_05_selector_fail_closed_matrix.py (AFS-W3-05): unset, empty or unknown embedding, vector store, notification, inbound verifier, guardrail and LLM selectors raise. Recorded residual: the vision environment selector keeps a documented OpenCV default (asserted by test_afs_w3_05_vision_env_unset_keeps_documented_opencv_default); CONFIG-X scan and OQ-3 label are not product
- F-0136 [RERUN]: the default-tenant sites fail closed (AFS-W3-18, f94756388, #1621); tests/unit/applications/test_afs_w3_18_default_tenant_removal.py. Open parts are not product: the reachability test and the FRZ-TEN-10 scope for reference Tier-3 apps are a test and a decision
- F-0141 [RERUN]: a75edf37c (#1800) refuses an unset sandbox manager in strict UAEP posture; 0102b241d (#1826) logs laboratory posture skips in intergrax/runtime/nexus/uaep/uaep_executor.py; tests/unit/agents/test_uaep_executor_laboratory_posture_not_silent.py
- F-0144 [RERUN]: intergrax/runtime/capacity/production_adapters.py:100-120 resolve_kubernetes_backend raises CapacityBackendNotConfiguredError in PRODUCTION posture, in-memory scaler only for CI_DETERMINISTIC; tests/unit/architecture/test_nt_rel_red_first_probes.py::test_nt_rel_10. ELASTIC doc line 179 is a docs item
- F-0145 [RERUN]: tests/unit/architecture/test_nt_rel_red_first_probes.py::test_nt_rel_09_kafka_rabbitmq_must_not_be_silently_rewritten_to_eager_celery and test_nt_rel_09_broker_backend_must_not_build_an_eager_memory_worker pass at the tip; eager mode is explicit (intergrax/runtime/task/worker_bootstrap.py:196,:273). Env var documentation is a docs item
- F-0157 [RERUN]: tests/unit/architecture/test_g01_ebh3_scan_roots.py (the EBH-3 gate scans intergrax, agents and applications; any other root is scanned there as a closed census); no non-test module under agents/ or applications/ imports intergrax.integrations._shared (grep at the tip)
- F-0178 [RERUN]: intergrax/platform/enterprise_audit/impact_map.py:593 unmapped_product_paths is default-deny (14a85f843, DP-66); tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py::test_unknown_platform_path_fail_closed
- F-0179 [RERUN]: tests/qualification/ent_audit_x/unit/test_non_certifying_fast_modes.py and tests/qualification/enterprise_campaign/s3_04/test_audit_report_header_truth.py pass at the tip
- F-0219 [RERUN]: tests/unit/architecture/test_g01_profile_parity.py (PT-G01): every mirrored Tier-0/Tier-3 profile pair has a verified projection with no unmapped field; the per-hub owner statement is a docs item
- N-0003 [RERUN]: intergrax/applications/_shared/wiring_posture.py is threaded by the application callers (interaction_wiring, identity_wiring, environment_wiring, guardrail_runtime_bridge, memory_provider_admission and others); tests/unit/applications/test_a4007_caller_import_refusal.py. The row text keeps A4-007 open as a record

### NOT_PRODUCT

- D-0004 [P25]: a committed inventory at an exact SHA plus a reviewer confirmation; no product code (P25: NO-CODE)
- D-0006 [P25]: a committed inventory of PARTIAL entries plus a reviewer confirmation (P25: NO-CODE)
- D-0009 [P25]: promotion of FRZ-DEBT-01..06 in the freeze checklist (T-B7-PROMOTE-DEBT) is a record step (P25: NO-CODE)
- D-0139 [P25]: retry policy is composed in intergrax/runtime/task/worker_bootstrap.py:187,:228; DocumentStoreTaskWorker hosts are the recorded exception EX-D7-02 (NOT_COMPOSED): a decision, not a defect (P25)
- D-0144 [P25]: reviewer and record item (P25: NO-CODE)
- D-0148 [P25]: reviewer and record item (P25: NO-CODE)
- D-0149 [P25]: reviewer and record item (P25: NO-CODE)
- D-0150 [P25]: d8 artifact store is dormant and not composed in non-store hosts: the recorded exception EX-D8-02 (P25)
- D-0153 [P25]: documentation (BACKGROUND_TASKS.md B.2.3; PDC_GAP_REGISTER.md:171) (P25)
- D-0163 [RERUN]: intergrax/runtime/nexus/tools/invoker.py:664,:681-702 refuses a tool invocation whose invocation_context.tenant_id differs from the run tenant (mismatch guard; a missing tenant is not refused here); tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48 passes at the tip; docs/project/maintainers/architecture/ADR/ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md is Accepted (retain) with a reconciliation addendum: further product change optional. The row closes on the recorded decision (Q4, recommendation A); only an Operator choice of rework or revert would make it a product change
- D-0214 [P25]: record item (P25: NO-CODE)
- D-0310 [P25]: record item (P25: NO-CODE)
- D-0318 [READ]: a separate durable proof of hook_error/hook_timeout events is a test; the closure condition is a triage record
- D-0537 [READ]: run of the P6/CERT closed-world gates at an exact SHA and a known-red record; no product edit
- D-0646 [READ]: closure is an accepted-limitation record (owner, scope, impact class, expiry); the five surfaces are structural N/A
- D-0740 [READ]: closure is a run by a party other than the parent with committed log
- D-0742 [READ]: closure is a re-run of the state_x suite with committed log and a delta audit
- F-0140 [READ]: laboratory posture keeps its behaviour and is logged (0102b241d, #1826); closure is V6 recorded plus a cited or added gate
- F-0172 [P25]: ENT-AUDIT semantic wrappers and the debt gate are tests and scripts, not under intergrax/ (P25)
- F-0173 [P25]: ticket validators and T-ENF-2 are scripts and governance (P25)
- F-0175 [READ]: Operator decision OQ-10 first; a mapping, if chosen, adds checks under scripts/ and tests/ only
- F-0177 [P25]: wrappers and the debt gate are tests and scripts (P25)
- F-0207 [READ]: closure traces W1-PROD-ADR and RPL-REL-SQLITE-DUCKDB evidence; its product part follows D-0163
- N-0004 [READ]: the standalone ECAP executable is a qualification script (scripts/qualification/ecap_section_2c_gate.py exists), not under intergrax/, agents/ or applications/

## Rows with an UNDECIDED proposal

265 rows; the reason is in each row record under `proposal`.

