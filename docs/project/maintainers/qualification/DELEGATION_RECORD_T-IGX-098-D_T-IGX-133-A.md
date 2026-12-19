# Signing delegation record - T-IGX-098-D and T-IGX-133-A

Transcription by the designated session (IIAC Amendment 01 section 1.2). Not an Operator-written line.
No G6, IIAC or FRZ verdict is claimed.

## 1. Commission

The Operator's words were typed in Polish in the orchestrator chat
(`local_8ed38bf7-8d3a-4fd9-9885-8c172ea8da9e`) on 2026-12-05. This session received them through its
commissioning brief (sent for the orchestrator session `local_ab1dba51-85ef-4bdc-a081-92f09a1c1fc4`) and
confirmed by a transcript search that the reply below occurs in that chat.

- Question: "Czy przyjmujesz zalecenia dla O-1, O-2, O-3, O-5, O-6 i O-7?"
  (Do you accept the recommendations for O-1, O-2, O-3, O-5, O-6 and O-7?)
- Operator reply: "Tak, przyjmuję zalecenia" (Yes, I accept the recommendations)
- Recommendations presented, as quoted in the brief: "O-3: 098-D new conforming delegate signature on current
  digest, no legacy exception (one signer session)." and "O-5 approve 133-A through a signer session
  (documentation only)."
- O-1 (decision table, section 15 of `agent-env/plans/ENTERPRISE_CAMPAIGN_EXECUTION_PLAN.md`): adopt DEF133 as
  canonical and publish it through 133-A.

| Field | Value |
|-------|-------|
| Designated session | `local_dad47e73-f77b-4eda-a0e3-05b9b8b9d520` |
| Scope | approval of the current plan digest of `T-IGX-098-D` (O-3) and of `T-IGX-133-A` (O-5); publication of both; ends when executed |
| Expires | none stated |
| R-2 / R-3 statement | new session, dedicated solely to this signing commission, not a continuation, implementer of neither ticket (`process_enforced`) |

## 2. Authority check (Amendment 01 section 7.3)

Approval of a digest with no prior digest approval stays with the Operator. Here the Operator made that
decision himself or herself for the two named subjects (O-3, O-5); the standing mandate is not relied on for
it. This session records the decision after its own review, with a right to refuse. Nothing else is approved:
no new write-set expansion, enrollment, gate exception or legacy exception, and no ticket of O-7.

## 3. T-IGX-098-D - subject and checks

| Item | Value |
|------|-------|
| Base reviewed | `origin/development` `9390c5e8fb05d397e5901cf021d002e9b0cd035f` |
| Plan | `governance/tickets/plans/PLAN_T-IGX-098-D-B1.md` |
| Plan digest (recomputed, matches the ticket) | `51a13a70aba0031ee7c5160f4bb159618a787f1509983cab45fc465adaf7ac03` |
| Implementer session of that batch | `local_8a0dcc44-8693-480d-840b-900623203ca7` (its last report names PR 862 and commit `140d71935`) |

- Before the signature `verify_ticket_approvals --ticket` failed: the approval line carried a suffix.
- Plan: documentation only. Its write set is inside the ticket write set. The per-batch plan file entered the
  ticket write set under OD-S6-01 (EC orchestrator decision, as recorded in the ticket); the approval of the
  current digest covers it from now on.
- Commits `79423da75`, `29b9438b2`, `140d71935` touch only files of the plan write set and are on
  `origin/development`.
- Evidence file: 57 rows, 57 unique finding ids, histogram equals the summary (31 closed, 26 residual).
- Deviation, kept: batch B1+B3 was written and published while the approval line did not pass the verifier and
  the plan digest had no sign-off; earlier Package D batches had no plan digest. This approval does not make
  those writes or merges correctly approved.
- Earlier Package D batches (2026-11-29 to 2026-12-01) were not run in sessions with a host session id known to
  this session; the `Implementer session:` field names the implementer of the signed batch only.

Verdict: SIGN.

## 4. T-IGX-133-A - subject and checks

| Item | Value |
|------|-------|
| Source commit reviewed (local ref `igx/t-igx-122-b`) | `e55ef7dccbb1447a55a63b6b06141f3fdaa22caa`; three files copied byte for byte |
| Plan digest (recomputed, matches ticket and request) | `b23319f2f25376c7160b6991eceab229ffe224783d5de4c0c65202c6103c1d06` |
| Implementer (authoring) session | `local_d8e69df6-b08a-4ac7-8b9a-b92888262c49` (EC stream S7) |

- Write set: the plan, the ticket and one documentation file. No product, test or roadmap change.
- Provenance of the definitions: the cited local transcript `4cf3956d-bdb5-4c0f-9168-0209d0f1b438` exists, the
  SHA-256 of its first line equals the recorded value, and the Polish definitions of R15-R18 and R20 in it agree
  with the English rendering.
- Spot checks: snapshot tree matches; SCHED-01 diff is 7 files, +782/-422; closed-row sweep reproduces 129 rows
  and 16 rows without a commit reference (backticked non-ancestors found are numeric CI run ids; the figure of
  242 references was not reproduced exactly because the counting rule is not stated); the WBS has 151 tasks;
  AUD-EC04-07 marks the earlier terminal matrix invalidated. The gate snapshot of section 4 was not re-read.
- Adoption: under O-1 the definitions of R15-R18 and R20 in section 1 of the document are canonical. The wording
  "attests no gate and closes no roadmap row" stays in force.
- Observation: the same source transcript also holds a definition titled `EC04-R19` ("Governance and
  publication"). The campaign plan (section 10, O-2) states that no quoted R19 source exists and uses a
  reconstruction. This approval neither adopts nor rejects any R19 text. The Operator should see this before the
  R19 audit.
- Observation: the SCHED-01 commission names snapshot `3f24b7bdb`; the auditor must check drift against the
  then-current SHA.
- Deviation, kept: the documents were drafted before this approval; an earlier approval of the former id
  (T-IGX-122-A) is not carried over.

Verdict: SIGN.
