# Signing delegation record - T-IGX-120-A (revised plan)

Transcription by the designated session (IIAC Amendment 01 section 1.2). Not an Operator-written line.
No G6, IIAC or FRZ verdict is claimed.

## 1. Commission

The Operator's words, typed in Polish in the chat of the S1 implementer session
(`local_8d59e772-b5f0-4def-aaa0-becc57a8ef61`) on 2026-12-05. The signer received them through that
session's commissioning brief and did not read that chat itself.

- Question of that session: "Czy zlecasz nową, dedykowaną sesję signera do podpisania T-IGX-120-A i 120-B?"
  (Do you commission a new, dedicated signer session to sign T-IGX-120-A and 120-B?)
- Operator answer: "Zlecam signera" (I commission the signer)

| Field | Value |
|-------|-------|
| Designated session | `local_e188756e-30c2-44cb-99ca-87209a49356d` |
| Scope of this record | signature of `T-IGX-120-A`; the commission also names `T-IGX-120-B`, not signed here |
| Expires | none stated |
| R-2 / R-3 statement | new session, dedicated solely to this signing commission, not a continuation, not the implementer of the ticket (`process_enforced`) |

## 2. History under this commission

The first 120-A digest `721ef044a4359c8c224ade3c7831a8293f7a6ad5eeb1bee30e22b9877af2353d` was refused: the
write set missed the STATE-X classification file (record on branch `sign-t-igx-120`, PR 894). The refusal
named what a revision had to contain. The revision and the chosen classification were written outside
this session. The starting session reported that the orchestrator session approved the write-set
addition; that is a session decision, not an Operator statement. The same signer session re-reviewed the
revision on the starting session's request; the commission names the ticket and no digest.

## 3. Subject and checks

| Item | Value |
|------|-------|
| Commit reviewed | `de401dfbfd5cb0a3c02be6d047deed7ada247541` (on `origin/development` `8cc514cbb66a83b5c314ad9f2a201ccc1816f747`) |
| Plan digest (recomputed, matches ticket and request) | `e4324327e882c175f7d04be455f9c296009f630ed8aa14bbbb79007613a04f21` |

- `tests/qualification/state_x` on the unchanged subject: 693 passed, 6 skipped (redis not installed,
  baseline worktree absent).
- Probe with a placeholder store module and the planned `outside_state_x` entry, uncommitted
  (`tests/qualification/state_x` plus `tests/unit/governance/test_iiac_g0_inventory.py`): 700 passed,
  6 skipped, 2 failed. Both failures (`test_sxf_q31_production_delta_qualification_only`,
  `test_sx_p0_q24_no_production_file_changed_since_audited_head`) come from working-tree diff checks;
  the q24 source diffs against `HEAD` in this mode and the assertion named the uncommitted probe module.
  The closed-world classification tests passed. The probe was removed; the final implementation was not tested.

## 4. Verdict: SIGN

Observation, not a condition: `contracts/metrics_store.py` and `in_memory_metrics_store.py` are classified
`non_authoritative_projection` (owner stage `TRACE-X`), while the plan classifies the SQLite
implementation `outside_state_x` (`PLATFORM-EXTENSION`). Both forms are non-canonical and the gate accepts
the planned one. The implementer must follow the signed plan; a change of classification needs a new digest.

## 5. Addendum 2026-12-05 - commission of a dated correction (after the merge of PR 910)

Transcription by the designated correction signer (IIAC Amendment 01 section 1.2). Not an Operator-written
line. The Operator's words were typed in Polish in the orchestrator chat
(`local_8ed38bf7-8d3a-4fd9-9885-8c172ea8da9e`) on 2026-12-05. This session did not read that chat itself; it
received them through its commissioning brief, a later message of the orchestrator session, and the
orchestrator hand-off file (`.tmp/session/ec-orch/ORCHESTRATOR_HANDOFF.md`, not tracked).

### 5.1 Commission

- Question: "Czy zlecasz świeżej sesji podpisującej wykonanie tej datowanej korekty T-IGX-120-A?"
  (Do you commission a fresh signing session to carry out this dated correction of T-IGX-120-A?)
- Operator reply: "Tak, zlecam" (Yes, I commission it)
- Scope presented with the question (as transcribed in the hand-off file): add under the `Delegation:` line of
  the ticket `Delegate session: local_e188756e-30c2-44cb-99ca-87209a49356d` plus a dated note that it was added
  after the merge of PR 910; plan digest and `Approved:` date unchanged; it does not make the PR 910 merge
  correctly approved (the deviation stays recorded). One fresh signer session with a right to refuse.

### 5.2 Extension

This session first stopped without any edit: with only the line above, the verifier still failed on the
missing `Implementer session:` field. The Operator then extended the commission.

- Question: "Czy rozszerzasz zlecenie korekty T-IGX-120-A o dopisanie pola
  `Implementer session: local_58295274-983c-4f0d-ae83-e8c262b498ab`?"
  (Do you extend the T-IGX-120-A correction commission by adding that field?)
- Operator reply: "Tak, rozszerzam" (Yes, I extend it)
- Scope: adds exactly that field, covered by the same dated post-merge note; all other limits unchanged.

| Field | Value |
|-------|-------|
| Designated session | `local_a1a839b0-529b-4745-945e-92d28b980e2f` |
| Scope | the two ticket lines and the dated note named in 5.1 and 5.2, and this addendum; ends when executed |
| Expires | none stated |
| R-2 / R-3 statement | new session, dedicated solely to this correction, not a continuation, not the implementer of the ticket (`process_enforced`) |

### 5.3 Checks before the correction

- Plan digest recomputed: `e4324327e882c175f7d04be455f9c296009f630ed8aa14bbbb79007613a04f21` (matches).
- Delegate session: section 1 names `local_e188756e-30c2-44cb-99ca-87209a49356d`; commit `d4c0aa2fa` added the
  `Approved:` line.
- Implementer session: the transcript of `local_58295274-983c-4f0d-ae83-e8c262b498ab` (titled for the
  implementation of T-IGX-120-A) reports opening PR 910 with commits `85344c27e` and `abb201b44`. It differs
  from the delegate session.
- Before the correction `verify_ticket_approvals --ticket` failed for this ticket. The ticket and the verifier
  scripts were unchanged between the merge of PR 910 (`20cfb16b8`) and this check.
- This addendum does not re-review the plan or the implementation and does not make the merge of PR 910
  correctly approved.
