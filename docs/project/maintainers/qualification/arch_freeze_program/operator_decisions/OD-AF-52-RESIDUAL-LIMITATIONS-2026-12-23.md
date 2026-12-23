# DECISION - OD-AF-52 (AFS-W7-05) acceptance of residual limitations

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-52-RESIDUAL-LIMITATIONS-2026-12-23 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (before the new G2) |
| **Specification** | [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) section 1.8a |
| **Basis** | Section 1.8a rule 3 reserves the acceptance of a RESIDUAL to the Operator. |
| **Date** | 2026-12-23 |
| **Transcribed by** | AFS-W7-05 implementer (items AFS-W7-05-P23, P24 and P29), on the orchestrator's instruction |

## Status

RATIFIED (all nine limitations accepted as RESIDUAL): Operator chat decision 2026-12-23 (about 13:56 UTC), answer as quoted under **Decision** (English rendering of the Polish original). Publication of this record is not evidence.

## Decision

- **Date:** 2026-12-23, about 13:56 UTC, in the Operator chat of the campaign orchestrator session.
- **Question:** "Do you accept these 9 limitations as RESIDUAL (OD-AF-52), or do you reject any?" The nine items had been listed to the Operator by id, each with its limitation and reason.
- **Answer** (English rendering of the Operator's Polish chat message, not the original words): "I accept all 9 limitations as RESIDUAL, continue".
- **Items:** DF-070, DF-072, DF-077 (resume half only), DF-078, DF-088, DF-103, DF-108, DF-031, DF-095.
- **Scope:** exactly these nine rows as written in this record, and nothing else. Not DF-081 (repaired as a BLOCKER in AFS-W7-05-P25), not the G2 pin, not ENTRY, not a waiver of any red test, not any item under "Not proposed" or "Not decided by this record".
- **Provenance:** Recorded by the campaign orchestrator session on the Operator's stated decision; not a delegate decision under OD-AF-51. The transcribing implementer did not see the chat and wrote this text from the orchestrator's report.

A RESIDUAL is not FIXED. The return conditions of the deferred-findings rows stay in force.

## Limitations accepted as RESIDUAL

Each row quotes the deferred-findings register (`ARCH_FREEZE_DEFERRED_FINDINGS.md`); the register row is the full text. A RESIDUAL is not FIXED. "FRZ-SEC / FRZ-TEN area" means the row names no FRZ id and leaves the effect on N1-N13 undecided.

| ID | Limitation | Affected requirement | Why it is admissible as a limitation | Return condition or follow-up (register row) |
| --- | --- | --- | --- | --- |
| DF-070 | Session lookup does not check the user, and the SQLite session identifier is a global primary key although reads are filtered by tenant. | FRZ-SEC / FRZ-TEN area | No shipped runtime path creates sessions; the return condition is the first caller that does. | The first runtime caller that creates or resumes sessions. |
| DF-072 | The assistant, lab, PoC template and dispute simulation hosts accept the user identity stated in the request body inside the authenticated tenant. | FRZ-SEC / FRZ-TEN area | It is a design limit with the tenant verified; the return condition is the first of these hosts serving production traffic. | The first of these hosts serving production traffic. |
| DF-077 (resume half only) | Host resume of an existing execution passes the stored authority without a new admission call. | FRZ-SEC / FRZ-TEN area | It is an in-process trust boundary and the side-effect boundary authorizes on its own. The admission half concerns the trust in supplied authority that OD-AF-49 ruling 3 covers. | The next change to the admission contract, or any path that reads a decision from outside the process. |
| DF-078 | The laboratory host tenant setting does not narrow the debug read routes when no authenticated tenant authority is required. | FRZ-SEC / FRZ-TEN area | It concerns a development host, to be resolved before that host holds data of more than one tenant. Not determined: whether hosts without authentication are inside the isolation requirement; `tests/unit/debug/test_wf_debug_tenant_authority.py:345` pins the laboratory default. | Before the laboratory host is used with data of more than one tenant. |
| DF-088 | The LKW background worker in the Kafka compose overlay has no restart and no healthcheck, so it does not recover by itself after a crash. | No N1-N13 criterion identified | The change is production configuration, reserved to the Operator. | Production configuration, Operator decision; to be named with the new G2. |
| DF-103 | A debug API in a separate process from the loop that paused the task answers 409, because an approval needs a shared or durable continuation store. | No N1-N13 criterion identified | The approval is refused, not wrongly applied; the return condition is a deployment that approves from a separate process. | The next G2, where this limit is to be named; or a deployment approves from a separate process. |
| DF-108 | An `ESCALATED` continuation is terminal with no grant, and no path was found by which a person decides afterwards. | No N1-N13 criterion identified | The behaviour is fail-closed and follows ADR-PLATFORM-PLUGIN-001; the return condition is the first host that offers escalation to operators. | The first host that offers escalation to operators. |
| DF-031 | A stale accepted ENT baseline blocks a re-bootstrap with a `BASELINE:MANIFEST_DIGEST` blocker. | None of N1-N13 (DFR row) | The engine blocks and does not pass falsely; the case met in AFS-W5-11 was resolved by archiving the baseline. | ENT audit owner, after CLOSED. |
| DF-095 | The four functional diagnostics runners pass `attempt_id=None` to the validation lookup, so a live run would likely end in a scope mismatch. | No N1-N13 criterion identified | It is confined to diagnostic runners, on the condition that no such run is cited as M3 evidence before it is checked. | Check before any such run is cited as M3 evidence. |

## Not proposed

| ID | Reason |
| --- | --- |
| DF-081 | BLOCKER, under repair on the candidate in item AFS-W7-05-P25. |
| DF-029 | BLOCKER owed to AFS-W6-11 (M3 TES rebind): two EBH-7 identity tests stay red until then. Accepting it here would tolerate a red test, which is a separate reserved waiver. |
| DF-005 | BLOCKER owed to the AFS-W2-03 acceptance, no later than AFS-W6-11 (the register row). |
| DF-040 | BLOCKER owed to AFS-W6-02: the red-first baseline of NT-01..16 is not evidenced and the row says it blocks a full Campaign B PASS. |
| DF-051 | BLOCKER: one test recorded red. |
| DF-052 | BLOCKER: debt-register rows without a completed review record (N7). |

## Named with the new G2, no decision needed

- DF-071 (FOLLOW-UP): runs are owned per tenant, not per user; no document promises per-user run ownership.

## Not decided by this record

These reserved decisions stay separate: RB-2 activation at the new G2 (OD-AF-12), ENTRY, FRZ-FRZ, promotion, CLOSED, OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b, DP-54, the OD-ENT-01 baseline promotion, the PLG-02 wording, any RESIDUAL not in the table above, and a possible renewal of B6 ruling 5.

This record is no G2 pin, not ENTRY, not CLOSED, not RB-2 activation and not a qualification status. It is no PASS claim.
