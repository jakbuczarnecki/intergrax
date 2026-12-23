# DECISION - OD-AF-52 (AFS-W7-05) consolidated G2 procedural decision and residual limitations

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-52-G2-RESIDUAL-LIMITATIONS-2026-12-23 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (before the new G2) |
| **Specification** | [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) section 1.8a |
| **Basis** | Section 1.8a rule 3 reserves the acceptance of a RESIDUAL to the Operator; GitHub issue 2300 asks for one consolidated procedural decision. |
| **Date** | 2026-12-23 |
| **Transcribed by** | AFS-W7-05 implementer (item AFS-W7-05-P23), on the orchestrator's instruction |

## Status

`PROPOSED`. It takes effect only when the Operator merges into `development` the pull request that carries it (PR 2299); until then nothing in it is decided, and neither the campaign orchestrator nor the delegate of section 1.8a rule 3 can accept a RESIDUAL.

## What the Operator's merge of PR 2299 would decide

One consolidated procedural decision in three parts.

1. **OD-AF-51**: the closure-contract correction, specification section 1.8a.
2. **The G2 pin recorded in [OD-AF-50](./OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md)**, at the SHA that record names. State at the preparation of this record: held paths changed after the SHA named there (the AFS-W7-05-P21 repairs), so by the Conditions section of OD-AF-50 it is void, and this part has no object until a pin change updates it.
3. **Acceptance as RESIDUAL** of exactly the limitations listed in the table below, and of no other.

## Part 3: limitations proposed as RESIDUAL

Each row quotes the deferred-findings register (`ARCH_FREEZE_DEFERRED_FINDINGS.md`); the register row is the full text. A RESIDUAL is not FIXED. "FRZ-SEC / FRZ-TEN area" means the row names no FRZ id and leaves the effect on N1-N13 undecided.

Consequence of rejection, for every row: it becomes a BLOCKER, repaired on the candidate before G2 is pinned again.

| ID | Limitation | Affected requirement | Why it is admissible as a limitation | Consequence of rejection |
| --- | --- | --- | --- | --- |
| DF-070 | Session lookup does not check the user, and the SQLite session identifier is a global primary key although reads are filtered by tenant. | FRZ-SEC / FRZ-TEN area | No shipped runtime path creates sessions; the return condition is the first caller that does. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-072 | The assistant, lab, PoC template and dispute simulation hosts accept the user identity stated in the request body inside the authenticated tenant. | FRZ-SEC / FRZ-TEN area | It is a design limit with the tenant verified; the return condition is the first of these hosts serving production traffic. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-077 (resume half only) | Host resume of an existing execution passes the stored authority without a new admission call. | FRZ-SEC / FRZ-TEN area | It is an in-process trust boundary and the side-effect boundary authorizes on its own. The admission half concerns the trust in supplied authority that OD-AF-49 ruling 3 covers. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-078 | The laboratory host tenant setting does not narrow the debug read routes when no authenticated tenant authority is required. | FRZ-SEC / FRZ-TEN area | It concerns a development host, to be resolved before that host holds data of more than one tenant. Not determined: whether hosts without authentication are inside the isolation requirement; `tests/unit/debug/test_wf_debug_tenant_authority.py:345` pins the laboratory default. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-081 | On Windows, sandbox session reattachment compares directory paths, so tenant names that differ only in case share a directory. | FRZ-SEC / FRZ-TEN area (FRZ-SEC-01) | Only a resolver composed by tests reaches it. This is a tenant isolation defect in platform code: if FRZ-SEC-01 "tenant scope carried and enforced by ... runtime seams" covers uncomposed seams, it is a BLOCKER and must be rejected here. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-088 | The LKW background worker in the Kafka compose overlay has no restart and no healthcheck, so it does not recover by itself after a crash. | No N1-N13 criterion identified | The change is production configuration, reserved to the Operator. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-103 | A debug API in a separate process from the loop that paused the task answers 409, because an approval needs a shared or durable continuation store. | No N1-N13 criterion identified | The approval is refused, not wrongly applied; the return condition is a deployment that approves from a separate process. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-108 | An `ESCALATED` continuation is terminal with no grant, and no path was found by which a person decides afterwards. | No N1-N13 criterion identified | The behaviour is fail-closed and follows ADR-PLATFORM-PLUGIN-001; the return condition is the first host that offers escalation to operators. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-031 | A stale accepted ENT baseline blocks a re-bootstrap with a `BASELINE:MANIFEST_DIGEST` blocker. | None of N1-N13 (DFR row) | The engine blocks and does not pass falsely; the case met in AFS-W5-11 was resolved by archiving the baseline. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |
| DF-095 | The four functional diagnostics runners pass `attempt_id=None` to the validation lookup, so a live run would likely end in a scope mismatch. | No N1-N13 criterion identified | It is confined to diagnostic runners, on the condition that no such run is cited as M3 evidence before it is checked. | Becomes a BLOCKER, repaired on the candidate before G2 is pinned again |

## Not proposed

| ID | Reason |
| --- | --- |
| DF-029 | Later rung: two EBH-7 identity tests stay red until AFS-W6-11 rebinds TES. Accepting it here would tolerate a red test, which is a separate reserved waiver. |
| DF-040 | Reads as BLOCKER: the red-first baseline of NT-01..16 is not evidenced and the row says it blocks a full Campaign B PASS (AFS-W6-02). |
| DF-005 | Reads as BLOCKER: three tests recorded red; resolve by AFS-W2-03 acceptance, no later than AFS-W6-11. |
| DF-051 | Reads as BLOCKER: one test recorded red. |
| DF-052 | Reads as BLOCKER: debt-register rows without a completed review record (N7). |

## Named with the new G2, no decision needed

- DF-071 (FOLLOW-UP): runs are owned per tenant, not per user; no document promises per-user run ownership.

## Not decided by this record

These reserved decisions stay separate: RB-2 activation at the new G2 (OD-AF-12), ENTRY, FRZ-FRZ, promotion, CLOSED, OD-ARCH-FREEZE-01, OD-AF-15, OD-AF-16b, DP-54, the OD-ENT-01 baseline promotion, the PLG-02 wording, any RESIDUAL not in the table above, and a possible renewal of B6 ruling 5.

A merge of PR 2299 is not ENTRY, not CLOSED, not RB-2 activation and not a qualification status. It is no PASS claim.

## How to reject one item

The Operator does not merge PR 2299 and names the item. The campaign repairs it and proposes again.
