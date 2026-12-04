# T-IGX-051-C — ARCH-FREEZE remediation T-AF2-RW-TRUST (trust boundary wave)

## Scope

Delivery ticket for **T-AF2-RW-TRUST** / WP-12 W3 trust-boundary remediation on the `development` tor. Master-plan mapping: `llm/messages.py`, `graph_assembly.py`, `context/provider_lifecycle.py`, `context/planner.py` and related consumers.

Residuals routed here (MEP-AF2 v2.1, PDC table A): **EX-D2-01**, **EX-D2-02**, **EX-D2-05**, **EX-D2-07**, **EX-L-05**, **PDC-D2-R004** (RAG red root cause where product-bound).

Design goals: trust classes for model messages (untrusted content must not reach `role=system`), most-restrictive egress default, orphan `tool_call_id` fail-closed in STRICT, planner ledger sizing fidelity (**EX-D2-05**).

Write set is **disjoint** from PT-FC3 embedding/vector paths and from PT-WF harness evaluation paths (no planned edit of `harness_host_runtime.py` in this ticket).

Train reference: parallel implementation on `af2/pt-fc3` / PR train is allowed; do not merge `arch-freeze/rw-train` without operator mandate.

Scaffold only — no product commits, no PASS claim.

## Plan digest

Plan digest: 0e0caa58f78e608aa43ebda527ddb09e6c5da89fd6e93fd3c94da1854944bf3e

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-051-C.md`](plans/PLAN_T-IGX-051-C.md).

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat of the orchestrator session
local_677dfc06-8ec9-4a71-a17d-f35afc619088. The recording session did not see that chat; the words below are as relayed
by that session.

Operator decision (verbatim Polish "delegacja dla 051-C A1 wg rekomendacji"; English rendering "delegation for 051-C A1
as recommended"). The orchestrator session reports that the recommendation was a per-ticket signing delegation for the
digest below, modelled on T-IGX-046-H (`5eaaeb28d`).

Plan digest covered: 0e0caa58f78e608aa43ebda527ddb09e6c5da89fd6e93fd3c94da1854944bf3e

Review: DELTA_OK for this digest (independent reviewer subagent of the orchestrator session, not an author). The digest
covers the whole plan file: the base text (digest `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`
before the fold-in) and amendment A1.

Designated session: a fresh, independent signing session started after the commit that adds this section. Scope: record
the Operator's approval of the exact plan digest above for T-IGX-051-C only, in the `Approved` section of this ticket, on
branch `af-w1-051c`, for work that targets `development`. The earlier approval in the `Approved` section
(2026-11-21, OD-AF-AUTO-03) does not cover this digest. It rests on this section, not on record 2. Expires upon recording
this decision. Assurance: `process_enforced`.

Recorded by session: local_7346d2d7-b129-4946-8aed-89d5c6ba2104 (not the designated signing session).

## Approved

Approved: operator @ 2026-11-21T12:00:00+01:00

Approval source: OD-AF-AUTO-03 (autonomy session 2026-11-21); digest verified against canonical plan file.

Approved: operator-delegate @ 2026-12-04T13:44:30+01:00
Delegation: governance/tickets/T-IGX-051-C.md@5c83e8b9de1782b96fd5ee2beae790497df2a32f
Delegate session: local_4addce18-e6d1-42d5-974d-95eac8ff9afc

R-2 attestation supplied by the designated session (local_4addce18-e6d1-42d5-974d-95eac8ff9afc):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.



## Test contract

Defined in the plan (injection fixtures, STRICT negative tests, regression nodes). Not run at scaffold time.

## Out of scope

TENANT **051-A**, GATES **051-F**, SUPPLY **051-B/N**, merge to `rw-train`, FRZ promotion, FCS.

## Operator decision note (not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-1 T-IGX-051-C. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar.

## Lifecycle state

in_progress

P-R0-6: trust slice green; **not closed**

§7 fala 5A slice 3+: `NT-TRUST-06` **1 passed**, tenant-scope **11 passed**, §7.2 **64 passed** @ `dc083f6ea`; all `NT-TRUST-01`..`06` green; fala 5 close @ `e61e5136a`: trust+RAG **80 passed**, FC-3 bundle **260 passed**, 3 skipped — plan §7.2

## AF-W3-BATCH-15-19 — trust qualification and exact limits (2026-11-28)

Actual executor: Codex; the Operator granted a session-scoped exception for this batch's ticket-scoped commits and push. Write set: this checkpoint only; no new TRUST mechanism or plan change.

Approval-integrity residual: the canonical plan currently hashes, with `scripts/governance/plan_digest.py`, to **`af8e2e20ada830732461aea77daf9de6826ac804255cfa3a6a6a6b49012672c3`**, whereas this ticket and the mandate name **`c91d7ca4c3d970908b9bb4c76a88213175accb880a61f5bc8248fd3a08dfa1c9`**. Commit `93a425016e0146e37773228175cedb4b6cf23684` added the fala-5-close regression row and replay wording to the plan. The stored digest/approval are preserved; this checkpoint does not silently approve a different digest. The register labels historical OD-AF-AUTO-03 superseded; the current batch mandate directly authorizes the specified qualification, without creating a new implementation approval.

| Goal / control | Actual assertion and bounded disposition |
|---|---|
| EX-D2-01 / NT-TRUST-01 | `test_nt_trust_01_rag_fragment_uses_context_prefix` explicitly expects `role == "system"`, an intact injection string, a `[context:rag:` prefix and structured-transport detection **False**. It proves tagging, not isolation of untrusted text from system authority |
| EX-D2-01 / NT-TRUST-02 | `test_structured_transport_detection` detects plain system content as requiring structured transport; transport selection alone is not an authority-separation mechanism |
| EX-D2-02 / NT-TRUST-03 | `test_formatter_emits_source_tagged_blocks` expects `role == "system"`, `workspace` and the original payload. It does not assert a restrictive egress policy. Complete restrictive-egress evidence remains absent from this control |
| EX-D2-07 / NT-TRUST-04 | `test_nt_trust_04_whitespace_tool_call_id_rejected` rejects a whitespace-only id with `invalid model input message tool_call_id`; it does not demonstrate refusal of a non-empty unmatched correlation id |
| EX-D2-05 / NT-TRUST-05 | `test_nt_trust_05_planner_ledger_includes_tool_payload_tokens` includes the tool body in the grouped token estimate; this is the concrete planner-ledger witness |
| EX-L-05 / D2-R004 / NT-TRUST-06 | `test_resolve_tenant_scoped_vectorstore_fails_closed_without_tenant` expects `None` and no `tenant_vectorstore_managers` cache entry; this is a missing-tenant authority witness |

`intergrax/context/formatter.py` confirms the tagged system-message behavior. Broader trust-authority isolation, restrictive egress and non-empty orphan-correlation refusal remain unresolved evidence/design obligations for the existing architecture authority, not new implementation scope inferred here. Lifecycle remains **in_progress**. Historical 80-test and 260-test reports remain historical; the 260 green FC3 tests are not blanket-replayed. Current execution results are recorded additively below. No RB2, OP-B settlement, independent PASS or FRZ promotion.

Current canonical four-file qualification: **80 passed** (3 in `test_trust_fail_closed.py`, 2 in `test_context_formatter.py`, 59 in `test_messages.py`, 16 in `test_rag_scope.py`). All NT-TRUST-01..06 controls pass their actual assertions. Execution SHA `a10324df78fa0b0749c35c03f3e7f7404560001c`; end SHA `57e8bf769a53c2858b49a48702103c0855625f67`. Shared batch `.tmp/session/codex/af-w3-15-19/ptwf-trust-g02/pytest.log`, SHA256 `e475a385fedec95bc97df9abeb1bf8a2a0c4aba15a9cfd1b6395c301b6134ccb`, has **15 failed, 92 passed**, exit **1**; all 15 failures belong to PT-WF residual nodes, not these 80 TRUST nodes. Per-node JUnit: `ptwf-trust-g02/results.xml`.

The 19 nodes shared with the historical PT-WF app/other slice are replayed solely for TASK-10's mandatory current TRUST inventory; the other 61 TRUST nodes were outside that earlier slice. No duplicate current-batch execution of a TRUST node and no blanket FC3 replay. Passing these controls does not discharge the broader limitations above or repair the approval digest; lifecycle stays **in_progress**.
