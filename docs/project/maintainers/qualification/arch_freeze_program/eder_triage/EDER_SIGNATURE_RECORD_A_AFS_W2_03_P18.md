# EDER signature record A: Live production, provider and capacity qualification stays outside the freeze (group A)

Status: PENDING OPERATOR SIGNATURE. Nothing in this record is accepted, closed or fixed. It has no effect on the register until the Operator signs the line at the end of this record. Merging, reviewing or reading this record is not an acceptance. A refusal is recorded by leaving the line empty or writing REFUSED in it.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Live production, provider and capacity qualification (FRZ-PRD, FRZ-REL, FRZ-SEC rows) is not done and stays outside the architecture freeze. No live claim is made.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: live qualification not done). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: The limit is itself the control: no document or gate claims live qualification. The owning stages PROD-Q-P1 and PROD-Q-R1 stay open and keep the rows as their work.
- Review trigger: PROD-Q-P1 or PROD-Q-R1 is scheduled or starts, any document claims live qualification, a first live deployment, or D-0060 capacity evidence appears.
- If the Operator refuses: The 16 rows stay DEFERRED and open; the EDER counters keep DEFERRED above zero.

## Rows (16)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0043"></a>`EDER-D-0043` | FRZ-PRD-01: Independent production qualification evidence; acceptance owner PROD-Q live gate / SCENARIO-GATE. | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | NONE / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0044"></a>`EDER-D-0044` | FRZ-PRD-02: Per-provider live qualification (PROD-Q-P1, operator profiles). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | NONE / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0045"></a>`EDER-D-0045` | FRZ-REG-08: build_r1_sqlite_disposition for live HTTP / GCA is NOT_EXECUTED and owned by PROD-Q Dimension B (recorded dependency; REG-08 is | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0050"></a>`EDER-D-0050` | FRZ-SEC-09: Operator/infra retention config (not platform). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0052"></a>`EDER-D-0052` | FRZ-REL-05: Provider native termination live behaviour. | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0053"></a>`EDER-D-0053` | FRZ-REL-08: Production capacity (see PRD-11). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0054"></a>`EDER-D-0054` | FRZ-REL-09: Production capacity (see PRD-11). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0055"></a>`EDER-D-0055` | FRZ-REL-10: Production capacity (see PRD-11). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0056"></a>`EDER-D-0056` | FRZ-REL-11: Production capacity (see PRD-11). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | depends on D-0060 (FRZ-PRD-11 OPEN); parent-level check as D-0043 | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0058"></a>`EDER-D-0058` | FRZ-PRD-04: Live HTTP/GCA reproduction (R1-SQLITE-ENV-01 / PROD-Q-R1 mandatory child, roadmap places PROD-Q-R1 in live slice). | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:259@db1b95e58: PROD-Q parent OPEN for the live-integration slice (DP-41); live qualification outside the freeze. Parent-level check only, the row own checklist line was not read | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0060"></a>`EDER-D-0060` | FRZ-PRD-11: Load-level capacity of live deployment. | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:94 and :259@db1b95e58: FRZ-PRD-11 OPEN, measured production capacity absent | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0061"></a>`EDER-D-0061` | FRZ-PRD-12: Operator runbook for live environments. | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:95 and :260@db1b95e58: FRZ-PRD-12 OPEN, recovery not exercised on production backends; docs/project/maintainers/runbooks/EXECUTION_ENGINE_PRODUCTION_RUNBOOKS.md (2026-09-14) covers the engine, not live environments | CONDITIONS / MEDIUM | PROD-Q (CONFIRMED) |
| <a id="eder-d-0093"></a>`EDER-D-0093` | PROD-Q-P2 / P3 / PROD-Q: CLOSED BY OPERATOR - SCOPED (live qualification NOT QUALIFIED) [PATH_B_LIVE_DEFERRED] | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md:62@db1b95e58 PROD-Q-P2/P3/PROD-Q row still "CLOSED BY OPERATOR - SCOPED (live qualification NOT QUALIFIED)", PATH_B_LIVE_DEFERRED; roadmap L259 PROD-Q parent OPEN for the live slice | NONE / INFO | OPERATOR (CONFIRMED) |
| <a id="eder-d-0100"></a>`EDER-D-0100` | REQ-MCP-P-02: Negotiation deferred to FastMCP single transport | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:16@db1b95e58 "Negotiation deferred to FastMCP single transport"; :95 "none (DEFERRED)"; no second transport in the gap register (:17 stdio/SSE by design) | NONE / LOW | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0108"></a>`EDER-D-0108` | REQ-MCP-O-01: No separate MCP readiness probe | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:55 and :108@db1b95e58 DEFERRED, no delivery claimed; no readiness probe in intergrax/applications/_shared/mcp_application_server.py or fastapi_mcp.py (grep for readiness/ready: none) | NONE / LOW | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0159"></a>`EDER-D-0159` | OD-EBH5-03: allow L4 physical/live vendor tests | TRIAGED (DEFERRED_AS_STATED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-EBH5-03 "OPEN (default: deferred)"; no L4 decision recorded | CONDITIONS / INFO | EBH-5 (CONFIRMED) |

## Operator signature

One line. The register edit for these rows is applied only from a signed copy of this line (`apply_eder_signed_records_p18.py`).

SIGNATURE: I accept the rows of this record as stated. Operator: ______________ | Date: ______________
