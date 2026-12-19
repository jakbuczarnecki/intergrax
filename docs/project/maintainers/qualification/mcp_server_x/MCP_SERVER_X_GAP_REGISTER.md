# MCP-SERVER-X — gap register (REQ-MCP-*)

**EDER label:** `SNAPSHOT_AS_OF_646e63953ae1a7eb28a229322590c9cdcbb96625`

Each row: requirement → owner → gap → risk → task → test level → FRZ/ECAP touch (incremental evidence only; **no new FRZ IDs** on default path).

**P1 links:** architecture [`MCP_SERVER_X_ARCHITECTURE_AND_OWNERSHIP.md`](./MCP_SERVER_X_ARCHITECTURE_AND_OWNERSHIP.md); contract/protocol [`MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md`](./MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md); ADR-MCP-01..07 map gaps to decisions — closure remains P2–P7.

> **Currency note (EQO-W4 reconciliation, as of 2026-11-26 @ `646e63953`):** The requirement tables below preserve the P1-era gap baseline. Later P2–P8 implementation and scoped closure state are recorded in [`MCP_SERVER_X_FINAL_CLOSURE_REPORT.md`](./MCP_SERVER_X_FINAL_CLOSURE_REPORT.md), [`MCP_SERVER_X_P8_FRZ_EVIDENCE_NOTES.md`](./MCP_SERVER_X_P8_FRZ_EVIDENCE_NOTES.md), and [`operator_decisions/OD-MCP-P8-RESIDUAL-01.md`](./operator_decisions/OD-MCP-P8-RESIDUAL-01.md). This note claims no new PASS or FRZ promotion.

## Protocol / transport

| REQ-ID | Owner | Gap | Risk | TASK | TEST | FRZ/ECAP |
| --- | --- | --- | --- | --- | --- | --- |
| REQ-MCP-P-01 | Transport adapter | No platform contract pin for protocol revision FastMCP announces | False “full MCP” claim | MCP-P3-02 | L3 streamable HTTP only | FRZ-BND-06 (incremental) |
| REQ-MCP-P-02 | SDK | Negotiation deferred to FastMCP single transport | Low | — | DEFERRED | — |
| REQ-MCP-P-03 | Design | stdio/SSE not attached to host | By design v1 | — | OD-MCP-03 UNSUPPORTED | — |
| REQ-MCP-P-04 | Execution + cancel | Reference cancel/disconnect/unknown on P5 batch | Medium — **scoped qualified P5** | MCP-P7-03 | L2/L3 | EXE/REL incremental |
| REQ-MCP-P-05 | Definition contract | No shared error code catalog on definition contract | Medium | MCP-P2-05 | L1 | CMP incremental |

## Server definition & exposure

| REQ-ID | Owner | Gap | Risk | TASK | TEST | FRZ/ECAP |
| --- | --- | --- | --- | --- | --- | --- |
| REQ-MCP-S-01 | Platform contracts | No typed server identity | High | MCP-P2-01 | L1 | TYP/CMP incremental |
| REQ-MCP-S-02 | Composition | No enable/disable exposure policy | High | MCP-P2-03 | L1/L2 | CTR incremental |
| REQ-MCP-S-03 | Host mount | One mount per app; multi-definition ASGI compose missing | Medium | MCP-P2-04 | L1 | BND incremental |

## Capability classification (mandatory)

| Capability | Classification | Notes |
| --- | --- | --- |
| Tools | **MANDATORY** | Via `ToolContract` + host tools |
| Resources | **UNSUPPORTED_BY_DESIGN** v1 | OD-MCP-02 |
| Prompts | **UNSUPPORTED_BY_DESIGN** v1 | Skill-X owns behavior influence |
| streamable HTTP | **MANDATORY** | FastMCP 3.x |
| Other transports | **UNSUPPORTED_BY_DESIGN** v1 | OD-MCP-03 |
| sampling/roots extensions | **DEFERRED_WITH_JUSTIFICATION** | — |

## Contracts, security, execution

| REQ-ID | Owner | Gap | Risk | TASK | TEST | FRZ/ECAP |
| --- | --- | --- | --- | --- | --- | --- |
| REQ-MCP-C-01 | COMPAT exporter | Schema export exists; no surface version/fingerprint (delivered MCP-P4-03: compute_mcp_exposure_schema_fingerprint, intergrax/contracts/mcp_server_definition.py L179) | High | MCP-P4-03 | L1 | FRZ-CMP-* incremental |
| REQ-MCP-SEC-01 | Harness auth | Dev bypass documented; prod fail-closed qualified P5 | High — **P5 qual @ c59892829** | maintain | L2/L3 neg | FRZ-SEC/TEN incremental |
| REQ-MCP-SEC-02 | Principal resolver | Client `tenant_id` is assertion only | — | maintain | L2 | TEN incremental |
| REQ-MCP-X-01 | Host execution | `run_agent` path exists | — | requal if signature changes | regresja | EXE |
| REQ-MCP-X-02 | Catalog bridge | Child execution per ADR TL11 exists | — | EVOL-gated requal | L2 | EXE |
| REQ-MCP-X-03 | TOOL-LIFE-X | Retry/deadline owner unchanged | — | no engine retry | — | — |

## Operations, observability, DX

| REQ-ID | Owner | Gap | Risk | TASK | TEST | FRZ/ECAP |
| --- | --- | --- | --- | --- | --- | --- |
| REQ-MCP-O-01 | Lifespan | No separate MCP readiness probe | Low | DEFERRED unless host pattern exists | — | — |
| REQ-MCP-O-02 | Engine bounds | Result bound partial; concurrent session cap missing | Medium | MCP-P3-06 | L2 | REL incremental |
| REQ-MCP-OBS-01 | Trace | No single MCP invocation id on execution event | Medium | MCP-P5-07 | L2 | TRC incremental |
| REQ-MCP-DX-01 | Public API | Consolidated `mcp_developer_api` + guide @ P6 | High — **closed in P6 (scoped)**: `T-IGX-035-G` closed; P6 batch @ `5ff8606b0`, G6 `ACCEPT_SCOPED` @ `9b8c19d75`, IIIC `PASS_SCOPED`; requalification at the P7 exact SHA required | MCP-P6-01 | L1 import | DOC incremental |

## P6 residuals (unchanged by P6 closure)

REQ-MCP-DX-01 is the only row changed by P6 closure (scoped). All other rows above keep their status and risk. Open cross-stage items: `LIM-RESEARCH-STRICT-FACTORY-MEMORY` (PROD-Q, OPEN, non-blocking, no fabricated vendor qualification); OPEN-BP-01 (no required status checks on the `development` ruleset); REQ-MCP-OBS-01 dedicated trace id gap (P7). Findings F-MCP-P6-GOV-001/002/003 are preserved in the [P6 operator closure record](./MCP_SERVER_X_P6_OPERATOR_CLOSURE_RECORD.md).

## Qualification

Historical TOOL-LIFE-X / host MCP tests are **not** MCP-SERVER-X stage closure. Matrix **MCP-ACC-01..20** is mandatory (@ [`MCP_SERVER_X_QUALIFICATION_MATRIX.md`](./MCP_SERVER_X_QUALIFICATION_MATRIX.md)).

## P7 residuals and findings

Source: [P7 qualification package](./MCP_SERVER_X_P7_QUALIFICATION_PACKAGE.md) @ `abbe1525450da77da6801b080619a600c20cd497`. R-P7-01 = REQ-MCP-OBS-01 (dedicated trace id, operator decision DR-1, no product change in P7); R-P7-02 = 11 pre-existing failures in `test_mcp_surface_opt_in.py`, `test_mcp_surface_opt_in_runtime.py` and `test_mcp_catalog_e2e_hung_server_qualification.py` (core set of 11 at `c59892829`, `d5c1383fc` and the P7 head, observed 11-13 because TL11 subprocess startup timeouts vary; excluded, not counted as passing; marked `gate`/`no_ci`, so green PR CI says nothing about them); R-P7-03 = no result bound on custom tools; R-P7-04 = no server-side deadline / client deadline does not stop server work; R-P7-05 = three error-code enum members declared but not raised; R-P7-06 = `harness_auth=None` in composition; R-P8-01 = a host mounted without harness auth trusts the client-asserted tenant/user (fail-open identity, existing tested behaviour; product decision for the operator, outside the findings-only loop). Documentation findings D-P7-01 and D-P7-02 are fixed in the contract and protocol matrix.

Disposition after the scoped closure ([OD-MCP-P8-RESIDUAL-01](./operator_decisions/OD-MCP-P8-RESIDUAL-01.md)): R-P8-01 stays an open scoped residual; its fail-closed composition fix is bundled into the PDC-X ACT-N11 activation at PDC-P7-00 (one independent delta audit and one two-phase rebind, own ticketed batch). OPEN-BP-01 is DEFERRED by the operator (`development` is not the critical branch; `main` is protected) and stays an accepted limitation; no ruleset change was made.

## P1-snapshot currency reconciliation (EQO-W4 @ `646e63953`, `EDER-F-0201` / `EDER-D-0099..0110`)

The P1-era requirement rows above are retained verbatim; the table below reconciles the tracked gap rows against baseline contract code and P2–P8 closure records without claiming any new PASS or FRZ promotion.

| Requirement / Item | Obligation ID | Current Verified State @ `646e63953` | Authority / Residual |
| --- | --- | --- | --- |
| `REQ-MCP-P-05`, `REQ-MCP-S-01`, `REQ-MCP-S-02`, `REQ-MCP-C-01` | `EDER-F-0201` | **Implemented post-P1 (scoped closed in P2–P8):** typed server identity, exposure policy, surface fingerprint, and shared error code catalog exist in `intergrax/contracts/mcp_server_definition.py:24,101,115,179`. Residual `R-P7-05` (three error-code enum members declared but not raised) remains documented in the P7 package. | `MCP_SERVER_X_FINAL_CLOSURE_REPORT.md` / `R-P7-05` |
| `REQ-MCP-P-01` | `EDER-D-0099` | **Reconciled in P2–P8 (scoped):** FastMCP streamable HTTP protocol revision pinning documented in [`MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md`](./MCP_SERVER_X_CONTRACT_AND_PROTOCOL_MATRIX.md) (`D-P7-01`/`D-P7-02` addressed in P7). | `MCP_SERVER_X_FINAL_CLOSURE_REPORT.md` |
| `REQ-MCP-S-03` | `EDER-D-0104` | **Open limitation (corrected wording, AFS-W2-03-P11):** only a single-definition mount exists (`mount_mcp_definition_on_harness_host` in `intergrax/applications/_shared/mcp_host_mount.py`); composing several MCP server definitions into one ASGI app is NOT implemented and no two-definition test exists. This row is not a delivered capability. `R-P7-06` (`harness_auth=None` in composition) and `R-P8-01` preserved as explicit residuals. | `MCP_SERVER_X_FINAL_CLOSURE_REPORT.md` / `R-P7-06` |
| `REQ-MCP-SEC-01` | `EDER-D-0107` | **Open scoped residual (`R-P8-01`):** host mounted without harness auth trusts client-asserted tenant/user; fail-closed composition fix bundled into PDC-X ACT-N11 activation per `OD-MCP-P8-RESIDUAL-01.md`. | `OD-MCP-P8-RESIDUAL-01.md` (`R-P8-01`) |
| `REQ-MCP-O-02` | `EDER-D-0109` | **Partially implemented + open residuals (`R-P7-03`, `R-P7-04`):** only a concurrent tool-call cap exists (`McpEngineConcurrentCallAdmission` in `mcp_engine_concurrency.py`, refusal code `mcp_concurrent_call_limit_exceeded`); a concurrent MCP session cap is NOT implemented (corrected wording, AFS-W2-03-P11); custom-tool result bound (`R-P7-03`) and server-side deadline cancellation (`R-P7-04`) remain documented residuals. | `MCP_SERVER_X_P7_QUALIFICATION_PACKAGE.md` (`R-P7-03`/`R-P7-04`) |
| `REQ-MCP-OBS-01` | `EDER-D-0110` | **Open scoped residual (`R-P7-01`):** dedicated single MCP invocation trace ID deferred with no product change in P7 per operator decision DR-1. Note 2026-12-12: later implemented by the MCP-RC campaign as `mcp_invocation_id` (accepted in `MCP_SERVER_X_RC_INDEPENDENT_AUDIT_DOSSIER.md`, gate G-TR-01 / R-P7-01; the combined change re-audit verdict is PASS_SCOPED, see `MCP_SERVER_X_RC_INDEPENDENT_REAUDIT_DOSSIER.md`, not a certification). | `MCP_SERVER_X_P7_QUALIFICATION_PACKAGE.md` (`R-P7-01` / DR-1) |
| `OPEN-BP-01` (branch ruleset) | Cross-stage | **Explicitly OPEN / Operator-Deferred:** `development` branch has no required status checks enforced (`main` is protected); accepted limitation per `OD-MCP-P8-RESIDUAL-01.md`. | Operator (`OPEN-BP-01`) |

## Per-requirement closing record (ECS-S3-05, EQOA-A7-022)

Implementation or qualification commit per requirement, from the [SHA ladder](MCP_SERVER_X_SHA_LADDER.md) and the residuals above. A dash means no closing change exists; nothing here adds a PASS.

| REQ-ID | Closing task | SHA | State |
| --- | --- | --- | --- |
| REQ-MCP-P-01 | MCP-P3-02 | `bee38a76b415cd4ca701fcc592e41b1f56e37f59` | scoped |
| REQ-MCP-P-02 | none (DEFERRED) | — | deferred, no delivery claimed |
| REQ-MCP-P-03 | none (OD-MCP-03) | — | unsupported by design |
| REQ-MCP-P-04 | MCP-P7-03 | `abbe1525450da77da6801b080619a600c20cd497` | scoped; client deadline does not stop server work (R-P7-04) |
| REQ-MCP-P-05 | MCP-P2-05 | `e21453caf1bba45f94e21781f4872fb1ac58f806` | delivered; R-P7-05 open |
| REQ-MCP-S-01 | MCP-P2-01 | `e21453caf1bba45f94e21781f4872fb1ac58f806` | delivered |
| REQ-MCP-S-02 | MCP-P2-03 | `e21453caf1bba45f94e21781f4872fb1ac58f806` | delivered |
| REQ-MCP-S-03 | MCP-P2-04 | `e21453caf1bba45f94e21781f4872fb1ac58f806` | scoped; R-P7-06 and R-P8-01 open |
| REQ-MCP-C-01 | MCP-P4-03 | `a21a6629a6f8aa25519d4e25ac0004b38426669b` | delivered |
| REQ-MCP-SEC-01 | maintain (P5 qualification) | `c5989282937f5e592748cb606b2272d04837c601` | R-P8-01 open scoped residual |
| REQ-MCP-SEC-02 | maintain (P5 qualification) | `c5989282937f5e592748cb606b2272d04837c601` | maintained |
| REQ-MCP-X-01 | none (requalify on signature change) | — | existing path, no closing change |
| REQ-MCP-X-02 | none (EVOL-gated requalification) | — | existing path, no closing change |
| REQ-MCP-X-03 | none (no engine retry) | — | owner unchanged |
| REQ-MCP-O-01 | none (DEFERRED) | — | deferred, no delivery claimed |
| REQ-MCP-O-02 | MCP-P3-06 | `bee38a76b415cd4ca701fcc592e41b1f56e37f59` | partial; R-P7-03 and R-P7-04 open |
| REQ-MCP-OBS-01 | MCP-P5-07 | `8b153422ec1e526c588b7144e934d268055a6df8` | R-P7-01 open scoped residual (at that SHA; see the 2026-12-12 note on `REQ-MCP-OBS-01` above) |
| REQ-MCP-DX-01 | MCP-P6-01 | `5ff8606b089828b334ebac133518ba47c9f6f7ce` | closed in P6 (scoped) |
