# EDER signature record C: Verified by-design limits and ratified DUP-X rows (group C)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: C. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Features deliberately unsupported in v1 (stdio and SSE, resources, prompts, other transports), tenant_id as an assertion only, ratified DUP-X candidates and the lab-only COMPAT-R3 fence are accepted as stated limits.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: documented v1 design limit). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: The limit is documented in the owning stage record and re-read on the tree; the COMPAT-R3 bypass is fenced as lab-only.
- Review trigger: The stated design limit changes, a signature change triggers requalification, or the lab-only mechanism is used outside the lab.
- If the Operator refuses: The 17 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Rows (17)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0633"></a>`EDER-D-0633` | DUPX-F-COMPAT-R3-FENCE: COMPAT-R3 bypass ratified as lab-only fenced residual (DUP-08/09, Major) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:27 DUPX-F-COMPAT-R3-FENCE RATIFIED lab-only; tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py passed @db1b95e58 (run together with the D-0660 file, 7 passed) | NONE / MEDIUM | DUP-X (CONFIRMED) |
| <a id="eder-d-0634"></a>`EDER-D-0634` | DUPX-CAND-02: registry_v2 projection — see delta dossier (DUP-03, DUP-13) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:34@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0635"></a>`EDER-D-0635` | DUPX-CAND-03: CANONICAL Class D — caller matrix (DUP-10) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:35@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0636"></a>`EDER-D-0636` | DUPX-CAND-04: Harness projection — delta dossier (DUP-03, DUP-11, DUP-14) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:36@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0637"></a>`EDER-D-0637` | DUPX-CAND-06: context dedup wrapper — delta dossier (DUP-01, DUP-05) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:38@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0638"></a>`EDER-D-0638` | DUPX-CAND-09: DISTINCT observability export routing — delta dossier (DUP-10, DUP-12) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:41@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0639"></a>`EDER-D-0639` | DUPX-CAND-13: Ephemeral store — delta dossier (DUP-01) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:45@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0640"></a>`EDER-D-0640` | DUPX-CAND-15: COMPAT-R3 lab-only (DUP-08, DUP-09) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_FINDINGS_REGISTER.md:47@db1b95e58 RATIFIED, text unchanged | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0649"></a>`EDER-D-0649` | REQ-MCP-P-03: stdio/SSE not attached to host | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:17@db1b95e58 "By design v1" | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0650"></a>`EDER-D-0650` | REQ-MCP-P-04: Reference cancel/disconnect/unknown on P5 batch | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:18@db1b95e58 text unchanged ("Medium, scoped qualified P5"); the P7 test files could not be collected here (fastmcp not installed in this environment), so the tests were not run | NONE / MEDIUM | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0651"></a>`EDER-D-0651` | Capability Resources: UNSUPPORTED_BY_DESIGN v1 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:34@db1b95e58 UNSUPPORTED_BY_DESIGN v1 | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0652"></a>`EDER-D-0652` | Capability Prompts: UNSUPPORTED_BY_DESIGN v1 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:35@db1b95e58 UNSUPPORTED_BY_DESIGN v1 | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0653"></a>`EDER-D-0653` | Capability Other transports: UNSUPPORTED_BY_DESIGN v1 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:37@db1b95e58 UNSUPPORTED_BY_DESIGN v1 | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0654"></a>`EDER-D-0654` | REQ-MCP-SEC-02: Client tenant_id is assertion only | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:46@db1b95e58 row unchanged | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0655"></a>`EDER-D-0655` | REQ-MCP-X-01: run_agent path exists | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:47@db1b95e58 row unchanged | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0656"></a>`EDER-D-0656` | REQ-MCP-X-02: Child execution per ADR TL11 exists | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:48@db1b95e58 row unchanged | NONE / INFO | MCP-SERVER-X (CONFIRMED) |
| <a id="eder-d-0657"></a>`EDER-D-0657` | REQ-MCP-X-03: Retry/deadline owner unchanged | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md:49@db1b95e58 row unchanged | NONE / INFO | TOOL-LIFE-X (CONFIRMED) |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card C accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)
