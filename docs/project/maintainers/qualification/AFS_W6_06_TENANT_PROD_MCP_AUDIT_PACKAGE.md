# AFS-W6-06 tenant, production-architecture and MCP delta: executor record and audit package (Q07)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W6-06). Legacy refs PT-Q07, T-IGX-052-G.

Status: executor evidence PASS; independent V-AUD verdict NOT yet issued. This record is not a verdict and does not claim one.

## Measured tree

- Base: `development` @ `18f8c0f3993c1473d2ff387123200807d3988619` (merge of #2152).
- `git diff --stat bcb445293091656b47c22d6589b23398c0c23666 HEAD -- intergrax agents applications` is empty: product tree = G2 (FCS `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` is docs/tests only over it).
- Runs: `uv run --extra mcp pytest -q`, explicit files, no xdist, `--basetemp .tmp/pt/w6-06/<x>/`. Logs are under `.tmp/pt/w6-06/` and are not committed.

## Executor runs (light targeted, at the base above)

| Scope | Files | Result |
|---|---|---|
| TENANT-X (current-head, fast and gate files, incl. replay-carrier reclassification) | `tests/qualification/tenant_x/test_*.py` (16) | 213 passed, exit 0 |
| MCP-SERVER-X delta (P5, P6, P7 L1/L2/L3, failure injection, matrix consistency) | `tests/qualification/mcp_server_x/test_*.py` (12) | 183 passed, 81 warnings (fastmcp `streamable_http_client` deprecation), exit 0 |
| PROD-Q architecture scope (P0 discovery, integrity, current-head, R1 gates) | `tests/qualification/prod_q/test_prod_q_p0_*.py` | 133 passed, 2 skipped, exit 0 |

Skips (PROD-Q P0 integrity, Windows host): `test_prod_q_p0_integrity.py:239` POSIX-only process-group check; `:305` descendant-termination check needs a job-object mechanism. Both are pre-existing platform skips, not new.

Not run: PROD-Q P1/P2/P3 live and strict-reachability files (live qualification stays deferred per `PROD_Q_OPERATOR_SCOPE_CLOSURE_2026_11_02.md`; Path B). No Operator-mode run was used.

## Prior independent verdicts (not valid at G2/FCS)

| Family | Prior independent verdict | SHA | Valid at G2/FCS? |
|---|---|---|---|
| TENANT-X | CLOSED / independently accepted, FRZ-TEN-01..12 PASS (`TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md`) | `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558` | No: product tree changed since (replay-carrier re-pin 849 to 875 in AFS-W3-18); TEN-REVAL is the re-validation (AFS-W7-06) |
| MCP-SERVER-X | `PASS_SCOPED`, `CERTIFIED_PASS_SCOPED`, `P8_TERMINAL_VERIFIED` (`mcp_server_x/MCP_SERVER_X_FINAL_CLOSURE_REPORT.md`) | `eadb1c2116feb0a2090b234a36fd4182bd6ace8d` | No: audited before the G2 product tree; the delta since then has no independent verdict |
| PROD-Q architecture scope | Operator scoped closure and independent B6 record (`PROD_Q_R1_R7_Q_B6_INDEPENDENT_TECHNICAL_VERDICT_RECORD.md`) | see files | No: scoped only, not parent PASS, predates G2 |

Acceptance "verdicts published PASS" (Evidence V-AUD) needs a verdict from a session distinct from planner, implementer, executor and signer, at G2/FCS. None exists, so it is not claimed here.

## Audit package for the independent auditor

- Scope: (1) TENANT-X with FRZ-TEN-01..12 inputs for TEN-REVAL; (2) PROD-Q architecture scope (P0 families, Path B excluded); (3) MCP-SERVER-X delta between `eadb1c2116feb0a2090b234a36fd4182bd6ace8d` and G2 `bcb445293091656b47c22d6589b23398c0c23666` (`intergrax/applications/_shared/mcp_*`, `intergrax/contracts/mcp_server_definition.py`).
- Preregistration: PASS only if the three runs reproduce at the auditor's own SHA, the MCP delta shows no behaviour change outside recorded corrections, and the PROD-Q skips stay platform-only. Any FIX row or unexplained red is FAIL.
- Inputs: the tables above, the FRZ-TEN rows of `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, the AFS-W2-09, AFS-W3-18 and AFS-W5-01 records.
- Commands (each once, no xdist):
  - `uv run --extra mcp pytest -q --basetemp .tmp/pt/w6-06/a tests/qualification/tenant_x/test_*.py` (about 70 s)
  - `uv run --extra mcp pytest -q --basetemp .tmp/pt/w6-06/b tests/qualification/mcp_server_x/test_*.py` (about 5 min)
  - `uv run --extra mcp pytest -q --basetemp .tmp/pt/w6-06/c tests/qualification/prod_q/test_prod_q_p0_*.py` (about 2 min)
- Output: verdict record under `docs/project/maintainers/qualification/` naming the auditor session and SHA.

## Defects found

None new. No product, `scripts/` or `.github/` change.
