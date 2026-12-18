# EDER independent reviewer receipts: D-0473 and D-0573 (AFS-W2-03)

| Field | Value |
| --- | --- |
| **Date** | 2026-12-18 |
| **Reviewer session** | `local_11da1461-1388-444e-977b-5f04f703d652`. This session did not edit `register.jsonl`, `partial_inventory.jsonl` or `severity_rating_log.jsonl`, and is not the register editor or the executor of PR #2175. |
| **Review SHA** | development HEAD `a7bf9ebdb3d0d8773515d50eaf91bdccba8338ca` |
| **Ruling record** | `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` (#2174, sha256 `1d59a49c8e982ea9a95d6b526ace18ef4235a54de96199a089facdb559aee095`), sections EDER-D-0473 and EDER-D-0573 |
| **Executor evidence reviewed** | `EDER_RESIDUAL_APPLICATION_EVIDENCE_AFS_W2_03.md` on PR #2175, branch head `16ab6ce13a81cd3cc33a4118978f62ad88817dbc` (open; not merged at review time) |
| **Specification** | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |

Product tree identity: `git diff --stat bcb445293091656b47c22d6589b23398c0c23666 a7bf9ebdb3d0 -- intergrax agents applications tests/unit/applications` is empty. The review SHA therefore has the G2 product tree for the files reviewed.

## 1. EDER-D-0473 (AW-7C status text): receipt

| # | Check (ruling) | Finding at `a7bf9ebdb3d0` | Result |
| --- | --- | --- | --- |
| 1 | Roadmap `:2101`-`:2105`: AW-7C chain rows CLOSED; the AW-7C row names `2fab207f3e850f1b339523587a19906ea1e9b292` | `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (sha256 `889c61863d34e50c63dbce4f4349fd53702866a26c7082c03a1dcb453c7575cd`). Rows: `:2101` AW-7C-P2..CERT "SUBSUMED — LINEAGE ONLY" (folded into CLOSURE-R1 and the final parent cert at `2fab207f`), `:2102` AW-7C-CLOSURE-R1 CLOSED, `:2103` AW-7C-CLOSURE-R1-R1 CLOSED, `:2104` AW-7C-CLOSURE-R1-PARENT-RECERT CLOSED, `:2105` AW-7C "CLOSED / independently accepted", "Final parent-cert HEAD: `2fab207f3e850f1b339523587a19906ea1e9b292`". The preceding rows `:2099` P0-3B and `:2100` P1-ARCH are also CLOSED. | PASS |
| 2 | Line 3 of `AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md`: the status-owner note makes the roadmap row the owner and supersedes READY FOR AUDIT | The file has sha256 `ad000252d2a149d6e0aba2b82cf60e089e3909cd0b17841fab74f58f1fd398a6`. Line 3 reads "the stage status is owned by the `AW-7C` row of the completion roadmap: `[x] CLOSED` @ `2fab207f…`". The same line says the status lines below that read `CURRENT`, `READY FOR AUDIT`, `BLOCKED` "are the historical state at submission and are superseded". | PASS |
| 3 | `git merge-base --is-ancestor 2fab207f <SHA>` | `git merge-base --is-ancestor 2fab207f3e850f1b339523587a19906ea1e9b292 a7bf9ebdb3d0d8773515d50eaf91bdccba8338ca`: exit 0 | PASS |
| 4 | Only stale status text with impact NONE remains | The `READY FOR AUDIT` lines that remain (for example `:31`, `:56`, `:64`, `:880`, `:1103`) and the line 5 "AW-7C CURRENT" verdict are historical text covered by the line 3 note. No script, gate or product path reads the document's status: `grep -rln AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION scripts intergrax governance tests .github` (excluding tickets) matches only `tests/qualification/roadmap_replay_x/_historical_rows.py`. That file holds a copy of the roadmap row text with the link, which reads CLOSED, not the document's status. Impact NONE. | PASS |

**D-0473 receipt: PASS.** The remainder is stale historical status text in the AW-7C document. The roadmap `AW-7C` row is the status owner. Readers must follow the line 3 note, which is the residual limitation the ruling accepts.

## 2. EDER-D-0573 (R-P8-01): verification of the executor's claim

What is decided (WP12-Q16, `arch_freeze_program/WP12_OPEN_QUESTIONS.md:24`): is MCP identity fail-open (R-P8-01) or already fail-closed (MRC-1)? The B-1 check X-A8-022 decides. R-P8-01 closes only after X-A8-022 reads NOT_REPRODUCED and an independent audit (`RW_PLAN_v19.md:1010`). The bound test is NT-ROW-074 (`RW_PLAN_v19.md:572`): "an MCP host mounted without harness auth refuses a client-asserted tenant".

### 2.1 Code review (at the review SHA, equal to G2 for these files)

- `intergrax/applications/_shared/mcp_identity_mode.py:28`: `DEFAULT_MCP_IDENTITY_MODE = McpIdentityMode.HARNESS_BOUND`. `coerce_mcp_identity_mode(None)` returns that default (`:33`-`:36`).
- `intergrax/applications/_shared/mcp_harness_principal.py`:
  - `resolve_mcp_caller_principal` raises `MCP_PRINCIPAL_REQUIRED` in `HARNESS_BOUND` whenever no verified principal resolves. It does so with or without an HTTP request, and whatever the value of `fails_closed`.
  - Outside `HARNESS_BOUND` it still raises when harness auth can verify a caller.
  - `LOCAL_DEV_EXPLICIT` without auth admits only in-process and loopback clients (`_enforce_local_dev_admission`).
- `resolve_mcp_run_agent_identity`: with a principal, client-asserted tenant and user are assertions only, and a conflict is refused (`MCP_TENANT_ASSERTION_CONFLICT`). The assertion-only branch is reachable only in `LOCAL_DEV_EXPLICIT`, and is refused there too when `fails_closed`.
- `assert_mcp_identity_composition` (`:42`-`:59`, as the executor cites): with `fails_closed`, it refuses composition in `LOCAL_DEV_EXPLICIT` or without harness auth that can verify a caller. `fails_closed` defaults to `False` (`mcp_application_server.py:70`). The executor's caveat is confirmed: the composition guard is opt-in. The default request-time path does not depend on it, because `HARNESS_BOUND` refuses an unverified caller on its own.
- No product composition opts into `LOCAL_DEV_EXPLICIT`. `grep -rn LOCAL_DEV_EXPLICIT intergrax agents applications --include=*.py` outside the two defining modules finds only a docstring (`mcp_nexus_server.py:80`) and the warning log emitted on opt-in (`mcp_server_engine.py:246`-`:248`).

### 2.2 Run (preregistered: expect 5 passed, 0 failed; any failure means FAIL)

`uv run --extra mcp python -m pytest -q --basetemp .tmp/pt/audit-w2-03 tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py` at `a7bf9ebdb3d0`: **5 passed** (07a-07e), exit 0, 15.02 s. This matches the executor's result at G2 and is consistent with the W6-06 profile F run (27 passed, `AFS_W6_06_INDEPENDENT_VERDICT.md:48`).

`test_ten_07a` shows the X-A8-022 behaviour directly. It covers a default server composed without harness auth and without `fails_closed`. A client-asserted tenant (`tenant_id="victim"`) is refused with `MCP_PRINCIPAL_REQUIRED`, and the host is never executed.

### 2.3 Verdict

**R-P8-01: NOT_REPRODUCED at G2 (independently confirmed). X-A8-022 reads NOT_REPRODUCED.** MCP identity is fail-closed by default. An MCP host mounted without harness auth refuses a client-asserted tenant before execution. This receipt is the independent reviewer receipt that names R-P8-01, as the ruling requires. With the executor's X-A8-022 record (PR #2175), the D-0573 clearing condition is met once #2175 is merged.

Limits, not blocking:

1. The fail-open path still exists as an explicit, logged developer opt-in (`LOCAL_DEV_EXPLICIT` with `fails_closed=False`), restricted to in-process and loopback clients. That is the documented mode, not R-P8-01.
2. A loopback check cannot tell a same-host reverse proxy from a local client. If `LOCAL_DEV_EXPLICIT` were ever deployed behind such a proxy, remote callers would be admitted. No product composition does this. Recorded as observation DFC-W2-03-R1 (LOW), no repair asked.
3. The composition guard stays opt-in (`fails_closed=False` default), per the draft RW decision Q-TEN-08 cited by the executor.
4. Stability under repetition was not established (single run).

## 3. Non-claims

This record makes no edit to any register row, severity log, partial inventory or ruling. It changes no product code and decides nothing on AFS-W2-03 readiness. The register edits stay with the application PR #2175.
