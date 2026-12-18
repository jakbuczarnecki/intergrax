# EDER residual application evidence (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).

This note records the application of `OPERATOR_DELEGATED_RULINGS_2026-12-18_EDER_RESIDUAL.md` (PR #2174) to `register.jsonl`, `partial_inventory.jsonl` and `severity_rating_log.jsonl`, and the agent-task evidence for D-0576 and D-0573. Base: development at `a7bf9ebdb3d0d8773515d50eaf91bdccba8338ca`. G2: `bcb445293091656b47c22d6589b23398c0c23666`. The rulings take effect on the Operator's ratification of the ruling record; nothing here is an independent verdict.

## D-0576 (R-P7-02, three MCP test files): result

Files (named by the ruling record): `tests/unit/applications/test_mcp_surface_opt_in.py`, `tests/unit/applications/test_mcp_surface_opt_in_runtime.py`, `tests/unit/applications/test_mcp_catalog_e2e_hung_server_qualification.py`.

Environment: detached worktree at G2 (`HEAD` verified `bcb445293091656b47c22d6589b23398c0c23666`), `uv sync --frozen --extra dev-ci --extra dev-ci-rag`; no xdist; the worktree was removed after the runs.

| Run | Command (worktree path abbreviated) | Exit | Result | Log sha256 |
|---|---|---|---|---|
| 1, without the `mcp` extra (brief command) | `uv --directory <G2 worktree> run python -m pytest <3 files> -q --tb=line --basetemp .tmp/pt/w203-d0576` | 1 | 15 passed, 1 skipped, 1 failed | `e33984d3a918e4c0b3dcf8628cde61ced364528ac76c706ae39b14b93a1d1c2d` (`evidence_afs_w2_03_residual/d0576_run_without_mcp_extra.log`) |
| 2, with the `mcp` extra (the ruling record and the row condition require it) | `uv --directory <G2 worktree> run --frozen --link-mode=copy --extra dev-ci --extra dev-ci-rag --extra mcp python -m pytest <3 files> -q --tb=line --basetemp .tmp/pt/w203-d0576b` | 0 | 32 passed, 0 failed, 0 skipped (213.85 s) | `0b3de924385116a1cd8607a1c45c44765e10d694316faf7aad916eafc03b7d8c` (`evidence_afs_w2_03_residual/d0576_run_with_mcp_extra.log`) |

Run 1 failed only on `test_mcp_enabled_factory_mounts_mcp_route_when_available` with `MCPDependencyError ... Install Intergrax-ai[mcp]` and skipped on `could not import 'fastmcp'`: an environment cause (extra missing), the same pattern recorded in `AFS_W3_22_KR07_KR23_FOLLOWUP.md:58-:69`. It is kept for honesty and is not the closing run. Run 2 is the run the row condition names ("run with the mcp extra at the freeze pin and pass ... included in the selection"); the three files are all in the selection, equal to the 32 passed of KR-23 at `b7b6dce70`, now at G2.

Outcome: the row condition is met; D-0576 is CLOSED_VERIFIED at G2 and its PARTIAL marker is cleared. No product defect was found.

## D-0573 (R-P8-01): X-A8-022 check at G2 and verdict

What X-A8-022 asks (in-tree): `arch_freeze_program/WP12_OPEN_QUESTIONS.md:24` (WP12-Q16): "Is MCP identity fail-open (R-P8-01) or already fail-closed (MRC-1)? The B-1 check X-A8-022 (R06) decides." R-P8-01 "closes only after B-1 X-A8-022 (NOT_REPRODUCED at B) and an independent audit" (`arch_freeze_program/rw_plan_binding_record/RW_PLAN_v21.md:1037`; v19:1010). The bound test is NT-ROW-074 (`RW_PLAN_v21.md:598`).

Evidence at G2 (the product tree on development equals G2, `arch_freeze_program/AFS_W6_09_TREE_IDENTITY_PROBE.md`; line numbers are those of `intergrax/` at G2):

- `intergrax/applications/_shared/mcp_harness_principal.py:42-59`: `assert_mcp_identity_composition` raises `McpIdentityCompositionError` when `fails_closed` and the mode is `LOCAL_DEV_EXPLICIT` or no harness auth can verify a caller (`_harness_auth_requires_principal`, `:108`).
- Composition sites call it: `intergrax/applications/_shared/mcp_application_server.py:75`, `mcp_server_engine.py:234`, `mcp_nexus_server.py:291`, `mcp_catalog_tools.py:63`.
- `tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py`: `test_ten_07a` (default mode refuses an asserted tenant with `MCP_PRINCIPAL_REQUIRED`, host never executed), `07b`, `07c` (fails_closed composition refused), `07d` (assertion branch refused when fails_closed), `07e` (conflicting assertion refused). Run at G2 with the `mcp` extra: 5 passed, exit 0, `evidence_afs_w2_03_residual/d0573_x_a8_022_test_run.log` sha256 `011e2d34441512337e7530d00c69a0cc6c67cba84e465f095d878086e3cab556`, command `uv --directory <G2 worktree> run --frozen --link-mode=copy --extra dev-ci --extra dev-ci-rag --extra mcp python -m pytest tests/unit/applications/test_rw_tenant_mcp_client_asserted_tenant.py -q --tb=line --basetemp .tmp/pt/w203-d0573`.
- Independent W6-06 verdict at G2 already ran this file inside profile F (27 passed) and passed the MCP-SERVER-X delta (`arch_freeze_program/w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md:12`, `:48`); it does not name R-P8-01 or X-A8-022.

Executor verdict: **R-P8-01 NOT_REPRODUCED at G2** (MCP identity is fail-closed through the typed composition guard and the principal-required refusal). Stated limits: (1) this is the executor's check, not an independent audit; (2) the composition guard is opt-in, `fails_closed` defaults to `False` at `mcp_application_server.py:70`, and the draft RW decision is to keep that default and add the guard (`RW_PLAN_v21.md:1122`, Q-TEN-08); the request-time refusal in `07a` holds in the default mode; (3) X-A8-022 as a B-1 run (R06) replayed by PT-B01/PT-B1W/PT-BA is not in the tree at G2 beyond this check.

Because the ruling record requires an independent reviewer receipt (or an auditor addendum to the W6-06 verdict) that names R-P8-01 explicitly, D-0573 stays PARTIAL. Evidence is prepared; the independent verdict is not made here.

## D-0473 (AW-7C status text): independent reviewer checklist

D-0473 is not closed. The independent reviewer (a review-run session that did not edit the register or this note) must check, on a named SHA, and return a receipt with that SHA:

1. `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` lines 2101-2105: the AW-7C chain rows (AW-7C-P2..CERT subsumed, AW-7C-CLOSURE-R1, AW-7C-CLOSURE-R1-R1, AW-7C-CLOSURE-R1-PARENT-RECERT, AW-7C) read CLOSED or independently accepted, and the AW-7C row names the final parent-cert HEAD `2fab207f3e850f1b339523587a19906ea1e9b292`.
2. `docs/project/maintainers/qualification/AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md` line 3: the status-owner note makes the roadmap AW-7C row the status owner and says its `READY FOR AUDIT`, `CURRENT`, `BLOCKED` lines are superseded.
3. `git merge-base --is-ancestor 2fab207f3e850f1b339523587a19906ea1e9b292 <SHA>` is true.
4. The remainder is only stale historical status text with impact NONE (no `READY FOR AUDIT` line left that contradicts the roadmap without the line-3 note).
5. The receipt is from a session distinct from the register editor. If any check disagrees, D-0473 stays PARTIAL.

## Applied changes

| Row | Change |
|---|---|
| D-0023, D-0344, D-0364, D-0460 | authored closure condition from the record, bound to AFS-W7-17 (`canonical_refs`, lifecycle PLANNED); stay PARTIAL |
| D-0024 | closure condition bound to AFS-W7-17 with D-0023; stays SUPERSEDED and PARTIAL |
| D-0177 | severity HIGH, OWNER_RATED, log line; bound to AFS-W7-04 (condition unchanged); stays PARTIAL |
| D-0393 | severity LOW, OWNER_RATED, log line; bound to AFS-W7-17; stays PARTIAL |
| D-0473 | closure condition names the receipt; documentation limitation recorded; stays PARTIAL |
| D-0573 | closure condition names the receipt and this note; stays PARTIAL |
| D-0576 | CLOSED_VERIFIED at G2; PARTIAL cleared |
| D-0578 | CLOSED_VERIFIED, closing evidence cited; PARTIAL cleared |
| D-0264, D-0595, D-0567 | unchanged (rulings keep the authored binding) |

D-0344 closure-condition wording is corrected as the record requires: 03/04/05/08 are not confirmed as accepted; the condition requires the reviewer to confirm that their status in the register matches the direction record.

## Closure by independent receipts (follow-up)

The independent reviewer receipts are in `EDER_INDEPENDENT_REVIEWER_RECEIPTS_AFS_W2_03.md` (PR #2177, review SHA `a7bf9ebdb3d0d8773515d50eaf91bdccba8338ca`): D-0473 PASS, and D-0573 R-P8-01 NOT_REPRODUCED at G2 (independently confirmed, X-A8-022 NOT_REPRODUCED). With the evidence above (PR #2175), D-0473 and D-0573 are CLOSED_VERIFIED and their PARTIAL markers are cleared. The receipt's LOW observation DFC-W2-03-R1 is recorded as DF-039 and is non-blocking.

## Counts

PARTIAL (partial_inventory): 14 before the application, 12 after #2175, 10 now. Cleared: D-0578, D-0576, D-0473, D-0573. Still PARTIAL, each bound to a named task that depends on AFS-W6-11: AFS-W7-17 D-0023, D-0024, D-0344, D-0364, D-0460, D-0393 (6); AFS-W7-04 D-0177 (1); AFS-W6-13 D-0264, D-0595 (2); AFS-W6-11 D-0567 (1). Freeze disposition FIXED 78 to 82 (D-0576, D-0578, D-0473, D-0573). No exception dispositions are issued.

## AFS-W2-03 acceptance status

The Specification allows PARTIAL at this stage only for rows whose sole closing evidence comes from a task depending on AFS-W6-11 (AFS-W6-11, AFS-W6-13, AFS-W7-04, AFS-W7-17), each with an authored closure condition: the 10 remaining PARTIAL rows meet that form. The 14 residue rows of the 2026-12-18 record are all dispositioned or bound. AFS-W2-03 is nevertheless NOT MET as a whole: `eder_freeze_counters` still reports `UNDISPOSED` 572 of 1073 rows and PARTIAL "NOT_ESTABLISHED" (698 rows not assessed in `partial_inventory.jsonl`), and final PARTIAL = 0 is verified at AFS-W7-10.
