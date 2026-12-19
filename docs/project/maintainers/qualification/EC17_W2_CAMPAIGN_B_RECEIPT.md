# EC-17 / R17 W2-W3 and Campaign B receipt (mandate M-003)

Recorded 2026-12-09. Probe revision: `development` `3df4f2851` (includes #1312 and #1313); probe command hashes equal the preregistered hashes of `EC17_EVIDENCE_RECEIPT.md` / `eqo_closure/runs/*/RUN_MANIFEST.json` (`matches_preregistration` true in every run). Product change: this PR (section Fix). Not an independent audit; certifies nothing. Historical verdicts (WB01 FAIL, WB02 FAIL, WB03 FAIL, WB04 BLOCKED, WB05 BLOCKED, WB06 FAIL, WB07 FAIL, WB08 BLOCKED, WB09 FAIL, WB10 FAIL, WB11 FAIL, WB12 BLOCKED; `runs/ec17/EC17_RECORD.md`) are unchanged. Prior receipts are evidence, not rediscovered. Runner: `scripts/qualification/ec_evidence_reuse.py run --only <ID>`, one probe per process.

## W2 items (13)

| Item | Result at `3df4f2851` | State |
|---|---|---|
| W2-01 | 171 passed (X3 OTLP failures gone) | met for tested scope; OD-031 A4-031 residual below |
| W2-02 | 20 passed | met; WL-K1-B-04 hardened by the new AST gate (Fix) |
| W2-03 | 98 passed | met |
| W2-04 | 196 passed | met |
| W2-05 | 54 passed | met |
| W2-06 | 36 passed, 2 skipped | met |
| W2-07 | 39 passed | met |
| W2-08 | not run this session (command ~970 s, over the tool limit; WB01 is its first file) | BLOCKED: not run |
| W2-09 | 18 passed | tested part met; WL-K1-A-05 and A-07 open (below) |
| W2-10 | 21 passed (A4-007 closed by #1312) | met |
| W2-11 | 16 passed | tested part met; WL-K1-C-03/04 supply residuals open |
| W2-12 | 15 passed | tested part met; same residuals as W2-09/11 |
| W2-13 | 3 passed | BLOCKED: A4-040 (ARCH-FREEZE), WL-K3-02 had no implementation commit |

## Work areas WB01-WB12

| Area | Result | Historical verdict kept |
|---|---|---|
| WB01 | not run this session (~530 s) | FAIL |
| WB02 | 74 passed, 1 skipped | FAIL |
| WB03 | 39 passed | FAIL |
| WB04 | not run this session | BLOCKED |
| WB05 | not run this session | BLOCKED |
| WB06 | not run this session | FAIL |
| WB07 | 57 passed, 1 skipped | FAIL |
| WB08 | 44 passed | BLOCKED |
| WB09 | 77 passed | FAIL |
| WB10 | exit 1: 3 failed (`test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`), 69 passed: blocker X1 stays | FAIL |
| WB11 | not run this session (compat_x gates changed by Fix; X2 open) | FAIL |
| WB12 | 33 passed, 1 skipped | BLOCKED |

## Findings (51)

State: `MET` = product change present and covered by a passing probe or test at the revision above; `BLOCKED` = exact blocker.

| Area | Finding | State | Evidence or exact blocker |
|---|---|---|---|
| WB01 | A1-021, A5-003, A7-030 | BLOCKED | audit and process findings: need WB01 rerun (not run) and independent audit (X5) |
| WB01 | A4-015 | MET | no `RuntimeContext` construction in `agents/`; W2-01 pass |
| WB01 | A4-044 | MET | `test_fc1_host_task_routing_posture.py` in W2-01 |
| WB02 | A4-006 | MET | `check_runtime_event_tenant_propagation.py` targets `uaep_executor.py`: OK; WB02 pass |
| WB02 | A4-027 | MET (serving) | verified principal tenant bound on authenticated serving routes; lab/poc request models keep default `lab` on non-strict surfaces: BLOCKED residual (decision) |
| WB02 | A7-009, A7-028, A7-031, A8-006 | BLOCKED | N/A and skip dispositions plus domain hub rules: audit-owned (X5); WB02 itself passes |
| WB03 | A3-027 | MET | `test_skill_execution_pinning_wiring_store_precedence.py` (W2-04 pass) |
| WB03 | A4-026 | MET | verifier factory fails closed on unset or unknown mode; intake requires a verifier; WB03 pass |
| WB03 | A4-031 | BLOCKED | OD-031=A open: `uaep_executor.py` skips context assembly when engine or adapter is absent; fail-closed was not authorized (EQO unlock packet) |
| WB03 | A4-037 | MET | `test_od_037_guard_human_decision_persistence.py`; WB03 pass |
| WB04 | A2-047, A5-015, A7-013 | BLOCKED | WB04 not run this session; prior `EC17_EVIDENCE_RUNS.md`: A2-047 15 nodes and A7-013 gates ran, A5-015 ENT-AUDIT FULL BLOCKED (tenant_x current-head gates) |
| WB05 | A2-009 | MET | no `integrations._shared` import in `agents/` or `applications/`; W2-03 pass |
| WB05 | A3-011 | MET | `git grep hasattr -- intergrax/rag` empty |
| WB05 | A4-007 | MET | #1312; 44 passed (EC24 receipt), W2-10 21 passed |
| WB05 | A4-020 | MET | `test_rw_bnd05_provider_switch_gate.py` in W2-03 |
| WB05 | A7-021 | BLOCKED | WB05 not run this session |
| WB06 | A4-025, A4-042, A5-002 | BLOCKED | WB06 not run this session (config_x, globals, stream-guard tests ran in `EC17_EVIDENCE_RUNS.md`) |
| WB07 | A2-043, A2-049 | MET | WB07 pass |
| WB07 | A4-034, A4-045 | BLOCKED | WB07 passes; A4-034 dormant duplicate retry budgets (`contracts/retry_budget.py`, `runtime/reliability/step_retry_budget.py`, `runtime/resilience/local_provider_retry_budget.py`) and A4-045 vocabularies are consolidation work, not fixed here |
| WB09 | A2-027 | MET | WB09 pass (77) |
| WB09 | A4-040 | BLOCKED | external blocker: ARCH-FREEZE holds the direct `uvicorn.run`; not fixed |
| WB10 | A2-019, A2-030, A5-012 | BLOCKED | WB10 fails 3 replay gates (X1) |
| WB11 | A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A6-007, A7-003, A7-007, A7-037 | BLOCKED | WB11 not run this session (X2: 5 unclassified candidates in `compat_x`); skip-marker and audit findings need the independent audit |
| WB12 | A2-031, A3-019, A5-010 | BLOCKED | WB12 passes, but audit-type dispositions (row-level replay, DUP-X reexamination) need X5 |
| WB12 | A4-039 | BLOCKED | two `ProofReceipt` models remain (`contracts/execution_evidence/receipt.py`, `proofs/receipts/contracts.py`); merging them is a wide contract change |
| WB12 | A4-047 | BLOCKED | scenario contract owners: design decision |
| WB12 | A8-020 | MET (scope half) | Fix below; BLOCKED (receipt identity half): `_derive_receipt_id` is locked as not tenant-scoped by `test_compression_receipt_identity_scopes_tenant_attribution` pending a contract decision |

Counts: findings MET 15 (A4-015, A4-044, A4-006, A4-027, A3-027, A4-026, A4-037, A2-009, A3-011, A4-007, A4-020, A2-027, A8-020 scope half, A2-043, A2-049), BLOCKED 36 (including A4-040, A4-034, A4-045). W2 items: W2-01..07 and W2-10 met by probe, W2-09/11/12 tested parts met with open residuals, W2-08 not run, W2-13 BLOCKED. EC-17 is not accepted.

## Open residuals named by the W2 items

| Residual | Where |
|---|---|
| WL-K1-A-05 (Q-RC-01) | SQLite/PostgreSQL schedule stores do not implement `UncertainScheduleSource` (`runtime/long_running/uncertain_reconciler.py`) |
| WL-K1-A-07 (Q-RC-03) | `BackgroundActiveWorkController` not wired into any product host; `QueueWorkerWiring.active_work_sources` unused |
| WL-K1-C-03/04 | strict-root supply residuals not investigated |
| WL-K1-B-04 | `scripts/maintenance/check_intergrax_no_applications_imports.py` is regex-only and is an input of the ARCH-FREEZE manifest, so it is not edited; the new AST test covers the gap |

## Fix (this PR)

| Change | Tests |
|---|---|
| A8-020: `from_langchain_document` requires `bound_tenant_id`; accepts `bound_namespace` and `bound_workspace_id`; metadata namespace or workspace that is present without an equal bound value fails closed; `from_legacy_rag_hit` forwards all three | `tests/unit/compat/langchain/test_documents.py` and `test_wf_campaign_b_tenant_bridge.py`: 50 passed; `tests/unit/rag/document_loaders/test_legacy_runtime_document_tenant_scope.py` plus the new AST gate: 11 passed (run in separate processes because `test_documents.py` reloads the module) |
| WL-K1-B-04: new `tests/unit/runtime/architecture/test_ec17_lower_layer_no_tier3_imports_ast.py` (static, `import_module`, `__import__`, `from intergrax import applications`; positive, negative and lookalike cases; scans the gate's roots, currently clean) | included above |

Campaign B probe `pp_ten.py` NT-11a/b exercises the changed signature; it skips outside a `/_wt/` path and was not run here.

## Method notes

Probe loops longer than 180 s were moved to the background by the harness. The first worktree was removed during the session and the run restarted at `3df4f2851`; earlier results at `35be4d7dc` (W2-01..13 pass) are not retained.

## Second pass (probe revision `e0b9cecd7`, the parent of #1314)

Probes ran one commit before #1314 merged; #1314 changed only the LangChain bridge, its tests and this receipt, so no probed area here is affected. Preregistered command hashes matched. Probes: W2-08 131 passed, 1 skipped (one runner process, 379 s); WB01 37 passed, 1 skipped; WB04 13 passed; WB05 first run 2 failed, 21 passed; WB06 32 passed; WB11 69 passed (X2 `compat_x` candidates no longer fail).

| Item | Result | State |
|---|---|---|
| W2-08 | pass | met |
| WB01 | pass | A4-015 and A4-044 stay MET; A1-021, A5-003, A7-030 stay BLOCKED (audit-type) |
| WB04 | pass | A2-047 and A7-013 MET (gates pass); A5-015 stays BLOCKED (ENT-AUDIT FULL, X5) |
| WB05 | 2 regressions from recent merges, fixed below; the 29-test rerun (the two gate files plus Legal wiring and queue wiring tests) passes | A7-021 MET |
| WB06 | pass | A4-025, A4-042, A5-002 MET; ambient `os.environ` reads in `intergrax/runtime` (28 sites) are not removed |
| WB11 | pass | gates pass; findings A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A6-007, A7-003, A7-007, A7-037 stay BLOCKED where they are audit or skip-marker dispositions (X5) |

Fixes: `applications/legal_application/host/wiring.py` no longer imports `intergrax.integrations._shared` (closed-list gate `test_nt_bnd_05_2`); it takes the operator notification binding from `build_profile_from_env()`. `intergrax/agent_distribution/admin_service.py` docstring no longer contains the text `from applications`, which the Tier-0 import gate matched (`test_ebh5_rpl_g_tier0_no_agents_import_applications`).

Finding count after this pass: A4-025, A4-042, A5-002, A7-021, A2-047, A7-013 move to MET, so MET 21 and BLOCKED 30. WB10 (X1) and the residuals above are unchanged; W2 items: W2-01..08 and W2-10 met by probe.
