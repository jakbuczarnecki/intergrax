# K1-E lane plan: EQO-A product nodes

> Intended path: `agent-env/plans/af-close/K1-E.md`. This file is at the plan-mode path because plan mode allowed no
> other write. The orchestrator may copy it there. Planning only: nothing run, edited or committed.

## 1. Context and conclusion

AF-CLOSE closes ARCH-FREEZE. Master plan section 5 K1-E says each EQO-A product node runs in the lane that owns its
write set, PT-WA first. WORKLIST adds: "K1-E rows add no writer".

- **K1-E keeps no product writer.** It keeps two read-only replay batches (R1, R2) and the ECF aliases (E-14..17).
- Open product or gate work belongs to other lanes. Four items are in no accepted sibling plan (section 4).
- Basis: HEAD `aabd3925c`. WORKLIST was read at `646e63953`. The only diff since in `intergrax agents applications
  scripts tests` is K0.1 (`runtime/nexus/tools/invoker.py` plus 11 test files), so its states still hold.
- Evidence is static (code, git, plans). No test was run. "Landed" does not mean qualified.

## 2. Node table

| Node (WL row) | State on `aabd3925c` | Evidence | Write set | Owner lane |
|---|---|---|---|---|
| PT-WA 043-G (E-07) | landed, unqualified | `502b1a36b`, `7fbb93dce`, `5c15b55cd`, `145b49bad` on HEAD; K1-B plan finds no real runtime-to-applications import | evidence only | K1-B (B0, B3) |
| PT-WB 043-H (E-08) | landed, **two RW negatives reported red** | Part G `87fcaf321`; WL-K1-B-09 (NT-BND-05-2, NT-OWN-05-1), cause unknown | evidence only; fix paths unknown | K1-B |
| FC-1 043-A (E-01) | landed, unqualified | WORKLIST; `test_fc1_*` present | evidence only | K1-A |
| FC-2 043-B (E-02) | landed, unqualified | `test_fc2_*` present; PRD-03 is a Path B exception | evidence only | K1-A |
| FC-3 043-C (E-03) | landed, unqualified | `test_fc3_*` present | evidence only | K1-D |
| FC-4 043-D (E-04) | landed, unqualified | skill pin and KV durability tests present | evidence only | K1-D |
| 043-E capacity (E-05) | landed, unqualified | `test_fc2_capacity_fail_closed.py` present; ticket `quality_gate` | evidence only | K3 |
| 043-F CONFIG-X scan (E-06) | **open** | ticket `draft`, no approval; plan says measurement F-A2 not run, needed before approval | `tests/qualification/config_x/_config_x_semantic_production_scan.py` (edit), `test_config_x_fc3_vendor_slug_defaults.py` (new) | K1-F |
| WD 043-I (E-09) | landed, unqualified | four `ent_audit_x/unit/test_wd_*` present | evidence only | K3 |
| WF 043-J E2 + owner batch (E-10) | **open, blocked** | Campaign B-1 not confirmed; `e4857f515` not on HEAD; `test_wf_fail_closed.py` absent | `intergrax/runtime/execution/runtime.py`, owner-batch paths unknown | K1-A, **not in its plan** |
| WF part 1, E3, E4 (E-11) | landed, unqualified; residuals in section 3 | `2c6d7af1a`, `4179af496`, `92f284869` on HEAD; three `test_wf_*` tenant files present | evidence only | K1-C |
| ENT-AUDIT Part E 043-M (E-12) | landed, ticket `in_progress` | baseline promotion excluded; `enterprise_audit` is ACT-N11 sensitive | evidence and ticket closure | K3 |
| 043-N (E-13) | landed, unqualified | ticket `quality_gate`; test in `test_fc1_harness_strict_persistence_wiring.py` | evidence only | K1-A |
| ECF OD-FC3 / FC1R / SERVE / DYN (E-14..17) | **unverifiable** | item texts not on disk; K0.3 addendum changes only the target branch to `development` | unknown | alias, K1-E |
| D08 046-D | landed (docs), excluded | `f026d4c3c`, `1289c9ee4`, `552bcdcbc` | none | none (bookkeeping K4) |
| E05 044-F | code landed, excluded | `00c5da6b8` .. `f44323f61` on HEAD; NODE_LEDGER stale | none | K4 |
| T01 065-A / 073-E (K1-C-08) | verify, ticket `in_progress` | held-outs NT-04b, NT-07, NT-15e; NT-02 alpha FAIL expected | `tests/unit/campaign_b/_pt_t01_matrix.py`; product unknown | K1-C, **not in its plan** (K1-F-15 triages 2 gate failures; K3-11 has A4-006) |
| G01 046-H (K3-06) | open | ticket `plan_pending`; partial `6976660bd` only on `ec/agent-registry` | `scripts/maintenance/check_agent_registry_bypass.py` and gates, gate tests | K3 |
| G02 046-G (K3-08) | open | ticket `draft` | `tests/qualification/**`, `scripts/maintenance/**` (est.) | K3 |

## 3. E3/E4 confirmation (K0.4 ruling 6)

**E3 and E4 product code and negative tests are landed.** `WF_E2_E4_STATUS.md`, `PLAN_T-IGX-043-J.md` and the EC7
wording that WORKLIST cites are stale (K4). I found no Campaign B-1 record that names E2-E4. This is presence, not a
passing run: R2 supplies that.

- E3: `compat/langchain/documents.py` requires `metadata.tenant_id` and refuses a mismatch with `bound_tenant_id`.
  `bound_tenant_id` is optional; without it the document's own tenant is accepted. Callers not traced.
- E4: `ExperimentSession` requires a tenant and passes it on `get`, `link_run`, `set_decision`. Experiment routes in
  `intergrax/debug/router.py` pass the resolved tenant.
- Residual 1: `SQLiteExperimentStore` treats `tenant_id=None` as unscoped, and `intergrax/debug/cli.py:101,108,119,135`
  calls list, get, decide and link-run that way.
- Residual 2: `router.py` falls back to the literal tenant `"default"` when no principal exists and neither auth nor
  tenant authority is required. K1-C's plan does not name this file in its FRZ-TEN-10 work.
- Under DP-33 (reachability first, fix only if reachable), K1-C should disposition both. K1-E edits neither.

## 4. Gaps for the orchestrator at GO

| # | Gap | Recommendation |
|---|---|---|
| G1 | E-10 is assigned to K1-A; the K1-A plan has no batch for it | Add to K1-A, after B1-B7: first a read-only step where B-1 names a fail-closed violation for E2 and the owner-batch rows are listed. Code only if one is named, under 043-J plan rev 2 with a new approval. Otherwise record E2 as no-op. Rows (rw_plan): BND-06, OWN-02, PLG-01/02/06/07, PRD-08, TEN-01; the matrix reads PASS, so GA.2 decides which reopen |
| G2 | WL-K1-B-09: K1-B B0 only records failures; no batch fixes them | Add a K1-B fix batch right after B0, ticket 078+, same two test files as acceptance, FRZ-BND-05 and OWN-05 |
| G3 | PT-T01 has no K1-C batch; NT-04b/07 point to missing T-IGX-051-J | Add a K1-C batch after B5 with the new 078+ ticket (ruling 10); NT-15e stays on 043-J |
| G4 | E4 residuals are in no plan | Add to K1-C B5: reachability check, then fix or record |

Not checkable: K1-D, K1-F and K3 plans were not in `agent-env/plans/af-close/` when this was written. Before their
`GO`: K1-F must carry 043-F; K3 must carry 046-H, 046-G, T-IGX-043-M closure; K3-06 precedes K3-05.

## 5. Batches K1-E keeps

Both are evidence only. WORKLIST names another `exec` lane for each row; since no path is written, one lane running
them saves pytest slots and avoids repeats (question 4). The exec lane still owns any fix.

**Ticket draft** (one for both, next free `T-IGX-<N>-A`, N >= 078, verified on origin): "AF-CLOSE K1-E: EQO-A
product node replay". Write set: `.tmp/proof/<ticket>/<run>/`, `.tmp/session/arch-freeze/close/status/K1-E.json`,
the ticket and its plan. No `intergrax/`, `agents/`, `applications/`, `scripts/`, `tests/` edits. A tracked report
file is not planned; K4 takes results from the ticket.

**Common:** run `uv run --frozen pytest <paths> -q --tb=short`, one command per batch, under
`D:/Projekty/_wt/_locks/pytest.lock`, in an assigned worktree at the recorded integration SHA. Below, `U`=`tests/unit`,
`A`=`U/applications`, `AR`=`U/architecture`, `Q`=`tests/qualification`. The file lists come from file names and
ticket history. Before the run, compare each with the test command in `PLAN_T-IGX-043-*.md` and add what is missing.

**Common acceptance:** every row has SHA, command, per-node PASS/FAIL/SKIP and log path. A skip is not a pass. A
failure is recorded and returned to the exec lane; K1-E fixes nothing. No FRZ status changes and no closure claim
(DP-03: independent G6 audit; DP-06: a contradicted PASS counts as BLOCKS).

### R1: FC-1..FC-4, 043-E, 043-I, 043-M, 043-N (E-01..05, E-09, E-12, E-13)

| Row | Paths |
|---|---|
| E-01, E-13 | `A/_shared/test_fc1_harness_strict_persistence_wiring.py`, `AR/test_fc1_router_and_loop_construction_gate.py`, `U/runtime/execution/test_fc1_host_task_routing_posture.py`, `U/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py`, `U/runtime/nexus/test_fc1_nexus_loop_persistence_posture.py` |
| E-02 | `A/test_fc2_{memory_org_session_admission,otlp_composition_fail_closed,queue_worker_fail_closed,sandbox_composition_fail_closed,wiring_posture}.py`, `A/architecture/test_fc2_capacity_ci_posture_not_used_by_product_code.py` |
| E-05 | `U/runtime/capacity/test_fc2_capacity_fail_closed.py` |
| E-03 | `U/integrations/providers/llm_guardrail/test_fc3_guardrail_fail_closed.py`, `U/model_inference/test_fc3_vision_fail_closed.py`, `U/rag/embedding/test_fc3_embedding_selector_fail_closed.py`, `U/rag/vectorstore/test_fc3_vectorstore_selector_fail_closed.py`, `U/runtime/interactions/test_fc3_inbound_verifier_fail_closed.py`, `U/runtime/notifications/test_fc3_notification_selector_fail_closed.py` |
| E-04 | `U/distributed/contracts/test_kv_durability_attestation.py`, `U/distributed/test_{redis,sqlite}_kv_store_durability.py`, `U/skills/test_skill_execution_pinning_{durability_guard,wiring_store_precedence}.py`, `U/skills/test_version_pinning.py` |
| E-09 | `Q/ent_audit_x/unit/test_wd_{changed_since_default_deny,evol_x_tree_mapping,fast_promotion_disclosure,frz_family_attribution}.py` |
| E-12 | `Q/ent_audit_x/unit/test_{manifest_and_exits,changed_since_impact_map,evidence_publication_strict,frz_aud_w402_neg,frz_coverage_matrix_complete,baseline_manifest_digest_promotion,run_qual_wave}.py` |

Brace groups are shorthand; expand them in the actual command. R1 excludes L3 clean-checkout, full-smoke and
adversarial integration runs and all live profiles. For `baseline_manifest_digest_promotion`, promotion itself stays
out of scope: run the test only and write no baseline.

- **FRZ evidence:** EXE-02, PLG-05, PRD-03, PRD-07, REL-07/09/10, SEC-04 (unit level only; K1-C also notes DIM16 S2b
  durability debt), CFG-02/06 (cannot qualify while the matrix cites a removed `ollama` import: K4; also needs 043-F).
- **Depends on:** GA.3 and GO.

### R2: 043-G and 043-H remainder, 043-J part 1 and E3/E4 (E-07, E-08, E-11)

K1-B B0 already replays the seam ledger, closed world, KR-18, integrations leakage, BND-05, OWN-05 and applications
import gates. **R2 does not rerun them**; it cites the B0 report. R2 runs only what B0 does not:

- 043-G: `U/agents/test_wa_agent_import_rule.py`, `U/agents/web_search_qualifier/test_wa_search_provider_injection.py`,
  `A/test_wa_lkw_roster_search_provider.py`, `A/test_wa_wiring_port_inversion.py`,
  `AR/test_wa_contract_relocation_parity.py`, `U/runtime/architecture/test_wa_boundary_inversion_gate.py`
- 043-H: `A/test_wb_{gca_hosted_strict_serving,import_allowlist,llm_resolver_canonical,llm_resolver_delegation,profile_projection_registry,serving_bind_defaults}.py`,
  `U/contracts/test_wb_profile_projection.py`,
  `Q/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py`
- 043-J: `U/compat/langchain/test_wf_campaign_b_tenant_bridge.py`, `U/compat/langchain/test_documents.py`,
  `U/debug/test_wf_debug_tenant_authority.py`, `U/debug/test_experiment_persistence_api.py`,
  `U/experiments/test_wf_experiment_store_tenant.py`, `U/experiments/test_experiment_workflow.py`,
  `A/test_harness_evaluation_wiring.py` (G-09)
- **Extra acceptance:** E-08 is not reported as qualified while WL-K1-B-09 is red. Part G needs the Operator
  ratification on the OP-C batch (ruling 7). E-11 carries the two residuals; passing tests do not close them.
- **FRZ evidence:** BND-04, BND-05, OWN-03, OWN-05, PRD-05; 043-J rows only as far as part 1 and E3/E4 exercise them.
- **Depends on:** GA.3, GO, K1-B B0 result. Run before K1-C B3/B5 change the shared files, or record the later SHA.

### E-14..E-17 (no batch)

Keep as aliases with no writer. Candidates by name only, not confirmed: OD-FC3 to E-03, OD-FC1R to E-13, OD-SERVE
to E-08; OD-DYN has none. The Operator packet cites "existing digests" and a chat packet of 2026-11-26 that is not on
disk. Needed: item text and digest. Do not close them by name match. Gates stay: SCOPE plus product-path go.

## 6. Order

1. GA.3 and GO.
2. **PT-WA first:** K1-B B0, then R2's 043-G files (lane 0 rule; PT-WA code is already on HEAD).
3. R2 remainder, then R1. R1 does not depend on B0 and may go first if the pytest slot is free.
4. Elsewhere: K1-B fix for B-09, then E-08 qualification; K1-A B-1 step for E-10; K1-C B5, G4, T01.
5. Merge order of the FC wave was B, A, C, F; B, A, C are on HEAD, so only F (K1-F) remains.
6. All product and `scripts/` changes land before G2. A replay before G2 is early evidence only; G2 qualification and
   FCS follow and are not replaced by R1/R2. A later edit to a covered path makes that row's result stale.

## 7. Overlap check against K1-A, K1-B, K1-C

R1 and R2 write no tracked product or test file, so they cannot collide. They share only the pytest slot.

| Path or topic | Claims | Order |
|---|---|---|
| `applications/_shared/environment_wiring.py` | 043-A/B/C landed; K1-C B3, B4, B5 | no K1-E edit; replay first |
| GCA `package_b_strict_production_serving_command.py` | 043-H Part G landed; K1-C B3 | same |
| `long_running/postgresql_task_checkpoint_store.py` | K1-A B5; K1-A expects a conditional PT-WB edit | no PT-WB edit is planned here; a B-09 fix must check it |
| `runtime/execution/runtime.py` (E2) | not in the K1-A, K1-B or K1-C overlap tables as found | recheck when K1-A adds G1 |
| `harness_host_runtime.py` | in the 043-J draft set; K1-C says it will not edit it | recheck at G1 |
| config_x scan module | 043-F (K1-F) and possibly 046-G (K3) | 043-F first, then K3-08 rebases |
| `check_intergrax_no_applications_imports.py` | K1-B B3; K3-06, K3-08 may extend it | K1-B first |
| BND-05/OWN-05 tests | K1-B B0 replays; B-09 fixes (G2) | K1-E does not touch or rerun |
| `intergrax/debug/{router,cli}.py`, `experiments/store.py` | no K1-C claim by name | K1-C only (G4) |

## 8. Risks

1. **Assigned but unplanned work** (G1-G4) can fall between lanes. Fix at GO.
2. **Red B-09** blocks FRZ-BND-05/OWN-05 evidence; a fix is a product change, so it must precede G2 and any ACT-N11
   rebind (RB-2).
3. **False closure:** landed commits and present tests are not qualification. Status docs and tickets are stale in
   both directions.
4. **Authorisation:** the code-wave plans require milestone M1 (PDC P9 closed), AR-39..AR-44 and approval lines. I did
   not confirm that M1 holds. Check at GA.3 before any 043-J or 043-F code.
5. **043-F gate meaning:** the ruling scopes failing findings to the eight FC-3 paths; hits elsewhere are recorded,
   no provider allowlist. Widening needs a new Operator ruling.
6. **Replay list completeness:** see the cross-check step in section 5.

## 9. Decisions that apply (`OPERATOR_DECISIONS_REMEDIATION_WAVE1.md`)

| Scope | Decisions |
|---|---|
| All rows | C3 (strict fail-closed, negatives, regression, independent exact-SHA audit), C6, OD-REM-02/03, DP-03, DP-06, DP-11, DP-22 |
| PT-WA | DP-13 (inversion, no allowlist), DP-14 (agent import rule) |
| G01 | DP-14 (registry-bypass gate rewrite), DP-22 (AST gates canonical); no DP mapped for G02 |
| PT-WB | DP-15, DP-16, DP-17, DP-18, DP-19, DP-20 |
| FC wave | DP-24, DP-25, DP-26, DP-27 (A/B); DP-28 (C); DP-29 (043-E); DP-30 (B/D, FIND-AF2-14 exception); DP-31 (D); DP-32 |
| WF | DP-23 (default tenant fail-closed), DP-33 (E3/E4 reachability first) |
| 043-F | DP-10 (gate lands with its fixes), DP-61 (EBH-7 pin order) |

I did not map DP-12, 21, 34-37, 56, 58-60, 65 or 68 to a node; check them in that file before a product `GO`.

## 10. Verification of this plan

R1 and R2 are the verification. Per batch: one pytest command, then
`uv run python -m scripts.governance.igx_gov ticket`; independent reviewer checks that results match the logs and
that no product, test or script file changed.

## Questions

1. ECF E-14..17: can the item texts and digests of the 2026-11-26 packet be supplied? Until then they stay aliases.
2. E-10: add it to K1-A, with the B-1 violation check before any code?
3. Add at GO: a B-09 fix batch (K1-B), a PT-T01 batch and the E4 residuals (K1-C)?
4. May K1-E run the replays itself (R1, R2) instead of the exec lanes?
5. K1-F and K3 plans were not visible: will GO require 043-F in K1-F (F-A2 run, approval) and 046-G/H in K3?
