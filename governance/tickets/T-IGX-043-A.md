# T-IGX-043-A — EQO-A remediation wave, FC-1: execution routing and Nexus construction (A4-044, A4-009, A4-037, A4-024, A4-015, A4-031)

## Scope

Product-path ticket of the RW train (DP-11; master-plan node `PT-FC1`; RW-PLAN v13 appendix A1 block `PT-FC1 (T-IGX-043-A)`; authorization AR-41), from the Campaign A dossier findings EQOA-A4-044, EQOA-A4-009, EQOA-A4-037, EQOA-A4-024, EQOA-A4-015 and EQOA-A4-031 (baseline `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`, PR #589; first read at `origin/development` `7960ae7f6c82da60ca9acdc0ceebf63810002a42`; re-read at the head of `arch-freeze/rw-train` `05699b633cdb1318c215f6529e449420efc1382c`, which contains PT-WA). Design: DP-24 (hybrid fail-closed), DP-26 (first-routable fallback removed in STRICT/PRODUCT, typed LAB opt-in with a `fallback_used` event), DP-27 (`NexusLoop(production_mode=)` required keyword), with DP-18 / DP-13 / DP-14 coordination where files overlap seam work.

- Part A (firm): the host-task router uses the loop's own router so production-only routing checks apply on the canonical host-task path (A4-044); `AgentRouter` and `NexusLoop` take an explicit `production_mode`; the first-routable fallback needs a typed LAB opt-in and is refused in STRICT/PRODUCT (A4-009); the spec flag default is removed (A4-015 defaults).
- Part B (firm; Operator decisions D-FC1-01 and D-FC1-03): in `production_mode=True` the Tier-1 store openers (which stay LAB-only roots) do not read ambient env, and a missing task-memory, runtime-event or HITL decision store needs an injected store or an explicit typed acknowledgement: hosts with HITL inject the SQLite decision store from the existing persistence composition, hosts and workers without HITL pass `disable_human_decision_persistence=True`, which is refused when HITL tools are wired (A4-024, A4-037); the Tier-3 wiring no longer lets env re-enable task memory that the profile disabled. The new arguments travel through both spec builders that PT-WA created from the former single builder (Tier-3 `host_orchestration_backend_spec_builder.py`, Tier-1 `host_orchestration_environment_spec_builder.py`).
- Part C (firm; probes V2 and V6 are CONFIRMED at the baseline, B-1 alpha run R03; step 0 replays both at the train head): `production_mode` of the Tier-2 agent contexts is derived from the host posture, in four files including `intergrax/agents/defaults.py` (A4-015 b); a STRICT `NexusLoop` requires a context engine and LLM adapter (A4-031). A negative replay removes the matching part.
- Sweep: 215 `NexusLoop(` calls without `production_mode=` and 7 `AgentRouter(` test calls get an explicit `production_mode=False` (behavior-preserving), plus ten notebooks and two usage docs; the sweep proof covers 104 test files (100 under `tests/`, 4 under `applications/*/tests/`), three of them already passing `production_mode=` and affected by Parts B and C.

Write set (exact lists in plan section 4; parsed counts): product paths firm 35 (none new: 19 source files, 12 documents and notebooks, 4 tests under `applications/`), conditional 17 (2 forwarders, `tool_wiring.py`, `scenario_runtime_baseline.py`, 13 files that call `build_harness_host_runtime`); tests and support firm 109 (6 new test files, 100 sweep files under `tests/`, 3 under `testing_support/`), conditional tests 7; four owner-document sentences. Firm total 148, conditional total 24 (RW-PLAN v13 appendix A1 reads 30 product, 143 total, 14 conditional; plan section 18 lists every difference). No new product file. ACT-N11: every product path above breaks the IIAC activation until the single RB-2 re-pin at the final train product tree; this ticket does not perform it and merges only into `arch-freeze/rw-train`.

Decisions carried: D-FC1-03 (option D), the ceiling of up to 21 conditional product paths (this version has 17), the merge order (FC-2, FC-1, FC-3, CONFIG-X scan extension; PT-WA and PT-WB before this ticket on `host_orchestration_environment_spec_builder.py`, `harness_host_runtime.py`, `nexus_loop.py`), per the Operator's answers of 2026-11-16 as published in `docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_ANSWERS_CODE_WAVE_TRANSCRIPTION.md`.

Prerequisites before implementation starts: milestone `M1` (PDC P9 closed) per `WP-12/WAVE_SCHEDULE.md`; nodes `SCOPE`, `DS-2`, `DS-3`, `PT-B01`; train lane 3 (PT-WA merged, PT-WB merged, PT-FC2 merged). The Operator's product-path go for AR-39..AR-44 is recorded in the published transcription (addendum 1). Implementation starts only when the Approved section of this ticket is filled through the train wave-packet process (OD-AF-22).

No PASS, closure, FRZ promotion, stage certification or independent verification is claimed anywhere in this ticket or its plan. Reachability of A4-044, A4-037, A4-024, A4-015 b and A4-031 from a production host is established only by the B-1 alpha probes at the baseline and by the tests of the plan, none of which has been run on the train head.

## Plan digest

Plan digest: 6143720d5db252b789afedb96ce95216929dca4a2f295b0f4a996aad4b146739

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-043-A.md` (drafted at `.tmp/session/arch-freeze/w3-packet-2/043-A/PLAN_T-IGX-043-A.md`). The digest was computed with `scripts/governance/plan_digest.py` on the draft; it must be recomputed after any edit of the plan. AF-A1 amended the plan (section 21) and recomputed this digest; the Operator approved the amended digest on 2026-12-04 (see Approved).

## Operator signing delegation (batch of 2026-12-04)

Commission date: 2026-12-04 (Europe/Warsaw), Operator chat with the ARCH-FREEZE orchestrator.

Authority: the Operator decision in the orchestrator session `0d598241-50e8-40bb-9989-9ab0901e09ba`, 2026-12-04.

Question put to the Operator (verbatim, Polish):

> "Czy udzielasz jednej delegacji na podpisanie wszystkich tych planów według rekomendacji, razem z domyślnymi odpowiedziami B1–B14?"

Operator answer (verbatim, Polish):

> "Tak, deleguję"

English rendering: "Do you grant one delegation to sign all of these plans as recommended, together with the default answers B1-B14?" - "Yes, I delegate."

The list the question referred to: T-IGX-043-M (amendment A1), 052-I, 078-C (amendment A1), 053-H, 053-I, 052-B, 115-A to 115-G, 115-M, 043-A, 043-J, 051-F, 051-G, 051-H, 052-E and 065-A. The B1-B14 defaults are recorded in `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 3.

Plan digest covered: 6143720d5db252b789afedb96ce95216929dca4a2f295b0f4a996aad4b146739

The canonical plan file carries amendment A4 (FRZ-PLG-05). A4 lands after T-IGX-051-A.

Designated session: one fresh, independent signing session started after the commit that adds this section. Scope: record the Operator's approval of the exact plan digest above for T-IGX-043-A, in the `Approved` section of this ticket, on branch `af-deleg-batch`, for work that targets `development`. The same session signs the other tickets of this batch, each under its own section. It approves no earlier commit, and an earlier `Approved` line in this ticket covers only the digest it was recorded for. It rests on this section. Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_d3594925-d829-4420-bddd-31ff6aa4ceaa (not the designated signing session).

## Approved

Earlier approval (history only): operator @ 2026-12-04T08:00:02+01:00
Approved digest: 64db13b89d14ef8257844bed3b1da12c1d924550ace7b18ea28e80aa0d5b6f13
Relayed by: orchestrator session local_677dfc06 (ARCH-FREEZE native orchestration); confirmed by the Operator in the implementer session

Superseded approval (digest d04de75531eeaea4824f6f7142217e1f78f61cb35f611e65c68fb2df7a5a5408): operator-delegate @ 2026-11-17T15:17:24+01:00; delegation record `docs/project/maintainers/qualification/arch_freeze_program/RW_TRAIN_DELEGATION_RECORD_4.md@5ba8c4928a06345d6885a59cc2519a793de73caf`; delegate session local_64ab068c-841e-4021-9874-5d5ba65f95ff.

Approved: operator-delegate @ 2026-12-04T14:03:47+01:00
Delegation: governance/tickets/T-IGX-043-A.md@71f4c93c504a83f27337a918a840e51d440cd7f0
Delegate session: local_a13b6670-7583-4cf1-8e05-f3022204e99b

R-2 attestation supplied by the designated session (local_a13b6670-7583-4cf1-8e05-f3022204e99b):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Nothing was run when this ticket was drafted. One process at a time, one `uv run pytest` per verification step with multiple paths, under the lock `D:/Projekty/_wt/_locks/pytest.lock`; the exact nodes and files are in sections 6 and 7 of the plan:

- Baseline state of the regression slices R1 (routing), R2 (host task) and R3 (loop, HITL, stores) before any edit.
- Red-first on a detached checkout of the train base (RW-PLAN section d rule): the six new test files (27 tests: NT-FC1-01..26 and NT-BND-05-1); the three controls NT-FC1-03, 11, 18 are green before and after, the other 24 are expected to fail on the unmodified code (17 refusals: NT-FC1-01, 02, 05..08, 10, 12, 13, 15..17, 19..21, 25, 26; 7 new-behavior or structural checks: NT-FC1-04, 09, 14, 22, 23, 24 and NT-BND-05-1), and to pass after the change; a negative replay of V2 or V6 turns NT-FC1-24 or NT-FC1-25 into a control.
- Sweep proof R5, bounded: the 104 sweep-proof test files listed in `R5_SWEEP_FILES.txt`, exactly 5 commands (one per group, explicit file lists, no globs), one at a time under the lock, run once after the sweep and once at the end (AR-FC1-03b).
- Regression: R1, R2, R3, the gate slice R4 (`test_npsc4_2_residual_compatibility_gate.py`, `test_dup_x_b4_npsc_orchestration_backend_negative_boundary.py`, `test_dup_x_npsc_boundary_gates.py`, `test_ebh_4_r1_r3_b6_typing_gate.py`, `test_obs_diag_x3_universal_spine_adoption.py`, `test_diag_platform_adoption_gate.py`, `test_audit_ideal_depth_gate.py`, STATE-X, HARNESS-01 and CONFIG-X gate files), the sweep proof R5 and the train L1 commands of RW-PLAN section e (R7).
- `uv run ruff check` and `uv run pyright` on the changed Python files; `uv run python scripts/docs/check_docs_domain_pairs.py`; `scan_call_sites.py` must report no `NexusLoop(` or `AgentRouter(` call without `production_mode=`.
- No broad or diagnostic suite, no Docker, no vendor integration (C10/C15 freeze). The independent audit is a separate session at the exact wave head (node `PT-Q02`).

## Out of scope

- Every other fail-closed selector and wiring (A4-017, A4-019, A4-026, A4-030, A4-032, A4-035, A4-036, A4-002), seam relocations of W-A / W-B (DP-13..DP-19), the closed-list entry naming the two Tier-1 store openers as LAB-only (seam documents), planner and assembly `production_mode=False` literals outside the named findings (registered as a Campaign B observation, D-FC1-05), the freeze-document statement for the HITL acknowledgement.
- The IIAC re-pin (RB-2), the EBH-7 pin, FRZ status promotion, stage closure, GitHub settings and rulesets, validator code, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock`, the roadmap, the FRZ checklist, PDC-X and IIAC record directories, any new file under `intergrax/`, `agents/` or `applications/`, Docker or vendor work.

## Operator decision note (not an approval)

Operator words (verbatim): "Tak, wg rekomendacji" (2026-12-04T10:34:31+01:00). Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 2, row C1. Relayed record by ARCH-FREEZE task L-03. Plan digest the decision refers to: `6143720d5db252b789afedb96ce95216929dca4a2f295b0f4a996aad4b146739`.

This note signs nothing. The digest is unsigned until a signing delegate signs it in the strict grammar. The canonical plan file carries amendment A4 (section 22, FRZ-PLG-05); the approval block above does not cover it. Q-A4-02 (orchestrator): A4 lands after T-IGX-051-A.

## Lifecycle state

implemented_pending_pt_q02

## Implementer session

Implementer session: local_b41a9ef4-8b78-425a-af3d-e383b306d2da

## Implementer notes (outside the plan text and the approval block)

Deviations and residuals recorded by the implementer; the plan digest is unchanged.

- D-1 Lint commits S4a and S4b before Part A (approved by the ARCH-FREEZE orchestrator, not a plan amendment). The pre-commit gate runs `ruff check` and `ruff format --check` (ruff 0.15.20) on every staged Python file, and 124 of the 150 existing Python files of the write set failed it (436 findings measured with the repository configuration on exactly those files; 73 files also failed the format check). S4a is the mechanical commit (safe fixes plus format, 113 files); S4b carries the same mechanical fixes for the 11 files that also needed manual edits, with 35 residual findings fixed by hand. No behaviour change; an AST comparison (imports and annotations normalised) shows no difference for the 116 files without manual edits and only the intended removals for the 8 files with manual edits. The only `noqa` added is E501 on the end of two scaffold templates (`new_application.py`, `new_application_product.py`), whose long markdown lines are generated text.
- D-2 Test reds present at the train head before this ticket and unchanged by S4a and S4b (same result at a detached checkout of `37fd3e984`): `tests/unit/runtime/execution/test_decision_orchestration_recovery.py::test_decision_orchestration_checkpoint_recovery_participation` and `::test_malformed_physical_checkpoint_fails_without_mutating_decision_checkpoint`; `tests/unit/runtime/execution/test_execution_runtime.py::test_resume_root_execution_id_matches_identity_through_lifecycle`; `tests/unit/scaffold/test_npsc2_canonical_scaffold_execution.py::test_scaffold_generators_emit_canonical_execution_surface[lab]` and `[product]`.
- R-1 Open residual (agreed with the ARCH-FREEZE orchestrator, option 2; follow-up ticket T-IGX-043-N): the second half of the plan's B4 consistency rule, handing the injected human decision store to the `ToolWiringContext`, is NOT implemented. Evidence: in the harness path the tool wiring context is assembled inside `intergrax/applications/_shared/environment_wiring.py::wire_application_environment` (the `wiring_context` is built around lines 380-440 and passed to `build_application_tool_wiring` at about line 450); `wire_application_environment` has no parameter for a human decision store, and the tool registry, composition and registry snapshot are baked from that context there, so `tool_wiring.py` alone (the plan's only carrier file) cannot receive the store and a post-hoc registry rebuild in `harness_host_runtime.py` would desync composition and snapshot. The fix is one optional keyword on `wire_application_environment` plus `replace(wiring_context, human_decision_store=...)` before the call at about line 450, in `environment_wiring.py`, which is outside this ticket's write set. The first half is implemented: in STRICT the harness refuses `disable_human_decision_persistence=True` when the effective tool profile enables the HITL bundle (`should_register_bundle`). NT-FC1-26 is written for that first case only; case 2 is not written (no skip, no xfail).
- R-2 Part C1 carrier: `RuntimeRequest` has no posture field, so the posture is host-injected through the agent constructor. `ExternalContractorAdapterAgent` derives `production_mode` from its existing `require_sanctioned_external_work_mutations` (set by the STRICT governed-contractor host); `OrganizationWorkerAgent` and the `acp_stub_reflex.build_agent_runtime_context` helper take an explicit `production_mode` (default False, lab). Consequence: a production `RuntimeContext.build` fails closed without host machinery that these Tier-2 stubs cannot supply inside the write set (`dependency_concurrency_admission`, `agent_runtime_governance`, ...), so a STRICT `ExternalContractorAdapterAgent.build_context` now raises (`ToolDependencyAttemptBoundaryMaterializationError` first; pinned by a test) until the STRICT governed-contractor host supplies those inputs. NT-FC1-24 pins the posture each site hands over with `RuntimeContext.build` replaced by a recorder.
- R-3 Part C2 consequence: `NexusLoop` refuses `production_mode=True` without a context engine and an LLM adapter. `build_worker_host_task_execution_from_registry` (and the worker bootstrap forwarders) has no `context_manager` argument, so a STRICT worker cannot be composed through them until a carrier exists.
- R-4 NT-FC1-02: an ownerless production-eligible agent cannot be registered at all (`AgentAssemblyError` at `AgentRegistry.register`), so the plan's configuration is unattainable; the test pins that refusal and the routing posture is exercised by NT-FC1-01 and NT-FC1-04.
- R-5 B9 applied: `scenario_runtime_baseline.py` passes `disable_human_decision_persistence=True` and the task-memory acknowledgement for STRICT (a STRICT path through it exists: `test_diag_foundation_5_destructive_proof.py` failed without it).
- R-6 Product call sites of `build_harness_host_runtime` edited with `disable_human_decision_persistence=True` (hosts without HITL tools; the harness refuses it in STRICT if the HITL bundle is enabled): governed_contractor, research, legal, dispute_sim, lab, local_workspace (two sites), `intergrax/harness/app.py`, and the product scaffold template. Not edited (LAB only): attestation_demo, intergrax_assistant, poc_template, the lab scaffold template.
- D-3 Verification record (train head `475e34cde` merged). Red-first at a detached checkout of `37fd3e984`: `test_fc1_agent_router_posture_and_fallback.py` 6 of 7 red (NT-FC1-11 control green), `test_fc1_host_task_routing_posture.py` NT-FC1-01 and NT-FC1-04 red (NT-FC1-02 and the NT-FC1-03 control green; NT-FC1-02 is unattainable at the base as in R-4), the two AST gates red (NT-FC1-12, NT-BND-05-1), the persistence-posture and harness-wiring files fail at collection (they import the new typed errors and keywords). On the branch all six files pass (33 tests). The sweep proof R5 (5 commands, 104 files, `--continue-on-collection-errors` because `fastmcp`, `celery` and `psycopg` are not installed) was run once after Parts A and B; every red it showed also exists at the base except the 15 tests of the two R-8 files, which are fixed in `a494cbbe2` (13 STRICT `NexusLoop` sites plus two STRICT environment factory calls now pass the acknowledgements and context doubles). R1/R2, R3 and R4 slices: every red also exists at the base (scaffold canonical surface, `agent_registry_storage`, finalization hook, harness_01 and EBH-4 import classification, npsc1 host surface). The R7 L1 scripts `check_agent_registry_bypass.py` and `check_integration_vendor_imports.py` exit 1 identically at the base. TYP-05: no file under `intergrax/contracts` changed; detector output before and after is identical.

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-EXE-02 | NT-EXE-02-1, NT-EXE-02-2 |
| FRZ-PLG-05 | NT-PLG-05-1 |

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

### AF-W3-PT-FC1-01 executor settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC1 | AF-W3-PT-FC1-01`. Authorization: **OD-AF-W3-FC1-01 variant A**; canonical ticket T-IGX-043-A; DECISION_ID OD-AF-W3-FC1-01.

| Obligation | Verdict |
|---|---|
| TASK-04 governance (register, plan §19, digest, `build_rw_plan.py`) | **DELIVERED** (plan digest `4f89b891…edf093`) |
| TASK-06 four `RuntimeContext.build` sites | **GREEN** — Tier-1 `materialize_agent_runtime_context` / `build_stub_agent_runtime_context` / `build_lab_agent_runtime_context` |
| TASK-08 `test_wa_13` | **GREEN** — DP-14 import scan + BND-05 construction scan on `agents/**` |
| FRZ-BND-05 (`test_scan_flags_a_rogue_agent`) | **GREEN at HEAD**; canonical test blob `06412ff4…` unchanged; **RED_AT_PREFIX promotion not claimed** (historical prefix replay not re-run in this session) |
| FRZ-EXE-02 (NT-EXE-02-1) | **GREEN at HEAD** on amended `test_wa_13`; **RED_AT_PREFIX promotion not claimed** |
| FRZ-PLG-05 (`test_sup_06a_altered_installed_file_refused`) | **GREEN at HEAD**; **RED_AT_PREFIX promotion not claimed** |
| FC2 `app_name` / WB RED / batched qualification / full SHA proofs | **Not re-executed in this slice** (FC2 settled per T-IGX-043-B checkpoint; WB pre-fix RED preserved) |

**OP_B_PENDING:** remains **12** until three mechanism-aligned `RED_AT_PREFIX` GA2R records are delivered per OD-AF-CLOSE-B6.

### AF-W3-PT-FC1-02 executor settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC1 | AF-W3-PT-FC1-02`. Authorization: OD-AF-W3-FC1-01 A, OD-AF-W3-BND05-01 A, OD-AF-CLOSE-B2/B6.

| Item | Verdict |
|---|---|
| TASK-02 FC2 `app_name` precedence | **DONE** (T-IGX-043-B commit in this session) |
| TASK-03 `build_agent_runtime_context` | **DONE** — forwarder to Tier-1 `build_stub_agent_runtime_context`; **14 fleet agents** + harness test + `acp_uaep_shim` callers censused |
| TASK-04 composition semantics | **VERIFIED** — LAB/STRICT/production posture and fail-closed host authority residual unchanged (R-2); no LAB defaults for STRICT/PRODUCT |
| TASK-05 write set | **DONE** — `agents/boundary_demo/boundary_demo_agent.py` and `tests/unit/agents/test_wa_agent_import_rule.py` in regenerated T-IGX-043-A write set; PT-WA→FC1 serialization preserved; **`intergrax/runtime/execution/lab_reference_agent_runtime.py` → `PRODUCT_WRITE_AUTHORITY_FINDING_OPEN`** (not added to approved write set) |
| TASK-06 FRZ-EXE-02 | **EVIDENCE_MISSING** — DP-14 + construction scan green at HEAD; not promoted |
| TASK-07 FRZ-PLG-05 | **EVIDENCE_MISSING** — digest unit green; product admission not delivered |
| TASK-08 FRZ-BND-05 | **PARTIAL** — historical RED log digest verified (`62c53305…`); test blob `06412ff4…` at pin; canonical node **GREEN** at session HEAD; **no** mechanism-aligned `RED_AT_PREFIX` GA2R row for `test_scan_flags_a_rogue_agent` |
| TASK-09 sources / RW-PLAN | **PARTIAL** — `build_rw_plan.py` + plan digest refreshed; full `SOURCES.sha256` LF validation not completed on Windows host |
| TASK-10 qualification | **PARTIAL** — batched FC2/ACP/BND-05/FC1 harness/WA import tests green (33+4); full mandated Enterprise slice not run; `igx_gov ticket` blocked (`uv` not on PATH for gate subprocess) |

**FRZ-EXE-02 / FRZ-PLG-05:** `EVIDENCE_MISSING`. **FRZ-BND-05:** `EVIDENCE_MISSING`. Lifecycle then: `plan_approved`; not `DONE`; **G2** open. State as of 2026-11-27; the current lifecycle is `implemented_pending_pt_q02` (see Landing record: PR #827).

### AF-W3-PT-FC1-03 settlement (2026-11-27)

Session: `INTEGRAX | ARCH-FREEZE | W3 | PT-FC1 | AF-W3-PT-FC1-03`. Authorization: OD-AF-W3-FC1-02 variant A.

| Item | Status |
|---|---|
| OD-AF-W3-FC1-02 | DECIDED; variant A recorded in operator register |
| FC1 write authority | `intergrax/runtime/execution/lab_reference_agent_runtime.py` in plan §4 firm list; `HISTORICAL_PUBLICATION_FINDING: PRESERVED`; `CURRENT_WRITE_AUTHORITY: AUTHORIZED`; historic commit `9d0e7c7283f6bc5fac075de5c34dc0971e38f396` |
| FC2 write authority | `tests/unit/applications/_shared/test_fc2_celery_app_name_precedence.py` in plan §5; historic commit `9154971a7ddcfd819137e16c44bf932b44b28093` |
| BND-05 evidence | `RED_AT_PREFIX` at prefix `13b3789c60910ccd3882bfd39641fb5f8d3530fc`, fix `9d0e7c7283f6bc5fac075de5c34dc0971e38f396`, pin `7b7ec4488c504f1c90dba599d5742197dbbf0c1e`; tracked logs under `continuation/RED_FIRST_EXECUTION_FRZ-BND-05_*` |
| FRZ-EXE-02 / FRZ-PLG-05 | `EVIDENCE_MISSING` |
| STRICT host authority | OPEN_RESIDUAL |
| Ticket lifecycle (2026-11-27) | `plan_approved`; not full DONE. State as of 2026-11-27; the current lifecycle is `implemented_pending_pt_q02` (see Landing record: PR #827). |

## AF-W3-FUNCTIONAL-DELIVERY-07 formal implementation landing (2026-11-29)

Reuse PT-FC1 settlements; FRZ-EXE-02/PLG-05 EVIDENCE_MISSING; BND-05 RED_AT_PREFIX preserved. Landing SATISFIED for firm FC1 on development. Qualification: 49/49 PASS (FC1 modules + test_scan_flags_a_rogue_agent). Lifecycle: implemented_pending_pt_q02.

## AF-A1 pre-G2 OP-B settlement (2026-12-04)

Task AF-A1 of the ARCH-FREEZE orchestration. Authorization: **OD-AF-W3-FC1-03** (D1-A, D2-A, D3-A); write set: plan section 4 and section 21.

| Item | Result |
|---|---|
| FRZ-EXE-02 (NT-EXE-02-1) | `RED_AT_PREFIX`. Witness `tests/unit/architecture/test_rw_exe02_agent_runtime_context_construction.py::test_rw_exe02_agents_construct_no_runtime_context`, blob `960ee0e2e420f60923b791c0ce332d5afc9efc03`. Red (exit 1, 3 construction sites under `agents/`) at prefix `77774cbd5daa66d599e9ab9ef8d98d5ed70f4f86` with only the test overlaid; green (exit 0) at pin `82068cf42a0cdd9697c9220f551f62d82f8ebd04`; fix `9d0e7c7283f6bc5fac075de5c34dc0971e38f396`. Records and logs: `continuation/RED_FIRST_GA2R_RESULT.json` / `.md`. |
| Limits of that record | The test was authored after the fix and run against the real defective prefix. It covers direct `RuntimeContext` construction under `agents/` only; the ticket census site `intergrax/agents/authoring/acp_stub_reflex.py` is outside that scope (`intergrax/agents` is covered by the FRZ-BND-05 gate), NT-EXE-02-2 is not part of it, and the DP-14 import assertions stay in `test_wa_13`. |
| FRZ-PLG-05 | **`EVIDENCE_MISSING`**. The only red available is the absence of the new function; no product composition passes an installed-digest resolver to plugin provenance admission. Delivery is a separate product change under an amended or new ticket. |
| Landing record | Lifecycle header, `rw_plan_bindings.v1.json` and `RW_PLAN.md` now agree with the 2026-11-29 landing record: landed, `implemented_pending_pt_q02`. PT-Q02 audit is pending; completion is not claimed. |
| Pre-G2 gate | `PRE_G2_OP_B_SETTLEMENT` stays FAIL: other rows are open. No PASS is claimed for G2, FRZ or G6. |
| Blocker amendment, round 1 | `test_verify_rw_plan_phase_check3_op_b_closure03.py` added to the write set on the ARCH-FREEZE orchestrator's authorization: the helper for other settled rows now reads the live plan, limited to the OP-B obligation set (`:38-46` of that test, commit `f77909e8c`); no assertion changes (plan section 21). |
| Observed, not changed | `tests/unit/agents/test_wa_agent_import_rule.py` (`test_wa_13`) formats `violation.reason`, but the detector record has `kind`; a real construction violation would raise `AttributeError` instead of the assertion. |
| Plan approval | The Operator approved the amended plan (section 21), digest `64db13b89d14ef8257844bed3b1da12c1d924550ace7b18ea28e80aa0d5b6f13`, on 2026-12-04 (see Approved). The earlier delegate approval covered digest `d04de75531eeaea4824f6f7142217e1f78f61cb35f611e65c68fb2df7a5a5408` and is superseded. The plan text was not edited after this digest, so its wording that approval is awaited describes the state before it. |

## Landing record: PR #827 (2026-12-04)

Recorded by ARCH-FREEZE task L-03 (S0.1). The ticket text naming `arch-freeze/rw-train` is read as `development` (decision D-01 of `agent-env/plans/ARCH_FREEZE_ROADMAP_PLAN.md`). It changes no scope, plan, plan digest or approval.

| Item | Result |
|---|---|
| Integration | PR #827 (merge `10db2bee615f445aee11408252398ea1a2bd189b`, 2026-12-04T08:45:41+01:00) into `development`; branch merge `46627ae87` (`af-a1-043a`). |
| Landed | FRZ-EXE-02 OP-B red-first evidence (`RED_AT_PREFIX`) and the reconciled landing record; details in the AF-A1 section above. |
| Still open | FRZ-PLG-05 stays `EVIDENCE_MISSING` (amendment under D-04); the independent audit `PT-Q02` is pending. |
| Lifecycle | `implemented_pending_pt_q02`. No completion, `PT-Q02`, FRZ, G2 or G6 PASS is claimed. |

## Amendment A4 implementer evidence and settlement note (2026-12-04)

Written by the implementer. It changes no scope, plan text, plan digest, approval or lifecycle state.

| Item | Result |
|---|---|
| Fix | `e083aa45fbe569cda9b1677c953a4e2f7ef2275b` on branch `af-b1-043a-a4`, base `157e1dc97` (rebased onto `origin/development`; evidence rerun on the new commits). STRICT host wiring composes the installed-tree digest resolver when none is injected and applies plugin provenance (required in STRICT) to tool and skill catalog bootstrap; `build_harness_host_runtime` forwards `plugin_provenance`. Product lines +22/-2 in 3 files. |
| Step 0 (fix candidate) | NT-PLG-05-2: `SecurityAssemblyError`, `plugin_provenance_invalid`. NT-PLG-05-5: `ToolCatalogBootstrapError`, `plugin_provenance_invalid`. Matches 22.3. |
| Prefix `157e1dc97` | 3 failed, 2 passed: NT-PLG-05-2 and -5 behavioural red, -6 structural `TypeError` (not counted). Log: `continuation/RED_FIRST_EXECUTION_FRZ-PLG-05_prefix_157e1dc9.log`. |
| Pin `e083aa45f` | 5 passed at HEAD `e083aa45fbe569cda9b1677c953a4e2f7ef2275b`. Log: `continuation/RED_FIRST_EXECUTION_FRZ-PLG-05_pin_e083aa45.log`. |
| Witness rebinding request (Q-A4-03) | Rebind the FRZ-PLG-05 witness from `test_sup_06a_altered_installed_file_refused` to `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py::test_rw_plg05_strict_host_wiring_refuses_altered_installed_plugin_file`. Operator decision; `RW_PLAN.md` and ledgers not edited. |
| Regression (22.6 step 3, run on base `7729009dd` before the later rebases) | Base without the new file: 16 failed, 2 errors, 112 passed. At the fix: 16 failed, 2 errors, 117 passed. Same 18 node ids, same exception types and messages; no new red. The base reds are not fixed here. |
| 22.4 conditional files | Not edited: the six tests are red at base for other reasons and their outcome did not change. 051-B MINOR-1/2 stay open. |
| ruff / pyright | ruff check and format clean on the 4 files. pyright: 4 errors in the two wiring modules, the same 4 occur on base content; 2 `reportMissingImports` for `lab_application` in the new test file. |
| Remaining gap (outside the A4 write set) | Integration entry-point plugins (`bootstrap_application_integration_catalog`) and context plugins (`bootstrap_application_context_catalog`) are still discovered without provenance. FRZ-PLG-05 is covered here for security-defense, tool and skill plugins only; a follow-up amendment is recommended. |
| Command deviations | `-p no:cacheprovider` dropped (pytest exits 4: unknown config option `cache_dir`). The machine-wide slot semaphore replaced the single pytest lock. Two regression-size runs before the rebase hung after the pytest summary; the own process tree was killed after the result line was written. |
