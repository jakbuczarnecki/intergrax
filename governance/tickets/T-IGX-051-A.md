# T-IGX-051-A — T-AF2-RW-TENANT: tenant binding (sandbox sessions, object keys, tool context, artifact read, observation tenant, install CAS, MCP tenant, unscoped memory)

## Scope

Product-path ticket of the RW train (master-plan node `T-AF2-RW-TENANT`, lane 7; branch `arch-freeze/rw-train` only; DP-11 single integrated wave). Binding scope: `RW_PLAN.md` **v18** Appendix A1 block `T-AF2-RW-TENANT (T-IGX-051-A)`, its negative-test rows NT-ROW-065..074, its regression row and its lane and overlaps. The ticket closes nothing by itself; closure conditions are in plan section 11. Draft revision 2 of 2026-11-17 (revision 1: plan digest `77e5d3db0922e3bed45a1821a0a7a6de2161c60119f1e68992af130e6ffc32d2`, written against v13, 14 / 22 / 0; revised after the orchestrator's step-0 dry run at the train head `881428fb231f34215a67364aa5788a4f2f986e83`, record `dry-run/DRY_RUN_T-IGX-051-A.md`, and after the RW-PLAN v14 ruling Q-TEN-01 that amended A1). Evidence is read at `origin/arch-freeze/rw-train` `05699b633cdb1318c215f6529e449420efc1382c` and at the dry-run head; none of the 74 v18 paths differs between them, and `harness_host_runtime.py` still differs from `origin/development` (PT-WA).

Serialization: the ticket starts only after PT-WA and PT-WB and after PT-WF, PT-FC1, T-AF2-RW-SUPPLY, PT-FC3, PT-FC2 and T-AF2-RW-TRUST have merged into `arch-freeze/rw-train` (RW-PLAN section c: shared paths `harness_host_runtime.py`, `policy_wiring.py`, `admin_service.py`, `environment_wiring.py`, `memory_wiring.py`, `memory_provider_admission.py` and the `tests/unit/rag/*` glob). It runs in parallel only with T-AF2-RW-TYP; PT-T01 starts after it. Every shared file is read at the train head at that time, not at the draft base.

Findings addressed, by ID and title only (labels quoted with their source: DS-EXC, the PDC exception and debt registers, the RW-PLAN):

- EX-D4-04 hosted sandbox session opened under the fixed labels `harness`/`bootstrap` (plan part A);
- EX-D8-03 `ToolWiringContext` has no tenant and the raw `storage.*` tools are not tenant-bound; EX-L-02 object keys and audit of raw `storage.*` and `workspace.*` tools (part B);
- EX-D8-04 the governed artifact read capability is tenant-wide, with no run or principal binding (part C);
- EX-D5-05 (PDC-D5-R015) `tenant_id` absent from the base observation model, strict host without a tenant (part D);
- EX-L-09, the G-12 part: `install_agent` into an occupied slot (part E);
- R-P8-01 an MCP host without effective harness auth trusts a client-asserted tenant or user (part F);
- F-D2-11, tenant part: reindex queue hooks are global and tenant-blind (part G);
- EX-D2-06 (PDC-D2-R002): STRICT forbids unscoped memory, an Operator decision, class C (part H);
- the TENANT-X carrier re-pin that the new tenant fields require (part I, GAP-10 added as a firm path by the amendment, found by the dry run as DR-TEN-02).

Related items named in the RW-PLAN row but owned elsewhere, not edited here: FRZ-TEN-10 (moved to PT-WF Part JA by dedupe D-04), FRZ-TEN-01 and the G-09 part of EX-L-09 (PT-WF, DP-23), FRZ-CFG-02, FRZ-CFG-06 and FRZ-SEC-04 (owner PT-FC3). This ticket promotes no FRZ row.

Write set (exact lists in the plan, section 5; differs from Appendix A1 v18 by the pin file and the four addendum paths until L-03 applies the settlement rows (D3)): **20 firm product paths** (adds `intergrax/applications/_shared/runtime_config_bridge.py`), **17 firm test paths** (8 new, 9 edited), **9 conditional product paths** and **33 conditional test paths**; firm total 37, conditional total 42; 9 negative-test ids (NT-RW-TEN-01..09) in 46 test nodes (adds 08i). The conditional paths are edited only under the rulings and census results named in the plan (Q-TEN-02 option 1, Q-TEN-03 option B, a cross-process compare, the backend contract, and tests that the step-0 census shows turning red). No docs, no scripts. Requests that A1 v18 does not satisfy and that are not part of the write set until RW-PLAN is amended and the digest recomputed: GAP-11 (the application MCP facades that would pass `fails_closed`) and GAP-12 (PT-WD impact-map paths; not this ticket's scope). GAP-10 (`tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py`, the carrier pin) is added by the amendment and is no longer a request. `policy_wiring.py` and `harness_host_runtime.py` are firm paths whose expected edit is none after PT-WF and PT-FC1. The first commit of the ticket is a behaviour-free lint commit of the staged files (ruff 0.15.20, plan section 8, group L0). ACT-N11: every product path above breaks the IIAC activation until the single RB-2 re-pin; this ticket does not perform it and must not merge outside the wave.

Contract surfaces: the write set has no path under `intergrax/contracts/`; the wave-packet contract check (`.tmp/session/arch-freeze/closed-world/typ_measure.py` and `.tmp/session/arch-freeze/rw-plan/work/typ05/measure_typ05.py`) is expected to report nothing new and must report no new `Any`, `object` or reflection metric and no new string-keyed lookup table if an amendment ever adds a `contracts/` path (OD-AF-11).

Implementer session field: left empty by the drafter; the implementer session id is written before the approval commit, because the strict validator rejects an empty value once a delegate approval block exists.

Scope hold: no edit of `intergrax/`, `agents/` or `applications/` before the wave of this ticket and the delegate approval below. Commits carry the trailer `Ref: governance/tickets/T-IGX-051-A.md`.

No PASS, closure, FRZ promotion, stage certification or independent verification is claimed anywhere in this ticket or its plan.

## Plan digest

Plan digest: 571da3eea736a3359bddbb19c28b3207325c452d78ec85301675d4cac85beb3d

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-051-A.md` (drafted at `.tmp/session/arch-freeze/w3-drafts/rw-tenant/PLAN_T-IGX-051-A.md`; the plan is copied unchanged into `governance/tickets/plans/` when the ticket is committed). The digest was computed with a copy of `scripts/governance/plan_digest.py` from `origin/development` on the draft; it must be recomputed after any edit of the plan.

## Operator signing delegation

Commission date: 2026-12-04 (Europe/Warsaw), operator chat.

Operator decision (English rendering of the Polish answer "Tak, potwierdzam zakres PR, delegacja dla 051-A D1 wg
rekomendacji" to "Will you issue a delegation to sign 051-A D1 (digest 571da3ee…) with D2-D4 as recommended?"):

> Yes, I confirm the PR scope, delegation for 051-A D1 as recommended

Plan digest covered: 571da3eea736a3359bddbb19c28b3207325c452d78ec85301675d4cac85beb3d

Packet answers per recommendation:

- D2 RATIFY: the earlier pin edits `17ee001ee` and `da5ca5b53` are approved as they stand.
- D3 WAIT: implementation of the amendment waits for the L-03 settlement rows.
- D4 ACCEPT: the expected-red node
  `tests/unit/applications/test_reference_hosts_memory_bridge.py::test_reference_hosts_sqlite_memory_wiring`.

Reviews: review 7 PASS_WITH_FINDINGS on digest `8a5c246a38b2ffc825498435ad7c9d0cb2793cd70275880c619972c94dfe2274`, then
DELTA_FINDINGS (1 LOW, non-blocking) on `571da3eea736a3359bddbb19c28b3207325c452d78ec85301675d4cac85beb3d`. The LOW is
the node 08i S0 run at `1e1033573` against the one-worktree rule; the implementer recreates the single worktree at that
commit.

Designated session: a fresh, independent signing session started after the commit that adds this section. Scope:
record the Operator's approval of the exact plan digest above for T-IGX-051-A only, in the `Approved` section of this
ticket, on branch `af-w1-051a`, for work that targets `development`. It does not approve the pre-approval commits
`508f88011..e899d8eeb`, which need an independent review against the approved plan. The earlier approval in the
`Approved` section covers only digest `295addbec8e2055707aba46eab83e385375b3091c6a235ec583a082d5f55940e` and does not
cover `571da3eea736a3359bddbb19c28b3207325c452d78ec85301675d4cac85beb3d`. It rests on this section, not on record 2.
Expires upon recording this decision. Assurance: `process_enforced`.

Recorded by session: local_7346d2d7-b129-4946-8aed-89d5c6ba2104 (not the designated signing session).

## Approved

Approved: operator-delegate @ 2026-11-22T11:06:58+01:00
Delegation: docs/project/maintainers/qualification/arch_freeze_program/continuation/OPERATOR_DECISIONS_AUTONOMY.md@0889a64bf93003548b73e3e282b09e3bc0be20b8
Delegate session: local_219530f7-bbc9-4105-a52c-fadcbe8fea39

Approved: operator-delegate @ 2026-12-04T13:30:53+01:00
Delegation: governance/tickets/T-IGX-051-A.md@ccf9a9b27452a383e4fb709dcbaefd7af9680db5
Delegate session: local_ec07b41c-57df-4354-b03d-69d7c1df73fc

R-2 attestation supplied by the designated session (local_ec07b41c-57df-4354-b03d-69d7c1df73fc):

> I am a newly started session dedicated only to recording this approval. I continue no prior session, had no prior role in the ticket, did no implementation or audit, and my mandate ends on recording.

## Test contract

Nothing was run when this ticket was drafted. One process at a time, one `uv run pytest` per verification step with several paths, under the lock `D:/Projekty/_wt/_locks/pytest.lock` (`mkdir` must succeed, `rmdir` right after, also on failure; only the creator removes it); exact files in plan sections 6 and 7:

- Red-first (S0): the eight new test files (marker `unit`, no `gate` on the threaded and host-composing files) on a detached worktree at the pre-change commit; every R and S node fails by an assertion (not an import or collection error), a test of a new API first asserts the old surface; the control nodes (C) and the two conditional nodes (`test_ten_06f`, `test_ten_08a`) are recorded and, if green at the base, re-dispositioned by the RW-PLAN rule; `test_ten_04d` is shared with PT-WF and may already be green at the base; the log is kept for the auditor.
- After each part: the new test file of the part plus its regression directories; at the end the RW-PLAN regression row (`tests/qualification/tenant_x`, `tests/unit/runtime/sandbox`, `tests/unit/tools/providers`, `tests/unit/agent_distribution`, `tests/qualification/mcp_server_x`, `tests/unit/applications/test_mcp_identity_mode_fail_closed.py`, `tests/unit/rag/governance`) and the additional files named in plan section 7.
- Gates: the contract check above (run once at the ticket head); `uv run ruff check`, `uv run ruff format --check` and `uv run pyright` on the changed Python files; the five ci-smoke df5 nodes of `test_diag_foundation_5_destructive_proof.py` (regression); the three TENANT-X pin nodes (`test_tx_p0_r3_head_q02_class_field_carrier_count_stable`, `test_real_data_has_no_violation`, `test_gate_helper_raises_on_a_wrong_digest`), green only after the Part I re-pin.
- No broad or diagnostic suite, no Docker, no vendor integration, no real credentials, object stores or sandbox providers (C10/C15 freeze); in-process fakes are labelled as stubs in the PR body. Audit events and test output carry no key bodies, object bodies or secrets.
- The independent audit is a separate session at the exact wave head (node `PT-Q02`).

## Out of scope

- The requests GAP-11 and GAP-12 of plan section 4 until an amendment adds them; the conditional paths of A1 v18 unless their condition holds (`admin_models.py`, the store files, `online_evaluation.py`, `nexus_loop.py`, the eval tool, `online_evaluation_registry.py`, the `SandboxHostBackend` contract, tests the census does not turn red); the application MCP facades `applications/*/mcp/server.py`; the PT-WD impact-map files.
- FRZ-TEN-10 and the G-09 untenanted evaluation registry (PT-WF Part JA), `production_lifecycle.py`, `evaluation_wiring.py` (PT-WF), `retention.py` and the registry store files (T-AF2-RW-SUPPLY), anything under `intergrax/contracts/`.
- Tenant isolation inside a real sandbox, object store or revocation backend (PROD-Q); migration of objects written before the key change; the B-1 check X-A8-022 and the independent audit that R-P8-01 waits for.
- The IIAC re-pin (RB-2), the EBH-7 pin, FRZ status promotion, stage closure, GitHub settings and rulesets, validator code, `.github/`, `pyproject.toml`, `uv.lock`, the roadmap, the FRZ checklist, PDC-X and IIAC record directories, Docker or vendor work.

## Lifecycle state

plan_approved — P-R0-6: approved; product wave **not closed** (see `CHECKPOINT.md` R0-6 lifecycle)

## Implementer session

Implementer session: local_79a111e9-0bfd-458e-9e73-2ce206bf114c

## Operator decisions (2026-12-04T10:34:31+01:00, Decision 2)

Operator words (verbatim): "Tak, wg rekomendacji". Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, Decision 2; shown packet `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_PACKET_P1C_2026-12-04.md`. Recorded by relay by ARCH-FREEZE task L-03. This section records decisions only: it is not an approval and changes neither the plan, the plan digest nor the approval above. The re-pin amendment does not exist yet; its digest returns to the Operator.

| Item | Decision |
|---|---|
| E1 (Q-TEN-13) | A re-pin amendment that adds the TENANT-X pin file to the write set is allowed, with the 10 extra carriers listed and justified. The amendment digest is a new digest and returns to the Operator. |
| E2 (Q-TEN-10) | Part H is not accepted as narrower; the three-flag rule is completed within the write set. |
| E3 | `test_wf_serving_tenant_fail_closed.py` goes to the PT-WF owner ticket; it does not block this ticket. |

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

| FRZ row of the RW CODE_FIX inventory | Negative test ids in the RW plan |
|---|---|
| FRZ-TEN-10 | NT-TEN-10-1, NT-TEN-10-2, NT-WF-A07 |

Planned test files that the write set extracted from this ticket's plan does not contain: `tests/unit/applications/test_wf_serving_tenant_fail_closed.py`. The plan does not cover them yet.

FIND-AF2 mapping that names this ticket: FIND-AF2-09.

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## Verification evidence: D1 amendment at `f10015e64`

Run on 2026-12-04, branch `af-w1-051a`, one pytest process per step under `D:/Projekty/_wt/_locks/pytest.lock`.
Logs: `.tmp/proof/T-IGX-051-A/verify-f10015e64/` (untracked). This section records measurements only; it changes no
scope, plan, plan digest, approval or lifecycle state.

| Step | Result | Log, SHA-256 |
|---|---|---|
| S1-H addendum, literal command (with `-p no:cacheprovider`) | exit 4, no test ran: `Unknown config option: cache_dir` (`--strict-config` in `pyproject.toml`) | `s1h_literal_exit4.log` `25b6d26740d48b6374ad205a1675d92d5103b3251bc9c762bffb2f36d682062b` |
| S1-H addendum, same four files without that flag | 28 passed, 1 failed: `test_reference_hosts_sqlite_memory_wiring` with `ORG_STORE_NOT_DURABLE`. Matches the expected result | `s1h.log` `74585df8810208c23074c49bb1dcc42d13734bbf3215c3da117bf413e7af0cb9` |
| Section D, `tests/qualification/tenant_x`, without that flag | 209 passed, 4 failed (213). No carrier total or digest node failed at the 849 pin. The plan expects all nodes to pass: **not met** | `tenant_x.log` `0fc4a43cfea502cc01ff01801cf89af7c7687719bf4fd7d8c81d0eb900f90b7a` |
| The 4 failing nodes on `development` `15aef537e` (main checkout, no tracked change) | 4 failed, same `6 == 12` and R1 mechanism tuple differences. Red without this branch | `tenant_x_base4.log` `cbff7bd3116dda3228a69fd53b5f3fbf6dae78524be4806550896fba1e17c59b` |
| `uv run python -m scripts.governance.igx_gov ticket`, once | exit 0, `push-fast` PASS (Ruff changed-paths step: no Python files in scope) | `igx_gov_ticket.log` `1854745d05542b3f103143a714bb2d10af8375d3c316e60c8760edac98a481db` |

Failing nodes of section D:

- `test_tenant_x_final_current_head.py::test_tx_final_head_q01_final_ready_for_audit`
- `test_tenant_x_final_fast.py::test_tx_final_q06_report_ready_for_audit`
- `test_tenant_x_final_r1_integrity.py::test_tx_final_r1_q21_post_acceptance_head_drift_does_not_block_current_head_readiness`
- `test_tenant_x_r1_current_head.py::test_tx_r1_head_q01_inventory_reconciles_twenty_two_mechanisms`

Stop condition for `test_mem_final_audit_5b_sqlite_production_restart_e2e.py` (conditional edit): **not triggered**. The
file is one of the conditional census files of `PLAN_T-IGX-043-B.md` section 5 (PT-FC2). `T-IGX-043-B` is recorded
landed in `rw_plan.v1.json` on `development` `24451876d`, its ticket states that no census file needed an edit, and no
commit with its `Ref:` touches the file. `governance/tickets/` has no `T-AF2-RW-PLAN` ticket file; the canonical
`RW_PLAN.md` lists the path under the `T-IGX-043-B` adjustments. The file's change `252142c78` (`T-IGX-076-A`) is already in
`15aef537e`, and `15aef537e..24451876d` does not change the file. Deviation: the plan asks for this record before the
TENANT edit; it is recorded here after that edit (`9a398ad2a`).

## Verification evidence: independent review 14 fixes

Fix commit `25215e5f7`; merge of `origin/development` `6105b23cc` is `9d8c4b801` (tests below ran at that head). Logs in `.tmp/proof/T-IGX-051-A/review14/`.

- MED-1: composition refuses an injected sandbox session of another tenant (`InjectedSandboxTenantMismatchError`), and an injected session on a fail-closed host without a tenant (`HostedSandboxTenantRequiredError`). Node 01h pinned the bypass as intended and now expects the refusal. A non-fail-closed host without a tenant is unchanged.
- MED-2: node 02i composes two hosts over one object storage through `wire_application_environment`; it is coverage and was not red against the previous code.
- LOW-5: not reverted. The base import order of `test_reference_hosts_memory_bridge.py` fails ruff `I001`, so the pre-commit gate rejects the revert.
- LOW-3 and LOW-4: recorded follow-ups, unchanged.

| Check | Result | Log SHA-256 |
|---|---|---|
| 01h, 01i[balanced], 01i[strict] against the pre-fix wiring | 3 failed (02i also failed there, on an unwrapped test storage) | `med1_red.log` `a55c67bab6c2e21fffbb776736ea39253c71ea2b4a7784797940cdef7f36f346` |
| Same two files with the fix | sandbox nodes pass; 02i failed on the unwrapped test storage | `med1_green.log` `bca79b1d0bb03ea1c76730235389010e8cd3128639ece4396a0bb99218130c29` |
| Storage tenant file after wrapping the test storage | 20 passed | `med2.log` `8cfcca0771d042713ccf6c1d5ff37b7b9614934521526cb5bf85c25e166d4fd9` |
| Section 7 four files, `test_rw_tenant_*`, `tests/qualification/tenant_x`; first run | collection error: `fastmcp` not installed | `gates_collect_fastmcp.log` `1ceb1df9b4e3e2dc84afddaa3376015052d0a13d9ebc7c13ae3b6c4ceb81e296` |
| Same set with `--offline --extra mcp`, without `-p no:cacheprovider` | 297 passed, 5 failed: the expected sqlite wiring red (D4) and 4 TENANT-X nodes | `gates.log` `1a29c837b78c5e22400187074f0b7a6daeefc6f1fea59580852c6a2f583c9710` |
| The 4 TENANT-X nodes, branch files against `origin/development` files | 4 failed on both, identical assertion lines | `tx4_head.log` `2654b5b56b0b4410cc8aa5d13d2b06e6818bfa0f5b5a0fa898346700fe260ea9`, `tx4_base.log` `2d0e2b1509b17afd38ea6dc6f33dc93473c55e8a1f86c8a9eb4c8fc3a51bd82b` |
| `igx_gov ticket` | OK | `igx_gov.log` `aa840d16efb791eb71b413ca5c029fc57fe4650e3292f3569f70e2cf1973897f` |
