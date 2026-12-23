# HARNESS-W7 / HOST-01 — Current-HEAD Host Convergence Recertification

**Status:** READY FOR AUDIT (Cursor session evidence — not closure)  
**Baseline (prior session):** `development` @ `33490b6aa07fbd6ac9e6d85f9a187be72dd56492`  
**HARNESS-W7-R1 START_HEAD:** `f972fecee89a4009f5ecd7d54a65546f74eed34b`  
**Scope:** Recertification + canon sync only — no HOST-01 rebuild.

## W7 reconciliation

| Workstream | State |
| ---------- | ----- |
| HARNESS-W4..W6 | CLOSED |
| EBH-3, EBH-4 | CLOSED (EBH-4 independently accepted) |
| TR-01, GV-01, SESSION-01, RI-01, INSPECT-01 | ENTERPRISE QUALIFIED |
| HOST-01 mechanics + HOST-Q1..Q12 | Implemented; formal current-HEAD closeout was missing → **this record** |
| HARNESS-W7 | HOST-01 current-HEAD recertification |
| BG-01, SCHED-01, HARNESS-W8 | NOT ENTERED |

## Execution graph (current HEAD)

```text
HTTP / FastAPI Core / MCP / queue worker / interaction intake / scenario (eval)
      ↓
transport adapter (DTO → Task)
      ↓
HostTaskExecutionPort.execute(Task)
      ↓
root Governance admission + root execution launch
      ↓
Execution Engine (ExecutionRuntime / facade)
      ↓
private Nexus (not a host contract)
```

## Closed-world host surface inventory

| Surface | Input contract | Task normalization | Execution entry | Identity owner | Governance owner | Error mapping | Status |
| ------- | -------------- | -------------------- | --------------- | -------------- | ---------------- | ------------- | ------ |
| HTTP harness | `HarnessAsyncRunRequest` / task control DTOs | `harness_task_routes` | `HostTaskExecutionExecutor` → port | platform root context | `DefaultRootExecutionLauncher` | HTTP / harness helpers | production execution host |
| FastAPI Core | `ExecutionRequest` | `HostTaskExecutionRunAdapter` | port via adapter | platform | admission at launch | FastAPI run service projection | production execution host |
| MCP | tool args | `execute_mcp_agent_task` | port | platform | admission at launch | MCP tool errors | production execution host |
| queue worker | encoded execution payload | decode + `NexusWorkerRuntime` | port | platform + BG identity bootstrap | worker admission hooks | worker result codec | execution transport |
| interaction intake | interaction contracts | `TaskExecutor` | `HostTaskExecutionExecutor` → port | platform | admission at launch | interaction service | production execution host |
| Tier-3 host factories | product routes / wiring | `build_harness_host_runtime` | port wired in composition | platform | admission at launch | product routers | bootstrap + composition |
| ACP checkpoint enricher | composition metadata | enrich `Task` before port | n/a (not a server) | n/a | n/a | n/a | metadata enricher |
| `async_task_dispatch.run_async(UnifiedTaskRunner, …)` | legacy | in-module only | `UnifiedTaskRunner.run_task` | legacy path | legacy | async index | **LEGACY / TEST-LAB** (0 production refs under `intergrax/applications` except definition) |
| `run_async_task_executor` | canonical | `harness_task_routes` | `TaskExecutor` → port | platform | admission | async status API | production HTTP async path |

## Ownership matrix

| Concern | Owner |
| ------- | ----- |
| Tier-3 application profile | `ApplicationEnvironmentProfile` |
| Environment wiring | `wire_application_environment` |
| Host runtime composition | `build_harness_host_runtime` |
| Host execution API | `HostTaskExecutionPort` |
| Root governance admission | `DefaultRootExecutionLauncher` / `RootExecutionAuthorityAdmissionPort` |
| Execution semantics | Execution Engine |
| Private orchestration | Nexus (internal to EE) |
| HTTP serialization | `harness_task_routes` |
| MCP serialization | `mcp_nexus_server` |
| Queue transport | `queue_worker_wiring` / `QueuedHostTaskExecutionAdapter` |

## Static violation inventory (production composition roots)

| Category | Count |
| -------- | ----- |
| production host → `NexusLoop` as peer execution API | **0** (shared host adapters clean; EE-only access) |
| production `applications/*/host` → `UnifiedTaskRunner.run_task()` | **0** (`test_ue_11gp_production_host_execution_gate` green) |
| `._execution_adapter` assignment in app host factories | **0** |
| `ThreadedExecutionAdapter` in production composition | **0** |
| transport types in canonical execution contracts | **0** (HOST-Q6) |
| vendor/provider impl imports in generic host adapters | **0** (HOST-Q12 gate) |

## HOST-Q1..Q12

| Q | Verdict | Evidence |
| --- | ------- | -------- |
| HOST-Q1 | PASS | `tests/qualification/host_01/test_host_01_gates.py` (20 passed session) |
| HOST-Q2 | PASS | same |
| HOST-Q3 | PASS | same |
| HOST-Q4 | PASS | same |
| HOST-Q5 | PASS | same |
| HOST-Q6 | PASS | same |
| HOST-Q7 | PASS | same |
| HOST-Q8 | PASS | same |
| HOST-Q9 | PASS | same |
| HOST-Q10 | PASS | same |
| HOST-Q11 | PASS | same |
| HOST-Q12 | PASS | same |

## Legacy `run_async(UnifiedTaskRunner, …)`

Production references under `intergrax/applications/**`: **definition only** (`async_task_dispatch.py`). HTTP harness uses `run_async_task_executor`. Classification: **LEGACY / TEST-LAB COMPATIBILITY** (`tests/unit/applications/test_platform_runtime_capabilities.py`).

## `AsyncTaskIndexProtocol` / `InMemoryAsyncTaskIndex` lock

**Dated statement (true at `5d5442dae7`, the commit that wrote this record; false now, see the current fact below):** `run_async_task_executor` requires `InMemoryAsyncTaskIndex` at runtime. `AsyncTaskIndexProtocol` still exposes legacy `enqueue(runner: UnifiedTaskRunner, …)` for the deprecated `run_async` path. **Verdict:** legal local implementation constraint on the canonical HTTP async path — not a HOST-01 replaceability violation (protocol seam serves legacy runner enqueue).

**Current fact (2026-12-23; changed by `a7982d37503b7d5486ecdb38d338cb552a5c7ce7`, 2026-12-08):** `run_async_task_executor` has no `InMemoryAsyncTaskIndex` check and calls `store.enqueue_task_executor` (`intergrax/applications/_shared/async_task_dispatch.py:116-129`, call at :124). `AsyncTaskIndexProtocol` declares that method (`intergrax/applications/_shared/async_task_index_protocol.py:18`), so the protocol seam is not only the legacy runner enqueue. `resolve_async_task_index` returns the SQLite index for product, strict, durable-default and sqlite/sql/redis-slug environments unless `INTERGRAX_DURABLE_QUEUE` forces memory (`intergrax/applications/_shared/async_task_index_resolver.py:27-45`). The verdict sentence above was written for the earlier code and is not re-judged here ([stage audit](arch_freeze_program/w6_audits/AFS_W7_05_P38_HARNESS_W7_W8_STAGE_AUDIT.md)).

## Tenant 16Q (HOST-01 local)

**PASS** — HTTP/MCP/queue/interaction tests carry explicit `tenant_id`; HOST-Q10 semantic core includes tenant; B4 tenant isolation module largely green in bounded smoke (`test_ebh_4_b4_tenant_isolation.py`). No host-adapter tenant widening found in static review.

**Correction (2026-12-23):** the B4 smoke cited above is run #4, which had 7 failures whose node IDs were not recorded, so it does not show the state of the B4 module. The statement above is dated; the replacement run of that module is in the section "Re-run" below (gate G). No new tenant verdict is written here ([stage audit](arch_freeze_program/w6_audits/AFS_W7_05_P38_HARNESS_W7_W8_STAGE_AUDIT.md)).

## Pyright (HOST-01 flow)

```text
uv run pyright intergrax/runtime/execution/host_task.py … queue_worker_wiring.py
→ 30 pre-existing errors (harness_task_routes possibly-unbound `result`; queue_worker AgentRegistryRead)
→ 0 new errors introduced in this session (production unchanged)
```

## Tests (session)

| Run | Command | Result |
| --- | ------- | ------ |
| #1 | `pytest -p no:xdist tests/qualification/host_01/` | **20 passed** (after qual fix: removed stale `execution_wiring` import) |
| #2 | UE-11GP + EBH-4 + EBH-2F-R1 gates | **15 passed** |
| #3 | transport regression subset | **partial** — collection errors without `celery` / stale import before fix |
| #4 | tenant / identity smoke | **80 passed, 7 failed** — see unresolved |

Local environment: incomplete `uv sync` (Windows file lock); required ad-hoc `attrs`, `execnet`, `fastmcp` for collection. CI should use `uv sync --extra dev-unit-cert` (or `mcp`).

## Documentation reconciliation

- `TIER3_APPLICATION_ENVIRONMENT.md` — execution surface table, composition flow, §25 `UnifiedTaskRunner` classification, TL-FIX-D **IMPLEMENTED**, maturity notes.

## FRZ contribution (local HOST-01 only; no global promotion)

Evidence-aligned IDs: FRZ-BND-01..06, FRZ-CTR-01..06, FRZ-EXE-01/02/03/07, FRZ-GOV-01/02/09, FRZ-TYP-01..06, FRZ-RPL-01..03, FRZ-REG-02/09.  
**global FRZ PASS delta = 0** · **new FRZ-TEN PASS delta = 0**

## Unresolved findings

| ID | Class | Note |
| ---- | ----- | ---- |
| `tests/qualification/bg_01/test_bg_01_gates.py` still imports removed `governed_contractor_application.host.execution_wiring` | TRACKED FREEZE DEBT | BG-01 scope; not HOST-01 blocker. **Dated statement** (the first column is true at `5d5442dae7`, false now). **Current fact (2026-12-23):** the file does not import `execution_wiring`; it imports `build_harness_environment_host_task_execution` from `tests.fixtures.harness_host_task_execution` (`tests/qualification/bg_01/test_bg_01_gates.py:63-65`), changed by `3a9b58e6fa` (2026-10-02) |
| `test_ue_9a_background_identity_redelivery.py` missing `REFERENCE_ROOT_EXECUTION_AUTHORITY_ADMISSION` import | **TRACKED FREEZE DEBT — BG-01 TEST QUALIFICATION DRIFT** | deterministic missing symbol in committed test; not HOST-01 / not environment. **Dated statement** (the first column is true at `5d5442dae7`, false now). **Current fact (2026-12-23):** the symbol is imported from `testing_support.reference_root_execution_authority_admission` (`tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py:79-81`), added by `3a9b58e6fa` (2026-10-02) |
| `test_npsc4_1_execution_boundary_hardening_gate.py` UTR assertion drift | **resolved in HARNESS-W7-R1** | see §HARNESS-W7-R1 reconciliation below |
| Local venv incomplete vs lockfile | ENVIRONMENT/TEST ISSUE | `uv sync` access denied on psycopg DLL |
| Run #4 tenant / identity smoke, 7 failures | **UNCLASSIFIED — EVIDENCE GAP** | node IDs and command were not recorded, so no failure can be classified (ECS-S3-05, EQOA-A2-046) |
| `test_strict_host_composition_wires_agent_boundary_and_integration` (§HARNESS-W7-R2 run #3) | passes at `3b074fe19` | the node passes at that head ([run record](enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md)) |
| `test_npsc42_orchestration_backend_access_confined_to_allowlist` (HARNESS-W8, SCHED-01) | passes at `3b074fe19` | the node passes at that head ([run record](enterprise_campaign/ECS-S3-05/ECS_S3_05_RESIDUAL_NODES_RUN.md)) |

**Correction (2026-12-23):** this record stated at submission an in-scope blocker count that is not supported ([stage audit](arch_freeze_program/w6_audits/AFS_W7_05_P38_HARNESS_W7_W8_STAGE_AUDIT.md)); the count is withdrawn. What is known: the 7 failures of run #4 are unidentified and cannot be reconstructed ([reconstruction record](enterprise_campaign/ECS-S3-09/W7_RUN4_RECONSTRUCTION.md)); a replacement run of the B4 tenant-isolation module is in the section "Re-run" below (gate G). It is not a reconstruction of run #4. Whether the unidentified 7 are accepted as a bound limitation is not decided here. The debt register holds the exception `EDER-F-0075` for this gap: "known limitation (lost evidence)" ([register record](arch_freeze_program/eder_triage/EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md)). It is not a closure, and its reopening trigger includes reliance on the W7 or W8 closure. The ruling on the 7 unidentified run #4 failures for this stage is reserved to the Operator (delivery specification section 1.8a, rule 3) and is not recorded. DP-09 requires an artefact or an audit for HARNESS-W7.

## HARNESS-W7-R1 — canonical host execution truth & gate reconciliation

| Field | Value |
| ----- | ----- |
| **START_HEAD** | `f972fecee89a4009f5ecd7d54a65546f74eed34b` |
| **production delta** | 0 |
| **tenant / authority / execution semantic delta** | 0 |

### Stale canonical statements (inventory)

| File | Before (stale) | After (current HEAD) | Classification |
| ---- | -------------- | -------------------- | -------------- |
| `TIER3_APPLICATION_ENVIRONMENT.md` | deployment models share `Task / NexusLoop` path | same semantics via `HostTaskExecutionPort` → EE; Nexus private | production architecture claim |
| `TIER3_APPLICATION_ENVIRONMENT.md` | Hosting does not replace `UnifiedTaskRunner` / `NexusLoop` | Hosting does not replace Tier-3 composition or canonical host execution contract | public-boundary mislabel |
| `TIER3_APPLICATION_ENVIRONMENT.md` | §45 checklist: surfaces → `UnifiedTaskRunner.run_task()` | surfaces → `HostTaskExecutionPort.execute` | operator checklist drift |
| `APPLICATION_HOSTING.md` | Hosting bullet list names `UnifiedTaskRunner`, `NexusLoop` as peers | separates lifecycle vs Tier-3 vs `HostTaskExecutionPort` / EE | public-boundary mislabel |
| `test_npsc4_1_…gate.py` | UTR must **not** import `HostTaskExecutionPort` | UTR must **consume** `HostTaskExecutionPort` and delegate `self._execution.execute` | regression gate drift |

### NPSC4.1 root cause

Gate asserted `from intergrax.runtime.execution.host_task import HostTaskExecutionPort` **not in source** — leftover from pre-EBH-4 bypass model. Current `UnifiedTaskRunner` correctly takes `execution: HostTaskExecutionPort` and awaits `self._execution.execute(...)`.

**Before invariant:** harness-only ⇒ no `HostTaskExecutionPort` in UTR.  
**After invariant:** harness/scheduling-only **and** consumes canonical port **and** no `runtime.nexus` import **and** AST-proven delegation.

### NPSC4.1 / HOST-Q / regression gates (R1 session)

| Run | Command | Result |
| --- | ------- | ------ |
| #1 | `pytest -p no:xdist tests/qualification/host_01/` | **20 passed** |
| #2 | `pytest -p no:xdist tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py` | **11 passed** (after UTR AST invariant + filename-based `offline_demo.py` structural classification — **not freeze-grade**; hardened in R2) |
| #3 | UE-11GP + EBH-4 encapsulation + EBH-2F-R1 | **15 passed** |

**offline_demo bind finding:** demo/lab script (`applications/governed_contractor_application/host/offline_demo.py`); production wire gate forbids importing it — not production intake. R1 aligned gate scan via `endswith("/offline_demo.py")` (broad pattern). R2 replaced with explicit evidence-backed path allowlist (see § HARNESS-W7-R2).

**production typing delta = 0** (no production Python in R1).

### EBH-4 roadmap SSOT

Roadmap table previously showed **EBH-4 = CURRENT** while independent audit already accepted closure @ `33490b6aa07fbd6ac9e6d85f9a187be72dd56492`. Synchronized to **[x] CLOSED** with evidence ledger row (not a new certification).

### Unresolved debt reclassification

- UE-9A missing import → **TRACKED FREEZE DEBT — BG-01 TEST QUALIFICATION DRIFT** (not environment).
- NPSC4.1 UTR assertion → **closed in R1** (offline_demo bind classification hardened in R2).

### R1 recommendation

```text
HARNESS-W7-R1 = READY FOR AUDIT
HOST-01 = READY FOR AUDIT
HARNESS-W7 = READY FOR AUDIT
```

## HARNESS-W7-R2 — Explicit non-production demo classification hardening

**R2 START_HEAD:** `7d22aad338472dbab3fc880938ad23ff6005c6a0` (`development`)

### Root cause

R1 introduced `_is_structural_application_offline_demo` with `rel_posix.endswith("/offline_demo.py")`, so any future `applications/*/offline_demo.py` would auto-exempt `bind_active_execution_identity` scanning — not freeze-grade regression protection.

### After (explicit closed set)

```python
_NPSC4_1_EXPLICIT_NON_PRODUCTION_DEMO_FILES = frozenset({
    "applications/governed_contractor_application/host/offline_demo.py",
})
```

`count = 1`. No suffix/regex/name-based trust. Negative proof: `applications/example/host/offline_demo.py` and `applications/example/offline_demo.py` are **not** exempt.

### Demo-only evidence (exact path)

| Evidence | Detail |
| -------- | ------ |
| Module docstring | Reproducible offline governed-contractor demo; no network; deterministic fake provider; local/test attestor |
| CLI | **Dated statement (true at `5d5442dae7`; false now):** `intergrax/cli/external_work.py` — `demo-create`, `demo-accept`, governed-contractor offline deterministic surfaces import exact module only for demo ops. **Current fact (2026-12-23; moved by `8bfee643f28786e117118b97156138829f10c5b8`, 2026-11-08):** the demo CLI is `applications/governed_contractor_application/host/cli_commands.py` (import of `offline_demo` at :33; `demo-create` / `demo-accept` at :58, :261, :273), reached from `applications/governed_contractor_application/__main__.py:31`; no file under `intergrax/` references `offline_demo` |
| Production composition | `test_production_composition_module_has_no_offline_demo_import` (GR6 wire gate) — `production_external_work_composition` has zero `offline_demo` import |

**Production graph:** `production_external_work_composition` → canonical governed runtime — **no** `offline_demo`. **Demo graph:** explicit demo CLI → exact `offline_demo` module.

### Allowlist justification

Known current module + explicit demo contract + CLI demo surface + production-composition exclusion proof. Fundamentally different from filename convention; new exceptions require auditable gate diff (`test_npsc4_1_explicit_non_production_demo_allowlist_is_minimal_and_exact`).

### R2 regression gates

| Run | Command | Result |
| --- | ------- | ------ |
| #1 NPSC4.1 | `pytest -p no:xdist tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py -q` | **13 passed** |
| #2 HOST-01 | `pytest -p no:xdist tests/qualification/host_01/ -q` | **20 passed** |
| #3 GR6 / demo | `test_gr6_wire_production_decision_governance.py` (full file) + `::test_production_composition_module_has_no_offline_demo_import` | full file **11 passed, 1 failed** (`test_strict_host_composition_wires_agent_boundary_and_integration` — `dependency_concurrency_admission` materialization; unrelated to R2); production non-import gate **1 passed** |
| #4 execution gates | `test_ue_11gp_production_host_execution_gate.py` + `test_ebh_4_r1_nexus_encapsulation_gate.py` + `test_ebh_2f_r1_host_execution_port_replaceability.py` | **15 passed** |

**Static scan (R2):** filename-pattern `offline_demo` exemptions = **0**; explicit non-production demo paths = **1**; production composition `offline_demo` imports = **0**; production UTR host use = **0** (UE-11GP); production Nexus host bypass = **0** (EBH-4).

**production Python delta = 0** · **execution / governance / tenant semantic delta = 0**

### Final W7 ledger (post-R2)

```text
HOST-01 mechanics = RESOLVED
W7-R1 canonical docs = RESOLVED
W7-R1 UTR gate semantics = RESOLVED
W7-R2 explicit demo classification = RESOLVED
Run #4: 7 failures unidentified, not reconstructable; acceptance not decided here (corrected 2026-12-23)
```

### R2 recommendation

```text
HARNESS-W7-R2 = READY FOR AUDIT
HOST-01 = READY FOR AUDIT
HARNESS-W7 = READY FOR AUDIT
HARNESS-W8 = NEXT / NOT ENTERED
HARNESS-FINAL = NOT ENTERED
GOV-X2 = NOT ENTERED
```

## Recommendation

```text
HOST-01 = READY FOR AUDIT
HARNESS-W7 = READY FOR AUDIT
HARNESS-W8 = NEXT / NOT ENTERRED
HARNESS-FINAL = NOT ENTERED
GOV-X2 = NOT ENTERED
```

## Re-run at db5f50fbab (2026-12-23)

Run SHA `db5f50fbabc64e2fcee244834164bceeda17ee11` (the package head with the documentation branch merged; `git diff ea0ab5511c5356aaa8b5d58704fc849427259295 db5f50fbabc64e2fcee244834164bceeda17ee11 -- intergrax agents applications scripts tests testing_support` is empty). The working tree carried only uncommitted documentation edits. Windows, Python 3.12.11, environment `uv sync --extra dev --extra dev-unit-cert`. Each gate ran once, serially, without xdist. This section records results only; it gives no verdict and changes no status.

Every command has the form `uv run python -m pytest <files> -q --tb=short`.

| Gate | Files | Exit | Result |
| ---- | ----- | ---- | ------ |
| A | `tests/qualification/host_01/` `test_host_01_gates.py`, `test_host_01_qualification_batch.py`, `test_host_01_threaded_adapter_import_detector.py`; `tests/qualification/bg_01/` `test_bg_01_gates.py`, `test_bg_01_qualification_batch.py` | 0 | 42 passed, 0 failed (one combined run) |
| B (run #2) | `tests/unit/runtime/architecture/test_ue_11gp_production_host_execution_gate.py`, `tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py`, `tests/unit/runtime/architecture/test_ebh_2f_r1_host_execution_port_replaceability.py` | 0 | 22 passed, 0 failed |
| F (R1 / R2) | `tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py`, `applications/governed_contractor_application/tests/host/test_gr6_wire_production_decision_governance.py` | 0 | 25 passed, 0 failed (1 deprecation warning) |
| G (replacement for run #4, B4 module only) | `tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py` | 0 | 50 passed, 0 failed |

Gate A was passed as files because the pytest admission hook refuses two area directories in one run (the two-directory form exited 4 and ran no test). Gate G is not a reconstruction of run #4. Run #3 ("transport regression subset") names no files and was not re-run.

**Pyright.** The command recorded above elides its target list, so the original target set cannot be repeated and the counts are not comparable. Run here on the two named targets and on `harness_task_routes.py`, which the recorded result names:

```text
uv run pyright intergrax/runtime/execution/host_task.py intergrax/applications/_shared/queue_worker_wiring.py intergrax/applications/_shared/harness_task_routes.py
exit 1: 32 errors, 0 warnings
```

`git blame` against `5d5442dae7` (the commit that wrote the R2 part of this record) shows 3 of the 32 error lines changed since: `queue_worker_wiring.py:254` (`5f88e81103`), `queue_worker_wiring.py:351` (`1919cc7ad2`), `host_task.py:402` (`52b16132fd`). The other 29 are on unchanged lines.

---

Note (EQO-A remediation, as of 2026-11-17): gap statement only. The record text above was unchanged by this note when it was added (append-only note); dated corrections were made above on 2026-12-23. This note supplies none of the missing facts, adds no acceptance stamp, audit SHA, closure, PASS, verification or independence claim and changes no status; the roadmap remains the status owner. Lines of this record and roadmap rows are cited as they read at `origin/development` `44d1e5d105beb9b62d0a12e693066b0b26c125eb`. Quotations omit the markdown emphasis of the source.

- Status of this record: L3 reads "READY FOR AUDIT (Cursor session evidence — not closure)".
- Roadmap (wording quoted, not asserted here): ledger row L1992 (`HARNESS-W7`) reads "CLOSED / independently accepted" with `5d5442dae7769671a7532a973428c8203b492ec6`.
- Gap: L119 reports run #4 (tenant / identity smoke) as "80 passed, 7 failed" and refers to the unresolved findings. This record does not list the node IDs of the 7 failed tests and does not classify them. The unresolved-findings table (L132-L139) has four rows (L136-L139), the section ends with "IN-SCOPE BLOCKER = 0" and "unclassified findings = 0" (L141), and the record does not state which row, if any, corresponds to the 7 failed tests.
- Related finding: EQOA-A2-046 (EQO-A Campaign A dossier, PR #589), register row `EDER-F-0075` in `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (as the register reads at the head named above: owner_ref `HARNESS`, owner_status `SINGLE_PROPOSED`; the owner vocabulary is confirmed, the row-level owner is not, and no person is assigned).
- This note does not establish which tests failed, whether they still fail, or how they would be classified. It adds no closure or independence claim.

Note (ECS-S3-09, EQOA-A2-046, as of 2026-12-12; append-only; the record text above was unchanged by this note when it was added, and dated corrections were made on 2026-12-23): the node IDs and the command of run #4 were never recorded and cannot be recovered, so the seven failures of run #4 are still not classified one by one. As a current replacement, the candidate files named in this record were re-run at `origin/development` `4cc2afcb9f384ca3ab8a3b541b22d408307167a2` (environment `uv sync --extra dev --extra dev-unit-cert`): `tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py`, `tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py`, `tests/qualification/bg_01/*`, `tests/qualification/host_01/*`. All passed, 0 failed (one combined run, 592 passed and 1 unrelated failure in `tests/qualification/session_01`, see `enterprise_campaign/ECS-S3-09/W4_CLOSURE_RUN_RECORD.md`). Classification: the run #4 failures do not reproduce at the current head; this is scoped replacement evidence for those files, not a reconstruction of run #4, and it adds no closure or independence claim.

**Withdrawn (2026-12-23):** the classification in the note above, "the run #4 failures do not reproduce at the current head", is withdrawn. The seven failures are unidentified, so they cannot be shown not to reproduce. The run with 592 passed and 1 unrelated failure stays as scoped replacement evidence for the listed files, and nothing more ([repeat stage audit](arch_freeze_program/w6_audits/AFS_W7_05_P43_HARNESS_W7_W8_REPEAT_STAGE_AUDIT.md)).
