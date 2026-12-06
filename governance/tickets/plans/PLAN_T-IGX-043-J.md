# PLAN T-IGX-043-J — PT-WF scaffold (ARCH-FREEZE development tor)

Status: this plan is narrower than the PT-WF scope of the ticket: it covers the G-09 harness slice and the experiment / debug tenant-authority slice only, and claims **no FRZ row** (§4). E2–E4 product work remains BLOCKED on Campaign B-1. Canonical wave: `WP12_TICKETS_DRAFT.md` row PT-WF; **AR-44**. Signature and lifecycle state are recorded in the ticket, not in this file.

## 1. Purpose

Keep qualified on `development`: G-09 (tenant-scoped evaluation registry on STRICT/PRODUCT harness hosts) and tenant authority on the experiment workflow and debug surfaces (related prior art: finding F-D5-07 in `PLAN_T-IGX-041-E`). Conditional E2–E4 repairs and the RW gate tests of the ticket's other rows are not covered by this digest (§4.2).

## 2. Prerequisites

- `SCOPE` formally valid on train (blocked until `T-AF2-RW-PLAN-AUDIT` PASS).
- **PT-B01** diagnostics when required by DAG.
- No concurrent edit of `harness_host_runtime.py` with TENANT batch.

## 3. Write set (initial, to be detailed before `plan_pending`)

Retained unchanged because the RW plan generator reads this heading and its tables. It is the initial indicative record, grants no write authority and is superseded by section 3A. The gate declaration of 3.1 is not covered by this digest (§4.2); the ticket reference to 3.1 points to this record.

| Area | Paths (indicative) |
|------|---------------------|
| G-09 / harness | `applications/_shared/harness_host_runtime.py`, `evaluation_wiring.py` |
| E2 | `runtime/execution/runtime.py` |
| E3 | `compat/langchain/documents.py` |
| E4 | `experiments/store.py`, `debug/router.py`, `experiments/workflow.py` |

### 3.1 RW gate test (FRZ-BND-06 / NT-BND-06-1)

| Path | Marker |
| --- | --- |
| `tests/unit/architecture/test_rw_gates_transport_semantics.py` | NT-BND-06-1 — transport adapter must not construct or interpret `RuntimeEvent` semantics |

## 3A. Write set (exact)

| Path | Intent |
|---|---|
| `intergrax/applications/_shared/harness_host_runtime.py` | G-09; edit only to repair a failing node of §7 |
| `intergrax/applications/_shared/evaluation_wiring.py` | G-09; same limit |
| `intergrax/experiments/store.py` | Tenant-scoped list / get; same limit |
| `intergrax/experiments/workflow.py` | Tenant authority on register / decide / run; same limit |
| `intergrax/debug/router.py` | Tenant authority on debug routes; same limit |
| `tests/unit/applications/test_harness_evaluation_wiring.py` | G-09 negatives and regression |
| `tests/unit/debug/test_wf_debug_tenant_authority.py` | Debug tenant negatives |
| `tests/unit/experiments/test_experiment_workflow.py` | Workflow tenant negatives |
| `tests/unit/experiments/test_wf_experiment_store_tenant.py` | Store tenant negative |
| `governance/tickets/T-IGX-043-J.md`, `governance/tickets/plans/PLAN_T-IGX-043-J.md` | Ticket and plan |

No other path. `governance/tickets/plans/regression_scope_fc3_bundle.txt` is read only.

**Tier statement:** product paths are inside the `intergrax/` package (Tier-0 `intergrax/experiments/`, `intergrax/debug/`; shared application wiring `intergrax/applications/_shared/`). Tests are under `tests/unit/`. No path under `agents/` or `applications/` changes, and no `intergrax/` module may gain an import from them.

## 4. Test contract

### 4.1 Covered

The negatives of §7.1 and §7.5, the regression nodes of §7.3 and the commands of §7.4. They are slice evidence, not FRZ row evidence.

### 4.2 Not covered by this digest

| Item | State | Why / what it needs |
|---|---|---|
| FRZ-BND-06 (`NT-BND-06-1`, `tests/unit/architecture/test_rw_gates_transport_semantics.py`) | not covered | The file is absent, and the tracked queue adapter `intergrax/queueing/providers/document_store/document_store_task_queue.py` constructs a `RuntimeEvent`, so the gate needs a repair-or-boundary decision first: plan amendment |
| FRZ-OWN-02 (`NT-OWN-02-1`, contract census) | not covered | test file absent; amendment |
| FRZ-PLG-01, FRZ-PLG-02, FRZ-PLG-06, FRZ-PLG-07 (`test_rw_gates_plugin_contracts.py`) | not covered | test file absent; amendment |
| FRZ-PRD-08 (`test_rw_gates_production_only_bypass.py`) | not covered | test file absent; amendment |
| FRZ-TEN-01 and `NT-WF-A01` (`test_wf_tenant_evaluation_fail_closed.py`) | not covered | this digest adds and claims nothing for the row; the missing file needs an amendment |
| E2 (`intergrax/runtime/execution/runtime.py`), E3 (`intergrax/compat/langchain/documents.py`), E4 beyond the landed tenant checks (`NT-WF-NEG-E2/E3/E4-01`) | BLOCKED on Campaign B-1 | product paths and negatives enter by amendment after B-1 |
| Owner-repair batch (`tests/unit/applications/test_wf_fail_closed.py`, not present) | not started | amendment |

The ticket's traceability to these rows stays open; signing this digest satisfies none of them.

## 5. Out of scope

Everything of §4.2; TENANT work (T-IGX-051-A); FC-1 / FC-3 overlapping edits without a recorded merge order; `scripts/`, `.github/`; FRZ promotion; FCS; merge to the RW train; `ARCH_FREEZE_CLOSED`. `harness_host_runtime.py` is not edited concurrently with the TENANT batch or PT-FC1.

## 6. Path to a green PT-WF regression

The ticket records the PT-WF regression as blocked (batch AF-W3-BATCH-15-19: 13 of 14 queue nodes red and 15 application reds). This digest does not claim that regression and grants no authority to repair paths outside §3A. Order: (1) run the §7 commands and record results; (2) every remaining red is attributed to an owner ticket; (3) a red owned by T-IGX-043-J outside §3A needs a plan amendment or a separate repair ticket with its own approval; (4) T-IGX-043-J is not closed while any attributed red stands.

## 7. Test contract (fala 3 — verified node ids)

Notation: pytest node ids on `development`; the §7.1 and §7.3 ids were first collected @ `2c521ccd5` (2026-11-21, logs `.tmp/session/arch-freeze/REGRESSION-78-fala3/`).

### 7.1 Negative tests (`NT-WF-*`; red-first not demonstrated, see §7.5)

| Node id | Assertion | Pytest node id | Slice |
|---------|-----------|----------------|-------|
| NT-WF-G09-01 | STRICT + online registry without `tenant_id` → validation error contains `G-09` | `tests/unit/applications/test_harness_evaluation_wiring.py::test_validate_evaluation_wiring_strict_online_registry_requires_tenant` | G-09 (**green** @ `aac4b083b`) |
| NT-WF-G09-02 | `assert_evaluation_assembly_valid` raises `EvaluationAssemblyError` for same wiring | `tests/unit/applications/test_harness_evaluation_wiring.py::test_validate_evaluation_wiring_strict_online_registry_requires_tenant` (second assert in test) | G-09 (**green**) |
| NT-WF-G09-03 | baseline release requires trend comparison when configured | `tests/unit/applications/test_harness_evaluation_wiring.py::test_validate_evaluation_wiring_rejects_baseline_without_trend` | G-09 (**green**) |

E2–E4 negatives are not part of this contract (§4.2). The "red-first" wording of the ticket test contract is superseded by §7.5.

### 7.2 FC-3 regression anchor (batch 78 file bundle; PLAN_T-IGX-043-C §6)

When `regression_nodes.txt` is absent from the plan package, use the file bundle (same as fala 1–2 session record):

`governance/tickets/plans/regression_scope_fc3_bundle.txt` (copied from `.tmp/session/arch-freeze/REGRESSION-78-fala1/regression_scope.txt` with path fixes).

Regression command (one process, one test slot):

```text
uv run pytest $(grep -v '^#' governance/tickets/plans/regression_scope_fc3_bundle.txt | tr '\n' ' ')
```

(PowerShell: read non-comment lines from `regression_scope_fc3_bundle.txt` into one `pytest` invocation.)

ENV (fala 3): `uv sync --extra dev-ci` plus `langchain-core` / modality extras as in `REGRESSION-78-fala2/env_collect_blocked.md` when collect errors cite missing modules.

### 7.3 WF evaluation regression nodes (PT-WF harness scope)

| Node id | Pytest node id |
|---------|----------------|
| NT-WF-REG-01 | `tests/unit/applications/test_harness_evaluation_wiring.py::test_resolve_evaluation_wiring_options_maps_profile_fields` |
| NT-WF-REG-02 | `tests/unit/applications/test_harness_evaluation_wiring.py::test_wire_application_evaluation_builds_registry_and_bridge` |
| NT-WF-REG-03 | `tests/unit/applications/test_harness_evaluation_wiring.py::test_build_harness_host_runtime_wires_evaluation_policy_bundle` |

### 7.4 Commands (this ticket)

1. G-09 / harness: `uv run --frozen pytest tests/unit/applications/test_harness_evaluation_wiring.py`
2. Tenant authority: `uv run --frozen pytest tests/unit/debug/test_wf_debug_tenant_authority.py tests/unit/experiments/test_experiment_workflow.py tests/unit/experiments/test_wf_experiment_store_tenant.py`
3. FC-3 batch bundle: command in §7.2 (run in the background)
4. Before push: `uv run python -m scripts.governance.igx_gov ticket` with `Ref: governance/tickets/T-IGX-043-J.md`

No `-n`; `-p no:cacheprovider` is not used, because it aborts in this repo. The repository pytest plugin isolates cache and basetemp per invocation, so no cache or basetemp option is passed.

### 7.5 Tenant-authority negatives and red-first procedure

| Node id | Pytest node id | Assertion |
|---|---|---|
| NT-WF-TA-01 | `tests/unit/debug/test_wf_debug_tenant_authority.py::test_wf_debug_authenticated_foreign_query_tenant_rejected` | authenticated caller naming a foreign tenant is rejected |
| NT-WF-TA-02 | `tests/unit/debug/test_wf_debug_tenant_authority.py::test_wf_debug_experiment_cross_tenant_mutations_rejected` | cross-tenant experiment mutation is rejected |
| NT-WF-TA-03 | `tests/unit/experiments/test_experiment_workflow.py::test_wf_session_registration_rejects_foreign_tenant` | foreign-tenant registration is rejected |
| NT-WF-TA-04 | `tests/unit/experiments/test_experiment_workflow.py::test_wf_session_decide_rejects_foreign_experiment` | decision on a foreign experiment is rejected |
| NT-WF-TA-05 | `tests/unit/experiments/test_experiment_workflow.py::test_wf_session_run_rejects_foreign_record_before_execution` | foreign record is rejected before execution |
| NT-WF-TA-06 | `tests/unit/experiments/test_wf_experiment_store_tenant.py::test_experiment_store_scopes_list_and_get_by_tenant` | list and get are tenant scoped |

Red-first procedure (not run for this digest; **no red-first claim** exists until its logs are recorded). The pin is the 40-hex HEAD of the implementation branch, recorded before running. Each group uses its own detached worktree (per `/igx-worktree`) at the prefix, overlaid with only the listed test files from the pin:

| Group | Prefix | Overlay and command |
|---|---|---|
| NT-WF-TA-01..05 | `6e4017c86c8b1ca3ade3853793dbb48a9eabecb2` (parent of `2c6d7af1a`) | overlay `tests/unit/debug/test_wf_debug_tenant_authority.py` and `tests/unit/experiments/test_experiment_workflow.py`; `uv run --frozen pytest` with the five NT-WF-TA-01..05 node ids of the table above |
| NT-WF-G09-01, -03 | `3497faa58d21095e1ac6dbec1dad0edfbd571c60` (parent of `aac4b083b`) | overlay `tests/unit/applications/test_harness_evaluation_wiring.py`; `uv run --frozen pytest` with the two node ids of §7.1 |

NT-WF-TA-06 carries no red-first claim and is not part of the procedure. A negative is red-first only if it fails on its assertion at the prefix and the same command passes at the pin; a collection or import error is not a behavioural red and is recorded as such.

## 8. Continuation cross-ref (fala B2 — E2–E4 deferred, harness noop)

No product edit on paths in §3 rows **E2–E4** in this wave (Campaign **B-1** not confirmed; `SCOPE` / `T-AF2-RW-PLAN-AUDIT` remain open per §2).

### 8.1 Harness re-qualification (G-09)

Historical record: §7.4 command 1 was re-run at head `bab8114d8` on branch `af-dev-pt-wf` (includes G-09 follow-up qualification from slice 1).

```text
uv run python -m pytest tests/unit/applications/test_harness_evaluation_wiring.py -q -o cache_dir=<scratch>/pt-wf-b2/cache --basetemp=<scratch>/pt-wf-b2/bt
```

(Historical command; the current commands of §7.4 pass no cache or basetemp options.)

**12 passed** (2026-11-21). Logs: `.tmp/session/arch-freeze/REGRESSION-78-falaB2/` (optional).

Fala 5 close re-run @ `e61e5136a` on `af-dev-fala5-close` (development tor pin; E2–E4 untouched): same command — **12 passed** (2026-11-21).

### 8.2 E2–E4 continuation (status unchanged)

| Slice | Gate | Continuation |
|-------|------|----------------|
| E2 | Campaign B-1, MEP §F E2 | Name `NT-WF-NEG-E2-01` by plan amendment after B-1 |
| E3 | Campaign B-1, MEP §F E3 | Name `NT-WF-NEG-E3-01` by plan amendment after B-1 |
| E4 | Campaign B-1, MEP §F E4; F-D5-07 | Name `NT-WF-NEG-E4-01` by plan amendment after B-1 |

Cross-ref: `PLAN_T-IGX-043-C` §2 (`SCOPE` includes Campaign B-1/B-2); `PLAN_T-IGX-041-E` (F-D5-07). Owner-repair batch (`tests/unit/applications/test_wf_fail_closed.py`) not started.

## 9. wf-exec continuation (operator UNBLOCK @ `e69e1ff58`, 2026-11-21; historical record)

Branch `af-dev-wf-exec` from pin `e69e1ff58` (`ci-smoke` G-09 centralization). No E2–E4 product edit; Campaign B-1 still gates implementation (§8.2).

### 9.1 Documented provisional pytest anchors (not plan closure)

| Node id | Proposed pytest node id @ `e69e1ff58` | Slice |
|---------|---------------------------------------|-------|
| NT-WF-NEG-E2-01 | *(negative TBD post B-1)*; anchor `tests/unit/runtime/execution/test_execution_runtime.py::test_inference_root_runtime_binds_identity_authority_budget` | E2 (**BLOCKED**) |
| NT-WF-NEG-E3-01 | `tests/unit/compat/langchain/test_documents.py::test_from_langchain_rejects_missing_tenant` | E3 (**BLOCKED**) |
| NT-WF-NEG-E4-01 | `tests/unit/experiments/test_experiment_workflow.py::test_experiment_session_echo_workflow` | E4 (**BLOCKED**) |

SSOT continuation: `docs/project/maintainers/qualification/arch_freeze_program/continuation/WF_E2_E4_STATUS.md`.

### 9.2 Verification of that wave

Harness command 1 was skipped then (no harness or `evaluation_wiring` change).

## 10. Landed changes outside the write set (not approved by this digest)

Commits referencing this ticket changed paths that §3A does not list. Signing this plan does not approve, authorize or review them; each needs a separate Operator authority record or an independent review.

| Commit | Paths outside §3A |
|---|---|
| `e6b1d97f7` (2026-11-21) | `intergrax/applications/_shared/evaluation_assembly_resolver.py` |
| `4179af496` (2026-11-23) | `intergrax/applications/_shared/harness_auth.py`, `intergrax/experiments/models.py`, `intergrax/experiments/persistence_contract.py`, `intergrax/rag/document_loaders/compat/legacy_runtime_document.py`, three test files |
| other test and fixture commits of this ticket | test and fixture files not listed in §3A |

## 11. Amendment A1 - FRZ-BND-06 transport-semantics gate and queue adapter repair

Supersedes, for `FRZ-BND-06` (`NT-BND-06-1`) and the write set of 11.5 only: the `FRZ-BND-06` row of section 4.2 and the closing sentence of 4.2 as far as it concerns that row; the sentence "No other path" of section 3A, which gains the paths of 11.5; and the exclusion "Everything of §4.2" of section 5 as far as it covers those paths, including `intergrax/runtime/events/` and `intergrax/queueing/`. Everything else is unchanged. Not implemented before a recorded approval of this digest.

### 11.1 Gap at base `93d1efd89d47b684571c366ba8c37e3e9dc16a83`

The gate file is absent. `DocumentStoreTaskQueue._emit_queue_lifecycle_event` in `intergrax/queueing/providers/document_store/document_store_task_queue.py` constructs a `RuntimeEvent`, and `_queue_lifecycle_payload` chooses its typed payload and task state: a queue transport adapter defines runtime event semantics.

### 11.2 Decision: repair, no boundary exception

A new runtime-owned module `intergrax/runtime/events/queue_lifecycle.py` builds the payload and the event from typed canonical identity, tenant id, document task id and a lifecycle event type, and records it on the bus. The adapter keeps only row parsing and identity checks and calls it. Event type, phase, payload keys and values, tenant authority and the silent-skip conditions are unchanged.

### 11.3 Gate

`NT-BND-06-1` parses (AST) every module under `intergrax/queueing/`, `intergrax/hosting/`, `intergrax/integrations/providers/message_bus/` and `applications/*/mcp/`, and the transport modules of `intergrax/applications/_shared/` (`mcp_*.py`, `fastapi_*.py`, `*_http_*.py`). A missing scan root or pattern is a failure. No module is exempt. It covers both construction and interpretation of `RuntimeEvent` and its envelopes (`rw_plan.v1.json`, row `FRZ-BND-06`).

Governed namespaces are `intergrax.runtime.events` (package and every submodule) and `intergrax.contracts.runtime_event`. A transport module may bind from them only these three names, in the `from <module> import <name>` form: `RuntimeEventType` from `intergrax.runtime.events.runtime_event`, `RuntimeEventBus` from `intergrax.runtime.events.event_bus`, `record_queue_lifecycle_event` from `intergrax.runtime.events.queue_lifecycle`. Violations:

1. any other imported name, whether a class, function, constant or module: `RuntimeEvent`, envelope, codec and payload classes; interpretation, coercion and parsing functions; `import intergrax.runtime.events.payloads` and any other `import` of a governed module, with or without `as`; `from intergrax.runtime import events`; `from intergrax.runtime.events import payloads`; `from intergrax.contracts import runtime_event`; star imports; the same targets written as relative imports;
2. a string literal naming a governed module passed to `import_module` or `__import__`;
3. an annotation naming `RuntimeEvent`, also as a string, on a parameter, return value or variable (a transport function that accepts or returns the event);
4. a call that constructs `RuntimeEvent` (direct name, alias or module attribute, including `model_validate`, `model_validate_json` and `model_construct`).

Synthetic negative inputs cover each form of items 1 to 4, among them an imported payload function, `import intergrax.runtime.events.payloads`, an imported interpretation function and a function parameter annotated `RuntimeEvent`; positive inputs cover the three permitted bindings. Limit, stated and not claimed: attribute reads on an unannotated value that never names the type are not detected statically, because hosting events carry attributes of the same names. If the gate finds an offender other than the queue adapter, the implementer stops and escalates.

### 11.4 Red-first

(R) commit adds the gate test; the repository-scan node `test_nt_bnd_06_1_transport_adapters_hold_no_runtime_event_semantics` fails at R with `AssertionError` naming the queue adapter. (G) commit adds the runtime module and repairs the adapter; all nodes pass. The test blob is identical at R and G; no overlay. Both red-first log paths are bound in `write_set.extra_paths` of `rw_plan_bindings.v1.json` by the `T-IGX-073-E` settlement note before the prefix run.

### 11.5 Exact write set

- `tests/unit/architecture/test_rw_gates_transport_semantics.py` (new)
- `intergrax/runtime/events/queue_lifecycle.py` (new)
- `intergrax/queueing/providers/document_store/document_store_task_queue.py`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-BND-06_prefix_<sha8>.log` (new)
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-BND-06_pin_<sha8>.log` (new)
- `governance/tickets/T-IGX-043-J.md`, `governance/tickets/plans/PLAN_T-IGX-043-J.md`

Settlement of the row in the ledger files is owned by T-IGX-073-E and is not in this write set. If a gate over runtime modules or the impact map rejects the new module, the implementer escalates instead of editing outside this set.

### 11.6 Disposition of the earlier implementation

Commits `0e499ade2` (R), `c02f3944c` (G) and `2a6185740` (logs) were made after a chat go-ahead on the first text of this amendment, before an approval was recorded on the ticket, and their gate did not meet 11.3. They are withdrawn by a normal revert commit, and the ledger settlement by `b36d78b60`; history is not rewritten. Their SHAs and logs are not red-first evidence. The work is redone as new R and G commits only after a recorded approval.

### 11.7 Verification

`uv run pytest tests/unit/architecture/test_rw_gates_transport_semantics.py tests/qualification/pdc_x/d7/test_d7_enqueue_identity.py tests/qualification/pdc_x/d7_repair/test_q2_head_of_line.py tests/qualification/pdc_x/d7_repair/test_q3_conditional_claims.py tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py -q`, plus the unit tests that import the queue adapter; `uv run ruff check` on the changed Python files; `uv run python -m scripts.governance.igx_gov ticket`. Nine failures of this set exist unchanged at the base (impact map entry for `intergrax/llm/messages.py`; eight vendor knowledge sync tests); the set must show no other failure.

## 12. Amendment A2 - FRZ-BND-06 full transport coverage

Supersedes 11.3 (scan scope and permitted bindings), 11.4 (run pair and counted evidence) and 11.5 (write set) for `FRZ-BND-06` only. The rest of section 11, including the grammar items 1 to 4 and the queue adapter repair, stays in force. Not implemented before a recorded approval of this digest. No requirement narrowing.

### 12.1 Gap at `b2358bc0e10fb0b3be90147170f8f08bdf087bd9`

`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` (row `FRZ-BND-06`) requires an inventory and gate for hosting, queue, MCP and HTTP transport adapters; each accepts a typed payload and owns no runtime semantics. The 11.3 scope (201 modules) does not read most HTTP adapters. The runs of prefix `4bb21af586b5` and pin `4fad6fe94883` witness the queue adapter only; they stay tracked and are not counted.

### 12.2 Inventory and scan scope

A transport module is any non-test Python module under `intergrax/`, `applications/` or `agents/` that meets at least one rule:

1. the 11.3 scope;
2. it lies under `intergrax/fastapi_core/`, `applications/*/serving/` or `applications/*/hosting/`;
3. it imports, statically or through a literal `import_module`/`__import__`, a server or broker framework: `fastapi`, `starlette`, `sse_starlette`, `aiohttp`, `flask`, `django`, `tornado`, `websockets`, `uvicorn`, `http.server`, `socketserver`, `mcp`, `fastmcp`, `grpc`, `celery`, `aio_pika`, `pika`, `kafka`, `aiokafka`, `nats`, `azure.servicebus`.

The gate computes the set from these rules, so a new adapter is read without a list edit. A missing root, pattern or rule match is a failure. No module is exempt. At the gap SHA rules 1 to 3 select 402 modules.

Classified as not transport adapters (they receive no request or message); the approving delegate decides this classification with the digest: `intergrax/debug/formatters.py`, `progress_service.py`, `store.py` (debug read services that import governed event modules); `applications/lab_application/host/integration_wiring.py`, `applications/poc_template_application/host/integration_wiring.py` (composition roots that wire a store); `intergrax/runtime/` modules including the observability exporters of HARNESS-W5; outbound vendor clients. A repair must not move event interpretation into any of the five named files.

### 12.3 Offenders and decision: repair

| Module | Gap | Decision |
| --- | --- | --- |
| `intergrax/debug/router.py` | reads events from the store and projects `RuntimeEvent` attributes (`_runtime_event_item`, `task_runtime_events`) | repair: the read and projection move to the runtime |
| `applications/local_workspace_application/serving/runtime_event_metadata.py` | imports `RuntimeEvent`, filters by event type and reads payloads | repair: the read and aggregation move to the runtime |
| `intergrax/debug/app.py` | annotates and passes a `RuntimeEventPersistence` handle | no product change; covered by the handle rule of 12.4 |
| `applications/local_workspace_application/serving/fastapi_router.py` | same | no product change; same rule |

Product changes:

- new `intergrax/runtime/events/transport_read.py`: frozen typed `RuntimeEventView` and `read_task_runtime_event_views(store, *, task_id, tenant_id, limit)`; field values, the task-then-run fallback and tenant scoping are unchanged;
- new `intergrax/runtime/events/tool_event_summary.py`: `RUNTIME_EVENT_SUMMARY_KEY`, `build_runtime_event_summary`, `runtime_event_summary_is_safe`, `collect_runtime_events` and `read_tool_event_summary(store, *, task_id, run_id, candidate_run_ids, tenant_id)`, holding the store reads, TOOL_* aggregation and redaction rules now in the application module; no store gives the same empty summary; output unchanged;
- `intergrax/debug/router.py` maps `RuntimeEventView` to its response model; `runtime_event_metadata.py` keeps only the derivation of candidate run ids from the task result and attachment of the summary to metadata; its test imports the moved functions from the runtime module.

HTTP responses do not change.

### 12.4 Grammar changes

The permitted bindings of 11.3 gain exactly: `RuntimeEventPersistence` from `intergrax.runtime.events.persistence_contract`, as an injection handle only; `RuntimeEventView` and `read_task_runtime_event_views` from `intergrax.runtime.events.transport_read`; `RUNTIME_EVENT_SUMMARY_KEY` and `read_tool_event_summary` from `intergrax.runtime.events.tool_event_summary`. This widens the allowed list, so a new violation item is added:

5. in a transport module, an attribute access (including a method call) or a `getattr` on a parameter, variable or `self` field annotated `RuntimeEventPersistence`, also as a string or inside a union.

Rejected alternative: no permitted store binding, with a new contracts-level opaque handle. It changes the signatures of the debug factories, the progress service and the application router without removing any semantics from a transport. Limits, stated and not claimed: a handle reached without such an annotation or through an alias, attribute reads on unannotated event values, computed dynamic imports, and routes registered without a decorator.

### 12.5 Tests and red-first

File `tests/unit/architecture/test_rw_gates_transport_semantics.py`:

- `NT-BND-06-1`, counted: `test_nt_bnd_06_1_transport_adapters_hold_no_runtime_event_semantics`. At (R2) it fails with `AssertionError` naming `intergrax/debug/router.py` and `runtime_event_metadata.py`, and no other module; at (G2) it passes.
- `test_nt_bnd_06_1_refuses_each_semantics_form` (existing, extended) and new `test_nt_bnd_06_1_refuses_runtime_event_handle_use` (item 5 forms); `test_nt_bnd_06_1_permits_the_three_hand_off_bindings` extended with the new bindings and a handle pass-through.
- new `test_nt_bnd_06_2_inventory_reads_every_adapter_rule`: synthetic repository with one module per rule of 12.2; each is selected; an empty rule is a failure.
- new `test_nt_bnd_06_3_route_handlers_declare_typed_payloads`: every parameter of a decorated route, tool or resource handler in the scan set that has no `Depends(...)` default is annotated, and not with bare `dict`, `Any`, `object` or `Mapping`. A measurement at the gap SHA read 134 decorated handlers and no such parameter (the 8 unannotated parameters all have a `Depends(...)` default). This node is a regression gate with synthetic negatives, not red-first evidence. If it finds a real untyped payload, the implementer escalates.

(R2) changes only the test file; (G2) changes product files; the test blob is identical, no overlay. New runtime tests may be added in (G2) as `tests/unit/runtime/events/test_transport_read.py`. Both log paths are bound by a `T-IGX-073-E` note before the prefix run. A repository-scan offender other than the two named, or a gate or impact map that rejects a new module, means escalation.

### 12.6 Exact write set

- `tests/unit/architecture/test_rw_gates_transport_semantics.py`
- `tests/unit/runtime/events/test_transport_read.py` (new)
- `intergrax/runtime/events/transport_read.py` (new)
- `intergrax/runtime/events/tool_event_summary.py` (new)
- `intergrax/debug/router.py`
- `applications/local_workspace_application/serving/runtime_event_metadata.py`
- `applications/local_workspace_application/tests/test_runtime_event_metadata.py`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-BND-06_prefix_<sha8>.log` (new)
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/RED_FIRST_EXECUTION_FRZ-BND-06_pin_<sha8>.log` (new)
- `governance/tickets/T-IGX-043-J.md`, `governance/tickets/plans/PLAN_T-IGX-043-J.md`

Ledger settlement stays with `T-IGX-073-E` and is not in this write set.

### 12.7 Verification

One pytest over the gate file, the new runtime test, `tests/unit/debug/test_api.py`, `tests/unit/debug/test_wf_debug_tenant_authority.py`, the two application tests above, `tests/unit/runtime/architecture/test_harness_w5_typed_observability_transport_gate.py` and `tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py`; failures present at the base are compared by node id and no new one is allowed. `uv run ruff check` on changed Python files; `uv run python -m scripts.governance.igx_gov ticket`.

### 12.8 Related records, outside this write set

- `MCP-SERVER-X` mapping (A8-022): the MCP adapter roots are inside this gate. Residual R-P8-01 still closes only after check X-A8-022 and an independent audit (MEP-AF2 v2.1, WP12-Q16); this amendment does not close it.
- `PLAN_T-IGX-050-C` states 60 declared exceptions. That was true when its package was published; `EX-D6-05` makes the register hold one more. The signed 050-C plan is a historical record and is not edited. The correction needed is in `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md`: a dated Table A row for `EX-D6-05` and the count 61. Owner: `T-IGX-050-C` (owner of that document), by its own amendment; not done here.

### 12.9 Authorization, review findings and execution notes (2026-12-06)

- Authorization: mandate `governance/mandates/M-002.yaml` (OD-AF-M002) replaces the recorded-approval and delegate-signature conditions of sections 11 and 12; the review and qualification conditions stay.
- Review findings: A2 was reviewed CHANGES_REQUIRED before M-002 (PR #927 body). No findings text exists in the PR comments, the decision register row E-8(a), `PLAN_T-IGX-152-B.md` or the records they link, so no finding is addressed here and sections 12.1 to 12.8 apply unchanged. No requirement is narrowed.
- Inventory: a module under a `tests` directory, a `conftest.py` and a `test_*.py` or `*_test.py` file are test modules and are not selected. At base `f708701c6` rules 1, 2 and 3 select 201, 140 and 138 modules; their union is 402.
- Item 5 is scope-aware: a handle name is visible in the function that annotates it and in nested functions that do not rebind it by a parameter; a `self` field is visible in its class. A sibling handler whose parameter of the same name has another type is not a handle use.
- `NT-BND-06-1` reports every offending line in its assertion message, so the prefix log names each offending module.
- `NT-BND-06-3` reads 139 decorated handlers at base `f708701c6` and finds no untyped payload parameter.
- Extra node: `test_nt_bnd_06_2_missing_rule_root_fails` (a missing `applications/*/hosting` root fails) and `test_nt_bnd_06_2_repository_rules_each_select_modules`; synthetic negatives of `NT-BND-06-3` are `test_nt_bnd_06_3_refuses_untyped_handler_payload`.

## Plan digest

Computed with `uv run python scripts/governance/plan_digest.py governance/tickets/plans/PLAN_T-IGX-043-J.md`. The value is recorded outside this file, because a plan cannot contain its own digest.
