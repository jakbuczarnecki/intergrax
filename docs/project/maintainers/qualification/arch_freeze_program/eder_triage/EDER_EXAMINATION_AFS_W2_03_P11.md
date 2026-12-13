# EDER examination of the rows P8 left undetermined (AFS-W2-03-P11)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Tree examined: `development` at `264a70fbc` (includes #1803, the P8 record).
Implementer session: local_a107a227-4b62-4408-a894-686a2b04748a.

Author: the implementer of this package. This is NOT an independent reading. It changes no `register.jsonl`
row and claims no closure. Verdicts are my reading of code at the tree above; "not checked" means exactly that.
Source of the rows and notes: `EDER_EXAMINATION_AFS_W2_03_P8.md` sections 2-4.

Verdict values as in P8: FIXED, PRESENT, PARTLY, NOT A PRODUCT DEFECT, UNDETERMINED.

## 1. Result in short

- EDER-F-0174: the 12 runs exit 0 at this tree. All 12 SHAs were found in tracked records. No impact rule had to
  be added; the rule set that already exists (`EVOL_X_TREE_IMPACT_RULES`, `test_wd_evol_x_tree_mapping.py`) covers
  the eight evol_x paths.
- EDER-D-0141: 8 production producers examined (P8 counted 11 text hits of `TaskRequest(`; I list the distinct production
  sites, see section 3). No tenant-scoped enqueue drops an identity it holds. Two system-task producers have no initiating identity
  and are documented, not given one. No product change, so no RED/GREEN test.
- EDER-D-0104 and D-0109: the wording in `MCP_SERVER_X_GAP_REGISTER.md` is corrected (docs only). The feature is not
  built.
- The remaining "not checked" notes are settled with file:line. One P8 verdict is revised: the security audit
  trail of D-0135 is a library plus a wiring function with no production-host caller (PARTLY, see 5.4). No product
  defect that contradicts a product claim was found, so no product file changed.

## 2. EDER-F-0174, the 12 certification runs

Closure condition: `build_impact_map.py --since-sha exits 0 for all 12 cert SHAs (bounded run, AR-15d)`.

Where the SHAs come from (tracked records, no untracked log used):
`docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/TOOL_RUN_LOG.md` lines 37-48
(rows `A5-impact-<stage>`), and the same table in
`docs/project/maintainers/qualification/arch_freeze_program/continuation/CAMPAIGN_B_V5_EQUIVALENCE.md` (R25, 12
SHAs). The two tables agree. All 12 SHAs were found; none is missing. Ten distinct commits (CONFIG-X = COMPAT-X,
STATE-X = CTRL-X); all ten exist as commit objects in this clone (`git cat-file -t` = `commit`).

Command per SHA: `uv run python scripts/enterprise_audit/build_impact_map.py --since-sha <sha> --output
.tmp/session/p11/<sha>.json`, run once per distinct SHA, exit code taken from the command itself.

| Stage | since_sha | Exit now | Exit in Campaign A (TOOL_RUN_LOG) |
|---|---|---|---|
| TENANT-X | `5ccb72fccd4e3820ebdc9c18008afe6f7d59f558` | 0 | 1 |
| CONFIG-X | `84b8739b8b6e62c8e580e26ca3011f6aa46d457a` | 0 | 1 |
| COMPAT-X | `84b8739b8b6e62c8e580e26ca3011f6aa46d457a` | 0 | 1 |
| STATE-X | `bd54941d933069b8bfb2819bb819c1cbdbe71576` | 0 | 1 |
| TRACE-X | `fac9a43f3b128fde63541d2b56ebd8f4a751e8fb` | 0 | 1 |
| CTRL-X | `bd54941d933069b8bfb2819bb819c1cbdbe71576` | 0 | 1 |
| GOV-X2 | `318a4d835534ef5c48575f4649551c957dacd8ea` | 0 | 1 |
| EBH-5 | `33ecf19cc020b112d9e586c87b49e819202f5d6d` | 0 | 1 |
| DUP-X | `a7d83925b375b5f08eb0f175ced2c17fa026bba9` | 0 | 1 |
| EVOL-X | `7a4f279fd8c0986431941c77283d872ea5b0c1ba` | 0 | 0 |
| ENT-AUDIT-X | `5f178174e2462b038d544b61192a666d5b0ca79f` | 0 | 0 |
| MCP-SERVER-X | `919e34b8f9fbccfc62a16205d8647d6e6070ce45` | 0 | 0 |

Verdict: FIXED at this tree for the run. The rules that make it pass:
`intergrax/platform/enterprise_audit/impact_map.py` `_EVOL_X_TREE_CHECK_IDS` and `EVOL_X_TREE_IMPACT_RULES`
(about lines 250-262; seven prefixes, covering `_constants.py`, `adapters`, `conftest.py` named in the dossier),
pinned by `tests/qualification/ent_audit_x/unit/test_wd_evol_x_tree_mapping.py` (passes, section 7).
Limits: this is a run at one tree, not the "exact SHA with log or JUnit committed" the closure condition asks for;
the stdout of the runs is not committed by this package. "Bounded run, AR-15d" was not separately measured.

## 3. EDER-D-0141, `TaskRequest(` producers

Contract: `intergrax/queueing/contracts/task_queue.py:142-158`. `identity: TaskExecutionIdentity | None = None`.
The contract does NOT require identity on every request: it is optional by design and pinned as such by
`tests/qualification/pdc_x/d7/test_d7_enqueue_identity.py::test_task_request_is_backward_compatible_without_identity`.
The requirement is on producers that have an initiating principal: they carry it (ADR-PDC-07: carry, never mint).

Production sites in `intergrax/` and `applications/` (test files excluded). The P8 count of 11 counted
the `TaskRequest(` text hits; the 8 distinct production producers are:

| Site | Tenant-scoped | Sets identity | Verdict |
|---|---|---|---|
| `intergrax/runtime/task/queued_host_task_execution_adapter.py:65` | yes | yes: principal from `request.user_id`, trace from `request_id`; no principal raises `producer_identity_required` | OK |
| `intergrax/runtime/vendor_knowledge/sync_jobs.py:250` (`enqueue_job`) | yes | yes: `origin_principal_id`/`origin_trace_id` of the job; none raises `producer_identity_required`; recovery copies both (`enqueue_recovery`) | OK |
| `intergrax/tools/providers/message_bus/service.py:69` | yes | yes: trusted `identity` argument, else the governed task principal (`_caller_identity`, :43-48); tool input cannot set it | OK |
| `intergrax/memory/retention_sweep.py:280` (`memory_retention_sweep_task_request`) | yes | takes `identity` from the caller and carries it unchanged; default `None` | OK as a builder. No production caller (also P8, EX-D2-03 NOT_COMPOSED), so nothing drops an identity today |
| `intergrax/queueing/providers/document_store/document_store_task_queue.py:1327` (`_request_from_row`) | yes | re-reads the stored `identity` dict back into the request | OK (read-back, not a producer) |
| `applications/local_workspace_application/background_ingest/worker_handler.py:121` | yes | carries the four canonical ids it validated. `BackgroundExecutionIdentity` (`intergrax/runtime/background_execution/bootstrap.py:30`) has no principal or trace field, so none is held and none is dropped. This request is passed in-process to `handle_background_ingest_task_request`, not enqueued | OK |
| `intergrax/runtime/task/worker_bootstrap.py:328` (`schedule_artifact_retention_sweep`, Celery beat trigger) | yes (per tenant) | no | SYSTEM TASK, no initiating identity (below) |
| `applications/local_workspace_application/host/artifact_retention.py:174` (`ArtifactRetentionSweepSchedule._run`) | yes (per tenant) | no | SYSTEM TASK, no initiating identity (below) |

The two system sweeps are timer-driven: no user, no request and no principal exists at the enqueue point. The
only identity available would be a made-up service principal, which ADR-PDC-07 and the comments at the other sites
("never minted or defaulted") exclude. Documented, not changed. Whether system tasks should carry a
platform-owned service identity is an Operator decision (EX-D7-03), not a code defect: the contract allows
`None`.

Verdict D-0141: PARTLY stays the honest word for the row (the adoption gap is closed for the three request-driven
producers and tested in `tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py`; system tasks are
open by decision). No tenant-scoped enqueue that holds an identity drops it, so no RED/GREEN test and no
product change. Fix pre-G2: No.

## 4. EDER-D-0104 and EDER-D-0109, gap register wording

File: `docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md` (rows at lines 82 and 84,
CRLF endings kept).

| Row | Code fact | Old wording | New wording |
|---|---|---|---|
| D-0104 / REQ-MCP-S-03 | `intergrax/applications/_shared/mcp_host_mount.py:82 mount_mcp_definition_on_harness_host` mounts one definition; no multi-definition compose function exists | "Reconciled in P2-P8 (scoped): multi-definition ASGI composition path reconciled" | "Open limitation (corrected wording): only a single-definition mount exists; composing several definitions is NOT implemented, no two-definition test" |
| D-0109 / REQ-MCP-O-02 | `intergrax/applications/_shared/mcp_engine_concurrency.py:46 McpEngineConcurrentCallAdmission` caps concurrent tool calls (code `mcp_concurrent_call_limit_exceeded`); no session cap exists | "concurrent session cap implemented in `mcp_engine_concurrency.py`" | "only a concurrent tool-call cap exists ... a concurrent MCP session cap is NOT implemented" |

Limitation stated: one MCP definition per host mount; concurrency is bounded per tool call, not per session. The
features are not built (not asked). The closure conditions of both rows (L1 test with two mounted definitions;
session cap with L2 test) stay unmet. The original requirement rows (lines 27 and 56) are kept verbatim, as the
register's own note says.

## 5. The remaining "not checked" notes

### 5.1 F-0113, the S2b clause (scope authority)

S2b = retrieval source scope (EDER-N-0001 title: "relocated to `intergrax/contracts/rag_retrieval_source_scope.py`
without deciding who may bind").

- The contract: `intergrax/contracts/rag_retrieval_source_scope.py:174-190` (`bind_...`, `reset_...`, context
  manager); the public RAG input schema excludes `allowed_source_ids`
  (`tests/unit/tools/providers/rag/test_rag_source_scope_seal.py:55-136`); step metadata cannot widen the scope
  (`test_nt14_step_metadata_cannot_widen_rag_scope.py`).
- Who may bind (the clause "S2b scope authority tested"): `applications/local_workspace_application/host/source_scope_authority.py:36`
  `LkwSourceScopeAuthority` (grant with signature `:42`, `require_granted :50`, `guard :63`), composed at
  `host/factory.py:226`; tested by `applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py`
  (ECS-S5-39: no grant, forged grant and empty scope are rejected with `source_scope_not_host_granted`).
- Limit: the authority lives in the LKW application; other hosts have no equivalent. That generic decision is the
  Operator item EDER-N-0001 (`EDER_DECISION_MAP.json`, OPEN_NEEDS_OPERATOR), unchanged here.

Verdict: the clause is met for the shipped LKW host (PRESENT, tested). F-0113 closure itself needs the
independent audit. The LKW authority test and `test_rag_source_scope_seal.py` were read, not run, in this package; only the NT-14 test was run (section 7).

### 5.2 F-0164, the doc clauses

- "EBH-5/6/7 claims hold only from `8bfee643f`": recorded at
  `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:400` and
  `docs/project/maintainers/qualification/EC09_EC12_EC23_BLOCKER_RECEIPT.md:36`. `8bfee643f` is an ancestor of
  this tree (`git merge-base --is-ancestor`). PRESENT.
- "dynamic-import scanning covers all of intergrax": `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py:93-118`
  walks `_TIER0 = intergrax/` (`:16`); the negative control outside `intergrax/cli` is at `:123-128`. PRESENT.
- "new gate in the freeze selection": the gate carries the `gate` marker (`:13`), so the manual full unit gate
  (`-m "gate and not no_ci"`) selects it. The receipt `EC09_EC12_EC23_BLOCKER_RECEIPT.md:38` itself says it is NOT
  listed in the enterprise-audit `FREEZE` mode. So membership holds for the CI gate selection and does not hold
  for the enterprise-audit FREEZE manifest. PARTLY, as the receipt already states.

### 5.3 EX-D5-05, tenant on `OnlineEvaluationObservation`

- The base model now has `tenant_id: str | None` with a non-blank validator:
  `intergrax/runtime/architecture/online_evaluation_models.py:27,30-35`. The residual-matrix text "tenant_id absent
  from the base model" (`PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md:80`) is out of date on that point.
- Write path: `record_shadow_observation` stamps `TenantOnlineEvaluationObservation` when a tenant is given
  (`intergrax/runtime/architecture/online_evaluation.py:98-118`); `_stamp` refuses a foreign-tenant row
  (`online_evaluation_registry.py:95-101`); the tenant-scoped registry is selected when the host has a tenant
  (`intergrax/applications/_shared/evaluation_wiring.py:64-65`); adaptive signal emission passes `task.tenant_id`
  (`intergrax/runtime/adaptive/signal_emission.py:77,111`).
- Still open: `tenant_id` is optional on the base model and on the default path (`evaluation_wiring.py:57-58`: the
  untenanted registry "must not be shared between tenants"). That is the untenanted-host case already accepted as
  EX-L-09 and awaiting an Operator decision.

Verdict: PARTLY. The stated defect (no tenant on the model) is gone; mandatory tenant is an Operator decision. No
product change.

### 5.4 EX-D6-02, composition of the D6 controls

Per control, whether a production host path (`intergrax/`, `applications/`, not tests, not scripts) composes it:

| Control | Composed | Evidence |
|---|---|---|
| R024 security configuration | yes | `assert_product_host_security_configuration` called at `intergrax/applications/_shared/harness_host_runtime.py:383,756` |
| R016 plugin provenance | yes (as an injected admission) | `harness_host_runtime.py:365,386,440` |
| R020 audit trail | NO | `resolve_security_audit_trail_wiring` (`security_audit_trail_wiring.py:37`) is called only by `scripts/maintenance/check_immutable_security_audit_trail.py:23,35` and probe scripts; the only production use of `SecurityAuditTrail` is the in-memory trail at `production_agent_capability_runtime.py:191` |
| R009 credential revocation | NO | `ScopedCredentialBroker` (`intergrax/integrations/credentials/broker.py:30`) is constructed in no production module; the revocation test uses it directly |

This revises P8 section 4.2 row D-0135 ("FIXED"): the trail and the validator exist and are tested, but the trail
is not composed into a product host, so D-0135 is PARTLY, and D-0132 "FIXED for the tested path" stays limited to
the broker library path. Whether this contradicts a product claim: the open row EX-D6-02 already says "no production
composition of the D6 controls" and its closure condition is a host-factory composition plus an integration test, or
a downgrade of the matrix rows. That is a feature/composition package (T-AF2-RW-SUPPLY), not a defect fix in this
package. No product change. Fix pre-G2: only if the Operator keeps the R020/R009 rows as claimed capabilities.

### 5.5 D-0143, tenant scope in the artifact write path

- Write: `ArtifactStore.put` (`intergrax/runtime/nexus/artifacts/store_base.py:108`); versions are keyed by the
  artifact's own `(tenant_id, artifact_id)` (`in_memory_artifact_store.py:41-48`; sqlite `put`
  `sqlite_artifact_store.py:230-239` selects `MAX(version)` per `tenant_id AND artifact_id`), so a write in one
  tenant cannot append a version to another tenant's artifact.
- The tenant of a production write comes from the run, not from tool input: `plan_context_invocation.py:69-75`
  passes `state.tenant_id` into `ToolOutputSpiller.spill_if_large` (`spill.py:98-107`).
- Authorization is by design not in the store (`store_base.py:103` "tenant checks ... belong to the governed access
  port"). The port checks the tenant before any store call (`governed_access.py:305-306`, `:403-406`) and answers a
  foreign id as not found (`:443-446`). Tests: `tests/qualification/pdc_x/d8/test_xd10_tenant_and_ttl.py` (cross-tenant
  read denied, denial does not reach the store, foreign id not found, sweep of one tenant never touches another).
- Observation, not a defect against a claim: `Artifact`/`put` do not reject a blank `tenant_id`
  (`models.py:59-65` validates only the digest). No product claim says they do.

Verdict: PRESENT as designed (FIXED for the claim "cross-tenant read denied"). Fix pre-G2: No.

## 6. What changed

- `docs/project/maintainers/qualification/mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md`: two table cells (section 4).
- This file.
- No product file, no test file, no `register.jsonl` row. `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py`
  watches product files; none changed, so no `KNOWN_PENDING` entry was added.

## 7. Tests run

One pytest process, no `-n`: `test_xd10_tenant_and_ttl.py`, `test_d7_enqueue_identity.py`,
`tests/unit/queueing/test_rw_recovery_producer_identity_behaviour.py`, `test_wd_evol_x_tree_mapping.py`,
`test_nt14_step_metadata_cannot_widen_rag_scope.py`: 34 passed. The 10 impact-map runs of section 2 are the
F-0174 evidence. Not run: the LKW source-scope authority test, the freshness test (no product file changed).
