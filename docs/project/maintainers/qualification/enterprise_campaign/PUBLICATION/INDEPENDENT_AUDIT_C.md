# Audit record: ECS-X-AUD-C, publication groups over the frozen baseline

- Item: ECS-X-AUD-C
- Candidate SHA: `7456984b56f86afcfc74800a66bc2dbf627dfc68` (as named by the order)
- Baseline G2: `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`
- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`

Reviewer: AI session, not an external audit

Method: code reading only. Nothing was run and no file was changed. Test results quoted in other records were not reproduced. Paths are relative to the candidate checkout `D:\Projekty\_wt\intergrax\ec-integration`. That checkout is on branch `ec-integration`; I had no shell and did not verify that the branch points to the candidate SHA.

These verdicts are advisory. They are not a G6 pass and not a merge review.

## 1. Result

No HIGH and no MEDIUM defect was found. Four LOW findings are open.

| Group | Verdict | Condition before publication |
|---|---|---|
| IDENTITY | ACCEPTED WITH FINDINGS (F1) | Marker for `bind_run`; migration text M1 |
| TOOL_AUTHORIZATION | ACCEPTED | Report version markers; migration texts M2 to M5 |
| TOOL_EFFECT | ACCEPTED WITH FINDINGS (F2) | Migration text M6 |
| GOVERNANCE_BOUNDARY | ACCEPTED WITH FINDINGS (F3) | Draft must answer the audit sink question; migration texts M7 to M9 |
| LEGAL_HOST | ACCEPTED WITH FINDINGS (F4) | Migration texts M10 and M11 |
| SKILL_REGISTRY | ACCEPTED | Correct the stale F5 text in the draft; migration text M12 |
| HARDENING | ACCEPTED | Reason for Class B stated; compatibility note M13 |
| PACKAGING | ACCEPTED | None |
| TOOLING | ACCEPTED | Note M14 |

**Precondition for every held-path group.** `held_path_freeze.v1.json` line 4 says `"phase": "FREEZE_HOLD"`. Policy line 528 says for that phase "no exception exists; a needed held change is an escalation and a new `G2`". The reopen drafts rely on exception records, which exist only in `POST_FREEZE` (policy lines 529 and 547). None of the six Class C groups can be published until the phase changes.

## 2. Findings

| Id | severity | path:line | defect | failure scenario |
|---|---|---|---|---|
| F1 | LOW | `intergrax/agents/persistence/declarative_run_binding.py:15-28`; call at `intergrax/agents/authoring/acp_run.py:327-331` | Breaking protocol change that the run-time check cannot see | An external invoker with the old `bind_run` passes `isinstance`, then raises `TypeError` at its first run |
| F2 | LOW | `intergrax/runtime/tools/idempotency_pre_effect_coordinator.py:213-227`; release condition at `intergrax/runtime/nexus/tools/invoker.py:546` | The key is completed with a failure although nothing was submitted | A call cancelled before submit is stored as done; a retry with the same key replays `task_cancelled` and never runs |
| F3 | LOW (latent) | `intergrax/runtime/hooks/llm_hooks.py:48` | The hook subject names a request tenant but no resource tenant | If LLM hooks are wired with a defense plugin, every tenant call is blocked |
| F4 | LOW (documentation) | `applications/legal_application/docs/BUILD_AND_DEPLOY.md:49` and `:237` | The listed extras do not match the project file | An operator who selects Cohere is told to add an extra that is already there |

### F1. `bind_run` has a new keyword without a marker
- **Code:** `acp_run.py:327-331` always passes `canonical_identity`. `DeclarativeToolInvokerWithRunBinding` is `runtime_checkable`, which checks method names and not signatures.
- **Effect:** it fails closed, so no identity is lost, but the integrator learns about it at the first run and not at wiring.
- **Smallest fix:** a version constant beside the protocol, plus text M1. A signature check at wiring would be better but is not required.

### F2. Cancel and deadline keep the idempotency key
- **Code:** the invoker releases a claim only when `boundary.failed_on_error and boundary.releases_claim()`. Cancel and deadline results (`invoker.py:1570`, `1589`, `1601`, `1614`) do not set `failed_on_error`. With certainty `NOT_STARTED`, the coordinator classifies them as `safe_terminal` and completes the key.
- **Effect:** the work is not repeated and no double effect is possible. A legitimate retry with the same key is refused its run.
- **Status:** not a regression against G2. `INDEPENDENT_DELTA_TSH.md` line 22 says cancel and deadline "settle as before", but does not name this consequence.
- **Smallest fix:** release the claim on these paths too when `releases_claim()` is true. Otherwise, state in M6 that a cancelled call needs a new key.

### F3. LLM hook subject would be denied
- **Code:** `MiddlewareExecutionSubjectFacet(tenant_id=tenant)` leaves `resource_tenant_id` empty. `tenant_scope.py:38-39` then returns "resource has no tenant and is not declared global".
- **Effect today:** none. I found no product caller of `llm_hook_context` or `run_llm_generation_hooks`, and the parity table marks the hook point as not wired.
- **Cause:** the inventory required by OPD-101 missed this producer.
- **Smallest fix:** pass `resource_tenant_id=tenant` at line 48.

### F4. Legal build document lists the wrong extras
- **Code:** `applications/legal_application/pyproject.toml:12` declares `llm-cohere-native`, `llm-ollama`, `observability-otlp`, `rag-langchain-embeddings`, `vector-qdrant` and `parsing-docling`.
- **Document:** line 49 says "`llm-ollama` extra only". Line 237 omits `llm-cohere-native` and `parsing-docling`.
- **Smallest fix:** correct both sentences.

### Observations, not counted as findings
- **Context hook after the build.** In `context_manager.py:301-305` the after-hook blocks after the core build has already written shared context. The node still fails, so no result is used.
- **Partial skill registry.** `intergrax/skills/registry/factory.py:35-63` restores the snapshot on `Exception` only. An interrupt or cancellation during bundle registration leaves partial changes.
- **Worker proof evidence.** `scripts/proof/dg001b_r5_qualification_support.py:574` accepts any `TypeError` from worker construction as the injected failure. A constructor that does not accept `tenant_coverage` would also raise `TypeError`. The current failing constructor matches the protocol, so there is no false success today. I did not check whether G2 had the same weakness.

## 3. What was checked and held

**Identity and tenant**
- A tenant or user conflict between the request and the carried identity is refused (`intergrax/contracts/request_identity_spine.py:65-76`).
- Unequal wired and run identities are refused (`intergrax/tools/registry/tenant_binding.py:39-48`).
- The invoker overwrites the tool request's tenant and identity from the run (`invoker.py:2371-2374`). I found no way to forge them through the invoker.
- Record tools refuse a call without a run tenant and use the run tenant for the partition (`intergrax/tools/providers/records/handlers.py:40-46`).
- Secret paths, human decisions, feature flags and semantic memory search are bound to the trusted identity. Remaining tool argument gaps are those accepted in OPD-142.

**Deny becoming allow**
- None found. A missing cost scope match now denies.
- `tenant_scope.py:18-40` denies a tenant-less resource unless it is declared global, and denies a resource that is both global and tenant-owned. No product code sets `resource_is_global=True`.

**Tool effects**
- I found no path that releases a claim after a submit, an admission or an admission in doubt. The redrive treats every exception as possibly effective.

**Legal host**
- An authenticated caller without a tenant gets 403. A body tenant or user that differs from the authenticated one gets 400.
- The body supplies identity only outside fail-closed wiring, or as the user when the credential names none. In the production posture the source is forced to `context_only`.
- The caller becomes a service principal and can never act as a human approver.

**Skills, packaging, scripts**
- Bundles cannot remove, replace or add beyond what they list. I found no other caller that bypasses the check.
- Each application's extras cover the providers in its shipped profile, and a test derives this. I read the test but did not run it.
- I found no proof or qualification script that reports success without running. Missing prerequisites give exit 3, a failed gate gives exit 4.

**Policy limits**
- One `getattr` was added in `intergrax/` within my groups (`invoker.py:240`). It reads one data field, type-checks it and falls back to `None`. This is not the forbidden "`getattr` / string-based vendor logic as architecture dispatch" (policy line 321).
- No added import breaks the tier rules.

**Known limits confirmed, not worse than stated**
- **Audit sink:** the bounded in-memory sink drops the oldest events beyond 10,000, warns once and counts the loss (`intergrax/runtime/agent_governance/audit.py:20-63`). The read adapter cannot report the loss. `FIXU_RECORD.md` states all of this.
- **Cost scopes:** forecasts accept non-tenant scope kinds without an ownership check (REC-5 / D6).
- **Packaging:** no image was built and no docling run was made (`FIXR_RECORD.md`).

## 4. Classes

| Group | Stated class | Judgement | Reason |
|---|---|---|---|
| IDENTITY | C | Right | Existing contract changed. Line 139: "Any change to an **existing** frozen public contract", C "even if \"small\"" |
| TOOL_AUTHORIZATION | C | Right | Allow/deny semantics change (line 133) |
| TOOL_EFFECT | C | Right | Outcome and claim semantics change (lines 133 and 139) |
| GOVERNANCE_BOUNDARY | C | Right | Allow/deny semantics and a public contract change (lines 133 and 139) |
| LEGAL_HOST | C | Right | Identity authority and refusal behaviour change |
| SKILL_REGISTRY | C | Right | Plugin framework (line 172) |
| HARDENING | B | Acceptable, reason needed | See below |
| PACKAGING | A | Acceptable | New allowed bindings, no ownership change (line 173) |
| TOOLING | A | Acceptable | Qualification harness, A or B (line 174) |

**HARDENING.** New response fields have defaults, and no ownership or decision semantics change. However, the debug endpoints now return 409 for three errors that were handled as generic value errors. The classification must say why these debug contracts are not frozen public contracts. Without that statement, line 139 applies, and line 44 sets the default to Class C.

## 5. Version markers

Rules applied:
- **Line 546:** "A new or evolved public contract carries an explicit version (see Public contract policy) and is Class C unless it only adds an optional, backward-compatible element inside an extension point".
- **Line 329:** new contracts are "explicit, typed, bounded, versionable, deterministic, fail-closed, vendor-neutral".
- **Line 331:** "**Breaking** an existing frozen public contract → **always Class C**."
- **Line 547:** a version change of a frozen contract needs an exception record and a Reopen Record.

No diff in these groups adds or changes a contract version.

| Contract | Marker needed | Smallest correct place |
|---|---|---|
| `DeclarativeToolInvokerWithRunBinding.bind_run` | Yes, breaking for implementers | Version constant beside the protocol, `declarative_run_binding.py:15` |
| `QuotaGovernanceReport` | Yes, a limit without `scope_kind` can now deny | Raise `schema_version` from `1.0.0`, `intergrax/runtime/architecture/cost_quota.py:50` |
| `TenantFairnessQuotaPlan` | Yes, same reason | Raise `schema_version` from `1.0.0`, `intergrax/runtime/architecture/tenant_fairness_quota.py:30` |
| `MiddlewareExecutionSubjectFacet` | Yes, new `resource_is_global` and a changed meaning of an empty resource tenant | Version constant beside the class, `intergrax/contracts/middleware_hook_semantics.py:19` |
| `AgentRunRequest` (`agent_run.v1`) | No change of the literal | The carried identity is private and the wire form is unchanged. State at `intergrax/contracts/agent_run.py:137-157` that it is runtime-only and lost on serialization |
| Tool execution request and wiring models, human decision output, task progress response | No existing version field seen | Name them in the Reopen Record (HARDENING: in the compatibility note) |

Absence of the `schema_version` change for `scope_kind` was already noted as INFO in `INDEPENDENT_CHECK_FIXB.md` (F6). Under line 546 it is required for publication.

## 6. Reopen drafts

Required in all drafts:
- State the `FREEZE_HOLD` precondition from section 1.
- Regenerate the file inventory. It was taken at `c410fc49e24dc8bb1d31e8384d80171322b1c426`, not at the candidate.
- Add the version markers and migration texts from this record.

| Draft | Invariants named | Missing |
|---|---|---|
| IDENTITY | INV-2, INV-3, INV-8, REL-6 | INV-5 (contracts first): `bind_run` and `AgentRunRequest` change |
| TOOL_AUTHORIZATION | INV-2, INV-8, REL-6 | INV-5 (quota contracts); INV-7 (persistence), because the record partition key changes |
| TOOL_EFFECT | INV-2, INV-3, INV-4, REL-1, REL-2, REL-3 | REL-6 and REL-4: claim settlement changes, persistence ownership must be stated as unchanged |
| GOVERNANCE_BOUNDARY | INV-2, INV-9, REL-5, REL-6 | INV-5 (`resource_is_global`) |
| LEGAL_HOST | INV-2, INV-5, INV-8 | REL-6 (refusal on identity conflict) |
| SKILL_REGISTRY | INV-5, INV-6 | REL-6 (a refused bundle must leave the registry unchanged) |

Two drafts need corrected content:
- **GOVERNANCE_BOUNDARY** asks whether a production host relies on the in-memory sink. The answer is **yes**. `intergrax/applications/_shared/declarative_tool_wiring.py:127-134` builds the boundary without a sink, and no shipped host passes a durable one. The draft must say so and state the REL-5 consequence: the governance trail is lost at restart and is incomplete after 10,000 events. The smallest improvement is for the read adapter to raise its integrity error when `dropped_event_count > 0`, and for the wiring to pass a durable sink through.
- **SKILL_REGISTRY** says finding F5 (removal of listed skills) is open. The code closes it at `intergrax/skills/registry/factory.py:56`.

The alternatives in the drafts are marked as reconstructed, not as records of past decisions. Keep that statement.

## 7. Required migration texts

Common rollback: revert the whole group to its G2 files. IDENTITY underlies TOOL_AUTHORIZATION, so revert TOOL_AUTHORIZATION first or both together. Rollback also restores the weaker checks of G2.

**M1. Run binding (IDENTITY)**
- Old: `bind_run` was called without an identity.
- New: it is always called with `canonical_identity`, which may be `None`. Conflicting tenants or users raise an error.
- Action: add the keyword to every own implementation and carry the identity to the tool call. Set the identity again after deserializing a request.
- Rollback: common. An implementation with the optional keyword also works with the old code.

**M2. Record storage (TOOL_AUTHORIZATION)**
- Old: record tools used the caller's partition key directly.
- New: the key is `intergrax.records.tenant.v1:<tenant>:<key>`. A call without a run tenant is refused.
- Action: old records are not reachable through the tools, and no migration is delivered. Before the upgrade, export them, decide the owning tenant of each and write them again under that tenant.
- Rollback: old code does not see records written after the upgrade. Export them first.

**M3. Secrets, feature flags and memory (TOOL_AUTHORIZATION)**
- Old: secret paths, flag users and memory users came from the call.
- New: secrets must lie under `tenants/<tenant>/`. Empty, `.` and `..` segments and backslashes are refused. Flag and memory users must equal the trusted identity.
- Action: move secrets to the tenant path. Make sure runs that use these tools carry an authenticated identity.
- Rollback: keep the secrets at the old paths until the upgrade is accepted.

**M4. Human decisions (TOOL_AUTHORIZATION)**
- Old: the approver was not required to be the verified human of the run.
- New: the approver comes from the trusted identity and must be a human user. The text `[recorded-by:hitl.submit_response]` is reserved in notes.
- Action: route approvals through a human login. Legal API callers are service principals and cannot approve with this tool. Remove the reserved text from own notes.
- Rollback: common. Review decisions recorded after the rollback, because the approver is no longer verified.

**M5. Cost quotas (TOOL_AUTHORIZATION)**
- Old: a limit whose scope did not match could let the request pass.
- New: a missing match denies. Identifiers that carry the scope only as a prefix, without `scope_kind`, also deny.
- Action: set `scope_kind` on every limit and check that each active tenant has a matching one.
- Rollback: remove `scope_kind` from stored data first, if the old model refuses unknown fields.

**M6. Tool outcomes and idempotency (TOOL_EFFECT)**
- Old: some failures before submit were stored as completed, and some codes and certainty values differed.
- New: an error proven to occur before submit releases the key, so the same key can run. A failure with a possible effect is stored as uncertain and refused. Cancel and deadline before submit still complete the key (F2).
- Action: check consumers that match outcome code or certainty. Use a new key after a cancelled call. Resolve uncertain entries through recovery, not by retry.
- Rollback: drain running tool calls first and resolve uncertain entries.

**M7. Resources without a tenant (GOVERNANCE_BOUNDARY)**
- Old: a tenant request could reach a resource that named no tenant.
- New: it is denied unless the resource sets `resource_is_global=True`. A global resource that also names a tenant is denied.
- Action: set `resource_tenant_id` in every own hook producer. Declare a resource global only if it is shared on purpose.
- Rollback: common. Remove the new field from own code, because the old contract does not have it.

**M8. Blocking hooks and execution start (GOVERNANCE_BOUNDARY)**
- Old: a context hook block did not stop the node. In strict or production posture, execution could be built without a context engine or model adapter.
- New: a block gives a failed node. Construction and run are refused when either part is missing. Lab posture keeps the skip.
- Action: review own context hooks that return a block. Configure both parts before the upgrade.
- Rollback: common. Blocks are advisory again after it.

**M9. Governance audit trail (GOVERNANCE_BOUNDARY)**
- Old: the in-memory sink grew without limit.
- New: it keeps the newest 10,000 events, warns once and counts the dropped ones.
- Action: hosts that need a complete trail must wire a durable sink. Shipped hosts do not. Watch for the warning and export before the limit.
- Rollback: common. Memory growth returns.

**M10. Legal identity (LEGAL_HOST)**
- Old: identity in the body could differ from the authenticated caller.
- New: a difference gives 400, and a credential without a tenant gives 403. Production accepts identity from the authenticated context only, whatever `LEGAL_IDENTITY_SOURCE` says.
- Action: give every credential a tenant. Remove tenant and user from request bodies or make them equal.
- Rollback: common. Clients that send matching values work with both versions.

**M11. Legal model provider (LEGAL_HOST)**
- Old: without `LEGAL_LLM_PROVIDER`, the host used Ollama.
- New: there is no default. `LEGAL_LLM_PROVIDER` wins, then `INTERGRAX_LLM_*`. Without a selection, or with an unknown name, the host refuses to start.
- Action: set `LEGAL_LLM_PROVIDER=ollama` to keep the old behaviour. Check whether `INTERGRAX_LLM_*` is set, because it now takes effect.
- Rollback: the explicit setting can stay.

**M12. Skill bundles (SKILL_REGISTRY)**
- Old: a bundle could remove or replace skills of others, and a failing bundle left partial changes.
- New: removal, replacement and unlisted additions are refused, and the registry is restored on error.
- Action: list every skill a bundle registers. Use a new skill identifier instead of replacing one.
- Rollback: common.

**M13. Debug endpoints (HARDENING)**
- Old: invalid, non-resumable and stale checkpoints were handled as generic value errors.
- New: they return 409. Progress responses have the new fields `task_snapshot_valid` and `task_snapshot_error`. Messages no longer repeat snapshot values.
- Action: treat 409 as a state conflict, not as an input error. Accept the new fields. Do not parse the message text.
- Rollback: common.

**M14. DG-001 proof scripts (TOOLING)**
- Old: `--env-json` was accepted, and an environment file was written to disk.
- New: the option and the file are gone. Qdrant is a prerequisite. Child output is redacted.
- Action: pass settings through the environment and start Qdrant. Delete old environment files, because they may hold credentials.
- Rollback: common.

PACKAGING needs no migration text. Images must be rebuilt to contain the new extras and system libraries.

## 8. Coverage

**Read in full**
- All nine group diffs, `PUBLICATION_CLASSIFICATION.md`, and the six reopen drafts of my Class C groups.
- `FIXR_RECORD.md` and `FIXU_RECORD.md`.
- Identity: `agent_run.py`, `request_identity_spine.py`, `declarative_run_binding.py`, `acp_uaep_shim.py`, `catalog_declarative_invoker.py`, `runtime_request_bridge.py`, `tenant_binding.py`, `run_tenant_handler.py`.
- Tools: the cost, platform, records, human decision and memory services, the records handlers, `cost_quota.py`, `tenant_fairness_quota.py`.
- Governance and hooks: `tenant_scope.py`, `audit.py`, `audit_read.py`, `defense_plugin.py`, `task_security_context.py`, `llm_hooks.py`, `middleware_context_builders.py`.
- Other: the skill registry factory and runtime, `registered_skill.py`, the model profile registry, `background_worker_constructor.py`, `dg001b_r5_worker_child.py`, the legal model selection test, the application dependency test.

**Read in part**
- The evolution policy, core invariants, operator decisions and campaign registers.
- `invoker.py`, `acp_run.py`, `nexus_execution_bound_catalog_tool_invoker.py`, `idempotency_pre_effect_coordinator.py`, `tool_operation_recovery.py`.
- `context_manager.py`, `graph_executor.py`, `application_security_wiring.py`, `security_assembly_resolver.py`, `declarative_tool_wiring.py`, `runtime_config_bridge.py`, `dependency_attempt_execution_boundary.py`, `run_route_identity.py`.
- Legal router, wiring, settings, build document and project file; the governed contractor identity wiring; the local workspace worker factory.
- Both DG-001 proof scripts, `dg001b_r5_qualification_support.py`, the formal closure preflight.
- `INDEPENDENT_CHECK_FIXB.md`, `INDEPENDENT_CHECK_REC.md`, `INDEPENDENT_DELTA_D01_TSG.md`, `INDEPENDENT_DELTA_TSH.md`, the tool tenant and selector records, `RESIDUALS_RES2.md`.

**Seen only as diff, surrounding source not read**
- `uaep_executor.py`, `intergrax/debug/` (`models.py`, `progress_service.py`, `router.py`), `checkpoint_resume_validation.py`, `paused_row_isolation.py`, `host_tenant_gate.py`, `agent_runtime_governance_factory.py`.
- `applications/legal_application/host/factory.py`, except the identity source line.
- The remaining DG-001 support and contract files, `intergrax_proof_reachability.py`, `generate_roadmap_replay_x_matrices.py`, `pdc_x_requirements.py`, and the scaffold, Dockerfile, project and lock files of PACKAGING.

**Not read**
- The other records under `ECS-S5-42/`.
- The reopen drafts and diffs of groups outside this order (LKW_HOST, LONG_RUNNING, MESSAGING, PERSISTENCE_PROVIDERS), except for single search hits.
- The G2 tree itself. Baseline behaviour was taken from the removed lines of the diffs.

**Not run**
- Tests, builds, images, scripts and any concurrency or process-loss check.

DONE: All nine groups were audited by code reading with no HIGH or MEDIUM defect and four LOW findings; publication still needs the POST_FREEZE phase, the version markers, the draft corrections and the migration texts.
