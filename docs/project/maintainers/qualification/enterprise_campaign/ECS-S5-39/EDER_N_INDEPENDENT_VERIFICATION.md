# ECS-S5-39 - independent verification of EDER-N-0001 and EDER-N-0002

Verified revision: `a84fa5e3692c6c7860213cf24047611b298dc988` (merge of PR #1607). Verification V-DSP, contract C-DSP.
Verifier: host session `local_22b471a2-613d-46ca-82f5-123d26f775c2`, sub-agent `agent-aa68a11dcc1d793b2`. The verifier implemented nothing under review and changed no product code.
Object under review: the delivery recorded in `EDER_N_DISPOSITION_RECORD.md`.

## Verdicts

| Row | Closure condition (register, unchanged) | Verdict |
|---|---|---|
| EDER-N-0001 | "Binding authority named and enforced at the composition root, or the relocation recorded as a scoped limitation." | MET (first branch) |
| EDER-N-0002 | "One canonical definition with the other tier importing it through a neutral contract, or an explicit statement that the mirror is intended." | MET (first branch) |

## Method

Own probes, written for this verification and run against the verified revision (session-local file under `.tmp/`, not committed), plus the delivered tests.

## EDER-N-0001 probes

| Probe | Observed |
|---|---|
| `POST /v1/local_workspace/run` with `allowed_source_ids` and no grant | 403 `source_scope_not_host_granted` |
| `/run` with five smuggled forms (nested `metadata`, `context`, `options`, case variant, trailing space with `_hydrate_legacy`) | 200, the step is reached, no retrieval scope is bound |
| Mutant: the guard replaced by identity | 200 and the caller's sources are bound, so the first probe is not vacuous and the guard is the enforcement |
| Ports handed to the scheduler, task control, interaction intake and MCP wiring | all are the guarded port |
| Interaction intake (strict host, signed request), control without a scope | 200, no scope bound |
| Interaction intake with `allowed_source_ids` in the payload metadata | refused with `source_scope_not_host_granted` before the step; no scope bound; over HTTP the answer is 500, not 403 |
| Background ingest task built from a job | metadata keys are fixed; no `allowed_source_ids` |
| `model_runtime_proof` composition | no `/run` and no intake route (404); the search route rejects an extra `metadata` field (422) |

`git grep` confirms `agents/local_search/steps/search_job.py` as the only production binder; `tests/unit/architecture/test_rag_source_scope_single_binder_gate.py` passes.

### Unwrapped entry points

- Background ingest worker (`host/background_worker_factory.py` uses `runtime.execution`): it does not break the condition. The only registered task is ingest, its runtime task is built by `build_background_ingest_runtime_task` from a fixed key set, and no job field is copied into metadata under a free name. No input path can carry a scope to the binder.
- `model_runtime_proof/runtime.py`: it does not break the condition. It is a proof-only, in-process composition; its routes build task metadata from fixed fields and accept no free metadata, so no caller can assert a scope.

Both are structural facts, not enforcement: a later route or task kind added to either composition with caller-supplied metadata would need the guard first.

## EDER-N-0002 probes

- `NexusPlannerKind` and `NexusClassifierKind` are the same objects in `intergrax.contracts.orchestration_enums`, in the application wiring module and in the runtime wiring module.
- Own AST scan of all tracked enum classes (test directories excluded): `NexusPlannerKind`, `NexusClassifierKind`, `MergeStrategy` and `MultiAgentOrder` are each defined once, in the contracts module. The equal value sets found between runtime and application code (commit status, conversation audience, readiness, risk level) are separate domain vocabularies, not orchestration enums.
- `test_nexus_kind_enums_single_definition` passes.

## Observations (neither changes a verdict)

- The intake refusal surfaces as 500 `internal_error` instead of 403.
- `model_runtime_proof` activation of the reference registry projection fails with `RevisionTrustAdmissionNotComposedError`; the delivered test `test_global_document_store_resolver_unchanged_after_session_close` is red for that reason. The probe above used the test registry projection. This is outside both rows.
- The limits listed in the disposition record (per-process key, dynamic access not seen by the binder gate) stand.

## Register effect

Both rows move to `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED. Severity, impact class, next track, closure conditions, audit-need field and triage blockers are unchanged. Impact stays `UNKNOWN` and the audit need `tbd`: closing does not classify them (precedent: EDER-F-0091 was closed with impact `UNKNOWN`). Because the audit need is undecided, this record is also cited as `independent_audit_ref`, so the closure satisfies the stricter reading.
