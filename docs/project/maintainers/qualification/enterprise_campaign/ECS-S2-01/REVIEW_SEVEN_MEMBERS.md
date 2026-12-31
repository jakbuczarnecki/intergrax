# Independent shim check: seven COMPAT-X members (ECS-S5-42-REV7)

> Record note (orchestrator, not part of the review): the text below is the reviewer's report, copied unchanged. The
> reviewer is a separate AI session (`igx-reviewer`, item ECS-S5-42-REV7, 2026-12-31) that wrote neither the modules
> nor their records; it is not an external audit. The worktree was at `14e40e3919` when the review was started. The
> three corrections were applied to `COMPAT_EXACT_DELTA.json` (causes of the entries that name modules 2, 4 and 5) and
> `EVIDENCE.md` in the commit that adds this file.

Static, read-only review of `D:\Projekty\_wt\intergrax\ec-integration`. I had no shell and ran no tests or scanner. Advisory only, not a certification.

**Result:** none of the seven is a compatibility shim or a parallel authority. Four are CONFIRMED and three are CONFIRMED WITH CORRECTION.

## Limit on the label (all seven)

- By my reading of the code, `TRANSLATION_ONLY` comes only from the keyword fallback (`_compat_x_classifiers.py:77-78`). Each module has callables that fail the real translation test (`_compat_x_ast_signals.py:688-705`).
- The parallel-authority check does not apply to keyword-only hits (`_compat_x_ast_signals.py:576-598, 663`). "No parallel authority" is therefore my judgement, not a scanner result.
- None of the seven contains a re-export of an old name, an alias, a deprecated parameter or an old-format reader.

## 1. `worker_recovery_governed_fulfillment_composition.py`: CONFIRMED

- **Trigger:** `adapter`, first at line 75; also 76, 78, 79, 130, 133.
- **Evidence:** One builder (103-175) constructs and connects services. It makes no admission or dispatch decision. Sync and async adapters share one `governed_dispatch` (126-135), so they are not old and new paths. No file remains at the old `autonomous_work` path; `impact_map.py:280-284` keeps that name only as a removed-path mapping.
- **Owner:** Governed dispatch belongs to `governed_task_scoped_qualified_capability_execution_dispatch.py:45`; admission to the injected `WorkerExecutionAdmissionPort` (117).
- **Users:** Three unit-test modules import it. I found no importer in `intergrax/`, `agents/` or `applications/`, although its docstring says "Production" (4, 93).
- **Record:** No error found. "Moved" fits the tree; "now imports" needs Git history.

## 2. `tools/core/run_tenant_handler.py`: CONFIRMED WITH CORRECTION

- **Trigger:** `adapter`, line 13 only (import of `invocation_wiring_adapter`).
- **Evidence:** Two current handler bases. `RunTenantScopedToolHandler` (36-46) passes on run tenant and identity. `RunTenantBoundToolHandler` (49-71) refuses a missing or mismatched tenant and overwrites the input tenant.
- **Against the claim:** `tools/registry/tenant_binding.py:28-36` implements a similar missing/mismatch check. It imports this module's error and reason codes and compares against the same run tenant. This is duplicated logic, not a competing authority.
- **Owner:** The run tenant value is set by the invoker (`runtime/nexus/tools/invoker.py:2372`). This module enforces it.
- **Users:** 19 production files, all under `intergrax/tools/`.
- **Correction:** The cause names one "tenant-scoped handler base". The file has two, and the second refuses calls. `EVIDENCE.md:196` ("repeats `ServiceToolHandler.execute` and adds the run tenant") describes only the first.

## 3. `integrations/contracts/document_parser.py`: CONFIRMED

- **Trigger:** `translate`, line 57 (`translate_audio`) and line 58 (its docstring).
- **Evidence:** One data model and three protocols without logic (15-68). "Translate" means speech translation. "Facade" (26) describes the parser protocol, not an old API.
- **Owner:** This module owns the contract. Provider selection belongs to `integrations/registry/media_resolution.py:18-32`; Whisper implements transcription (`providers/document_parser/whisper/adapter.py:34, 38`).
- **Users:** 56 files including tests: integration providers and registry, RAG loaders, tool wiring and the document tool service.
- **Record:** Correct. The docstring is a second trigger, so renaming the method alone would not clear the hit.

## 4. `tools/providers/database/handlers.py`: CONFIRMED WITH CORRECTION

- **Trigger:** `adapter`, line 6; also 10 and 30.
- **Evidence:** `_InvocationBoundSqlHandler` (25-32) refuses raw SQL when the port is a `RelationalStoreExecutionAdapter`, then delegates to the base.
- **Against the claim:** That adapter calls itself an "adapter over legacy RelationalStore transport" (`relational_store_execution_adapter.py:4`). The handler uses the class only to reject it, so it closes that path.
- **Owner:** The invocation-bound port is supplied through `invocation_wiring_adapter.py:70`; the profile-store adapter is built in `tools/registry/wiring.py:304-305`.
- **Users:** `database/bundle.py:15` and one test module.
- **Correction:** "Tenant binding" is too broad. The file compares no tenant; it refuses one store type. `DatabaseDescribeSchemaHandler` (43-44) does not have this guard.

## 5. `tools/providers/document/handlers.py`: CONFIRMED WITH CORRECTION

- **Trigger:** `adapter`, line 8 only.
- **Evidence:** `_AllowlistedSourceHandler` (20-30) confines `source_path` to the wired read allowlist, then calls the service.
- **Owner:** Path rules belong to `tools/providers/filesystem/allowlist.py:20-38`, which this file calls rather than copies.
- **Users:** `document/bundle.py:13` and one test module.
- **Correction:** The cause says "tenant binding". This file contains no tenant logic; it confines paths. `EVIDENCE.md:397` describes it correctly.

## 6. `tools/providers/graph/handlers.py`: CONFIRMED

- **Trigger:** `adapter`, line 13 only.
- **Evidence:** Raw Cypher is refused when graph RAG is enabled (30-34). A node naming another tenant is refused after the read (42-48).
- **Owner:** The run tenant comes from the request; the store is the wired `graph_store` (`graph/service.py:19-23`).
- **Users:** `graph/bundle.py:13` and one test module.
- **Record:** Acceptable, but the binding is partial: a node without `tenant_id` is returned to any run (46).

## 7. `tools/providers/records/handlers.py`: CONFIRMED

- **Trigger:** `adapter`, line 11 only.
- **Evidence:** One base (37-46) refuses a missing run tenant and puts the run tenant into the context. All six handlers use it.
- **Against the claim:** The missing-tenant check is repeated in the service (`records/service.py:56`, through `run_bound_tenant_id`). Both use the same value and the same refusal, so there is no second decision source.
- **Owner:** Partition confinement belongs to `records/service.py:49-57`.
- **Users:** `records/bundle.py:21` and two test modules.
- **Record:** Correct.

## Not established

- That the worktree is at `14e40e3919`, and the `introduced_by` commits, PR numbers and measured SHAs.
- The scanner's actual output, counts and fingerprints.
- Dynamic imports, and whether an out-of-tree host calls module 1.
- Whether the configured database port is really "tenant-checked", as the docstring at `database/handlers.py:26` says.
- The text of the Operator decisions cited in the records; I did not open those files.

DONE: seven modules reviewed; no shim or parallel authority found; four CONFIRMED, three CONFIRMED WITH CORRECTION (modules 2, 4, 5).
