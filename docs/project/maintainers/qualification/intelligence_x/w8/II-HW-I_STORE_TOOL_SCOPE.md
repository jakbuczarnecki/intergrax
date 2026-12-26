Specification: docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md

# II-HW-I - store tool scope (phase A candidate)

State: candidate. Tests are written and imported, **not executed**. No PASS or
qualification is claimed.

Tests: `tests/unit/tools/providers/test_run_store_tenant_binding.py`.
Paths below are under `intergrax/`; `tp/` is `tools/providers/`.

## Task memory: already bound, no change

`memory.read`, `write`, `list_keys`, `search`, `delete_key` have no tenant, user or
task argument (`tp/memory/contracts.py:12-81`). Their only store access is the
`memory_view` (`tp/memory/service.py:46-160`). It is built per execution
(`runtime/nexus/uaep/uaep_executor.py:1243`) and takes the tenant from the
canonical request identity and the task from the execution context
(`runtime/task_memory/memory_view.py:56,62-69`); every read, write, list and delete
passes those two values to the store. `namespace`, `key` and `prefix` select only
inside that (tenant, task) partition; `namespace` is checked by the host access
policy (`memory_view.py`, `_guard_namespace`). No model argument selects a user.

## Store-selected tools: fixed

The wired store decides which data these tools reach. Their handlers are now
`RunTenantScopedToolHandler` and call a `_for_run` entry point, which runs
`require_run_store_tenant` (`tools/registry/tenant_binding.py`) before the store is
touched: the run tenant must exist, and `vectorstore_manager.bound_scope` must be a
`VectorStoreScope` of that tenant (`rag/vectorstore/vectorstore_manager.py`,
property `bound_scope`). Otherwise `TenantScopeRequiredError`. In-process service
functions are unchanged.

- `rag.list_documents`, `get_document`, `check_index_status`
- `rag.delete_documents`, `describe_collection`, `list_collections` (same gap, not
  named in the assignment or in the HW-F note)
- `vector_store.count`, `delete`, `list_collections`, `health` (their `tenant_id`
  argument may only agree with the run tenant)

## Source paths: existing allowlist applied where the host wires one

`ToolWiringContext.read_allowlist_roots` is available at the tool layer
(`tools/registry/wiring.py`). The catalog entry points of `rag.ingest_document` and
`schedule_ingest_job` now check `source_path` with the filesystem tools'
`resolve_allowed_path` and pass the resolved path on (`tp/rag/scope.py`,
`confined_source_path`). Refusal is `used=False` with `path_not_in_allowlist` or
`path_must_be_absolute`. A host with no roots is unchanged.

## Behaviour changes

- Production composition builds the store with `create_vectorstore_manager`, and
  `VectorstoreManager` cannot be constructed without a scope. A custom or
  duck-typed store that declares no `bound_scope` is now refused by the tools
  above, single-tenant hosts included: nothing at the tool layer proves a host is
  single-tenant.
- A host that wires one tenant's store and serves runs of other tenants (including
  a lab default tenant) is now refused by these tools. `rag.retrieve` and ingest
  keep resolving a store for the run tenant.
- A host that wires read roots now refuses relative paths and paths outside the
  roots on both ingest tools.

## Open

- Hosts without read roots: the ingest tools still read any local `source_path`.
  Closing this needs a security decision: call `require_read_allowlist_roots` in
  `confined_source_path`, which makes read roots mandatory for every ingest host.
- `bound_scope` namespace and workspace are not applied by `list_document_ids` and
  `get_document` (`VectorstoreManager` delegates both to the provider).

## Not verified

- `source_path` naming a directory or a path changed after the check: what the
  loader or the workflow worker follows inside it.
- `list_collections` of a provider may name collections of other tenants.
- The graph unlink of `rag.delete_documents` takes document ids only; the graph
  store's own scope is not checked.
- `rag.search_by_metadata` and `purge_collection` bind the tenant argument (HW-F)
  but do not check `bound_scope`; the in-memory and Qdrant providers refuse a
  foreign `tenant_id` themselves.
