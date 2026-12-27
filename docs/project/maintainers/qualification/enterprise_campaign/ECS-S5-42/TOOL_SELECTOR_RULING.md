# Ruling on tools that trust other selectors, partly bound tools and `hitl.submit_response`

> **Status note, 2026-12-27.** The text below describes the revision it names. Since then ECS-S5-42-REC and ECS-S2-01-RP13 bound to the run tenant or the trusted identity: `records.*`, `cost.get_run_budget`, `cost.check_quota`, `cost.forecast_spend`, `platform.evaluate_feature_flag`, `memory.semantic_search` and five `hitl.*` tools; PR 2357 bound the RAG, message bus, notification and interaction tools and `eval.trajectory`. Residuals: `INDEPENDENT_CHECK_REC.md`. The other rows stand.

Revision read: `c5ebb39363313bb46bd8205366587c6760149481`. Follows `TOOL_TENANT_ARGUMENT_INVENTORY.md`.
Method: static reading by an independent AI reviewer in the same campaign (not an external audit). Nothing was run.
The orchestrator re-read the code for the points marked **confirmed**; everything else is the reviewer's reading only.

| Tool or group | Ruling | Severity |
|---|---|---|
| `records.*` (6) | DEFECT, live through `records.put` on `attestation_demo` (**confirmed**) | MEDIUM |
| `rag.search_by_metadata` | Not reachable: enabled on a host, granted to no shipped agent | latent MEDIUM |
| `rag.purge_collection` | Not reachable, same reason; a blank tenant is passed to the graph purge as `None` (**confirmed**) | latent HIGH |
| `memory.semantic_search` | Not reachable; the episodic branch has no user identity check (**confirmed**) | latent MEDIUM |
| `openai.*` (3) | Not reachable: the managed retrieval port is not wired | latent HIGH |
| `collaboration.*` (7) | Not reachable: no shipped host configures a suite | latent HIGH |
| `billing.*` (2), `crm.*` (3) | Not reachable: not configured | latent MEDIUM |
| `workflow.*` (5) | Not reachable: no orchestrator configured | latent MEDIUM, `cancel_run` HIGH |
| `database.query`, `database.execute` | Not reachable: the execution port is not carried over by the wiring | latent HIGH |
| `database.describe_schema` | Not reachable by a shipped agent | latent LOW |
| `graph.*` (2) | Not reachable: no graph store configured | latent HIGH |
| `braintrust.log_eval` | Not reachable by default | latent LOW |
| `hitl.submit_response` | Self-approval not possible; tool not reachable; approver id comes from the caller (**confirmed**) | latent LOW/MEDIUM |

"Not reachable" is a statement about shipped configuration, not a control. No written rule was found that makes the
host responsible for these bindings, so no group is ruled an accepted design.

## The live defect: `records.*`

- `intergrax/tools/providers/records/service.py`, `_store_partition`: a context without a tenant keeps the caller's key unscoped.
- `applications/attestation_demo` sets no tenant anywhere in its host or manifest, while its request body carries `tenant_id`,
  `partition_key` and `row_key`, which `agents/boundary_demo/boundary_demo_agent.py` passes to `records.put`.
- Effect: a run of tenant B that names tenant A's keys replaces tenant A's record.
- `tests/unit/tools/providers/records/test_records_tenant_scope.py::test_tenantless_context_keeps_unscoped_keys` asserts this behaviour.
- Exposure is low: a demo host with an in-memory store by default.
- Limit of the fix: the demo takes the tenant from the body, so binding separates honest tenants only.

## `hitl.submit_response`

The tool only writes a row to the human decision store. `intergrax/runtime/codecraft/ownership.py` states that stored
decisions are evidence only and never grant execution (**confirmed**). What remains is a record that may name a false
approver. `docs/project/architecture/CODE_CRAFT.md:373` still says the authorization gate reads that store (**confirmed**
as a contradiction with the code).

## Disposition

- **Repair in EC (item `ECS-S5-42-REC`):** `records.*` bound to the run tenant and refused when blank; the identity check
  of `memory.semantic_search` before both branches; the approver of `hitl.submit_response`; the `None` tenant of the graph
  purge if still present; the sentence in `CODE_CRAFT.md`. It starts after the run-tenant handler base class of PR 2357
  is on `development`, so that the class is not duplicated.
- **Operator decision needed:** the remaining latent rows. Nobody has accepted them as a limitation.

## Not checked

Vendor adapters, CRM and billing service bodies, `tenant_connection_auth.py`, the tenant of the RAG graph store, whether an
enabled but ungranted tool can be called outside production mode, third-party plugins and real deployment configuration.
`governed_contractor` accepts an integration profile from its environment, so a deployment could enable any of these providers.
