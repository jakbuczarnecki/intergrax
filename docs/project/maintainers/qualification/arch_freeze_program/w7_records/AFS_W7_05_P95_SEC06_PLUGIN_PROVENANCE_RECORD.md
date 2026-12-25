# AFS-W7-05-P95: third-party entry points on strict and product roots (FRZ-SEC-06 evidence)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

Evidence record only. It rates no row, proposes no acceptance or exclusion and changes no product code.

## 1. Outcome

**Product defect.** Groups for which a strict or a product configuration imports an unattested third-party entry point (shown by probe):

- `intergrax.memory_stores` (strict and product)
- `intergrax.rag.chunkers`, `intergrax.rag.retrievers`, `intergrax.rag.rerankers` (strict and product)
- `intergrax.policy_rules`, `intergrax.policy_definitions` (product non-strict only; strict refuses)
- `intergrax.decision_strategies`, `intergrax.decision_verification_stages`, `intergrax.decision_artifact_kinds` (strict and product, plugin named in the decision profile)
- `intergrax.decision_exposure_selection_strategies` (strict and product, plugin named in the decision profile; the discovery flag is not needed)
- `intergrax.execution_authority_policies`, `intergrax.execution_budget_allocation_policies` (strict and product, id set in `RuntimeConfig`)
- `intergrax.tool_selection_strategies`, `intergrax.tool_invocation_patterns` (id set in `RuntimeConfig`; shown at the resolver, which takes no posture input)

Two further public paths import without provenance, while the composition root for the same group refuses (section 4): an integration bootstrap helper and a context helper.

`PluginProvenanceAdmission` here always means an empty `AgentPackageTrustPolicy` with no key provider, so the third party is not attested. "Strict" is `execution_mode=STRICT`; "product" is `application_profile=PRODUCT` with a non-strict execution mode (`wiring_fails_closed`, `intergrax/applications/_shared/wiring_posture.py`).

## 2. Per-group table

Loader paths are under `intergrax/`. "Root" paths are under `intergrax/applications/_shared/` unless stated. `full root` is `wire_application_environment`. The group constants are in `core/plugins/discovery.py:23-41` (line in the first column).

| Group (constant line) | Loader; call that imports; selection | Switch and root path | Control before import | Result | Recorded decision naming the group |
|---|---|---|---|---|---|
| `intergrax.integrations` (:23) | `core/catalog_bootstrap.py:350` `register_plugins_with_report` (`core/plugins/discovery.py:334`); all discovered | `INTERGRAX_DISCOVER_PLUGINS`; `environment_wiring.py:351` | provenance admission, required on strict and product | REFUSED-BY-PROBE (strict also has a node: `test_supply_catalog_entry_point_provenance.py::test_strict_host_wiring_rejects_unattested_integration_and_context_plugins_before_import`). See section 4 | none |
| `intergrax.tools` (:24) | `core/catalog_bootstrap.py:363`; all discovered | flag; `environment_wiring.py:416` | provenance admission | REFUSED-BY-PROBE | none |
| `intergrax.skills` (:25) | `core/catalog_bootstrap.py:376`; all discovered | flag; `environment_wiring.py:416` | provenance admission | REFUSED-BY-PROBE | none |
| `intergrax.context` (:27) | `context/bootstrap.py:129` `bootstrap_context_catalog`, load at :200; all discovered | flag; `environment_wiring.py:355` | provenance admission (`context/bootstrap.py:196`) | REFUSED-BY-PROBE (strict node as for integrations). See section 4 | none |
| `intergrax.security_defenses` (:31) | `runtime/security/defense_plugin_loader.py:70`, load at :102; all discovered | flag; `environment_wiring.py:221`, called at :349 | provenance admission (`defense_plugin_loader.py:79`, :98) | REFUSED (`test_rw_supply_defense_plugin_provenance_required.py::test_sec_06_1b_strict_environment_wiring_requires_provenance`, `::test_sec_06_1d_product_non_strict_environment_wiring_requires_provenance`, `::test_sec_06_1_strict_root_refuses_unattested_defense_plugins`) | PDC-D6-R016 names the loader file, not the group |
| `intergrax.memory_stores` (:26) | `memory/resolver/discovery.py:57`, load at :81; all discovered | flag, and a memory feature that needs the catalog (`memory_wiring.py:231`); `environment_wiring.py:486` | none | LOADS UNATTESTED (strict and product, full root) | none |
| `intergrax.rag.chunkers` (:28) | `rag/bootstrap/entry_point_load.py:69` (`register_plugins_with_report` :89, no provenance argument); all discovered | flag (`rag/bootstrap/rag_stack_bootstrap.py:127`); full root with a tenant, `environment_wiring.py:401` | none | LOADS UNATTESTED (strict and product, full root) | none |
| `intergrax.rag.retrievers` (:29) | `rag/bootstrap/entry_point_load.py:96` (:141); all discovered | as chunkers | none | LOADS UNATTESTED (strict and product, full root) | none |
| `intergrax.rag.rerankers` (:30) | `rag/bootstrap/entry_point_load.py:148` (:181); all discovered | as chunkers | none | LOADS UNATTESTED (strict and product, full root) | none |
| `intergrax.policy_rules` (:32) | `runtime/policy/rules/plugin_loader.py:87`, load at :100; all discovered | flag and `env.policy_rules` set; `wire_policy_bundle` (`policy_wiring.py:169`), called at `environment_wiring.py:612` | strict: production admission (package qualification, not attestation; `policy_wiring.py:224`). product non-strict: none | LOADS UNATTESTED (product); strict: not imported, probe. Shown through `wire_policy_bundle`, not the full root | none |
| `intergrax.policy_definitions` (:33) | `runtime/policy/contribution.py:241`, load at :256; all discovered | as policy rules | as policy rules | LOADS UNATTESTED (product); strict: not imported, probe | none |
| `intergrax.decision_strategies` (:38) | `runtime/decision_plugin_composition.py:200`, load at :226; only plugins named in the profile reach the import from this root | flag or `decision_profile.plugins.discover_entry_points`, and `strategy_plugins`; `application_decision_composition.py:459`, used by `harness_host_runtime.py:611` | strict: manifest capability binding against the third party's own unsigned manifest; product non-strict: none by default; no provenance on either | LOADS UNATTESTED (strict and product) | none |
| `intergrax.decision_verification_stages` (:39) | `decision_plugin_composition.py:302`, load at :349 | as strategies, `verification_stage_plugins` | as strategies | LOADS UNATTESTED (strict and product) | none |
| `intergrax.decision_artifact_kinds` (:40) | `decision_plugin_composition.py:425`, load at :451 | as strategies, `artifact_plugins` | as strategies | LOADS UNATTESTED (strict and product) | none |
| `intergrax.decision_exposure_selection_strategies` (:41) | `decision_plugin_composition.py:527`, load at :566; one plugin named in the profile | `exposure_selection_strategy_plugin` alone, no flag; `application_decision_composition.py:442` | as strategies | LOADS UNATTESTED (strict and product) | none |
| `intergrax.execution_authority_policies` (:37) | `runtime/execution/authority/registry.py:31`, load at :36; only the configured id | `RuntimeConfig.execution_authority_policy_id` (no flag); `host_orchestration_backend_spec_builder.py:106` | none | LOADS UNATTESTED (strict and product) | none |
| `intergrax.execution_budget_allocation_policies` (:36) | `runtime/execution/budget/registry.py:31`, load at :38; only the configured id | `RuntimeConfig.execution_budget_allocation_policy_id`; same builder | none | LOADS UNATTESTED (strict and product) | none |
| `intergrax.tool_selection_strategies` (:35) | `runtime/nexus/tools/tool_selection_registry.py:19`, load at :24; only the configured id | `RuntimeConfig.tool_selection_strategy_id`; `runtime/nexus/tools/plan_context_invocation.py:425` | none | LOADS UNATTESTED (resolver level) | none |
| `intergrax.tool_invocation_patterns` (:34) | `tools/invocation_pattern/registry.py:17`, load at :22; only the configured id | `RuntimeConfig.tool_invocation_pattern_id`; `runtime/nexus/tools/tool_loop.py:555` | none | LOADS UNATTESTED (resolver level) | none |
| `intergrax.vendor_knowledge.providers` (`runtime/vendor_knowledge/contribution_catalog.py:28`) | same file `:50`; all discovered | only a code argument (`discover_entry_points`, default False); no environment flag or profile. The one shipped application call (`applications/local_workspace_application/serving/workspace_routes.py:622`) does not pass it | none | NOT REACHABLE for shipped roots. Host code that passes True (`applications/local_workspace_application/workspaces/connected_source_host_wiring.py:166`) gets an import with no control; the probe shows it for the catalog builder | none |
| `intergrax.cli.platform_commands` (`cli/command_set.py:12`) | `core/plugins/first_party.py:22`; only the `intergrax-ai` distribution | no switch; `resolve_platform_command_set` | first-party selection by distribution name, exactly one value | REFUSED-BY-PROBE | none |
| `intergrax.scaffold.package_writer` (`scaffold/package_writer.py:14`) | same | `resolve_scaffold_package_writer` | same | REFUSED-BY-PROBE | none |

`pytest11` is pytest's own group and is not covered.

## 3. Reach of the unattested imports

- A strict or product `wire_application_environment` with discovery on and **no** `PluginProvenanceAdmission` refuses at the security bootstrap (`environment_wiring.py:349`) before any later group. The full-root results for memory and RAG therefore apply to a host that supplies a provenance policy, which is what such a root needs in order to discover at all. Supplying it does not protect these groups: their loaders take no provenance argument.
- The direct composition paths (memory wiring, RAG stack, policy bundle, decision composition, orchestration spec builder, tool resolvers) do not pass the security bootstrap; they import without any provenance policy.
- In the memory and RAG full-root runs the composition later fails on memory provider admission. The import has already happened.
- No shipped application host sets the two policy ids or the two tool ids, and none passes a provenance policy.

## 4. Public paths that import unattested beside a refusing root

- `bootstrap_application_integration_catalog` (`integration_wiring.py:14`) defaults to no provenance and the environment flag. The probe drove it through `wire_dispute_sim_integrations` (`applications/dispute_sim_application/host/integration_wiring.py:15`, a product application): the unattested integration was imported. No caller of that wiring function was found in the repository. The local workspace, governed contractor and proof-of-concept template modules and the scaffold templates make the same call.
- `resolve_context_plugin_registry_from_environment` (`context_wiring.py:142`) switches discovery off only for STRICT (`context_wiring.py:86`, :104). With a product non-strict environment the probe shows the unattested context entry point imported, followed by a `ValueError` for a catalog conflict. No shipped caller was found.

## 5. Recorded decisions

- `docs/project/maintainers/architecture/ADR_PDC_06_RUNTIME_SECURITY_HARDENING.md:27`: "**OD-PDC-SCOPE-07 = A (implement):** plugin entry-point admission enforces provenance by reusing the agent package trust mechanism (`AgentPackageTrustPolicy`, Ed25519 verifier). Unsigned plugins are rejected in strict profiles." It names no group and excludes none.
- `docs/project/maintainers/architecture/satellites/SECURITY_ARCHITECTURE_D1_D8.md:57`, PDC-D6-R016: "`PluginProvenanceAdmission` verifies publisher attestations with the agent package trust coordinator before an entry-point target is imported; unsigned plugins are rejected when the policy forbids unsigned packages (default)". It lists three source files and no group.
- Exclusion X-2 of the specification (`ARCH_FREEZE_DELIVERY_SPECIFICATION.md:61`) and OD-AF-18 cover live isolation of E2B, Modal and Daytona. They name no entry-point group.
- No recorded decision was found that places any group outside the plugin trust model.

## 6. Method, commands and tree identity

- Tree under test: detached worktree at commit `9d91c8120c83b6de36e1d7f164f78e351ee97002`, tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`. `git status --porcelain` printed nothing before and after (exit 0).
- `uv sync --frozen` (exit 0), later `uv sync --frozen --extra vector-chroma` (exit 0).
- `uv run pytest tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py -v --basetemp <scratch>` (exit 0, 8 passed): `AFS_W7_05_P95_SEC06_evidence/provenance_nodes.log.txt`. An earlier attempt with `-p no:cacheprovider` stopped before collection (exit 4).
- `uv run python .tmp/p95/probe_p95.py` (exit 0): `AFS_W7_05_P95_SEC06_evidence/probe_p95.py.txt` and `probe_p95.log.txt`. It is a probe, not a repository test.

### Deviations from the brief and limits

- The probe patches nothing. Instead of replacing the entry-point source in process as the two tests do, it puts a real dist-info directory on `sys.path` (one distribution, one group, one entry point), so selection and the manifest read use product code. The distribution is not pip-installed.
- Import is detected by the target module appearing in `sys.modules`. The target is an empty class, so later type validation fails; the result concerns the import only.
- Environment variations used to reach a group (all through profile fields, environment variables or arguments): RAG off for tools, skills, memory and policy; a STABLE vector store (`chroma`, embedded mode, hence the extra) and a lab embedding binding for memory, policy and RAG; an inert object as model adapter; a tenant id; orchestration caps for strict policy-id runs.
- Policy groups were not reached through the full root: the run stops at memory provider admission first. Their result is at `wire_policy_bundle`.
- Tool selection and invocation were driven at the resolver, not through a tool loop.
- In several `REFUSED-BY-PROBE` product runs the full root stops later for an unrelated reason; the group's bootstrap had already run and the target was not imported.
- First-party selection trusts the distribution name from metadata. A third party claiming the name `intergrax-ai` was not probed.
- Selection behaviour of hosts outside this repository was not examined.

groups a strict or product root loads unattested: intergrax.memory_stores, intergrax.rag.chunkers, intergrax.rag.retrievers, intergrax.rag.rerankers, intergrax.policy_rules (product), intergrax.policy_definitions (product), intergrax.decision_strategies, intergrax.decision_verification_stages, intergrax.decision_artifact_kinds, intergrax.decision_exposure_selection_strategies, intergrax.execution_authority_policies, intergrax.execution_budget_allocation_policies, intergrax.tool_selection_strategies (resolver level), intergrax.tool_invocation_patterns (resolver level)
