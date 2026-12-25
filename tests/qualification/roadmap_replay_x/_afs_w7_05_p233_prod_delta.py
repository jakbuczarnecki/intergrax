# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05-P233 dispositions: product paths of the integration branch that had no row or a stale row head.

IMPLEMENTED — PENDING VERIFICATION: no evidence file named here was run for these rows, and they are not an
independent replay or audit. Each row states, from a comparison of syntax trees, what the latest commit of the path
did and how its evidence file relates to the module; where no test exercises a path the row says so. The head of a
row is that latest commit. Rows are grouped by the unit of work that made it. The last group was added by
AFS-W7-05-P238 for the product paths of the P235 change, on the same terms, and one more for the P239 change.
"""

from __future__ import annotations

from typing import Final

_H_088C969DDF: Final[str] = "088c969ddfb6c90573f016828abbe3eade8b9bb1"  # DEBT03
_H_0E423ED1EA: Final[str] = "0e423ed1ea032232da1265c4a7d732d9469fb49d"  # P157
_H_0F0D7A1CE7: Final[str] = "0f0d7a1ce7187fb4815218772da1f151909619eb"  # P192
_H_23787478BC: Final[str] = "23787478bc52df35a5a47955dfcfac90d4c1b3c8"  # P152
_H_257FECD19E: Final[str] = "257fecd19e64c357b540f8c31d5929921e10e59d"  # P144
_H_26E6BA75B6: Final[str] = "26e6ba75b66562255d0a5d069a0788f340b84702"  # P216
_H_52E9CE5ED3: Final[str] = "52e9ce5ed38fd40415aabd8b69a1ab91a845a71c"  # P202
_H_5853F6ED18: Final[str] = "5853f6ed18bf5014565eaf2466c211870ee5872c"  # P151
_H_69D2131A06: Final[str] = "69d2131a068d5a6fbd2b613d5892fbf7384b5850"  # P215_LINT
_H_7354562F46: Final[str] = "7354562f465020e27b91c4bf41794f6f2ef08233"  # HIT_DOC
_H_82A4BF5B95: Final[str] = "82a4bf5b95d6a175ee1530ce3d17d4b85f5c1fe5"  # P156
_H_86FA92CCF7: Final[str] = "86fa92ccf7ecaf724024ed0c9372068ef84f5382"  # SUPPRESSIONS
_H_8906DD31C8: Final[str] = "8906dd31c817b73d1070592a3497501358f2965f"  # P150
_H_8A2CF05771: Final[str] = "8a2cf05771b606d33e1256d94c44e6cdc74a4819"  # P215_WEB
_H_8D5B8A6C83: Final[str] = "8d5b8a6c83e6bd91772f14529e0e790f3731f08b"  # ALIASES
_H_9C4870F6D4: Final[str] = "9c4870f6d41158ab5db615856002561fa3338bc1"  # RECEIPT
_H_9D0E184A1D: Final[str] = "9d0e184a1d34699ac5156ad3a2f92ab8268c6a6b"  # MARKETPLACE
_H_B38523C687: Final[str] = "b38523c68747ff30e4070c466c911c4110fd4069"  # P167
_H_C279941DD2: Final[str] = "c279941dd2b29ff097163220c41a5571b943fbf8"  # P175
_H_E0239FB82D: Final[str] = "e0239fb82de02f788719bf5eb707a28b27a26d54"  # FEDERATION
_H_E9E59974F2: Final[str] = "e9e59974f2f6845c4c16d83e694590a9ee65d4e6"  # P145
_H_8D58ED04C7: Final[str] = "8d58ed04c7b7b08a38a58a1ccbe5cd6600ae452d"  # P235
_H_6D2D9A0893: Final[str] = "6d2d9a0893ddb29028e42c010791e3d55149f69c"  # P239
_H_7587937793: Final[str] = "75879377930b61c29c420ae3ab7aad2db47abc4e"  # P240

# Two paths settled by EC03 changed again in DEBT03, after the settlement and RP5 heads: exactly these paths may
# carry one more row at exactly this commit (see scoped_prod_delta_disposition_violations).
AFS_W7_SETTLED_DEBT03_PATHS: Final[frozenset[str]] = frozenset(
    {
        "applications/governed_contractor_application/host/environment_profile.py",
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
    }
)
AFS_W7_SETTLED_DEBT03_HEAD: Final[str] = _H_088C969DDF

AFS_W7_P233_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_088C969DDF,
        _H_0E423ED1EA,
        _H_0F0D7A1CE7,
        _H_23787478BC,
        _H_257FECD19E,
        _H_26E6BA75B6,
        _H_52E9CE5ED3,
        _H_5853F6ED18,
        _H_69D2131A06,
        _H_7354562F46,
        _H_82A4BF5B95,
        _H_86FA92CCF7,
        _H_8906DD31C8,
        _H_8A2CF05771,
        _H_8D5B8A6C83,
        _H_9C4870F6D4,
        _H_9D0E184A1D,
        _H_B38523C687,
        _H_C279941DD2,
        _H_E0239FB82D,
        _H_E9E59974F2,
        _H_8D58ED04C7,
        _H_6D2D9A0893,
        _H_7587937793,
    }
)

AFS_W7_P233_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    # FRZ-DEBT-03 removal of uninventoried compatibility surfaces, callers moved to the canonical module
    (
        _H_088C969DDF,
        "applications/TIER3_READINESS.md",
        "AFS-W7-05-P233 DEBT03 088c969ddf: non-Python file changed; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/dispute_sim_application/host/environment_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: a73dc70aa0",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/governed_contractor_application/host/collaborative_work_integration_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/lab_application/host/tool_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 7a44d20ad6",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/host/tool_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/host/wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: a22387f89a, 25c0df5c58",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/serving/schemas.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes AttachmentRefV1, LegalChatRequestV1, LegalChatResponseV1; no "
        "test imports or names this path; the evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/tests/host/test_legal_retention_composition.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/legal_application/tests/host/test_legal_retention_composition.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/tests/serving/test_legal_data_compliance_api.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/legal_application/tests/serving/test_legal_data_compliance_api.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/tests/serving/test_legal_fastapi_chat.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/legal_application/tests/serving/test_legal_fastapi_chat.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/tests/serving/test_legal_runtime_bridge.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/legal_application/tests/serving/test_legal_runtime_bridge.py",
    ),
    (
        _H_088C969DDF,
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/legal_application/tests/serving/test_legal_serving_identity.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/host/environment_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module; earlier "
        "commits of the path in the window: 008513a0e6",
        "tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/host/message_bus_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module",
        "tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/serving/run_artifact_metadata.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/serving/run_metadata.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/serving/workspace_routes.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: removes _map_search_hits; the evidence file names the module; earlier "
        "commits of the path in the window: c0c9d75143, 621c7b920d, cae11076d8, b1d6fa20bc",
        "tests/unit/runtime/vendor_knowledge/test_live_registration_bootstrap.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file; earlier "
        "commits of the path in the window: b67b8e9c59",
        "applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/host/test_message_bus_tool_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/local_workspace_application/tests/host/test_message_bus_tool_wiring.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/host/test_message_bus_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/local_workspace_application/tests/host/test_message_bus_wiring.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/test_evidence_slice.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/local_workspace_application/tests/test_evidence_slice.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/test_lkw_evidence_metadata.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/local_workspace_application/tests/test_lkw_evidence_metadata.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/test_run_artifact_metadata.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "applications/local_workspace_application/tests/test_run_artifact_metadata.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_hardening.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes test_map_search_hits_drops_cross_workspace_evidence, "
        "test_map_search_hits_maps_complete_evidence_without_file_read, "
        "test_map_search_hits_requires_complete_evidence; the evidence is this test file",
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_hardening.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/workspaces/connected_source_ids.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: removes connected_logical_document_path, "
        "connected_workspace_source_id, tenant_knowledge_source_binding_id, workspace_indexed_source_binding_id "
        "and 1 more; the evidence file imports the module",
        "tests/unit/runtime/vendor_knowledge/test_indexed_materialization_identity.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/workspaces/repository.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: removes "
        "ManagedWorkspaceRepository.get_connected_source_delivery_sequence_ledger; no test imports or names this "
        "path; the evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/local_workspace_application/workspaces/sync_service.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: removes _extract_ingest_summary; no test imports or names this path; "
        "the evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "applications/research_application/host/wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: removes build_research_registry_for_host; changes __all__; the "
        "evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/agents/reference_harness.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/agents/test_reference_harness_merged.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/codecraft_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/codecraft/test_orchestrator.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/conformance.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/context_engine_resolver.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/graph_spec_to_plan.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/host_queue_execution_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_host_queue_execution_wiring.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/memory_provider_admission.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_scenario_runtime_baseline.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/modality_wiring.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_p6_integration_tool_wiring.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/task_defaults.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes make_lab_harness_task_enricher; the evidence file imports the "
        "module",
        "tests/unit/applications/test_task_defaults.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/contracts/environment_profile/sub_profiles.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 9fbd1768db",
        "tests/unit/autonomous_work/test_uca6c_r5_canonical_tool_runtime.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/contracts/intent_route.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/codecraft/__init__.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module",
        "tests/unit/codecraft/test_static_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/codecraft/profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/codecraft/static_gate.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/codecraft/test_static_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/codecraft/test_runner.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence is this test file",
        "intergrax/codecraft/test_runner.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/context/assembly_runtime.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/context/test_ce_r1_r1_structural_runtime_boundary.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/core/qualification/functional_diagnostic_expectation.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/core/qualification/test_q2_qualification_semantics.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/core/__init__.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module",
        "tests/unit/integrations/test_profile.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/core/binding.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/core/defaults.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/credentials/scope_validation.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/integrations/credentials/test_scoped_credential_broker.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/providers/relational_store/sqlite/register.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/integrations/test_profile.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/providers/sandbox_host/e2b/network_policy.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/integrations/providers/sandbox_host/e2b/test_e2b_backend_security.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/providers/vector_store/pinecone/config.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes PineconeIntegrationConfig; the evidence file imports the module",
        "tests/unit/rag/vectorstore/test_beta_vector_soak_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/__init__.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/catalog_manifests.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/factory.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes build_profile_from_env, resolve, resolve_from_profile, "
        "resolve_slug; the evidence file imports the module",
        "tests/unit/integrations/test_profile.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/presets.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/test_guardrail_runtime_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/runtime_binding.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/integrations/registry/slugs.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.integrations.providers.cloud_platform.aws.adapter, which imports the module",
        "tests/unit/integrations/providers/cloud_platform/test_aws.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/provider_qualification/bindings.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.memory.provider_qualification, which imports the module",
        "tests/unit/memory/test_mem_ent13_typing.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/provider_qualification/checks/user_profile_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/memory/test_mem_ent13_behavioral_coverage.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/provider_qualification/durable_user_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module",
        "tests/unit/memory/test_mem_ent13c_durable_provider_qualification.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/resolver/resolver.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/memory/test_mem_ent8_procedural_memory.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/stores/document_store_user_profile_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_memory_wiring.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/stores/in_memory_user_profile_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes InMemoryUserProfileStore.__init__; the evidence file imports "
        "the module",
        "tests/unit/memory/test_mem_ent13_typing.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/stores/sqlite_user_profile_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: cae11076d8",
        "tests/unit/applications/test_memory_wiring.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/memory/user_profile_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/document_loaders/parsers/docling_converter_factory.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module; earlier commits "
        "of the path in the window: 8906dd31c8",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/embedding/bootstrap/default_embedding_engine.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/rag/embedding/test_p2_002_b3_embedding_runtime_binding.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/embedding/registry/execution_config.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/embedding/runtime/resolver.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/integrations/test_p2_002_b3_runtime_binding_extension.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/retrievers/engine/retriever_engine.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes RetrieverEngine.__init__, "
        "RetrieverEngine._retrieve_with_retry, RetrieverEngine.last_execution, RetrieverEngine.retrieve; the "
        "evidence file imports the module",
        "tests/unit/rag/retrievers/test_retriever_engine_resilience.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/retrievers/engine/retriever_execution.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/retrievers/pipeline/retriever_pipeline.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes RetrieverPipeline.retrieve, RetrieverPipeline.retrieve_query; "
        "the evidence file imports the module",
        "tests/unit/rag/retrieval/test_retrieval_scope_propagation.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/retrievers/retriever_manager.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes RetrieverManager.retrieve, RetrieverManager.retrieve_query; "
        "the evidence file imports the module",
        "tests/unit/rag/retrieval/test_retrieval_scope_propagation.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/vectorstore/providers/chroma_vector_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/vectorstore/providers/inmemory_vectorstore.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/vectorstore/providers/pinecone_vector_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/rag/vectorstore/providers/qdrant_vector_store.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/architecture/__init__.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/architecture/context_engineering.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/architecture/context_regression_benchmark.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/architecture/test_context_regression_benchmark.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/codecraft/adaptive_trigger.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/codecraft/test_orchestrator.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/codecraft/orchestrator.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 949859ca27",
        "tests/unit/runtime/codecraft/test_aw_7b_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/codecraft/ownership.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 88d3b89810",
        "tests/unit/runtime/codecraft/test_aw_7b_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/codecraft/sandbox_resolver.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/codecraft/test_aw_7b_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/codecraft/substrate.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/codecraft/test_aw_7b_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/context_lifecycle/message_sequence_execution_port.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/functional_diagnostic_analyzer.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/diagnostics/test_diag_functional_2_analysis.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/functional_diagnostic_identity.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/functional_diagnostic_specification.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/diagnostics/test_diag_functional_2_analysis.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/specifications/c1_rag_functional_diagnostic_specification.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/system/functional_diagnostics_q5/test_q5_static_architecture.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/specifications/q2_tool_selection_functional_diagnostic_specification.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/core/qualification/test_q2_qualification_semantics.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/specifications/q3_web_search_functional_diagnostic_specification.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/system/functional_diagnostics_q3/test_q3_source_semantics.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/diagnostics/specifications/q4_model_routing_functional_diagnostic_specification.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/system/functional_diagnostics_q5/test_q5_static_architecture.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/events/phase_coverage.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/events/schema_guard.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/events/test_trace_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/events/trace_bridge.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/events/test_trace_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/execution/agent_runtime_context_materializer.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.runtime.nexus.uaep.uaep_executor, which imports the module",
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/execution/agentic.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/execution/test_agent_executor.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/hooks/nexus_lifecycle_hooks.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes NexusLifecycleHookCoordinator.after, "
        "NexusLifecycleHookCoordinator.before, nexus_lifecycle_hook_context; the evidence file imports the module",
        "tests/unit/runtime/human/test_g5b_hitl_resolution.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/human/escalation.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/human/test_human_decisions.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/human/pause.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 8f22371805, 18ff416da5, 7f1bb9865c, fcf6743849, 6750c54641, "
        "ee936c2aa9, 49a28d035e, 0babbcf607, 008513a0e6, a4aeb4895d",
        "tests/unit/runtime/human/test_declarative_hitl_grant.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/long_running/coordinator.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 374b0003e2, 008513a0e6",
        "tests/unit/debug/test_g6_api.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/modality/__init__.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/modality/modality_profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/acp_uaep_shim.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: f918ecf857, 2ca908197d, 649c581715, 0233217605",
        "tests/unit/agents/test_acp_run_session.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 65338a36bd, 09cba1adbc, a546763ac4, 4d3accabf3",
        "tests/unit/agents/test_runtime_request_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 5227dd463c, 2ca908197d, 0233217605",
        "tests/unit/agents/test_runtime_context_lifecycle_r6b.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/runtime_answer_mapping.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/contracts/test_runtime_cost.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/runtime_request_bridge.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: a0c0f4f2a9",
        "tests/unit/agents/test_runtime_request_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/runtime_tool_helpers.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/runtime/qualification/test_ebh_4_b4_tenant_isolation.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/agents/uaep_step_bridge.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/agents/authoring/test_uaep_step_bridge.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/config_sections.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.runtime.execution.host_runtime_config, which imports the module",
        "tests/unit/runtime/events/test_planner_events_plan_failed.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/context_manager.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 65338a36bd",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/engine_history_layer.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/nexus/context/test_engine_history_layer.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/memory_context_invocation.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/nexus/context/test_mem_xint3_runtime_recall_plane.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/shared_task_context.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/acceptance/agent_os/test_agent_os_scenarios.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/uaep_assemble.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: a0c0f4f2a9",
        "tests/unit/runtime/nexus/context/test_uaep_assemble.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/context/ucl_orchestration.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/context/test_ce_r1_r1_structural_runtime_boundary.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/delegation/explore_integration.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.runtime.nexus.execution.graph_executor, which imports the module",
        "tests/unit/runtime/nexus/execution/test_idt_fix_b_delegated_authority.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/engine/runtime_state.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 1898e587e2, 91b1293b2a",
        "tests/unit/runtime/nexus/tools/test_tool_gateway.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/messages/runtime_message_service.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/orchestration/task_finisher.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 65020b7654",
        "tests/unit/runtime/nexus/orchestration/test_task_finisher_artifact_bundle.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/run_factory/dry_run_factory.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/eval/test_eval_runner.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/tools/catalog_tool_invocation_port.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/tools/meaningful_side_effect_authorization_port.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/autonomous_work/test_uca6c_r5_canonical_tool_runtime.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/tools/tool_access_policy.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/qualification/plug_03/test_plug_03_gates.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 904cd74518, 1898e587e2, 0102b241de, a75edf37c8, 09cba1adbc, "
        "4d3accabf3",
        "tests/unit/runtime/nexus/engine/test_ecs_s5_42_p27_finalize_llm_tracker.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/observability/functional_validation_evidence.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/contracts/test_platform_problem_signal_contract_boundary.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/persistence/sqlite_composition.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_memory_wiring.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/policy/execution_mode_defaults.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/sandbox/contracts.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/runtime/codecraft/test_aw_7b_gate.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/sandbox/network_egress.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/task/task_metadata_bridge.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 5f15ef377e, db0e0139f4, a0c0f4f2a9, 0babbcf607",
        "tests/unit/runtime/nexus/orchestration/test_mp4r6_hitl_checkpoint_restore_approver.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/task/task_metadata_keys.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/scaffold/new_application_product.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: changes environment_profile_py; the evidence file imports the module; "
        "earlier commits of the path in the window: 0f0d7a1ce7, 96df34fc27",
        "tests/unit/applications/test_task_control_host_composition.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/speech_adapters/registry/profile.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/applications/test_lab_application_settings_phase_u.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/speech_adapters/registry/resolver.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports "
        "intergrax.speech_adapters.registry.profile, which imports the module",
        "tests/unit/applications/test_lab_application_settings_phase_u.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/tools/providers/vision/inference_support.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence file imports the module",
        "tests/unit/model_inference/test_modality_execution.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/websearch/providers/bing_provider.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/websearch/providers/google_cse_provider.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/websearch/providers/google_places_provider.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/websearch/providers/reddit_search_provider.py",
        "AFS-W7-05-P233 DEBT03 088c969ddf: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    # P157 names the metrics port argument query instead of promql
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p2/factories.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes create_otel_observability_backend; the evidence file imports "
        "the module; earlier commits of the path in the window: 949859ca27",
        "tests/unit/integrations/providers/document_store/test_dynamodb_query_paging.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p3/factories.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes _create_http_observability, _open_nats_client, "
        "_open_temporal_client, _resolve_sql and 21 more; the evidence file imports the module",
        "tests/integration/rag/test_neo4j_live_qualification.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p4/factories.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes _escalation_channel_factory, _http_obs_factory; no test imports "
        "or names this path; the evidence file is a test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p5/clients.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes ArangoDbGraphStore.get_node, ArangoDbGraphStore.run_query, "
        "HttpObservabilityClientAdapter.__init__, HttpObservabilityClientAdapter.query_instant and 5 more; the "
        "evidence file imports the module",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p5/factories.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes _cloud_secrets_factory, _feature_flag_factory, "
        "_graph_store_factory, _http_obs and 33 more; the evidence file imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/p6/factories.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes _create_ci_cd_backend, create_azure_pipelines_ci_cd, "
        "create_circleci_ci_cd, create_codecov_ci_cd and 5 more; the evidence file imports "
        "intergrax.integrations.providers.ci_cd.azure_pipelines.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p6_m6_p5_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/_shared/runtime_cutover_templates.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes CATEGORY_RUNTIME_SPECS; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/_catalog_client.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes ObservabilityCatalogClient.query_instant, "
        "ObservabilityCatalogClient.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.braintrust.integration, which imports the module",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/arize/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes ArizeObservabilityIntegration.query_instant, "
        "ArizeObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/braintrust/client.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes BraintrustRestClient.log_eval, "
        "BraintrustRestClient.query_instant, BraintrustRestClient.query_range, "
        "BraintrustRestClient.query_traces; no test imports or names this path; the evidence file is a test of "
        "the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/braintrust/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes BraintrustObservabilityIntegration.query_instant, "
        "BraintrustObservabilityIntegration.query_range; the evidence file imports the module",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/clickhouse/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes ClickhouseObservabilityIntegration.query_instant, "
        "ClickhouseObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.clickhouse.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p3_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/datadog/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes DatadogObservabilityIntegration.query_instant, "
        "DatadogObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.datadog.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p3_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/elasticsearch/config.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: docstrings only; the evidence file imports the module",
        "tests/unit/runtime/observability/test_operator_wiring.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/grafana/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes GrafanaObservabilityIntegration.query_instant, "
        "GrafanaObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.grafana.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/helicone/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes HeliconeObservabilityIntegration.query_instant, "
        "HeliconeObservabilityIntegration.query_range; no test imports or names this path; the evidence file is "
        "a test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/honeycomb/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes HoneycombObservabilityIntegration.query_instant, "
        "HoneycombObservabilityIntegration.query_range; no test imports or names this path; the evidence file is "
        "a test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/influxdb/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes InfluxdbObservabilityIntegration.query_instant, "
        "InfluxdbObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.influxdb.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/langfuse/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes LangfuseObservabilityIntegration.query_instant, "
        "LangfuseObservabilityIntegration.query_range; the evidence file imports the module",
        "tests/unit/integrations/providers/observability_backend/test_langfuse_observability_integration.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/langsmith/client.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes LangSmithRestClient.query_instant, "
        "LangSmithRestClient.query_range, LangSmithRestClient.query_traces; no test imports or names this path; "
        "the evidence file is a test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/langsmith/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes LangsmithObservabilityIntegration.query_instant, "
        "LangsmithObservabilityIntegration.query_range; the evidence file imports the module",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/loki/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes LokiObservabilityIntegration.query_instant, "
        "LokiObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.loki.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/mlflow/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes MlflowObservabilityIntegration.query_instant, "
        "MlflowObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.mlflow.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/newrelic/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes NewRelicObservabilityIntegration.query_instant, "
        "NewRelicObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.newrelic.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p7_m6_p6_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/opentelemetry_collector/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes OpenTelemetryCollectorObservabilityIntegration.query_instant, "
        "OpenTelemetryCollectorObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.opentelemetry_collector.bundle, which imports "
        "the module",
        "tests/unit/integrations/providers/test_p6_m6_p5_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/otel/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes OtelObservabilityIntegration.query_instant, "
        "OtelObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.otel.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p2_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/phoenix/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes PhoenixObservabilityIntegration.query_instant, "
        "PhoenixObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/posthog/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes PosthogObservabilityIntegration.query_instant, "
        "PosthogObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/prometheus/client.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes PrometheusRestClient.query_instant, "
        "PrometheusRestClient.query_range, PrometheusRestClient.query_traces; the evidence file imports the "
        "module",
        "tests/unit/integrations/providers/test_p6_m6_p5_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/prometheus/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes PrometheusObservabilityIntegration.query_instant, "
        "PrometheusObservabilityIntegration.query_range; the evidence file imports the module",
        "tests/unit/integrations/providers/test_p6_m6_p5_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/sentry/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes SentryObservabilityIntegration.query_instant, "
        "SentryObservabilityIntegration.query_range; the evidence file imports the module",
        "tests/unit/integrations/providers/observability_backend/test_sentry.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/signoz/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes SignozObservabilityIntegration.query_instant, "
        "SignozObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/splunk/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes SplunkObservabilityIntegration.query_instant, "
        "SplunkObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/tempo/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes TempoObservabilityIntegration.query_instant, "
        "TempoObservabilityIntegration.query_range; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.tempo.bundle, which imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_0E423ED1EA,
        "intergrax/integrations/providers/observability_backend/wandb/integration.py",
        "AFS-W7-05-P233 P157 0e423ed1ea: changes WandbObservabilityIntegration.query_instant, "
        "WandbObservabilityIntegration.query_range; no test imports or names this path; the evidence file is a "
        "test of the same commit and does not exercise it",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    # FRZ-DEBT-03 removal of the remaining unused and wrapper aliases
    (
        _H_8D5B8A6C83,
        "applications/lab_application/host/factory.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes create_lab_application; the evidence file names the module; "
        "earlier commits of the path in the window: 0f0d7a1ce7, 58d0df9895, 48ecb35ffa, 163e2082c8, 012401bcf7, "
        "7a44d20ad6",
        "tests/unit/architecture/test_ebh_2d_a_application_build_context_boundary.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/agent_distribution/__init__.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes __all__; the evidence file imports the module",
        "tests/unit/test_runtime_graph_semantics.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/agents/authoring/step_loop.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes AgentRuntime.execute_next_step; the evidence file imports "
        "the module",
        "tests/unit/agents/authoring/test_step_loop.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/contracts/context_assembly.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes CONTEXT_ASSEMBLY_POLICY_KEY, "
        "CONTEXT_INCLUDE_SHARED_ARTIFACTS_KEY, CONTEXT_INCLUDE_SHARED_HANDOFFS_KEY, CONTEXT_MAX_PRIOR_CHARS_KEY "
        "and 2 more; the evidence file imports the module; earlier commits of the path in the window: a49ce3dd0f",
        "tests/unit/runtime/nexus/context/test_assembly_runtime_deps.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/debug/app.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes create_debug_app; the evidence file imports the module; "
        "earlier commits of the path in the window: 858144cf4c, e41cc9058f",
        "tests/unit/debug/test_h3_interaction_intake.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/debug/interaction_service.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: module deleted; the evidence file names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/debug/models.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes CheckpointItem, CheckpointListResponse, DeliveryReceiptItem, "
        "DeliveryReceiptListResponse and 14 more; the evidence file imports intergrax.debug.router, which "
        "imports the module",
        "tests/unit/debug/test_wf_debug_tenant_authority.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/debug/router.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes create_debug_router; the evidence file imports the module; "
        "earlier commits of the path in the window: 1061459aa1, fcf6743849",
        "tests/unit/debug/test_wf_debug_tenant_authority.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/hosting/engine/engine.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: import statements only; the evidence file imports the module",
        "tests/unit/hosting/test_runner.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/hosting/engine/health.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: import statements only; the evidence file imports the module",
        "tests/unit/hosting/engine/test_diagnostics.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/hosting/engine/ports.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes __all__; the evidence file imports the module",
        "tests/unit/hosting/test_runner.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/lab/organization_worker.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes create_organization_worker_lab_app; the evidence file "
        "imports the module; earlier commits of the path in the window: e41cc9058f",
        "tests/unit/debug/test_default_intake_tenant_binding.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/llm_adapters/_shared/conformance.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes assert_generate_messages_returns_text; the evidence file "
        "imports the module",
        "tests/unit/llm_adapters/test_adapter_conformance.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/llm_adapters/_shared/openai_tool_call_interop.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes llm_tool_call_from_openai_shape; the evidence file imports "
        "the module",
        "tests/unit/llm_adapters/test_tool_call_identity.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/model_inference/adapters/remote_serving.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: import statements only; the evidence file imports "
        "intergrax.model_inference.registry.vision_profile, which imports the module",
        "tests/unit/model_inference/test_celery_modality_execution.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/model_inference/bootstrap.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes build_default_model_inference_registry; the evidence file "
        "imports the module",
        "tests/unit/tools/providers/test_modality_tools.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/rag/retrieval/resolve.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes resolve_retrieval_service; the evidence file names the module",
        "tests/unit/runtime/nexus/context/test_context_plan_integration.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/execution/continuation/durability_policy.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes DURABLE_CONTINUATION_EXPLICIT_STORE_REQUIRED_MSG; changes "
        "__all__; the evidence file imports the module",
        "tests/unit/applications/governed_contractor/test_prod_q_r1_r5_strict_gca_startup.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/integrations/__init__.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes __all__; the evidence file imports the module",
        "tests/qualification/pdc_x/p6_repair/test_p6r_observability_import.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/nexus/context/context_builder.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes SessionRagContextBuilder; the evidence file imports the "
        "module; earlier commits of the path in the window: 088c969ddf, 52590f4fe3",
        "tests/unit/runtime/nexus/context/test_context_builder.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/nexus/context/legacy_assembly_runtime_bridge.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes try_build_runtime_from_legacy_handles; the evidence file "
        "imports the module",
        "tests/unit/runtime/nexus/context/test_assembly_runtime_deps.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/nexus/tools/tool_planning_service.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes _prune_messages_for_openai; the evidence file imports the module",
        "tests/unit/runtime/nexus/tools/test_tool_planning_cache_stability.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/persistence/integration_profile_wiring.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes sqlite_bundle_for_profile; changes "
        "open_runtime_event_store_from_profile, open_trace_store_from_profile, "
        "sqlite_runtime_persistence_for_profile; the evidence file imports the module",
        "tests/unit/runtime/persistence/test_integration_profile_wiring.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/vendor_knowledge/__init__.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: changes __all__; the evidence file imports the module",
        "tests/unit/runtime/vendor_knowledge/test_contracts.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/vendor_knowledge/live/registration.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes LiveCapabilityHandlerProtocolV1; the evidence file imports "
        "the module",
        "tests/unit/runtime/vendor_knowledge/test_slack_live.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/scaffold/new_application.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes _app_slug, _env_prefix, _pascal, _short_id; the evidence "
        "file imports the module; earlier commits of the path in the window: 96df34fc27",
        "tests/unit/scaffold/test_adr_scaffold.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/tools/invocation_wiring.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes ToolWiringOverlay, ensure_tool_wiring_overlay; the evidence "
        "file imports the module",
        "tests/unit/tools/test_qualified_tool_invocation_resolver.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/tools/providers/speech/backends.py",
        "AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes ElevenLabsSpeechBackend, SpeechBackend, StubSpeechBackend; "
        "the evidence file imports the module",
        "tests/unit/tools/providers/test_modality_tools.py",
    ),
    # P202 restores the surfaces whose removal changed pinned sources
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/_shared/p2/clients.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf, 0e423ed1ea",
        "tests/unit/integrations/providers/test_p8_m7_p7_providers.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/_shared/p3/clients.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf, 0e423ed1ea",
        "tests/unit/integrations/providers/test_p3_providers.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/_shared/p7/factories.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/integrations/providers/vector_store/test_remaining_native_providers.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/_shared/p8/clients.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports "
        "intergrax.integrations._shared.p8.factories, which imports the module; earlier commits of the path in "
        "the window: 088c969ddf",
        "tests/unit/integrations/providers/test_p8_m7_p7_providers.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/_shared/rest_search.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports "
        "intergrax.integrations._shared.p3.clients, which imports the module; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/providers/test_p3_providers.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/bing/adapter.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/integrations/providers/search_provider/test_bing.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/bing/web_client.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/integrations/providers/search_provider/test_bing.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/google_cse/adapter.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/integrations/providers/search_provider/test_google_cse.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/google_cse/web_client.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/integrations/providers/search_provider/test_google_cse.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/google_places/opens.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/test_contract_conformance.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/google_places/web_client.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/test_contract_conformance.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/reddit/opens.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/test_contract_conformance.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/integrations/providers/search_provider/reddit/web_client.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/test_contract_conformance.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/runtime/nexus/context/metadata_keys.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: adds PRIOR_AGENT_OUTPUTS_KEY; the evidence file imports the module; "
        "earlier commits of the path in the window: 8d5b8a6c83",
        "tests/unit/runtime/nexus/context/test_context_manager_v2.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/websearch/pipeline/search_and_read.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports "
        "intergrax.websearch.service.websearch_executor, which imports the module; earlier commits of the path "
        "in the window: 088c969ddf, c279941dd2",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/websearch/providers/base.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_52E9CE5ED3,
        "intergrax/websearch/schemas/web_document.py",
        "AFS-W7-05-P233 P202 52e9ce5ed3: import statements only; the evidence file imports the module; earlier "
        "commits of the path in the window: 088c969ddf",
        "tests/unit/websearch/service/test_langgraph_web_search_node.py",
    ),
    # P167 moves the log search tool to the log search contract
    (
        _H_B38523C687,
        "intergrax/integrations/contracts/observability_backend.py",
        "AFS-W7-05-P233 P167 b38523c687: adds LogRecord, LogSearchBackend, LogSearchBackend.search_logs, "
        "LogSearchRequest and 1 more; the evidence file imports the module; earlier commits of the path in the "
        "window: 0e423ed1ea",
        "tests/unit/tools/providers/observability/test_observability_tools.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/_log_search_wire.py",
        "AFS-W7-05-P233 P167 b38523c687: new module defining build_log_search_body, parse_log_search_response, "
        "_flatten_attributes; the evidence file imports "
        "intergrax.integrations.providers.observability_backend.opensearch.client, which imports the module",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/elasticsearch/USAGE.md",
        "AFS-W7-05-P233 P167 b38523c687: non-Python file changed; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/elasticsearch/client.py",
        "AFS-W7-05-P233 P167 b38523c687: adds ElasticsearchRestClient.search_logs; the evidence file imports the "
        "module; earlier commits of the path in the window: 0e423ed1ea",
        "tests/unit/integrations/providers/observability_backend/test_elasticsearch_observability_retry.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/elasticsearch/integration.py",
        "AFS-W7-05-P233 P167 b38523c687: adds ElasticsearchObservabilityIntegration.search_logs; the evidence "
        "file imports the module; earlier commits of the path in the window: 0e423ed1ea",
        "tests/unit/runtime/observability/test_operator_wiring.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/opensearch/USAGE.md",
        "AFS-W7-05-P233 P167 b38523c687: non-Python file changed; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it",
        "tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/opensearch/client.py",
        "AFS-W7-05-P233 P167 b38523c687: adds OpenSearchRestClient.search_logs; the evidence file imports the "
        "module; earlier commits of the path in the window: 0e423ed1ea",
        "tests/unit/integrations/providers/test_harness_m9.py",
    ),
    (
        _H_B38523C687,
        "intergrax/integrations/providers/observability_backend/opensearch/integration.py",
        "AFS-W7-05-P233 P167 b38523c687: adds OpensearchObservabilityIntegration.search_logs; the evidence file "
        "imports intergrax.integrations.providers.observability_backend.opensearch.bundle, which imports the "
        "module; earlier commits of the path in the window: 0e423ed1ea",
        "tests/unit/tools/providers/observability/test_log_search_providers.py",
    ),
    (
        _H_B38523C687,
        "intergrax/tools/providers/observability/USAGE.md",
        "AFS-W7-05-P233 P167 b38523c687: non-Python file changed; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 3d8ce94987",
        "tests/unit/architecture/test_ebh_2a_public_contract_boundary_gate.py",
    ),
    (
        _H_B38523C687,
        "intergrax/tools/providers/observability/bundle.py",
        "AFS-W7-05-P233 P167 b38523c687: changes register_observability_tools; the evidence file imports the "
        "module; earlier commits of the path in the window: 3d8ce94987",
        "tests/unit/integrations/providers/observability_backend/test_observability_contract_query_neutrality.py",
    ),
    (
        _H_B38523C687,
        "intergrax/tools/providers/observability/contracts.py",
        "AFS-W7-05-P233 P167 b38523c687: changes LogsSearchInput, LogsTailInput; the evidence file imports the "
        "module; earlier commits of the path in the window: 3d8ce94987",
        "tests/unit/tools/providers/observability/test_observability_tools.py",
    ),
    (
        _H_B38523C687,
        "intergrax/tools/providers/observability/service.py",
        "AFS-W7-05-P233 P167 b38523c687: removes _extract_total_hits, _parse_log_hits, _search_log_documents; "
        "changes logs_search; the evidence file imports the module",
        "tests/unit/tools/providers/observability/test_observability_tools.py",
    ),
    # P192 hands shipped hosts a durable human decision store
    (
        _H_0F0D7A1CE7,
        "applications/dispute_sim_application/host/factory.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes create_dispute_sim_backend_app; no test imports or names this "
        "path; the evidence file is a test of the same commit and does not exercise it; earlier commits of the "
        "path in the window: a73dc70aa0, 96df34fc27, 7a44d20ad6",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: adds _HostRuntimeRequested, "
        "test_dispute_sim_host_hands_runtime_durable_human_decision_store; the evidence is this test file; "
        "earlier commits of the path in the window: a73dc70aa0",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/governed_contractor_application/host/factory.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes create_governed_contractor_backend_app; the evidence file names "
        "the module; earlier commits of the path in the window: 96df34fc27, 7a44d20ad6, 3b0c8e485c",
        "tests/unit/applications/test_prod_q_r1_r7_q_p2_c_package_closure_authority.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/lab_application/tests/host/test_lab_host_smoke.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: adds _HostRuntimeRequested, "
        "test_lab_host_hands_runtime_durable_human_decision_store; the evidence is this test file",
        "applications/lab_application/tests/host/test_lab_host_smoke.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/legal_application/host/factory.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes create_legal_backend_app; the evidence file names the module; "
        "earlier commits of the path in the window: 96df34fc27, 7a44d20ad6",
        "tests/qualification/enterprise_campaign/s5_30/test_ecs_s5_30_surface_classification.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/legal_application/tests/host/test_legal_host_app.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: adds _HostRuntimeRequested, "
        "test_legal_host_hands_runtime_durable_human_decision_store; the evidence is this test file; earlier "
        "commits of the path in the window: 7a44d20ad6",
        "applications/legal_application/tests/host/test_legal_host_app.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/local_workspace_application/host/host_runtime_composition.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes build_local_workspace_harness_host_runtime; no test imports or "
        "names this path; the evidence file is a test of the same commit and does not exercise it; earlier "
        "commits of the path in the window: 5dc24fd828, c0c9d75143, 7a44d20ad6",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes _build_runtime, "
        "test_factory_repository_and_tool_wiring_share_document_store, "
        "test_without_document_store_runtime_falls_back_to_inprocess_coordinator; the evidence is this test "
        "file; earlier commits of the path in the window: 7a44d20ad6, fcc47d3769",
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes test_factory_runtime_receives_web_url_staging_read_root; the "
        "evidence is this test file; earlier commits of the path in the window: 7a44d20ad6, 5bcf3eaddd",
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/research_application/host/factory.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: changes create_research_backend_app; no test imports or names this "
        "path; the evidence file is a test of the same commit and does not exercise it; earlier commits of the "
        "path in the window: 96df34fc27, 7a44d20ad6, 3b0c8e485c",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_0F0D7A1CE7,
        "applications/research_application/tests/host/test_research_host_smoke.py",
        "AFS-W7-05-P233 P192 0f0d7a1ce7: adds _HostRuntimeRequested, "
        "test_research_host_hands_runtime_durable_human_decision_store; the evidence is this test file",
        "applications/research_application/tests/host/test_research_host_smoke.py",
    ),
    # P150 removes the Docling provider import from the document loaders
    (
        _H_8906DD31C8,
        "applications/lab_application/serving/fastapi_router.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes mount_lab_routes; the evidence file names the module; earlier "
        "commits of the path in the window: db0e0139f4, 48ecb35ffa, 858144cf4c, 7a44d20ad6",
        "tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/integrations/contracts/document_parser_settings.py",
        "AFS-W7-05-P233 P150 8906dd31c8: new module defining DocumentParserMode, DocumentParserSettings; the "
        "evidence file imports the module",
        "tests/unit/rag/document_loaders/parsers/test_docling_local_parser.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/integrations/providers/document_parser/docling/adapter.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes _DoclingDocumentParser.is_available, "
        "_DoclingDocumentParser.parser_id; no test imports or names this path; the evidence file is a test of "
        "the same commit and does not exercise it",
        "tests/unit/rag/document_loaders/parsers/test_docling_local_parser.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/integrations/providers/document_parser/docling/config.py",
        "AFS-W7-05-P233 P150 8906dd31c8: removes DoclingMode; changes DoclingIntegrationConfig, "
        "DoclingIntegrationConfig._read_mode, DoclingIntegrationConfig.from_env; the evidence file imports the "
        "module",
        "tests/unit/integrations/providers/document_parser/test_docling_integration.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/integrations/providers/document_parser/docling/opens.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes parse_docling_file; the evidence file imports the module",
        "tests/unit/integrations/providers/document_parser/test_docling_integration.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/integrations/registry/document_parser_settings_resolution.py",
        "AFS-W7-05-P233 P150 8906dd31c8: new module defining resolve_document_parser_settings, "
        "open_default_local_document_converter; the evidence file imports "
        "intergrax.rag.document_loaders.config.document_loader_config, which imports the module",
        "tests/unit/rag/document_loaders/parsers/test_docling_local_parser.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/rag/document_loaders/config/document_loader_config.py",
        "AFS-W7-05-P233 P150 8906dd31c8: removes DoclingMode; changes DocumentLoaderConfig.__init__; the "
        "evidence file imports the module",
        "tests/unit/rag/document_loaders/parsers/test_docling_local_parser.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/rag/document_loaders/handlers/doc_smart_document_handler.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes DocSmartDocumentHandler.build_parsers; the evidence file "
        "imports the module",
        "tests/qualification/pdc_x/p8_repair/test_r1_rag_loader_family.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/rag/document_loaders/handlers/excel_smart_document_handler.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes ExcelSmartDocumentHandler.build_parsers; the evidence file "
        "imports the module",
        "tests/integration/rag/document_loaders/parsers/test_excel_smart_document_handler.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/rag/document_loaders/handlers/html_document_handler.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes HtmlSmartDocumentHandler.build_parsers; the evidence file "
        "imports the module",
        "tests/integration/rag/document_loaders/parsers/test_html_smart_document_handler.py",
    ),
    (
        _H_8906DD31C8,
        "intergrax/rag/document_loaders/handlers/pdf_smart_document_handler.py",
        "AFS-W7-05-P233 P150 8906dd31c8: changes PdfSmartDocumentHandler.build_parsers; the evidence file "
        "imports the module",
        "tests/integration/rag/document_loaders/parsers/test_pdf_smart_document_handler.py",
    ),
    # P156 names deployment and worker pool instead of concrete backends
    (
        _H_82A4BF5B95,
        "intergrax/applications/_shared/production_capacity_control_plane_policy_wiring.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: changes _POLICY_ISSUED_AT, "
        "build_production_capacity_control_plane_policy_bundle; no test imports or names this path; the evidence "
        "file is a test of the same commit and does not exercise it",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/applications/_shared/production_capacity_wiring.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: changes resolve_production_capacity_wiring; the evidence file imports "
        "the module",
        "tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/applications/_shared/scaling_wiring.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: changes wire_application_scaling; the evidence file imports the module; "
        "earlier commits of the path in the window: d30d10d4e0, 997845b37b",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/control_plane_governance.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: adds DEPLOYMENT_RESOURCE_TYPE, "
        "EcpResourceTenantResolver.resolve_deployment_tenant, "
        "EcpResourceTenantResolver.resolve_worker_pool_tenant, MUTATION_TYPE_SCALE_DEPLOYMENT and 12 more; "
        "removes CELERY_POOL_RESOURCE_TYPE, EcpResourceTenantResolver.resolve_celery_pool_tenant, "
        "EcpResourceTenantResolver.resolve_k8s_deployment_tenant, K8S_DEPLOYMENT_RESOURCE_TYPE and 12 more; "
        "changes EcpTenantScopedControlPlaneMutationEvaluator.evaluate, _parse_ecp_resource_scope, "
        "validate_ecp_resource_tenant_authority; the evidence file imports the module",
        "tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/governed_capacity_mutation.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: adds GovernedCapacityMutationExecutor._authorize_and_apply_deployment, "
        "GovernedCapacityMutationExecutor._authorize_and_apply_worker_pool, "
        "GovernedCapacityMutationExecutor.prepare_deployment_pending_authorization, "
        "GovernedCapacityMutationExecutor.prepare_worker_pool_pending_authorization and 4 more; removes "
        "GovernedCapacityMutationExecutor._authorize_and_apply_celery, "
        "GovernedCapacityMutationExecutor._authorize_and_apply_k8s, "
        "GovernedCapacityMutationExecutor.prepare_celery_pending_authorization, "
        "GovernedCapacityMutationExecutor.prepare_k8s_pending_authorization and 4 more; the evidence file "
        "imports the module",
        "tests/unit/runtime/capacity/test_ecp_control_plane_governance.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/production_adapters.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: adds DeploymentBackendKind, DeploymentCapacityObservation, "
        "DeploymentCapacityObservation.get_replicas, InMemoryDeploymentScaler and 9 more; removes "
        "CELERY_BACKEND_KIND, CeleryCapacityObservation, CeleryCapacityObservation.get_worker_count, "
        "CeleryProductionAdapter and 9 more; changes ProductionCapacityAdapters, apply_production_scale_probe, "
        "build_production_capacity_adapters; the evidence file imports the module",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/provisioner.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: adds DeploymentCapacityReader, DeploymentCapacityReader.get_replicas, "
        "DeploymentScaler, DeploymentScaler.scale_workload and 8 more; removes CeleryCapacityReader, "
        "CeleryCapacityReader.get_worker_count, CeleryScaler, CeleryScaler.scale_workers and 8 more; changes "
        "ScalingProvisioner.__init__, ScalingProvisioner.apply; the evidence file imports the module; earlier "
        "commits of the path in the window: 23787478bc, 997845b37b",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/queue_depth.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: changes make_queue_depth_provider, pending_queue_depth; the evidence "
        "file imports the module",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    (
        _H_82A4BF5B95,
        "intergrax/runtime/capacity/scheduler.py",
        "AFS-W7-05-P233 P156 82a4bf5b95: adds CapacityScheduler._apply_governed_deployment, "
        "CapacityScheduler._apply_governed_worker_pool; removes CapacityScheduler._apply_governed_celery, "
        "CapacityScheduler._apply_governed_k8s; changes CapacityScheduler.__init__, "
        "CapacityScheduler._apply_action, CapacityScheduler._enqueue_hitl_plan, "
        "CapacityScheduler._enqueue_unrestricted_hitl and 2 more; the evidence file imports the module; earlier "
        "commits of the path in the window: 23787478bc, 997845b37b",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    # FRZ-DEBT-03 removal of the federation completeness compatibility re-export
    (
        _H_E0239FB82D,
        "intergrax/capability_catalog/__init__.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file imports the module",
        "tests/unit/marketplace/test_me11_scale_resilience_caching.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/capability_catalog/federation.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file imports the module",
        "tests/integration/marketplace/test_me17_marketplace_production_qualification.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/capability_catalog/snapshot.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: changes __all__; the evidence file imports the module",
        "tests/unit/marketplace/test_me11_c1_cache_observability_metadata_freshness.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/capability_catalog/snapshot_cache.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file imports the module",
        "tests/unit/marketplace/test_me11_scale_resilience_caching.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/marketplace/acquisition/service.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file names the module",
        "tests/unit/marketplace/test_uca5_gap_acquisition_service.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/marketplace/observed_pipeline.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file imports the module",
        "tests/integration/marketplace/test_me17_marketplace_production_qualification.py",
    ),
    (
        _H_E0239FB82D,
        "intergrax/marketplace/service.py",
        "AFS-W7-05-P233 FEDERATION e0239fb82d: import statements only; the evidence file names the module",
        "tests/unit/marketplace/test_me11_c1_cache_observability_metadata_freshness.py",
    ),
    # P215 removes the added lint exemptions
    (
        _H_69D2131A06,
        "intergrax/agent_distribution/bounded_multi_agent_fanout.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: removes RequestT, ResultT; changes BoundedMultiAgentFanOutService, "
        "FanOutItem, FanOutItemFailure, FanOutItemOutcome and 4 more; the evidence file imports the module; "
        "earlier commits of the path in the window: 8d5b8a6c83",
        "tests/unit/agent_distribution/test_coordination_intent.py",
    ),
    (
        _H_69D2131A06,
        "intergrax/integrations/core/slug.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: changes SlugInput; the evidence file imports "
        "intergrax.integrations.registry.factory, which imports the module; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/integrations/test_profile.py",
    ),
    (
        _H_69D2131A06,
        "intergrax/integrations/providers/relational_store/sqlite/plugin.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: formatting or comments only, syntax tree unchanged; no test "
        "imports or names this path; the evidence file is a test of the same commit and does not exercise it; "
        "earlier commits of the path in the window: 088c969ddf",
        "tests/unit/runtime/integrations/test_contract_registry_v2.py",
    ),
    (
        _H_69D2131A06,
        "intergrax/memory/provider_qualification/runner.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: changes _qualify_typed_capability; the evidence file imports "
        "intergrax.memory.provider_qualification, which imports the module; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/memory/test_mem_ent13_typing.py",
    ),
    (
        _H_69D2131A06,
        "intergrax/memory/user_profile_manager.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: import statements only; the evidence file imports the module; "
        "earlier commits of the path in the window: 088c969ddf",
        "tests/unit/memory/test_memory_maint_depth.py",
    ),
    (
        _H_69D2131A06,
        "intergrax/runtime/integrations/registry_v2.py",
        "AFS-W7-05-P233 P215_LINT 69d2131a06: changes IntegrationCapability, IntegrationSecurityPosture, "
        "RegistrationKey; the evidence file imports the module; earlier commits of the path in the window: "
        "8d5b8a6c83",
        "tests/unit/runtime/integrations/test_contract_registry_v2.py",
    ),
    # P145 moves the sanctioned redrive declarations and bindings out of contracts
    (
        _H_E9E59974F2,
        "intergrax/contracts/external_operation_redrive_effect_binding.py",
        "AFS-W7-05-P233 P145 e9e59974f2: removes _HTTP_IDEMPOTENT_POST_QUAL_CONTRACT_ID, "
        "_bound_contract_requires_complete_physical_identity, assert_supplied_contract_matches_bound_identity; "
        "changes __all__; the evidence file imports the module",
        "tests/unit/runtime/external_operations/test_tool_life_x_r4_f8_remediation.py",
    ),
    (
        _H_E9E59974F2,
        "intergrax/runtime/external_operations/redrive_external_operation_authority.py",
        "AFS-W7-05-P233 P145 e9e59974f2: import statements only; the evidence file imports the module",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_d6_real_redrive_admission.py",
    ),
    # FRZ-DEBT-03 repair of defects hidden by lint suppressions
    (
        _H_86FA92CCF7,
        "intergrax/integrations/providers/search_provider/bing/__init__.py",
        "AFS-W7-05-P233 SUPPRESSIONS 86fa92ccf7: changes __getattr__; the evidence file names the module; "
        "earlier commits of the path in the window: 088c969ddf",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_86FA92CCF7,
        "intergrax/integrations/providers/search_provider/google_cse/__init__.py",
        "AFS-W7-05-P233 SUPPRESSIONS 86fa92ccf7: changes __getattr__; the evidence file names the module; "
        "earlier commits of the path in the window: 088c969ddf",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_86FA92CCF7,
        "intergrax/integrations/registry/contract_spec.py",
        "AFS-W7-05-P233 SUPPRESSIONS 86fa92ccf7: import statements only; the evidence file imports the module; "
        "earlier commits of the path in the window: 8d5b8a6c83, 088c969ddf",
        "tests/unit/integrations/test_profile.py",
    ),
    # FRZ-DEBT-03 removal of the marketplace tenant isolation facade
    (
        _H_9D0E184A1D,
        "intergrax/marketplace/__init__.py",
        "AFS-W7-05-P233 MARKETPLACE 9d0e184a1d: changes __all__; the evidence file imports the module",
        "tests/unit/marketplace/test_me9_multi_tenant_private_marketplace.py",
    ),
    (
        _H_9D0E184A1D,
        "intergrax/marketplace/visibility.py",
        "AFS-W7-05-P233 MARKETPLACE 9d0e184a1d: removes hard_marketplace_tenant_isolation; the evidence file "
        "names the module",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    (
        _H_9D0E184A1D,
        "intergrax/runtime/events/event_catalog.py",
        "AFS-W7-05-P233 MARKETPLACE 9d0e184a1d: formatting or comments only, syntax tree unchanged; the evidence "
        "file imports the module",
        "tests/unit/runtime/events/test_trace_bridge.py",
    ),
    # P152 makes the scaling policy targets and actions backend-neutral
    (
        _H_23787478BC,
        "intergrax/contracts/scaling_policy.py",
        "AFS-W7-05-P233 P152 23787478bc: changes ScalingActionKind, ScalingTarget; the evidence file imports the "
        "module",
        "tests/unit/runtime/capacity/test_scaling_policy_contract_neutrality.py",
    ),
    (
        _H_23787478BC,
        "intergrax/runtime/capacity/collector.py",
        "AFS-W7-05-P233 P152 23787478bc: changes CapacitySignalCollector.collect; the evidence file imports the "
        "module; earlier commits of the path in the window: 997845b37b",
        "tests/unit/runtime/capacity/test_ecp_depth_gate.py",
    ),
    # P151 names KV durability mechanisms by property
    (
        _H_5853F6ED18,
        "intergrax/distributed/contracts/kv_store.py",
        "AFS-W7-05-P233 P151 5853f6ed18: changes KVDurabilityMechanism; the evidence file imports the module",
        "tests/unit/distributed/test_redis_kv_store_durability.py",
    ),
    (
        _H_5853F6ED18,
        "intergrax/distributed/providers/redis_kv_store.py",
        "AFS-W7-05-P233 P151 5853f6ed18: docstrings only; the evidence file imports the module; earlier commits "
        "of the path in the window: d9b3a54649",
        "tests/unit/distributed/test_redis_kv_store_durability.py",
    ),
    # P175 selects web search providers explicitly and fails closed
    (
        _H_C279941DD2,
        "intergrax/integrations/registry/web_search_resolution.py",
        "AFS-W7-05-P233 P175 c279941dd2: adds resolve_web_search_providers; removes _DEFAULT_PRIMARY_SLUG, "
        "_DEFAULT_SECONDARY_SLUG, resolve_default_web_search_providers; the evidence file imports the module; "
        "earlier commits of the path in the window: 257fecd19e",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    (
        _H_C279941DD2,
        "intergrax/websearch/service/websearch_executor.py",
        "AFS-W7-05-P233 P175 c279941dd2: changes WebSearchExecutor.__init__; the evidence file imports the "
        "module; earlier commits of the path in the window: 257fecd19e",
        "tests/unit/websearch/service/test_provider_selection.py",
    ),
    # FRZ-DEBT-03 names the canonical search hit mapper in the discovery document
    (
        _H_7354562F46,
        "applications/local_workspace_application/docs/ASK_WORKSPACE_DISCOVERY.md",
        "AFS-W7-05-P233 HIT_DOC 7354562f46: non-Python file changed; no test imports or names this path; the "
        "evidence file is a test of the same commit and does not exercise it; earlier commits of the path in the "
        "window: 088c969ddf",
        "tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py",
    ),
    # P216 restores the domain method of the canonical SearchHit (DF-231)
    (
        _H_26E6BA75B6,
        "intergrax/integrations/contracts/search_hit.py",
        "AFS-W7-05-P233 P216 26e6ba75b6: adds SearchHit.domain; the evidence file imports "
        "intergrax.websearch.schemas.search_hit, which imports the module",
        "tests/unit/websearch/service/test_langgraph_web_search_node.py",
    ),
    # P144 applies the changed-paths format
    (
        _H_257FECD19E,
        "intergrax/integrations/contracts/search_provider.py",
        "AFS-W7-05-P233 P144 257fecd19e: adds SearchClientIntegration, SearchClientIntegration.client, "
        "WebSearchProviderSource, WebSearchProviderSource.web_search_provider; the evidence file imports "
        "intergrax.tools.registry.wiring, which imports the module",
        "tests/unit/tools/core/test_handler.py",
    ),
    # FRZ-DEBT-03 keeps the delivery receipt duplicate visible to the contract census
    (
        _H_9C4870F6D4,
        "intergrax/runtime/notifications/deliveries/delivery_ledger.py",
        "AFS-W7-05-P233 RECEIPT 9c4870f6d4: changes DeliveryReceipt, InMemoryDeliveryLedger.__init__, "
        "InMemoryDeliveryLedger.list_dead_letters, InMemoryDeliveryLedger.list_receipts and 3 more; the evidence "
        "file imports the module",
        "tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py",
    ),
    # P215 calls search_sync with its signature in WebSearchNode.run
    (
        _H_8A2CF05771,
        "intergrax/websearch/integration/langgraph_nodes.py",
        "AFS-W7-05-P233 P215_WEB 8a2cf05771: changes WebSearchNode.run; the evidence file imports the module; "
        "earlier commits of the path in the window: c279941dd2",
        "tests/unit/websearch/service/test_langgraph_web_search_node.py",
    ),
    # P235 hands strict hosts a durable human decision store
    (
        _H_8D58ED04C7,
        "applications/attestation_demo/host/factory.py",
        "AFS-W7-05-P238 P235 8d58ed04c7: hands the strict runtime a SQLite human decision store (DF-222); "
        "the evidence file imports the module",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_8D58ED04C7,
        "applications/intergrax_assistant_application/host/factory.py",
        "AFS-W7-05-P238 P235 8d58ed04c7: hands the strict runtime a SQLite human decision store (DF-222); "
        "the evidence file imports the module",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_8D58ED04C7,
        "applications/poc_template_application/host/factory.py",
        "AFS-W7-05-P238 P235 8d58ed04c7: hands the strict runtime a SQLite human decision store (DF-222); "
        "the evidence file imports the module",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    (
        _H_8D58ED04C7,
        "intergrax/scaffold/new_application.py",
        "AFS-W7-05-P238 P235 8d58ed04c7: both lab factory templates pass a SQLite human decision store (DF-222); "
        "the evidence file imports the module",
        "tests/unit/applications/test_afs_w7_05_p192_host_human_decision_store.py",
    ),
    # P239 renames the neutral issue tracker search keyword from jql to query (DF-225)
    (
        _H_6D2D9A0893,
        "intergrax/integrations/contracts/issue_tracker.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/issue_tracker/test_issue_tracker_port.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/_shared/p2/clients.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/test_p8_m7_p7_providers.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/_shared/p2/factories.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the github bundle, which imports the module",
        "tests/unit/integrations/providers/test_p2_providers.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/_shared/p5/factories.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/test_p5_m6_p4_providers.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/providers/issue_tracker/gitlab/adapter.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/test_p4_harness_providers.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/providers/issue_tracker/gitlab/client.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the gitlab adapter, which imports the module",
        "tests/unit/integrations/providers/test_p4_harness_providers.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/providers/issue_tracker/jira/adapter.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/issue_tracker/test_jira_knowledge_read.py",
    ),
    (
        _H_6D2D9A0893,
        "intergrax/integrations/providers/issue_tracker/jira/client.py",
        "AFS-W7-05-P238 P239 6d2d9a0893: search_issues takes query instead of jql (DF-225); "
        "the evidence file imports the module",
        "tests/unit/integrations/providers/issue_tracker/test_jira_knowledge_read.py",
    ),
    (
        _H_7587937793,
        "intergrax/tools/providers/issues/contracts.py",
        "AFS-W7-05-P240 7587937793: IssuesIssueOutput and IssuesCommentOutput now derive "
        "from the issue tracker port contracts "
        "instead of repeating their fields",
        "tests/unit/tools/providers/issues/test_issues_create_issue.py",
    ),
    (
        _H_7587937793,
        "intergrax/tools/providers/jira/contracts.py",
        "AFS-W7-05-P240 7587937793: JiraIssueOutput now derive "
        "from the issue tracker port contracts "
        "instead of repeating their fields",
        "tests/unit/tools/providers/jira/test_jira_tools.py",
    ),
    (
        _H_088C969DDF,
        "applications/governed_contractor_application/host/environment_profile.py",
        "AFS-W7-05-P241 DEBT03 088c969ddf: later change of a settled EC03 residual, import statements only; "
        "additive to the settled row; the evidence test loads the path at import "
        "and passed at f56da7b3bb (AFS-W7-05-P244: 3 passed)",
        "applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
        "AFS-W7-05-P241 DEBT03 088c969ddf: later change of a settled EC03 residual, import statements only; "
        "additive to the settled row; the evidence test loads the path at import "
        "and passed at f56da7b3bb (AFS-W7-05-P244: 2 passed)",
        "tests/unit/runtime/nexus/test_routing_hooks_through_evidence_wrapper.py",
    ),
)
