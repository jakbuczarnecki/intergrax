# © Artur Czarnecki. All rights reserved.

"""AFS-W7-05 final repair package dispositions: the production paths the package changed.

Each row describes the net change of the path in the package, read from its diff against development. The head of a
row is the latest commit that changed the path. The evidence file exercises the module or, for a test-file row, is
that file; it was run on the tree that carries the rows. Path-exact; not an independent replay and not an
independent audit. The rows of the P233 module are joined at the end; they and the rows re-headed by P233 are
IMPLEMENTED - PENDING VERIFICATION: their evidence was not run.
"""

from __future__ import annotations

from typing import Final

from tests.qualification.roadmap_replay_x._afs_w7_05_p233_prod_delta import (
    AFS_W7_P233_PROD_DELTA_ROWS,
    AFS_W7_P233_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._afs_w7_05_p353_prod_delta import (
    AFS_W7_P353_PROD_DELTA_ROWS,
    AFS_W7_P353_QUALIFICATION_HEADS,
)

_H_72FB8C7666: Final[str] = "72fb8c7666d3e7400fc4b80f7dad95646856b04a"  # AFS-W7-05-P117: forward the composed pl...
_H_7E9F21103A: Final[str] = "7e9f21103ae329e3174bc08ddf0c301232e4496a"  # AFS-W7-05-P116: enforce plugin provena...
_H_C7A77C2ABB: Final[str] = "c7a77c2abb2f1a84373c50b866512d04d4831d51"  # AFS-W7-05-P110: apply the formatter to...
_H_992DFC9E8D: Final[str] = "992dfc9e8d47c88fa17078da4992024e3be42219"  # AFS-W7-05-P113: refuse unattested deci...
_H_F32BCDFD82: Final[str] = "f32bcdfd829b2575cecf1eb4a4997b16e4fe9baa"  # AFS-W7-05-P115: sort imports in the tw...
_H_0E3C688B2E: Final[str] = "0e3c688b2e8e7a7997f7af2aa57dae4c547dc98a"  # AFS-W7-05-P111: admit plugin provenanc...
_H_D3137C5BB5: Final[str] = "d3137c5bb5655e4258d08e953ced819c4ba89d5b"  # AFS-W7-05-P112: require provenance for...
_H_97A22094CE: Final[str] = "97a22094ce5d5313679e941540c272ee9af4eee2"  # AFS-W7-05-P107: format the changed files
_H_F8085E40F4: Final[str] = "f8085e40f474460bf00fa8cc0357d539f4cecd53"  # fix(sec-06): recognise only the platfor...
_H_725E71E123: Final[str] = "725e71e123ad8122e7f38d4a8e73af0aa636e7a8"  # AFS-W7-05-P108: resolve media download...
_H_F054C5AB25: Final[str] = "f054c5ab25299d83c973f9b00c45a4037e4badcb"  # AFS-W7-05-P114: require provenance for...
_H_E9E59974F2: Final[str] = "e9e59974f2f6845c4c16d83e694590a9ee65d4e6"  # AFS-W7-05-P145: move sanctioned redrive...
_H_088C969DDF: Final[str] = "088c969ddfb6c90573f016828abbe3eade8b9bb1"  # AFS-W7-05 DEBT03
_H_8D5B8A6C83: Final[str] = "8d5b8a6c83e6bd91772f14529e0e790f3731f08b"  # AFS-W7-05 ALIASES

AFS_W7_FINAL_PKG_QUALIFICATION_HEADS: Final[frozenset[str]] = (
    frozenset(
        {
            _H_72FB8C7666,
            _H_7E9F21103A,
            _H_C7A77C2ABB,
            _H_992DFC9E8D,
            _H_F32BCDFD82,
            _H_0E3C688B2E,
            _H_D3137C5BB5,
            _H_97A22094CE,
            _H_F8085E40F4,
            _H_725E71E123,
            _H_F054C5AB25,
            _H_E9E59974F2,
            _H_088C969DDF,
            _H_8D5B8A6C83,
        }
    )
    | AFS_W7_P233_QUALIFICATION_HEADS
    | AFS_W7_P353_QUALIFICATION_HEADS
)

_T_ROOTS: Final[str] = "tests/unit/applications/test_sec_06_root_provenance_forwarding.py"
_T_MEMORY_DISCOVERY: Final[str] = "tests/unit/applications/test_memory_plugin_discovery_unified.py"
_T_SEAM: Final[str] = (
    "applications/local_workspace_application/tests/workspaces/"
    "test_vendor_knowledge_scoped_source_seam_qualification.py"
)
_T_ACME: Final[str] = "tests/integration/vendor_knowledge/test_acme_reference_external_provider_proof.py"
_T_CATALOG: Final[str] = "tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py"
_T_DECISION: Final[str] = "tests/unit/runtime/security/test_sec_06_decision_entry_point_provenance.py"
_T_MEMORY_RAG: Final[str] = "tests/unit/runtime/security/test_sec_06_memory_rag_entry_point_provenance.py"
_T_TOOL: Final[str] = "tests/unit/runtime/security/test_sec_06_tool_entry_point_provenance.py"
_T_POLICY: Final[str] = "tests/unit/runtime/security/test_sec_06_policy_entry_point_provenance.py"
_T_MEDIA: Final[str] = "tests/unit/multimedia/test_rw_ctr_media_provider_contract.py"
_T_REDRIVE: Final[str] = "tests/unit/runtime/external_operations/test_tool_life_x_r4_f8_remediation.py"

AFS_W7_FINAL_PKG_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_72FB8C7666,
        "applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py",
        "AFS-W7-05 final package 72fb8c7666: the composed plugin admission is forwarded to memory wiring, the RAG "
        "stack and the runtime context composition, also on the serving rebind",
        _T_ROOTS,
    ),
    (
        _H_7E9F21103A,
        "applications/local_workspace_application/tests/workspaces/"
        "test_vendor_knowledge_scoped_source_seam_qualification.py",
        "AFS-W7-05 final package 7e9f21103a: test file only: the calls that load third-party reference providers "
        "now opt out explicitly with require_plugin_provenance=False",
        _T_SEAM,
    ),
    (
        _H_7E9F21103A,
        "applications/local_workspace_application/workspaces/connected_source_host_wiring.py",
        "AFS-W7-05 final package 7e9f21103a: takes plugin_provenance and require_plugin_provenance (required by "
        "default) and forwards them to vendor-knowledge provider composition",
        _T_ACME,
    ),
    (
        _H_7E9F21103A,
        "applications/local_workspace_application/workspaces/connected_source_materializer.py",
        "AFS-W7-05 final package 7e9f21103a: the materializer registry builder takes plugin_provenance and "
        "require_plugin_provenance (required by default) and forwards them",
        _T_SEAM,
    ),
    (
        _H_7E9F21103A,
        "applications/local_workspace_application/workspaces/connected_source_wiring.py",
        "AFS-W7-05 final package 7e9f21103a: connected source wiring takes plugin_provenance and "
        "require_plugin_provenance (required by default) and forwards them",
        _T_SEAM,
    ),
    (
        _H_7E9F21103A,
        "applications/local_workspace_application/workspaces/vendor_knowledge_extension_composition.py",
        "AFS-W7-05 final package 7e9f21103a: the extension composition takes plugin_provenance and "
        "require_plugin_provenance (required by default) and forwards them to the contribution catalog",
        _T_SEAM,
    ),
    (
        _H_7E9F21103A,
        "intergrax/runtime/vendor_knowledge/adapter_composition.py",
        "AFS-W7-05 final package 7e9f21103a: adapter composition takes the plugin admission and the requirement "
        "flag and forwards them to provider discovery",
        _T_ACME,
    ),
    (
        _H_7E9F21103A,
        "intergrax/runtime/vendor_knowledge/live/bootstrap.py",
        "AFS-W7-05 final package 7e9f21103a: live registration bootstrap takes the plugin admission and the "
        "requirement flag and forwards them to provider discovery",
        _T_ACME,
    ),
    (
        _H_7E9F21103A,
        "intergrax/runtime/vendor_knowledge/plugin_composition.py",
        "AFS-W7-05 final package 7e9f21103a: plugin composition takes the plugin admission and the requirement "
        "flag and forwards them to the contribution catalog",
        _T_ACME,
    ),
    (
        _H_7E9F21103A,
        "intergrax/runtime/vendor_knowledge/provider_composition.py",
        "AFS-W7-05 final package 7e9f21103a: provider composition takes the plugin admission and the requirement "
        "flag and forwards them to the contribution catalog",
        _T_ACME,
    ),
    (
        _H_7E9F21103A,
        "intergrax/runtime/vendor_knowledge/contribution_catalog.py",
        "AFS-W7-05 final package 7e9f21103a: provider entry points are all admitted before the first import; a "
        "rejected one raises SecurityConfigurationError",
        "tests/unit/runtime/vendor_knowledge/test_contribution_catalog.py",
    ),
    (
        _H_C7A77C2ABB,
        "intergrax/applications/_shared/application_composition_context.py",
        "AFS-W7-05 final package c7a77c2abb: the composition context carries plugin_provenance, taken from the "
        "builder input",
        _T_ROOTS,
    ),
    (
        _H_C7A77C2ABB,
        "intergrax/core/plugin_env.py",
        "AFS-W7-05 final package c7a77c2abb: new resolve_entry_point_discovery: an explicit value is unchanged; "
        "unset, with provenance required, discovers only when a provenance admission is present",
        _T_CATALOG,
    ),
    (
        _H_C7A77C2ABB,
        "intergrax/core/plugins/admission.py",
        "AFS-W7-05 final package c7a77c2abb: new admit_entry_point_specs and require_entry_point_admitted: first "
        "party is admitted, third party goes through provenance, and a required but missing admission raises "
        "PLUGIN_TRUST_POLICY_MISSING",
        "tests/unit/core/plugins/test_sec_06_entry_point_admission_step.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/runtime/execution/host_runtime_config.py",
        "AFS-W7-05 final package c7a77c2abb: RuntimeConfig gains plugin_provenance (default None) and "
        "require_plugin_provenance (default True)"
        "; re-headed from C7A77C2ABB by AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: c7a77c2abb, 91b1293b2a",
        _T_TOOL,
    ),
    (
        _H_992DFC9E8D,
        "intergrax/applications/_shared/application_decision_composition.py",
        "AFS-W7-05 final package 992dfc9e8d: the decision plugin load policy receives the plugin admission and "
        "requires provenance when the wiring fails closed; composition and exposure selection take "
        "plugin_provenance",
        _T_DECISION,
    ),
    (
        _H_992DFC9E8D,
        "intergrax/applications/_shared/decision_wiring.py",
        "AFS-W7-05 final package 992dfc9e8d: ApplicationDecisionWiring carries plugin_provenance and forwards it "
        "to decision composition and exposure selection",
        _T_DECISION,
    ),
    (
        _H_992DFC9E8D,
        "intergrax/runtime/decision_plugin_policy.py",
        "AFS-W7-05 final package 992dfc9e8d: DecisionPluginLoadPolicy gains provenance and require_provenance "
        "(default True)",
        "tests/unit/runtime/test_decision_plugin_pre_load_admission.py",
    ),
    (
        _H_992DFC9E8D,
        "intergrax/runtime/decision_plugin_pre_load.py",
        "AFS-W7-05 final package 992dfc9e8d: a provenance step filters the admitted candidates before any "
        "entry point is loaded",
        "tests/unit/runtime/test_decision_plugin_pre_load_admission.py",
    ),
    (
        _H_F32BCDFD82,
        "intergrax/applications/_shared/integration_wiring.py",
        "AFS-W7-05 final package f32bcdfd82: require_plugin_provenance defaults to None, which discovers only "
        "with a provenance admission and then requires it; an explicit value behaves as before",
        "tests/unit/runtime/security/test_supply_host_helper_entry_point_provenance.py",
    ),
    (
        _H_F32BCDFD82,
        "intergrax/applications/_shared/context_wiring.py",
        "AFS-W7-05 final package f32bcdfd82: the late catalog check uses wiring_fails_closed, so a fail-closed "
        "host does not discover entry points from that path",
        _T_CATALOG,
    ),
    (
        _H_72FB8C7666,
        "intergrax/applications/_shared/environment_wiring.py",
        "AFS-W7-05 final package 72fb8c7666: plugin_provenance is forwarded to the RAG stack, memory wiring, "
        "session manager, policy bundle and composition context",
        _T_ROOTS,
    ),
    (
        _H_72FB8C7666,
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W7-05 final package 72fb8c7666: the composition plugin_provenance is passed to decision wiring",
        _T_ROOTS,
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/runtime_config_bridge.py",
        "AFS-W7-05 final package 72fb8c7666: materialize_runtime_config sets the two RuntimeConfig provenance "
        "fields and forwards the admission to RAG and runtime context composition"
        "; re-headed from 72FB8C7666 by AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: 72fb8c7666, c7a77c2abb, a0c0f4f2a9, "
        "8cf17935be, a49ce3dd0f",
        _T_ROOTS,
    ),
    (
        _H_0E3C688B2E,
        "intergrax/applications/_shared/entity_graph_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: memory store discovery receives plugin_provenance and requires "
        "provenance when the wiring fails closed",
        _T_MEMORY_DISCOVERY,
    ),
    (
        _H_0E3C688B2E,
        "intergrax/applications/_shared/long_horizon_memory_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: memory store discovery receives plugin_provenance and requires "
        "provenance when the wiring fails closed",
        "tests/unit/memory/test_mem_ent9_long_horizon_memory.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/applications/_shared/procedural_memory_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: memory store discovery receives plugin_provenance and requires "
        "provenance when the wiring fails closed",
        "tests/unit/memory/test_mem_ent8_procedural_memory.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/applications/_shared/specialized_memory_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: plugin_provenance is forwarded to the procedural and long-horizon "
        "memory resolvers",
        _T_MEMORY_DISCOVERY,
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/memory_vector_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: the admission and the fail-closed requirement are forwarded to the "
        "RAG stack and to session turn index plugin discovery"
        "; re-headed from 0E3C688B2E by AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: 0e3c688b2e",
        _T_MEMORY_DISCOVERY,
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/memory_wiring.py",
        "AFS-W7-05 final package 0e3c688b2e: plugin_provenance goes through memory platform wiring and the "
        "session manager; provenance is required when the wiring fails closed"
        "; re-headed from 0E3C688B2E by AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: 0e3c688b2e",
        _T_MEMORY_RAG,
    ),
    (
        _H_0E3C688B2E,
        "intergrax/applications/_shared/rag_runtime_bridge.py",
        "AFS-W7-05 final package 0e3c688b2e: the RAG stack receives plugin_provenance and requires provenance "
        "when the wiring fails closed; apply_rag_for_environment takes plugin_provenance",
        _T_MEMORY_RAG,
    ),
    (
        _H_0E3C688B2E,
        "intergrax/core/memory_bootstrap.py",
        "AFS-W7-05 final package 0e3c688b2e: session turn index plugin discovery takes plugin_provenance and "
        "requires provenance by default",
        "tests/unit/memory/test_memory_store_resolver.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/memory/resolver/discovery.py",
        "AFS-W7-05 final package 0e3c688b2e: memory store discovery takes provenance and requires it by "
        "default; refused specs are not loaded and are reported as rejected",
        "tests/unit/memory/test_memory_store_resolver.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/rag/bootstrap/entry_point_load.py",
        "AFS-W7-05 final package 0e3c688b2e: RAG chunker, retriever and reranker entry points are admitted "
        "before load and take plugin_provenance, required by default",
        "tests/unit/rag/bootstrap/test_rag_entry_point_load.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/rag/bootstrap/rag_stack_bootstrap.py",
        "AFS-W7-05 final package 0e3c688b2e: the admission and the requirement flag are forwarded to retriever, "
        "reranker and chunker bootstrap",
        _T_MEMORY_RAG,
    ),
    (
        _H_0E3C688B2E,
        "intergrax/rag/document_splitters/bootstrap/default_chunking_engine.py",
        "AFS-W7-05 final package 0e3c688b2e: the builder takes the admission and the requirement flag; unset "
        "discovery resolves through resolve_entry_point_discovery",
        "tests/unit/rag/test_rag_plugin_discovery.py",
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/rag/rerankers/bootstrap/reranker_bootstrap.py",
        "AFS-W7-05 final package 0e3c688b2e: the builder takes the admission and the requirement flag; unset "
        "discovery resolves through resolve_entry_point_discovery"
        "; re-headed from 0E3C688B2E by AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes "
        "create_default_reranker_registry_only; the evidence file imports the module; earlier commits of the "
        "path in the window: 0e3c688b2e",
        "tests/unit/rag/test_rag_plugin_discovery.py",
    ),
    (
        _H_0E3C688B2E,
        "intergrax/rag/retrievers/bootstrap/retriever_bootstrap.py",
        "AFS-W7-05 final package 0e3c688b2e: the builder takes the admission and the requirement flag; unset "
        "discovery resolves through resolve_entry_point_discovery",
        "tests/unit/rag/test_rag_plugin_discovery.py",
    ),
    (
        _H_088C969DDF,
        "intergrax/applications/_shared/policy_wiring.py",
        "AFS-W7-05 final package d3137c5bb5: the policy bundle takes plugin_provenance, requires provenance by "
        "default in the builder and by the wiring posture in wire_policy_bundle, and passes it to rule loading"
        "; re-headed from D3137C5BB5 by AFS-W7-05-P233 DEBT03 088c969ddf: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: d3137c5bb5",
        _T_POLICY,
    ),
    (
        _H_D3137C5BB5,
        "intergrax/runtime/policy/contribution.py",
        "AFS-W7-05 final package d3137c5bb5: policy definition entry points are admitted by provenance before "
        "load; refused ones are skipped and reported",
        "tests/unit/runtime/policy/rules/test_policy_plugin_contribution.py",
    ),
    (
        _H_D3137C5BB5,
        "intergrax/runtime/policy/rules/plugin_loader.py",
        "AFS-W7-05 final package d3137c5bb5: policy rule entry points are admitted by provenance before load; "
        "the load policy gains provenance and require_provenance (default True)",
        "tests/unit/runtime/policy/rules/test_policy_plugin_production_admission.py",
    ),
    (
        _H_E9E59974F2,
        "intergrax/runtime/external_operations/redrive_trusted_effect_bindings.py",
        "AFS-W7-05 repair package 2 e9e59974f2: renamed from intergrax/contracts/"
        "external_operation_redrive_trusted_effect_contracts.py, the sanctioned redrive effect declarations and "
        "bindings moved out of contracts (the old name had at 97a22094ce lost the Class B catalog tool provenance "
        "assertion to the HTTP provider module)",
        _T_REDRIVE,
    ),
    (
        _H_97A22094CE,
        "intergrax/tools/providers/http/class_b_qualification_provenance.py",
        "AFS-W7-05 final package 97a22094ce: receives the Class B catalog tool provenance assertion from the "
        "redrive contracts with unchanged behaviour",
        _T_REDRIVE,
    ),
    (
        _H_E9E59974F2,
        "intergrax/runtime/external_operations/sanctioned_physical_redrive_dispatch_admission.py",
        "AFS-W7-05 final package 97a22094ce: imports the provenance assertion from its new module; no behaviour change"
        "; re-headed from 97A22094CE by AFS-W7-05-P233 P145 e9e59974f2: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: 97a22094ce",
        "tests/unit/runtime/external_operations/test_tool_life_x_r4_f8_redrive_dispatch_adversarial.py",
    ),
    (
        _H_E9E59974F2,
        "intergrax/runtime/external_operations/tool_external_operation_redrive_binding.py",
        "AFS-W7-05 final package 97a22094ce: imports the provenance assertion from its new module; no behaviour change"
        "; re-headed from 97A22094CE by AFS-W7-05-P233 P145 e9e59974f2: import statements only; the evidence "
        "file imports the module; earlier commits of the path in the window: 97a22094ce",
        _T_REDRIVE,
    ),
    (
        _H_F8085E40F4,
        "intergrax/core/plugins/first_party.py",
        "AFS-W7-05 final package f8085e40f4: new is_first_party_entry_point: true only for the platform "
        "distribution name with a (group, name, value) equal to one of the three entry points declared in a "
        "literal set; nothing is imported; first-party binding load now counts only such entry points",
        "tests/unit/core/plugins/test_sec_06_first_party_recognition.py",
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/contracts/document_parser.py",
        "AFS-W7-05 final package 725e71e123: new MediaDownloader and MediaTranscriber protocols",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/providers/document_parser/whisper/adapter.py",
        "AFS-W7-05 final package 725e71e123: the adapter gains translate_audio and transcribe_to_vtt",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/providers/document_parser/whisper/integration.py",
        "AFS-W7-05 final package 725e71e123: the integration delegates transcription and raises "
        "IntegrationConfigurationError without a transcriber",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/providers/document_parser/yt_dlp/bundle.py",
        "AFS-W7-05 final package 725e71e123: the bundle gains download_audio and download_video",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/providers/document_parser/yt_dlp/integration.py",
        "AFS-W7-05 final package 725e71e123: the integration delegates downloads and raises "
        "IntegrationConfigurationError without a downloader",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/integrations/registry/media_resolution.py",
        "AFS-W7-05 final package 725e71e123: new module: resolves the media downloader and transcriber through "
        "the integration catalog, default providers yt_dlp and whisper",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/multimedia/audio_loader.py",
        "AFS-W7-05 final package 725e71e123: providers are resolved through the integration catalog instead of "
        "importing vendor provider modules",
        _T_MEDIA,
    ),
    (
        _H_725E71E123,
        "intergrax/multimedia/video_loader.py",
        "AFS-W7-05 final package 725e71e123: providers are resolved through the integration catalog instead of "
        "importing vendor provider modules",
        _T_MEDIA,
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/execution/authority/registry.py",
        "AFS-W7-05 final package f054c5ab25: a policy loaded by id is admitted before load; resolution takes the "
        "admission and requirement flag from the runtime config",
        "tests/unit/runtime/execution/authority/test_execution_authority_policy_registry.py",
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/execution/budget/registry.py",
        "AFS-W7-05 final package f054c5ab25: a policy loaded by id is admitted before load; resolution takes the "
        "admission and requirement flag from the runtime config",
        "tests/unit/runtime/execution/budget/test_execution_budget_allocation_policy_registry.py",
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/nexus/tools/plan_context_invocation.py",
        "AFS-W7-05 final package f054c5ab25: passes the two RuntimeConfig provenance fields to selection "
        "strategy resolution",
        _T_TOOL,
    ),
    (
        _H_8D5B8A6C83,
        "intergrax/runtime/nexus/tools/tool_loop.py",
        "AFS-W7-05 final package f054c5ab25: passes the two RuntimeConfig provenance fields to invocation "
        "pattern resolution"
        "; re-headed from F054C5AB25 by AFS-W7-05-P233 ALIASES 8d5b8a6c83: removes BoundedToolLoopResult, "
        "ToolLoopStopReason; the evidence file imports the module; earlier commits of the path in the window: "
        "f054c5ab25",
        _T_TOOL,
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/nexus/tools/tool_invocation_pattern.py",
        "AFS-W7-05 final package f054c5ab25: invocation pattern resolution takes the admission and requirement "
        "flag and forwards them to the registry",
        _T_TOOL,
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/nexus/tools/tool_invocation_registry.py",
        "AFS-W7-05 final package f054c5ab25: a pattern entry point is admitted by provenance before load",
        "tests/unit/runtime/nexus/tools/test_tool_invocation_registry.py",
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/nexus/tools/tool_selection.py",
        "AFS-W7-05 final package f054c5ab25: selection strategy resolution takes the admission and requirement "
        "flag and forwards them to the registry",
        _T_TOOL,
    ),
    (
        _H_F054C5AB25,
        "intergrax/runtime/nexus/tools/tool_selection_registry.py",
        "AFS-W7-05 final package f054c5ab25: a strategy entry point is admitted by provenance before load",
        "tests/unit/runtime/nexus/tools/test_tool_selection_registry.py",
    ),
    (
        _H_F054C5AB25,
        "intergrax/tools/invocation_pattern/registry.py",
        "AFS-W7-05 final package f054c5ab25: a pattern entry point is admitted by provenance before load",
        "tests/unit/platform_plugins/test_reference_enterprise_plugin.py",
    ),
    *AFS_W7_P233_PROD_DELTA_ROWS,
    *AFS_W7_P353_PROD_DELTA_ROWS,
)
