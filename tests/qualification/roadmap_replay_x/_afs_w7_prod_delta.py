# © Artur Czarnecki. All rights reserved.

"""AFS-W7 production delta dispositions for paths changed on `development` after the DUP-X re-pin base.

Each row describes the net change of the path since the re-pin base and names the PR. The head of a row is the
commit of the latest PR that changed the path (the squash commit of #2219, the OD-AF-32 fix commit of #2224, or the
commit of this package for the two paths it changes; the invoker wiring, secret tool and skill paths of #2265
carry the head of their own last AFS-W7-05 commit). The evidence file is part of that PR or already existed and
exercises the module; it was run on the tree that carries the rows. Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

from tests.qualification.roadmap_replay_x._afs_w7_05_closure_prod_delta import (
    AFS_W7_CLOSURE_PROD_DELTA_ROWS,
    AFS_W7_CLOSURE_QUALIFICATION_HEADS,
)
from tests.qualification.roadmap_replay_x._afs_w7_05_final_pkg_prod_delta import (
    AFS_W7_FINAL_PKG_PROD_DELTA_ROWS,
    AFS_W7_FINAL_PKG_QUALIFICATION_HEADS,
)

_H_W7_2219: Final[str] = "a49ce3dd0f419f0f545218d03d377746681c0e25"  # AFS-W7-05: W7 held-path fix-pack (#2219)
_H_W7_2224: Final[str] = "29b8ab4e326909d290aba898dd3ff098047680ef"  # AFS-W7-07: OD-AF-32 fixes (#2224)
_H_W7_TYPED: Final[str] = "8cf17935bee135830f5beed0db339683921dc15f"  # AFS-W7-05: typed access fix-pack regressions
_H_W7_2244: Final[str] = "e8356313cd0abf0f3a9612a7b4e8de94e3ac814b"  # AFS-W7-14: integration registry closure (#2244)
_H_W7_LAYOUT: Final[str] = "4a8e193a2948f08e215cbdf6acd2de5a481a7f9f"  # AFS-W7-05: layout slugs of the graph stores
_H_W7_IMPACT: Final[str] = "747f8e4698afb678125fee0f61e5972cd27542a3"  # AFS-W7-05: PDC impact map rows
_H_W7_INVOKER: Final[str] = "674b83e1d98ac8bbf12c0f6114455f1798482384"  # AFS-W7-05: capability grants, fail-closed
_H_W7_SECRET_RESULT: Final[str] = "1afad939e582978be099f5703e19812a2d85fbc6"  # AFS-W7-05: no raw secret in results
_H_W7_SECRET_MASK: Final[str] = "f4c1fd179582c42ed9060f37d32a1aca2bf9483c"  # AFS-W7-05: mask put_secret value
_H_W7_SECRET_WORDING: Final[str] = "5523b9e0d5632bbf5977f39579f663e923bf9fb5"  # AFS-W7-05: secret tool wording
_H_W7_P21_PAUSE: Final[str] = "8f22371805743e10135795d5af66ca9ab1a62fc6"  # AFS-W7-05-P21: DF-115 pause id scope
_H_W7_P21_RECEIPTS: Final[str] = "1061459aa1e396861a9567885767baf6b310a5e8"  # AFS-W7-05-P21: delivery ledger reads
_H_W7_P21_LEGAL_DOCS: Final[str] = "14a9e07a47646ebb7b8930b5178cd9065a662798"  # AFS-W7-05-P21: DF-097 docs

AFS_W7_QUALIFICATION_HEADS: Final[frozenset[str]] = (
    frozenset(
        {
            _H_W7_2219,
            _H_W7_2224,
            _H_W7_TYPED,
            _H_W7_2244,
            _H_W7_LAYOUT,
            _H_W7_IMPACT,
            _H_W7_INVOKER,
            _H_W7_SECRET_RESULT,
            _H_W7_SECRET_MASK,
            _H_W7_SECRET_WORDING,
            _H_W7_P21_PAUSE,
            _H_W7_P21_RECEIPTS,
            _H_W7_P21_LEGAL_DOCS,
        }
    )
    | AFS_W7_CLOSURE_QUALIFICATION_HEADS
    | AFS_W7_FINAL_PKG_QUALIFICATION_HEADS
)

_CTR03 = "tests/unit/architecture/test_rw_ctr03_pseudo_contract_dicts.py"
_EMBED = "tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py"
_FOLLOW_ON = "tests/unit/applications/governed_contractor/test_afs_w7_07_follow_on_run_identity.py"
_PLG07_SKILL = "tests/unit/architecture/test_rw_plg07_skill_mcp_integration_self_expansion.py"
_PLG07_REG = "tests/unit/architecture/test_rw_plg07_integration_registry_closure.py"
_SECRET_TOOLS = "tests/unit/tools/providers/test_platform_secret_tools_boundary.py"
_INVOKER_GOV = "tests/unit/applications/shared/test_product_declarative_invoker_governance.py"
_SK_EXP2 = "tests/unit/skills/test_sk_exp2_skill_bundles.py"
_SK_EXP4 = "tests/unit/skills/test_sk_exp4_skill_bundles.py"
_IMPACT = "tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py"
_P21_PAUSE = "tests/unit/runtime/human/test_afs_w7_05_pause_continuation_scope.py"
_P21_CLAIM = (
    "tests/unit/runtime/execution/suspended_operation/test_uca6c_r6_r5_9_r2_r1_r3_production_authority_transport.py"
)
_P21_RECEIPTS = "tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py"
_P21_LEGAL = "applications/legal_application/tests/host/test_legal_tool_wiring.py"


def _ctr03(path: str, what: str) -> tuple[str, str, str, str]:
    return (
        _H_W7_2219,
        path,
        f"AFS-W7-08 CTR-03 #2219: {what}; field names and values on the wire are unchanged",
        _CTR03,
    )


AFS_W7_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    _ctr03("intergrax/agents/acp_budget_reactions.py", "typed budget payload instead of an opaque dict"),
    _ctr03("intergrax/contracts/agent_decision.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/agent_execution_result.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/budget_reaction_hook.py", "typed budget payload; callers pass it by identity"),
    _ctr03("intergrax/contracts/capability_metering/usage_event.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/collaborative_work.py", "typed boundary-contract payloads"),
    _ctr03("intergrax/contracts/context_assembly.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/declarative_hitl.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/evaluated_policy_decision.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/execution_continuation.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/execution_evidence/boundary_event.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/external_operations/attempt.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/governed_continuation.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/human_approver.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/meaningful_side_effect.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/predictive/context.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/runtime_event.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/runtime_execution_context.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/runtime_policy_bundle.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/sanctioned_external_work_operation.py", "typed boundary-contract payloads"),
    _ctr03("intergrax/contracts/self_healing/execution/context.py", "typed boundary-contract payload"),
    _ctr03("intergrax/contracts/shared_context.py", "typed boundary-contract payload"),
    _ctr03("agents/external_contractor_adapter/schemas/adapt_result.py", "typed adapter summary"),
    (
        _H_W7_2219,
        "intergrax/skills/registry/factory.py",
        "AFS-W7-14 NT-PLG-07-2 #2219: a skill bundle registration that adds or replaces a skill beyond its manifest "
        "is refused with SkillBundleManifestViolation; a bundle that stays inside its manifest is unchanged",
        _PLG07_SKILL,
    ),
    (
        _H_W7_2219,
        "applications/dispute_sim_application/manifest.py",
        "AFS-W7-05 #2219: the shipped strict manifest declares its embedding provider binding (ollama) explicitly "
        "because the package gate no longer falls back to a laboratory default",
        _EMBED,
    ),
    (
        _H_W7_2219,
        "applications/legal_application/manifest.py",
        "AFS-W7-05 #2219: the shipped strict manifest declares its embedding provider binding (ollama) explicitly "
        "because the package gate no longer falls back to a laboratory default",
        _EMBED,
    ),
    (
        _H_W7_2219,
        "applications/research_application/host/environment_profile.py",
        "AFS-W7-05 #2219: the product environment profile declares its embedding provider binding (ollama) "
        "explicitly because the package gate no longer falls back to a laboratory default",
        _EMBED,
    ),
    (
        _H_W7_2224,
        "applications/governed_contractor_application/host/orchestrator.py",
        "AFS-W7-07 OD-AF-32 #2224: the accept follow-on runs under its own linked run id (derived from the CREATE "
        "run) and its correlation carries that id; the run-identity check admits exactly that derivation",
        _FOLLOW_ON,
    ),
    (
        _H_W7_2224,
        "applications/governed_contractor_application/host/strict_sanctioned_follow_on_http_execution_admission.py",
        "AFS-W7-07 OD-AF-32 #2224: follow_on_run_id derives the deterministic run id of a follow-on from the CREATE "
        "run; the admission uses it instead of reusing the immutable CREATE run record",
        _FOLLOW_ON,
    ),
    (
        _H_W7_2219,
        "intergrax/applications/_shared/package_wiring.py",
        "AFS-W7-05 #2219: the package gate integration profile under STRICT or PRODUCT takes the embedding provider "
        "binding from the environment profile or the environment build and fails closed with "
        "EmbeddingProviderConfigurationError; the laboratory default is no longer applied",
        _EMBED,
    ),
    (
        _H_W7_2219,
        "intergrax/contracts/agent_run.py",
        "AFS-W7-08 CTR-03 #2219: details, artifacts and structured_data are typed JsonObject (no validation change)",
        _CTR03,
    ),
    (
        _H_W7_2219,
        "intergrax/contracts/host_profile_slices.py",
        "AFS-W7-08 CTR-03 #2219: inline_rules entries are typed JsonObject (no validation change)",
        _CTR03,
    ),
    (
        _H_W7_2219,
        "intergrax/runtime/nexus/nexus_loop.py",
        "AFS-W7-11 #2219: the decision exposure session slot is typed NexusDecisionExposureRunSession | None instead "
        "of an exact-type check on an object slot; behaviour is unchanged",
        "tests/unit/architecture/test_rw_ctr03_pseudo_contract_dicts.py",
    ),
    (
        _H_W7_2219,
        "intergrax/runtime/nexus/orchestration/graph_runner.py",
        "AFS-W7-11 #2219: the graph runner decision exposure session is typed NexusDecisionExposureRunSession | None "
        "so the exact-type guards are not needed; behaviour is unchanged",
        "tests/unit/architecture/test_rw_ctr03_pseudo_contract_dicts.py",
    ),
    (
        _H_W7_TYPED,
        "intergrax/applications/_shared/runtime_config_bridge.py",
        "AFS-W7-05 8cf17935be: typed ToolWiringContext access instead of getattr in the tenant match assertion; "
        "behaviour is unchanged",
        "tests/unit/applications/test_runtime_config_bridge.py",
    ),
    (
        _H_W7_TYPED,
        "intergrax/contracts/runtime_cost.py",
        "AFS-W7-05 8cf17935be: as_llm_usage returns dict[str, float] (the duplicate LlmUsage TypedDict is dropped); "
        "values are unchanged",
        _CTR03,
    ),
    (
        _H_W7_2244,
        "intergrax/integrations/registry/catalog.py",
        "AFS-W7-14 #2244 (FRZ-PLG-07, R22 option b): registration refuses a slug outside the provider layout and a "
        "foreign override unless a pytest-only policy scope lifts it",
        _PLG07_REG,
    ),
    (
        _H_W7_LAYOUT,
        "intergrax/integrations/providers/layout.py",
        "AFS-W7-05 (this package): neptune, orientdb and arangodb are named in the provider layout as graph_store "
        "providers; the full preset bootstraps under the enforced registration policy (FRZ-PLG-07 regression of #2244)",
        _PLG07_REG,
    ),
    (
        _H_W7_IMPACT,
        "intergrax/platform/enterprise_audit/impact_map.py",
        "AFS-W7-05 (this package): eleven PDC-touched product modules map to existing manifest checks "
        "(domain rules with a per-module justification); no check or id is added",
        _IMPACT,
    ),
    (
        _H_W7_IMPACT,
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "AFS-W7-05 (this package): the shipped impact map SSOT regenerated from the generator output of impact_map.py",
        _IMPACT,
    ),
    (
        _H_W7_INVOKER,
        "intergrax/applications/_shared/declarative_tool_wiring.py",
        "AFS-W7-05 (#2265): per-agent capability grants are built for any fail-closed posture (STRICT or PRODUCT) "
        "while production_mode stays STRICT-only; an optional policy_bundle is carried into the catalog invoker "
        "only when the meaningful side-effect authorization port is composed",
        _INVOKER_GOV,
    ),
    (
        _H_W7_SECRET_RESULT,
        "intergrax/applications/_shared/integration_tool_profile.py",
        "AFS-W7-05 (#2265): a configured SECRETS_STORE integration no longer auto-enables platform.get_secret, "
        "put_secret or delete_secret (they need an explicit ToolProfile entry, FRZ-SEC-03); the remaining change "
        "is import reordering and line wrapping",
        _SECRET_TOOLS,
    ),
    (
        _H_W7_SECRET_WORDING,
        "intergrax/skills/providers/platform/manifests.py",
        "AFS-W7-05 (#2265): the platform.secrets_flags and platform.secret_admin skill descriptions say secret "
        "presence checks (never values); the assistant hub description is only reformatted",
        _SK_EXP4,
    ),
    (
        _H_W7_SECRET_WORDING,
        "intergrax/skills/providers/platform/platform.secret_admin/USAGE.md",
        "AFS-W7-05 (#2265): the one-line summary says put, delete and presence check of secrets, never values; "
        "documentation only",
        _SK_EXP4,
    ),
    (
        _H_W7_SECRET_WORDING,
        "intergrax/skills/providers/platform/platform.secrets_flags/USAGE.md",
        "AFS-W7-05 (#2265): the usage text states that platform.get_secret is a presence check and never returns "
        "the value; documentation only",
        _SK_EXP2,
    ),
    (
        _H_W7_SECRET_WORDING,
        "intergrax/tools/providers/platform/bundle.py",
        "AFS-W7-05 (#2265): the platform.get_secret tool description now reads as a presence check that never "
        "returns the value; the remaining change is import order",
        _SECRET_TOOLS,
    ),
    (
        _H_W7_SECRET_MASK,
        "intergrax/tools/providers/platform/contracts.py",
        "AFS-W7-05 (#2265): PlatformGetSecretOutput carries version and present instead of the value; "
        "PlatformPutSecretInput.value is a MaskedSecretStr that dumps only as a per-process keyed mask (FRZ-SEC-03)",
        _SECRET_TOOLS,
    ),
    (
        _H_W7_SECRET_MASK,
        "intergrax/tools/providers/platform/service.py",
        "AFS-W7-05 (#2265): the secret tools confine paths to the runtime tenant (tenants/<tenant>/..., fail closed "
        "without a tenant or on an escaping path); get_secret reports presence only; put_secret unwraps the masked "
        "value only for the store write",
        _SECRET_TOOLS,
    ),
    *(
        (
            _H_W7_P21_PAUSE,
            path,
            "AFS-W7-05-P21 (DF-115, FRZ-TEN-04): the id of a non-governed human pause is derived from tenant, task "
            f"and request id (was gcr_hr_<request id>); {what}. A pause stored under the earlier form is still "
            "answered by its own task, whose stored correlation carries that id, and is refused for another task or "
            "tenant. Replay: no replay L2 test or fixture contains a human-pause continuation id, so no recorded "
            "evidence of the repository holds the old form",
            evidence,
        )
        for path, what, evidence in (
            ("intergrax/runtime/human/pause.py", "an answer to a continuation of another task is refused", _P21_PAUSE),
            (
                "intergrax/runtime/nexus/orchestration/internal_continuation_orchestration.py",
                "a continuation of another task is never loaded or advanced at pause establishment",
                _P21_PAUSE,
            ),
            ("intergrax/runtime/nexus/orchestration/graph_runner.py", "the runner passes the task", _P21_PAUSE),
            (
                "intergrax/runtime/nexus/orchestration/intake_runner.py",
                "the resume authority uses the same helper",
                _P21_PAUSE,
            ),
            (
                "intergrax/runtime/execution/suspended_operation/hitl_resume_claim_preparation.py",
                "the resume claim uses the same helper",
                _P21_CLAIM,
            ),
        )
    ),
    (
        _H_W7_P21_RECEIPTS,
        "intergrax/debug/router.py",
        "AFS-W7-05-P21 (FRZ-TEN-04): the delivery receipt and dead-letter reads answer 403 under tenant authority "
        "because the ledger records no tenant; unauthenticated local development is unchanged. Replay: no test under "
        "tests/qualification reads these two routes",
        _P21_RECEIPTS,
    ),
    *(
        (
            _H_W7_P21_LEGAL_DOCS,
            f"applications/legal_application/{name}",
            "AFS-W7-05-P21 (DF-097): documentation only; the manifest decides the tools of the shipped Legal host",
            _P21_LEGAL,
        )
        for name in (".env.example", "README.md", "docs/BUILD_AND_DEPLOY.md")
    ),
    *AFS_W7_CLOSURE_PROD_DELTA_ROWS,
    *AFS_W7_FINAL_PKG_PROD_DELTA_ROWS,
)
