# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P53 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. The evidence file is part of that PR or already existed and exercises the module; the
evidence files of this module were run together with the ledger files. Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

_H_023321760: Final[str] = (
    "0233217605daf0c09971eb9e1c7f72ddf5329830"  # ECS-S5-39-MRP-F1: carry the host policy bundle into the declarative ca
)
_H_5A9F3295C: Final[str] = (
    "5a9f3295c3994dbcf974230c2f50727e7a9b3e01"  # ECS-S5-39-MRP: proof runtime resolves a durable store; record the stat
)
_H_E26ED5B38: Final[str] = (
    "e26ed5b38773c2f402d41103e103de8f134d4bf2"  # AFS-W2-03-P20: durable stores for admission-wiring consumers in tests
)
_H_5E5E4F14E: Final[str] = (
    "5e5e4f14e53c3826b920640c0b49c6e3c6b0e55e"  # AFS-W3-22-P8: accept the reference root admission allow as a known bun
)
_H_202C4E8B8: Final[str] = (
    "202c4e8b8c16e0e4d6d3c71981e16563f4fe5826"  # ECS-S5-42-P1: refuse non-ASCII signature headers; keep tool boundary o
)
_H_E41CC9058: Final[str] = (
    "e41cc9058f25655e9aa020df34ecf3cfc8eb5145"  # AFS-W2-08-P50: fix EE-final findings D1(a), D2, D6 at their causes (#1
)
_H_56F6F6797: Final[str] = (
    "56f6f67977bf3787e06c9ffbea0f9b2e31332e2c"  # ECS-S5-42-P20: consumer survives a failed iteration; adapter releases
)
_H_19BEBB820: Final[str] = (
    "19bebb8209cf78f4b5c3a98f6b61a40d7907e7f6"  # AFS-W3-22-P11: align provider conformance tests with current contracts
)
_H_532DD7AE7: Final[str] = (
    "532dd7ae7314185304e7a3570145353b3f6c462f"  # AHS-XP-03: enforce the W7D-7 LAB-only consent in code (#1891)
)
_H_71A46FB16: Final[str] = (
    "71a46fb164a8adfec7b7db76422030fc0260a120"  # ECS-S5-42-P13: map 19 PDC-touched modules as exact-file FULL impact en
)
_H_BD0BC6B37: Final[str] = (
    "bd0bc6b371e154d108de6f243f1756ef114afd19"  # AHS-XP-06: review fixes (governed path wiring, reconciliation, concurr
)
_H_3B6CFD043: Final[str] = (
    "3b6cfd043e6c9dada58194223d0c5883e45b07fe"  # AHS-XP-01: bind effective configuration to the canonical execution, ha
)
_H_54A7372B6: Final[str] = (
    "54a7372b6e92619a2c87f5b24c3292f8b033434a"  # AHS-XP-02: product price table v2 with verified vendor prices (#1886)
)
_H_08ED70AF8: Final[str] = (
    "08ed70af898d0c59b5d5e72ee0bbb9577f65f2ee"  # AFS-W2-03-P21: refuse a volatile aggregate accounting store in product
)
_H_522558F4E: Final[str] = (
    "522558f4ec453c3a52dc800a176dd391f87b921c"  # AHS-XP-04/05: enforce promotion gates and evidence on the executor (#1
)
_H_2F77A1645: Final[str] = (
    "2f77a1645dad2eb1b2f85fa0a8d74d98ed19fbf5"  # ECS-S5-42-P22: validate model usage before append; one id namespace fo
)
_H_CFFBDA0A4: Final[str] = (
    "cffbda0a42815b3117ed76a7ea442421ada294e0"  # AFS-W2-08-P59: make getattr audit, Nexus import classification and sou
)
_H_23DE16074: Final[str] = (
    "23de16074b8c5b8ff5891e33ce9e063bd97b6696"  # AFS-W2-03-P15: derive durability of injected-backend stores from their
)
_H_FC7FDA660: Final[str] = (
    "fc7fda66056abc985a607fac61da3fa306b057ad"  # ECS-S5-42-P10: engine-bound executor posture, skill handoff operation
)
_H_04C392ADE: Final[str] = (
    "04c392ade45673e296e7423ab80557c9d6ab2087"  # AHS-XP-01: seal production runner registration and attest via public a
)
_H_D1A42578C: Final[str] = (
    "d1a42578cfb13a424b4e73997d29d4af2f475655"  # ECS-S5-42-P25: admit every physical submit, atomic redrive reconcile,
)
_H_0102B241D: Final[str] = (
    "0102b241de84dec080c1a6637f73f5661862e45b"  # AFS-W2-03-P16: log laboratory posture skips; settle EDER-D-0072, F-014
)
_H_835DADAFE: Final[str] = (
    "835dadafe12169f16167fec38458a1c78d04cfb1"  # AFS-W2-08-P56: grant declared, profile-clamped tools per tool id in st
)
_H_3999A1CE9: Final[str] = (
    "3999a1ce914862caad32b0fa792015274715a1b1"  # ECS-S5-42-P21: in-flight set race, boundary release leak, interleaving
)
_H_56E8343EA: Final[str] = (
    "56e8343ea62deb7370080cd489b86d65fe7aaf5b"  # ECS-S5-42-P18: truthful evidence and reconstruction for collaborative-
)
_H_69B338D49: Final[str] = (
    "69b338d498b448c31c50d800ec52323cb4309d3a"  # ECS-S5-42-P3: witness tests for REPIN_5 section 5b items 1 to 4 (#1864
)
_H_5BCF3EADD: Final[str] = (
    "5bcf3eadddcb97bda06cfd22fe6bd2f8e1268e05"  # AFS-W2-08-P49: fix host test reds at their causes (audit trail evidenc
)
_H_8021C450A: Final[str] = (
    "8021c450ab3cecdc0e6a787ad4bfe4e039e16aa3"  # AFS-W2-03-P22: repair stale deployment-operations doubles and pin the
)
_H_FCC47D376: Final[str] = (
    "fcc47d376996be294f1b53a375e8b39d2a2f42fb"  # AFS-W2-03-P12: derive effective-profile store durability from the real
)
_H_F918ECF85: Final[str] = (
    "f918ecf8579bbd0f0f4262cfbf591b3150388a34"  # ECS-S5-42-P12: report the step's measured usage on the ACP cognitive a
)
_H_D8DD8AFFB: Final[str] = (
    "d8dd8affb847d49f3ff30d21ead2d8efdd16e4c0"  # AFS-W3-22-P7: clamp the projection-built registry by the pinned tool a
)
_H_564AF5D48: Final[str] = (
    "564af5d48b920a5e3c33070bc5112042571a483f"  # AFS-W2-08-P57: reconstruct known bundle-less policy decisions explicit
)
_H_20D1D3815: Final[str] = (
    "20d1d3815909e8fdf940003f31c231f9c7b2f31f"  # AFS-W3-22-P9: graph slot enforcement operation id is the slot action;
)
_H_65020B765: Final[str] = (
    "65020b765459b1da2e8c0b938233544cc424f247"  # ECS-S5-42-P9: aggregate reports executions of unknown cost (#1892)
)
_H_B24AE8240: Final[str] = (
    "b24ae824087336e0aa646430704180892d392bac"  # AFS-W3-22-P13: neutral gap acquisition strategy id; tools stop importi
)
_H_F6EE098F5: Final[str] = (
    "f6ee098f551124786ada7ad05329e86de70e0f57"  # ECS-S5-42-P24: exclusive reservation holds, locked durable budget pers
)
_H_A473A6C87: Final[str] = (
    "a473a6c8751d86002409e79115c85633c6d8c253"  # AHS-XP-07: Governance-owned durable stage approval store and lookup po
)
_H_2CA908197: Final[str] = (
    "2ca908197dbbd97b7891e7ed5413f693a2dfedf0"  # ECS-S5-42-P8: decouple UAEP shim from catalog concrete, anchor trace_x
)
_H_5446BE142: Final[str] = (
    "5446be1422301f8a1e76d17555c831b692ff3345"  # AFS-W3-22-P10: vendor knowledge sync wrapper contract and stale orches
)

AFS_W2_08_P53_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_023321760,
        _H_5A9F3295C,
        _H_E26ED5B38,
        _H_5E5E4F14E,
        _H_202C4E8B8,
        _H_E41CC9058,
        _H_56F6F6797,
        _H_19BEBB820,
        _H_532DD7AE7,
        _H_71A46FB16,
        _H_BD0BC6B37,
        _H_3B6CFD043,
        _H_54A7372B6,
        _H_08ED70AF8,
        _H_522558F4E,
        _H_2F77A1645,
        _H_CFFBDA0A4,
        _H_23DE16074,
        _H_FC7FDA660,
        _H_04C392ADE,
        _H_D1A42578C,
        _H_0102B241D,
        _H_835DADAFE,
        _H_3999A1CE9,
        _H_56E8343EA,
        _H_69B338D49,
        _H_5BCF3EADD,
        _H_8021C450A,
        _H_FCC47D376,
        _H_F918ECF85,
        _H_D8DD8AFFB,
        _H_564AF5D48,
        _H_20D1D3815,
        _H_65020B765,
        _H_B24AE8240,
        _H_F6EE098F5,
        _H_A473A6C87,
        _H_2CA908197,
        _H_5446BE142,
    }
)

AFS_W2_08_P53_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_023321760,
        "applications/local_workspace_application/host/factory.py",
        "ECS-S5-39-MRP-F1 #1852: the product host hands the composition policy bundle to the declarative catalog "
        "invoker; nothing else changes",
        "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py",
    ),
    (
        _H_023321760,
        "applications/local_workspace_application/model_runtime_proof/runtime.py",
        "ECS-S5-39-MRP #1839 and MRP-F1 #1852: the proof runtime resolves the product's own durable runtime document "
        "store when none is injected (no in-memory fallback; a host without a durable backend refuses composition) "
        "and builds the same declarative catalog invoker as the product host, carrying the host policy bundle",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_023321760,
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W2-08-P49 #1825 and ECS-S5-39-MRP-F1 #1852: the durable security audit trail of a product host takes the "
        "evidence persistence port, not its governance projection, and the host carries the composition policy bundle "
        "into the declarative invoker; the lab path is unchanged",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_023321760,
        "intergrax/applications/_shared/scenario_runtime_baseline.py",
        "ECS-S5-39-MRP-F1 #1852: the scenario baseline hands the composition policy bundle to the declarative "
        "invoker; nothing else changes",
        "tests/unit/applications/shared/test_declarative_tool_wiring.py",
    ),
    (
        _H_023321760,
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
        "ECS-S5-39-MRP-F1 #1852: the strict boot test composes the process with the admitting trust admission test "
        "stub and checks the built declarative invoker; test only",
        "applications/local_workspace_application/tests/host/test_strict_host_boot.py",
    ),
    (
        _H_023321760,
        "intergrax/applications/_shared/declarative_tool_wiring.py",
        "ECS-S5-39-MRP-F1 #1852: the declarative tool wiring accepts the runtime policy bundle and carries it only "
        "when the meaningful side-effect authorization port is composed, so the gate fails closed on a side-effecting "
        "tool no rule matches; without the port the behavior is unchanged",
        "tests/unit/applications/shared/test_declarative_tool_wiring.py",
    ),
    (
        _H_5A9F3295C,
        "applications/local_workspace_application/model_runtime_proof/runner.py",
        "ECS-S5-39-MRP #1839: the proof runner resolves one runtime document store through the product's own resolver "
        "on run and shares it across sessions; the in-memory reference store is no longer built",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_5A9F3295C,
        "applications/local_workspace_application/tests/lkw_test_composition.py",
        "AFS-W2-08-P49 #1825 and ECS-S5-39-MRP #1839: the strict test composition resolves the host runtime document "
        "store to a file-backed store, because strict composition refuses a volatile store for the effective profile "
        "revision and pinning authorities; test composition only",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/serving/test_knowledge_query_policy_http.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/serving/test_knowledge_surface_http.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/serving/test_slack_connected_source_http.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/serving/test_slack_connected_source_http.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/serving/test_workspace_setup_snapshot.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/serving/test_workspace_setup_snapshot.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/slack_companion/test_source_candidate_intake_integration.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/slack_companion/test_source_candidate_intake_integration.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_background_task_failure.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/workspaces/test_background_task_failure.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_connected_source_recovery.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only; replay: 42 "
        "of 43 tests pass, test_langchain_transport_normalizes_frozen_nested_metadata needs langchain_core which is "
        "not installed here",
        "applications/local_workspace_application/tests/workspaces/test_connected_source_recovery.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_managed_file_api.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/workspaces/test_managed_file_api.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/workspaces/test_managed_file_intake.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_api.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/workspaces/test_source_candidate_api.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_web_url_api.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only",
        "applications/local_workspace_application/tests/workspaces/test_web_url_api.py",
    ),
    (
        _H_E26ED5B38,
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
        "AFS-W2-03-P20 #1895: the test builds its store as the process-restart qualification document store instead "
        "of an in-memory store, so the durable-store requirement of the admission wiring holds; test only; replay: 2 "
        "of 3 tests pass, test_web_url_end_to_end_real_rag_ask_proof errors in setup with "
        "local_workspace_host_tenant_authority_missing and is not claimed",
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
    ),
    (
        _H_5E5E4F14E,
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        "AFS-W3-22-P8 #1858: the proof test provisions the explicit collaborative governance seed and the admitting "
        "trust admission stub for the strict ingest and uses a durable runtime store; test only",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_5E5E4F14E,
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
        "AFS-W3-22-P8 #1858: new test-only provisioning of membership, authority grant, workspace policy rule and "
        "operation policy profile for exactly one tenant, workspace, principal and an explicit operation list (no "
        "wildcard); the gate, boundary and evaluator are untouched",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_5E5E4F14E,
        "intergrax/applications/_shared/mcp_catalog_side_effect_enforcement.py",
        "AFS-W3-22-P8 #1858: the enforcement profile operation id is the per-tool action of the built side-effect "
        "request, because the gate requires request.action to equal the profile operation id; the rest is format",
        "tests/unit/runtime/nexus/tools/test_p8_tool_invocation_enforcement_operation_id.py",
    ),
    (
        _H_5E5E4F14E,
        "intergrax/runtime/governance/governance_evidence_persistence.py",
        "AFS-W3-22-P8 #1858: a re-evaluated decision under one idempotency key is a replay when every field but the "
        "recorded-at stamp is equal, and the same holds for the runtime event timestamp, so replaying the accepted "
        "decision is idempotent instead of an integrity conflict; any other difference is still refused",
        "tests/unit/runtime/governance/test_p8_governance_evidence_replay_idempotency.py",
    ),
    (
        _H_5E5E4F14E,
        "intergrax/runtime/nexus/tools/tool_invocation_meaningful_side_effect.py",
        "AFS-W3-22-P8 #1858: the operation id of the meaningful side-effect profile is the per-tool action itself and "
        "never the bare prefix, one value for lookup and validation",
        "tests/unit/runtime/nexus/tools/test_p8_tool_invocation_enforcement_operation_id.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/applications/_shared/business_outcome_webhook_verifier.py",
        "ECS-S5-42-P1 #1861: the signature comparison encodes both sides (utf-8, surrogatepass) so a non-ASCII "
        "signature header is refused as a mismatch instead of raising; the Mapping import moved to collections.abc",
        "tests/unit/applications/test_business_outcome_webhook.py",
    ),
    (
        _H_202C4E8B8,
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
        "ECS-S5-42-P1 #1861: the discovery test covers the Slack conversation channel backend through the in-memory "
        "store; test only",
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
    ),
    (
        _H_202C4E8B8,
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
        "ECS-S5-42-P1 #1861: a test pins that a non-ASCII confirmation token is rejected, not raised; test only",
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
    ),
    (
        _H_202C4E8B8,
        "applications/local_workspace_application/workspaces/connected_source_opaque_ref_codec.py",
        "ECS-S5-42-P1 #1861: format-only change of schema constants and field defaults; behavior unchanged",
        "applications/local_workspace_application/tests/workspaces/test_connected_source_discovery.py",
    ),
    (
        _H_202C4E8B8,
        "applications/local_workspace_application/workspaces/knowledge_administration_service.py",
        "ECS-S5-42-P1 #1861: the confirmation token comparison is non-raising for a non-ASCII token (it is rejected); "
        "the rest is import order and format",
        "applications/local_workspace_application/tests/workspaces/test_knowledge_administration_service.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/http_auth/harness_auth.py",
        "ECS-S5-42-P1 #1861: the harness token comparison encodes both sides (utf-8, surrogatepass) so a non-ASCII "
        "credential is refused instead of raising",
        "tests/unit/applications/test_harness_auth.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/runtime/external_operations/worker_execution_ownership_revocation_trust.py",
        "ECS-S5-42-P1 #1861: format-only change (signatures and a default encode); behavior unchanged",
        "tests/unit/runtime/external_operations/test_revocation_authorization_mac_non_ascii.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/runtime/interactions/verification/slack_signature.py",
        "ECS-S5-42-P1 #1861: the Slack signature comparison encodes both sides (utf-8, surrogatepass) so a non-ASCII "
        "header is refused as a mismatch instead of raising; typing modernised",
        "tests/unit/runtime/test_inbound_signature_non_ascii_headers.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/runtime/interactions/verification/teams_signature.py",
        "ECS-S5-42-P1 #1861: the Teams token comparison encodes both sides (utf-8, surrogatepass) so a non-ASCII "
        "header is refused as a mismatch instead of raising; typing modernised",
        "tests/unit/runtime/test_inbound_signature_non_ascii_headers.py",
    ),
    (
        _H_202C4E8B8,
        "intergrax/runtime/security/critical_action_signing.py",
        "ECS-S5-42-P1 #1861: the critical action signature comparison encodes both sides (utf-8, surrogatepass) so a "
        "non-ASCII signature is refused instead of raising; one lint suppression on the kind enum",
        "tests/unit/runtime/security/test_critical_action_signature_non_ascii.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/debug/app.py",
        "AFS-W2-08-P50 #1824: the debug app takes an optional workspace id and admits the certified internal harness "
        "identity bound to it; without one the previous admission is used",
        "tests/integration/debug/test_organization_worker_demo.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/experiments/workflow.py",
        "AFS-W2-08-P50 #1824: an experiment session takes an explicit workspace id and stamps it on the task "
        "metadata; the notebook example passes one",
        "tests/qualification/pdc_x/d5_repair/test_d5r_experiment_session.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/lab/organization_worker.py",
        "AFS-W2-08-P50 #1824: the organization worker takes an optional workspace id and admits the certified "
        "internal harness identity bound to it for both the run and the resume path",
        "tests/integration/debug/test_organization_worker_demo.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/runtime/execution/agent_runtime_context.py",
        "AFS-W2-08-P50 #1824 (net since the window base): artifact provenance requires a non-blank request agent id "
        "and raises ArtifactProducerIdentityError otherwise; imports are hoisted out of their local scopes; the rest "
        "is import order",
        "tests/unit/autonomous_work/test_uca6c_r6_r5_8_r2_h1_r1_production_composition_contract.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/runtime/execution/runtime.py",
        "AFS-W2-08-P50 #1824 (net since the window base): the runtime refuses a deadline authority resolver without a "
        "root cancellation view, and a root with a cancellation view but no deadline binds a cancellation-only "
        "protected-work admission over an unbounded projection; outer admission is never weakened; the rest is import "
        "order and format",
        "tests/unit/autonomous_work/test_uca6c_r2_canonical_execution.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/applications/_shared/uca6c_marketplace_qualified_execution_composition.py",
        "AFS-W2-08-P50 #1824: the marketplace qualified composition passes the root cancellation view to the "
        "execution runtime; the rest is import order",
        "tests/unit/applications/test_uca6c_marketplace_qualified_execution_composition.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py",
        "AFS-W2-08-P50 #1824: the scoped adaptive intake takes the root cancellation view and passes it to the "
        "execution runtime",
        "tests/unit/autonomous_work/test_aw_7c_cert_scoped_adaptive_integration_execution.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/runtime/execution/certified_internal_harness_governance_identity.py",
        "AFS-W2-08-P50 #1824: the certified harness identity admission requires an explicit workspace id (task "
        "metadata or a composition-bound workspace) and refuses a task without one with ValueError, instead of "
        "inventing a workspace from the tenant; a bound-workspace admission factory is added",
        "tests/unit/autonomous_work/test_uca6c_r3_governance_propagation.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/runtime/execution/compensation_side_effect.py",
        "AFS-W2-08-P50 #1824: no root cancellation view and no deadline authority are bound on purpose, so a "
        "compensation still runs after its parent was cancelled; outer admission is not weakened; the rest is import "
        "order",
        "tests/unit/autonomous_work/test_uca6c_r4_real_codecraft_execution.py",
    ),
    (
        _H_E41CC9058,
        "intergrax/runtime/execution/qualified_capability_execution_composition.py",
        "AFS-W2-08-P50 #1824: the qualified capability composition takes the root cancellation view and passes it to "
        "the runtime; the rest is import order and format",
        "tests/unit/autonomous_work/test_uca6c_r6_r5_8_r2_worker_governed_execution_e2e.py",
    ),
    (
        _H_56F6F6797,
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        "ECS-S5-42-P20 #1921 (net since the window base): the in-flight execution adapter decorator counts dispatches "
        "in progress, refuses new ones after stop_intake, serves as an active work source for the hosted shutdown "
        "drain, and its releases run even when the inner shutdown raises",
        "tests/unit/applications/test_in_flight_adapter_shutdown_release.py",
    ),
    (
        _H_56F6F6797,
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-S5-42-P20 #1921: the colocated worker consumer survives a failed iteration, and a claim slot held by the "
        "caller is handed over to the claimed rows; the claim failure path releases the slot",
        "tests/unit/queueing/test_document_store_worker_loop_resilience.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/catalog.py",
        "AFS-W3-22-P11 #1915: the catalog gains a registration sink and a contribution path, so the slack, teams, "
        "discord and telegram conversation packages add the conversation_channel category and contract spec to the "
        "row owned by their notification_channel package instead of registering a second row; the rest is format",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/collaboration_suite/google_workspace/__init__.py",
        "AFS-W3-22-P11 #1915: the package exports GoogleWorkspaceCollaborationSuiteClient; export only",
        "tests/unit/integrations/providers/test_conversation_channel_providers.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/_shared_row.py",
        "AFS-W3-22-P11 #1915: new helper that contributes the conversation_channel category to a row owned by "
        "notification_channel; the row factory dispatches on integration_category and the owning factory never "
        "receives that keyword",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/discord/register.py",
        "AFS-W3-22-P11 #1915: the discord conversation package augments the discord row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/register_all.py",
        "AFS-W3-22-P11 #1915: new entry that adds conversation_channel to the notification-owned rows (slack, teams, "
        "discord, telegram)",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/slack/register.py",
        "AFS-W3-22-P11 #1915: the slack conversation package augments the slack row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/slack/test_registry_boundaries.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/teams/register.py",
        "AFS-W3-22-P11 #1915: the teams conversation package augments the teams row owned by notification_channel "
        "(idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/conversation_channel/telegram/register.py",
        "AFS-W3-22-P11 #1915: the telegram conversation package augments the telegram row owned by "
        "notification_channel (idempotent) instead of registering its own manifest",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/providers/notification_channel/telegram/__init__.py",
        "AFS-W3-22-P11 #1915: the package exports create_telegram_notification_channel; the rest is line wrapping",
        "tests/unit/integrations/providers/notification_channel/test_webhook.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/bootstrap_core.py",
        "AFS-W3-22-P11 #1915: the core bootstrap also contributes the slack conversation channel to the slack row",
        "tests/unit/integrations/providers/conversation_channel/slack/test_registry_boundaries.py",
    ),
    (
        _H_19BEBB820,
        "intergrax/integrations/registry/bootstrap_extended.py",
        "AFS-W3-22-P11 #1915: the extended bootstrap registers the notification-owned conversation contributions; the "
        "rest is import wrapping",
        "tests/unit/integrations/providers/conversation_channel/test_notification_owned_rows.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/contracts/trusted_experience.py",
        "AHS-XP-03 #1891: new Memory-owned port for trusted harness experience (publication authorization, scoped "
        "retrieval, trust, freshness, retention, legal hold, deletion); experience never grants execution permission "
        "and never crosses a tenant or workspace boundary",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "AHS-XP-03 #1891: new SQLite persistence of trusted experience (records, publication authorizations, "
        "publisher grants, legal holds, deletions survive a new instance; every statement keyed by tenant and "
        "workspace)",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/trusted_experience_service.py",
        "AHS-XP-03 #1891: new reference implementation of the trusted experience port, deny by default (only a "
        "granted publisher may publish, a refused publication stores nothing, retrieval bounded to the exact tenant "
        "and workspace, legal hold suspends use and blocks deletion)",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "AHS-XP-03 #1891: new ADAS path to the Memory-owned port that keeps references only, re-corroborates every "
        "retrieved reference and fails closed (a refused publication raises, a refused or failing retrieval is an "
        "empty truncated recall)",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/contracts/experience_consent.py",
        "AHS-XP-03 #1891: new Memory-owned consent contract; the Operator consent covers publication of qualified "
        "experience in the isolated LAB environment only, is bound to one tenant and workspace, revocable, and the "
        "publication grant is the only proof a publisher may hold",
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/experience_consent_registry.py",
        "AHS-XP-03 #1891: new in-memory consent registry; the only issuer of publication grants, every use re-checks "
        "the record so a revoked consent refuses further publication",
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        _H_532DD7AE7,
        "intergrax/memory/stores/sqlite_experience_consent_registry.py",
        "AHS-XP-03 #1891: new SQLite consent registry; consents and revocations survive a new instance, the owner "
        "factory builds the registry",
        "tests/unit/memory/test_experience_consent_registry.py",
    ),
    (
        _H_71A46FB16,
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "ECS-S5-42-P13 #1905: map 19 modules changed since the PDC baseline as exact-file FULL impact entries, the "
        "set the default deny already selects for an unmapped product path; data only",
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py",
    ),
    (
        _H_71A46FB16,
        "intergrax/platform/enterprise_audit/impact_map.py",
        "ECS-S5-42-P13 #1905: the 19 modules are listed as exact files with FULL impact; no behavior change of the "
        "map logic",
        "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py",
    ),
    (
        _H_BD0BC6B37,
        "intergrax/runtime/adaptive/adaptation_executor.py",
        "AHS-XP-06 #1885 with AHS-XP-04/05 #1883: the executor records an activation operation before the pointer "
        "swap, reconciles it on restart, treats a repeated operation identity as idempotent, and applies only with an "
        "AHI-issued promotion decision",
        "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py",
    ),
    (
        _H_BD0BC6B37,
        "intergrax/applications/_shared/adaptive_wiring.py",
        "AHS-XP-06 #1885: the adaptive wiring takes a profile evidence store (in-memory default) and wires the "
        "proposal-store issued ledger of the promotion authority",
        "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py",
    ),
    (
        _H_BD0BC6B37,
        "intergrax/runtime/adaptive/activation_consistency.py",
        "AHS-XP-06 #1885: new activation consistency (operation identity, idempotency, restart reconciliation): an "
        "activation is recorded before the pointer swap and completed in the same transaction, the same identity with "
        "other parameters is refused, a stale expected version stays refused",
        "tests/unit/runtime/adaptive/test_activation_consistency.py",
    ),
    (
        _H_BD0BC6B37,
        "intergrax/runtime/adaptive/profile_mutation_store.py",
        "AHS-XP-06 #1885: the mutation store persists activation operations, begins a resolution and reconciles a "
        "pending operation against the active pointer",
        "tests/unit/runtime/adaptive/test_activation_consistency_inmemory.py",
    ),
    (
        _H_BD0BC6B37,
        "intergrax/runtime/architecture/runtime_governance_bridge.py",
        "AHS-XP-06 #1885: apply and rollback carry a tenant-scoped operation id, and a repeat of a committed "
        "activation keeps its recorded expected version (idempotent replay)",
        "tests/unit/runtime/adaptive/test_activation_consistency_governed_path.py",
    ),
    (
        _H_3B6CFD043,
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "AHS-XP-01 #1835: new ADAS adapter over the Execution-owned root execution port, the default production path "
        "for ADAS arms; it only maps the ADAS request and outcome to the port and holds no execution logic",
        "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py",
    ),
    (
        _H_54A7372B6,
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "AHS-XP-02 #1886: new ADAS adapter over the Execution-owned aggregate accounting port; it holds no ledger, "
        "every call is delegated to the owner and the SQLite ADAS accounting is demoted to a cache",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py",
    ),
    (
        _H_54A7372B6,
        "intergrax/llm_adapters/base/usage_log.py",
        "AHS-XP-02 #1886: the usage tracker keeps a per-run, per-model and per-route token tally that an owner "
        "re-prices; typing modernised",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_54A7372B6,
        "intergrax/runtime/execution/budget/execution_usage_records.py",
        "AHS-XP-02 #1886: new source of canonical execution usage records, joining the run id of the canonical run "
        "with the per-run usage log to tell which models an execution used and how many tokens, independent of the "
        "totals the run reported",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_54A7372B6,
        "intergrax/runtime/execution/budget/price_table.py",
        "AHS-XP-02 #1886: new versioned file-backed price source (price ref, per-model rates per 1000 tokens, sha256 "
        "digest); a table with a wrong digest, an invalid schema or a digest off its pin is refused, and a model "
        "absent from the table is unpriced so admission blocks",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_08ED70AF8,
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AHS-XP-01/02/03 and AFS-W2-03-P21 #1907 (net since the window base; the file also changed its line endings): "
        "the search controller takes the production execution and the owner accounting and Memory experience, "
        "measures arms and model calls, and in production mode (default) refuses a missing durable accounting store "
        "and a volatile injected owner; production_mode=False allows an in-memory store explicitly with one warning; "
        "publication needs a Memory-issued consent grant",
        "tests/unit/runtime/adaptive/agent_design_search/test_search_controller_wiring.py",
    ),
    (
        _H_08ED70AF8,
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        "AHS-XP-03 #1891 and AFS-W2-03-P21 #1907: new LAB composition root of the ADAS experience source; recall "
        "comes from the Memory-owned port only, publication stays disabled unless a consent grant resolves to a "
        "recorded unrevoked Operator consent in the LAB environment",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_08ED70AF8,
        "intergrax/runtime/execution/budget/owner_accounting_factory.py",
        "AHS-XP-02 #1886 and AFS-W2-03-P21 #1907: new production composition of the aggregate accounting owner "
        "(durable store and versioned price table by path; the product table pinned by its digest; a model without a "
        "verified price is unpriced); production mode refuses a missing durable store",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_08ED70AF8,
        "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
        "AHS-XP-02 #1886 and AFS-W2-03-P21 #1907: new durable append-only event store of the accounting owner (update "
        "and delete refused by triggers; the owner replays events so reservations stay charged across a restart)",
        "tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py",
    ),
    (
        _H_522558F4E,
        "intergrax/runtime/adaptive/profile_promotion.py",
        "AHS-XP-04/05 #1883: profile promotion gains the promotion stage (shadow, canary, production) and the "
        "evidence items a stage demands, with an evidence store protocol",
        "tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py",
    ),
    (
        _H_522558F4E,
        "intergrax/runtime/adaptive/promotion_authority.py",
        "AHS-XP-04 #1883: new AHI promotion authority, one scope-bound decision for proposal, gates, approval, tenant "
        "and version; it is issued by AHI code and re-verified at mutation time, the envelope gate is re-evaluated "
        "and passed_all_gates is cross-checked against the gate results",
        "tests/unit/runtime/adaptive/test_promotion_authority_decision.py",
    ),
    (
        _H_522558F4E,
        "intergrax/runtime/adaptive/adaptation_models.py",
        "AHS-XP-04 #1883: the capability gate and golden scenario gate flags default to not passed instead of passed, "
        "so a gate must be passed explicitly",
        "tests/unit/runtime/adaptive/test_ahs_xp_04_05_promotion_enforcement.py",
    ),
    (
        _H_2F77A1645,
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "AHS-XP-02 #1886, ECS-S5-42-P9 #1892 and ECS-S5-42-P22 #1922 (net since the window base): new Execution-owned "
        "aggregate accounting port and price source; search-wide consumption is accounted as append-only canonical "
        "records, totals are re-derivable from the executions' per-model usage and the price source (verify fails on "
        "a mismatch), the port holds no budget of its own, an execution of unknown cost is reported, and model usage "
        "is validated before it is appended with one id namespace for reserve and model calls",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p22_usage_validation.py",
    ),
    (
        _H_CFFBDA0A4,
        "intergrax/runtime/execution/deadline_authority/projection.py",
        "AFS-W2-08-P59 #1841: new narrow_child_deadline_for_budget reads the wall-time limit of a requested budget "
        "through a structural protocol and narrows the parent deadline with it; the field read stays in this module",
        "tests/unit/runtime/execution/test_p50_ee_final_findings.py",
    ),
    (
        _H_CFFBDA0A4,
        "intergrax/runtime/nexus/posture_contract.py",
        "ECS-X-PRODV-R2 and AFS-W2-08-P59 #1841: new posture contract of Nexus collaborators; a collaborator the "
        "caller supplies must carry the posture of its owner and a production owner refuses one that does not, so a "
        "lab collaborator never runs inside a production loop silently",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_CFFBDA0A4,
        "intergrax/applications/_shared/agent_runtime_governance_wiring.py",
        "AFS-W2-08-P56 #1831 and AFS-W2-08-P59 #1841: the strict host grants per tool id only the declared tools of "
        "an agent whose ToolProfile clamped them (a skill need is no host grant); a registry that does not report a "
        "profile yields no tool grant",
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        "AFS-W2-03-P15 #1868: the PostgreSQL checkpoint store declares survives_process_restart as true",
        "tests/unit/runtime/background_execution/test_background_execution_bootstrap.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/long_running/store.py",
        "AFS-W2-03-P15 #1868: the SQLite checkpoint store declares survives_process_restart (false for :memory:), and "
        "its schema migration runs under the locked schema migration helper",
        "tests/unit/runtime/background_execution/test_background_execution_bootstrap.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/long_running/persistence_contract.py",
        "AFS-W2-03-P15 #1868: new ProcessRestartDurableCheckpointStore protocol and "
        "checkpoint_store_survives_process_restart, true only when the store declares exactly True; the rest is "
        "typing modernisation",
        "tests/unit/runtime/background_execution/test_background_execution_bootstrap.py",
    ),
    (
        _H_23DE16074,
        "intergrax/applications/_shared/integrations/persistence.py",
        "AFS-W2-03-P15 #1868: the durability of the KV-backed and document-backed integration stores is derived from "
        "the injected backend instead of a constant true",
        "tests/unit/applications/test_product_observability_host_composition.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/execution/attempt_lifecycle/persistence.py",
        "AFS-W2-03-P15 #1868: the durability of the attempt lifecycle stores is derived from the injected KV or "
        "document backend instead of a constant true; the rest is format",
        "tests/integration/applications/test_unified_execution_entry_j3.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/execution/delegated_execution/correlation_persistence.py",
        "AFS-W2-03-P15 #1868: the durability of the delegated correlation store is derived from the injected document "
        "store instead of a constant true",
        "tests/integration/applications/test_unified_execution_entry_j3.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/execution/execution_terminal/persistence.py",
        "AFS-W2-03-P15 #1868: the durability of the execution terminal stores is derived from the injected KV, "
        "document or checkpoint backend instead of a constant true; the rest is import order",
        "tests/qualification/state_x/test_state_x_r1_checkpoint_resume_terminal.py",
    ),
    (
        _H_23DE16074,
        "intergrax/runtime/execution/lineage/document_store_persistence.py",
        "AFS-W2-03-P15 #1868: the durability of the lineage document store is derived from the injected document "
        "store; the rest is format",
        "tests/integration/applications/test_unified_execution_entry_j3.py",
    ),
    (
        _H_FC7FDA660,
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-S5-42-P10 #1902: the agentic router delegate is bound to the executor's current engine, so posture and "
        "execution come from one source",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_FC7FDA660,
        "intergrax/skills/host_lifecycle.py",
        "ECS-S5-42-P10 #1902: the skill host lifecycle records applied handoff operations in a handoff operation "
        "store (in-memory default) and checks it for an idempotent replay",
        "tests/unit/skills/test_skill_x_recheck_defects.py",
    ),
    (
        _H_FC7FDA660,
        "intergrax/skills/handoff_operation_store.py",
        "ECS-S5-42-P10 #1902: new narrow port and in-memory store recording applied skill host handoff operations for "
        "idempotent replay",
        "tests/unit/skills/test_skill_x_recheck_defects.py",
    ),
    (
        _H_04C392ADE,
        "intergrax/runtime/nexus/nexus_loop.py",
        "AHS-XP-01 #1882 and AFS-W2-03-P16 #1826: a production loop defaults the sandbox manager to the refusing "
        "unconfigured manager and refuses a collaborator of another posture; a laboratory loop without a sandbox "
        "manager logs a warning before it falls back to the default manager",
        "tests/unit/agents/test_uaep_executor_laboratory_posture_not_silent.py",
    ),
    (
        _H_04C392ADE,
        "intergrax/runtime/task/root_execution_port.py",
        "AHS-XP-01 #1835 and #1882: new Execution-owned root execution composition port that runs one task through "
        "the canonical UnifiedTaskRunner with admission, an optional sandbox requirement and a per-run budget; the "
        "effective configuration digest is part of the run identity so a verifier can recompute the binding",
        "tests/unit/runtime/task/test_root_execution_port.py",
    ),
    (
        _H_04C392ADE,
        "intergrax/runtime/execution/root_execution_production_composition.py",
        "AHS-XP-01 #1835 and #1882: new production composition of the root execution port that builds the one "
        "canonical engine per run, applies the effective configuration fields the engine takes (merge_strategy, "
        "max_parallel_nodes), refuses any other field, and attests what it applied by reading it back from the engine",
        "tests/integration/runtime/adaptive/agent_design_search/test_default_production_composition.py",
    ),
    (
        _H_04C392ADE,
        "intergrax/runtime/nexus/response/final_response_composer.py",
        "AHS-XP-01 #1882: the final response composer exposes its merge strategy as a read-only property so the "
        "runner can attest it; nothing else changes",
        "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/runtime/nexus/tools/invoker.py",
        "ECS-S5-42-P21 #1920 and P25 #1927 (net since the window base): a swap drains the in-flight attempts within "
        "the bounded drain and retires the invoker atomically, on expiry it fails with the typed timeout error and "
        "leaves pool, boundary and admission untouched; an attempt refused because the invoker or its boundary no "
        "longer admits is reported as NOT_STARTED, not UNCERTAIN; every physical submit is admitted, a stale claim is "
        "not retried, and one terminal classification covers a failed physical attempt",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p25_admission_every_attempt.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "ECS-S5-42-P25 #1927: the SQLite tool idempotency ledger migrates its schema under the locked schema "
        "migration helper; the rest is import order and typing",
        "tests/unit/runtime/tools/test_ecs_s5_42_p25_redrive_and_legacy_key.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/agents/persistence/compensation_queue_worker.py",
        "ECS-S5-42-P25 #1927: compensation jobs are claimed one at a time so each holds its lease only while it runs; "
        "a failed job is logged and reported as failed without aborting the rest, and a job whose execution raised "
        "keeps its unresolved claim and is quarantined as uncertain when the lease expires",
        "tests/unit/agents/persistence/test_compensation_queue_worker.py",
    ),
    (
        _H_D1A42578C,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "ECS-S5-42-P25 #1927: the Redis ledger reconciles a redrive in one atomic script and its acquire script fails "
        "closed with a legacy-key outcome when a row exists under the pre tenant-escape key encoding, since that row "
        "may belong to another tenant; typing modernised",
        "tests/unit/runtime/tools/test_ecs_s5_42_p25_redrive_and_legacy_key.py",
    ),
    (
        _H_0102B241D,
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "AFS-W2-03-P16 #1826: the UAEP executor takes a production_mode flag, a strict posture never defaults the "
        "sandbox manager (an unset one is a refusing stand-in) and a laboratory posture without a manager logs a "
        "warning before the default",
        "tests/unit/agents/test_uaep_executor_laboratory_posture_not_silent.py",
    ),
    (
        _H_835DADAFE,
        "intergrax/runtime/registry/agent_registry.py",
        "AFS-W2-08-P56 #1831: the registry records per agent whether a ToolProfile clamped the allowed tools and "
        "exposes it as tool_profile_applied",
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        _H_835DADAFE,
        "intergrax/contracts/agent_runtime_governance.py",
        "AFS-W2-08-P56 #1831: the runtime grant carries exact allowed tool ids and is_tool_allowed accepts a "
        "capability grant or the exact tool id, and a denied capability always wins",
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        _H_835DADAFE,
        "intergrax/runtime/agent_governance/capability_resolver.py",
        "AFS-W2-08-P56 #1831: the resolver checks the grant per tool id (is_tool_allowed) instead of the capability "
        "alone",
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        _H_835DADAFE,
        "intergrax/runtime/registry/agent_registry_read_view.py",
        "AFS-W2-08-P56 #1831: the read view passes tool_profile_applied through; the rest is typing modernisation",
        "tests/unit/applications/test_agent_runtime_governance_tool_grants.py",
    ),
    (
        _H_3999A1CE9,
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        "AFS-W2-08-P42 #1812, AFS-W2-08-P48 #1817 and ECS-S5-42-P21 #1920 (net since the window base): a shutdown "
        "that wins the race surfaces DependencyAttemptExecutionBoundaryClosedError instead of a private exception or "
        "a foreign CancelledError, and drain waits for active acquire calls and pending acquire terminals so a permit "
        "release is never lost; a permit release whose scheduling fails clears its attempt record so the drain does "
        "not wait for it, and a failed scheduling is reported as a lifecycle failure",
        "tests/unit/runtime/resilience/test_dependency_attempt_boundary_release_leak.py",
    ),
    (
        _H_56E8343EA,
        "agents/external_contractor_adapter/external_work_adapter.py",
        "ECS-S5-42-P18 #1913: the adapter records evidence and acts on the canonical runtime policy decision of the "
        "enforcement result, so a refusal by a collaborative layer is recorded with that layer's decision and never "
        "with a runtime allow",
        "tests/unit/agents/external_contractor_adapter/test_p18_adapter_decision_source.py",
    ),
    (
        _H_56E8343EA,
        "intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py",
        "AFS-W2-08-P57 #1830 and ECS-S5-42-P18 #1913: new closed registry of policy decisions produced without a "
        "policy bundle (access-list plans, declarative tool rules, engine default rules, post-run evaluation, the "
        "reference root admission allow, collaborative layer deciders); only a listed pair may carry an empty bundle "
        "triple and is then marked not bundle-attested, any other missing or partial bundle stays an integrity error",
        "tests/unit/runtime/observability/reconstruction/test_collaborative_layer_decision_reconstruction.py",
    ),
    (
        _H_56E8343EA,
        "intergrax/runtime/observability/reconstruction/policy_provenance_projection.py",
        "AFS-W2-08-P57 #1830 and ECS-S5-42-P18 #1913: the projection accepts an all-empty bundle triple only for a "
        "known bundle-less decision and marks it not bundle-attested; any other missing bundle field is an integrity "
        "error",
        "tests/unit/runtime/observability/reconstruction/test_collaborative_layer_decision_reconstruction.py",
    ),
    (
        _H_56E8343EA,
        "intergrax/runtime/policy/meaningful_side_effect_authorization.py",
        "ECS-S5-42-P18 #1913: governance evidence of a meaningful side effect records the decision of the layer that "
        "refused (never a runtime allow) and marks a decision of a collaborative layer or of the composition boundary "
        "in reason_code with a bundle-less provenance; the runtime decision and its bundle are recorded only when the "
        "runtime layer decided or every layer allowed",
        "tests/unit/runtime/observability/reconstruction/test_collaborative_layer_decision_reconstruction.py",
    ),
    (
        _H_69B338D49,
        "applications/governed_contractor_application/tests/host/test_env_example_queue_worker_default.py",
        "ECS-S5-42-P3 #1864: new witness test that the shipped .env.example pins the in-process queue worker off and "
        "the settings loader reads that value; test only",
        "applications/governed_contractor_application/tests/host/test_env_example_queue_worker_default.py",
    ),
    (
        _H_5BCF3EADD,
        "applications/legal_application/tests/legal_ac3_projection.py",
        "AFS-W2-08-P49 #1825: the legal host test names its skills in enabled instead of enabled_bundles, which would "
        "enable every legal skill whose tools the host ToolProfile does not carry; test composition only",
        "tests/unit/applications/test_application_startup_guards.py",
    ),
    (
        _H_5BCF3EADD,
        "applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py",
        "AFS-W2-08-P49 #1825: the test uses the admitting trust admission fixture; test only",
        "applications/local_workspace_application/tests/host/test_lkw_background_canonical_execution.py",
    ),
    (
        _H_5BCF3EADD,
        "applications/local_workspace_application/tests/host/test_lkw_ingest_report_retention.py",
        "AFS-W2-08-P49 #1825: the test uses the admitting trust admission fixture; test only",
        "applications/local_workspace_application/tests/host/test_lkw_ingest_report_retention.py",
    ),
    (
        _H_5BCF3EADD,
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
        "AFS-W2-08-P49 #1825: the tool wiring test builds the strict host with a file-backed document store, the "
        "explicit human decision persistence acknowledgement and the API continuation state store; test only",
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
    ),
    (
        _H_5BCF3EADD,
        "applications/local_workspace_application/tests/host/test_strict_host_protections.py",
        "AFS-W2-08-P49 #1825: the test no longer wraps the process composition with the admitting stub itself; test "
        "only",
        "applications/local_workspace_application/tests/host/test_strict_host_protections.py",
    ),
    (
        _H_8021C450A,
        "applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md",
        "AFS-W2-03-P22 #1909: the deployment document states that the composed host always runs the strict profile "
        "and refuses to start with the in-memory store in every environment; documentation only",
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
    ),
    (
        _H_8021C450A,
        "applications/local_workspace_application/tests/host/test_deployment_operations.py",
        "AFS-W2-03-P22 #1909: the doubles break the startup probe on the store type the strict host really composes "
        "(a file-backed store) instead of the in-memory store; test only",
        "applications/local_workspace_application/tests/host/test_deployment_operations.py",
    ),
    (
        _H_8021C450A,
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
        "AFS-W2-03-P22 #1909: new test that the composed LKW host is strict and refuses the in-memory document store "
        "in every environment; test only",
        "applications/local_workspace_application/tests/host/test_lkw_inmemory_store_refused.py",
    ),
    (
        _H_8021C450A,
        "intergrax/runtime/background_execution/admission_wiring.py",
        "AFS-W2-03-P22 #1909: format-only change of one error message literal; behavior unchanged",
        "tests/unit/runtime/background_execution/test_background_execution_bootstrap.py",
    ),
    (
        _H_FCC47D376,
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "AFS-W2-03-P12 #1810: the test uses a restart-durable test double of the document store, because strict "
        "composition refuses a plain in-memory store; test only",
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/applications/_shared/profile_resolution/activation_store.py",
        "AFS-W2-03-P12 #1810: the durability of the KV-backed active revision store is derived from the KV backend "
        "instead of a constant true; the rest is format",
        "tests/unit/applications/test_effective_profile_store_durability_derivation.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/applications/_shared/profile_resolution/persistence.py",
        "AFS-W2-03-P12 #1810: the durability of the effective profile revision and pinning stores is derived from the "
        "KV or document backend instead of a constant true",
        "tests/unit/applications/test_effective_profile_store_durability_derivation.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/applications/_shared/profile_resolution/wiring.py",
        "AFS-W2-03-P12 #1810: the active revision pointer is deliberately not durability-gated (no contract requires "
        "it, pinned executions keep their own revision); only the revision and pinning authorities are guarded; the "
        "rest is format",
        "tests/unit/applications/test_effective_profile_store_durability_derivation.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/integrations/contracts/document_store_process_durability.py",
        "AFS-W2-03-P12 #1810: a document store counts as restart-durable only when it declares "
        "survives_process_restart as exactly True (no truthiness coercion)",
        "tests/unit/applications/test_document_store_provider_restart_durability.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/integrations/providers/document_store/cassandra/adapter.py",
        "AFS-W2-03-P12 #1810: the Cassandra document store declares survives_process_restart as true (rows live in "
        "the external server); typing modernised",
        "tests/unit/applications/test_document_store_provider_restart_durability.py",
    ),
    (
        _H_FCC47D376,
        "intergrax/integrations/providers/document_store/mongodb/adapter.py",
        "AFS-W2-03-P12 #1810: the MongoDB document store declares survives_process_restart as true (rows live in the "
        "external server); typing modernised",
        "tests/unit/applications/test_document_store_provider_restart_durability.py",
    ),
    (
        _H_F918ECF85,
        "intergrax/agents/authoring/cognitive_step_runtime.py",
        "ECS-S5-42-P12 #1896: the ACP cognitive step answers with a typed runtime answer whose usage is the step's "
        "measured ledger difference; when it cannot be measured the stats stay unset (unknown cost, never a "
        "fabricated 0.0)",
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        _H_F918ECF85,
        "intergrax/contracts/execution_budget_ledger_port.py",
        "ECS-S5-42-P12 #1896: new read-only ExecutionBudgetConsumptionReaderPort for what one execution consumed, "
        "separate from the accounting port; a reserved execution reads as None",
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        _H_F918ECF85,
        "intergrax/runtime/execution/budget/step_usage.py",
        "ECS-S5-42-P12 #1896: new per-step usage read from the active execution budget ledger twice (before and after "
        "a step), reporting the difference; it never accumulates, caches or constant-fills usage",
        "tests/unit/runtime/execution/budget/test_step_usage.py",
    ),
    (
        _H_F918ECF85,
        "intergrax/runtime/nexus/agents/acp_uaep_shim.py",
        "ECS-S5-42-P12 #1896 and ECS-S5-42-P8 #1888: the ACP UAEP shim reports the step's measured usage on the "
        "answer, and it reads the policy bundle carrier protocol of the host invoker instead of importing a catalog "
        "concrete",
        "tests/integration/runtime/test_nexus_loop_echo.py",
    ),
    (
        _H_D8DD8AFFB,
        "intergrax/applications/_shared/registry_projection.py",
        "AFS-W3-22-P7 #1850: the projection-built registry is clamped by the pinned tool and skill profiles exactly "
        "as in the original build",
        "tests/unit/applications/test_registry_projection_tool_profile_clamp.py",
    ),
    (
        _H_D8DD8AFFB,
        "intergrax/applications/_shared/registry_projection_descriptor.py",
        "AFS-W3-22-P7 #1850: the descriptor rebuilds the registry with a capability bundle holding the pinned tool "
        "and skill profiles",
        "tests/unit/applications/test_registry_projection_tool_profile_clamp.py",
    ),
    (
        _H_564AF5D48,
        "intergrax/contracts/execution_reconstruction_policy_provenance.py",
        "AFS-W2-08-P57 #1830: the policy provenance projection carries policy_bundle_attested (default true), false "
        "for a known bundle-less decision",
        "tests/unit/runtime/observability/reconstruction/test_decision_provenance_bundleless.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/contracts/orchestration_consequential_effect_reliability.py",
        "AFS-W3-22-P9 #1912: a consequential effect takes legacy idempotency keys; an intent or outcome found under "
        "one of them counts as already recorded, so the effect never runs a second time",
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/contracts/orchestration_graph_slot_mse_operation.py",
        "AFS-W3-22-P9 #1912: new canonical MSE action prefix of orchestration graph slots; the enforcement operation "
        "id of a slot is its action, and the bare operation ids of earlier builders stay recognisable",
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/runtime/governance/orchestration_consequential_effect_reliability_boundary.py",
        "AFS-W3-22-P9 #1912: the boundary refuses to run an effect that is already recorded under a legacy "
        "idempotency key",
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/runtime/human/governed_continuation_grant.py",
        "AFS-W3-22-P9 #1912: a grant of the same or a legacy proposal scope is recognised "
        "(grant_belongs_to_same_or_legacy_proposal_scope); matching with the bare legacy operation id is allowed only "
        "through that explicit path",
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/runtime/nexus/orchestration/governed_consequential_operation.py",
        "AFS-W3-22-P9 #1912: legacy effect idempotency keys name the keys under which a slot effect was recorded "
        "before the enforcement operation id became the slot action, so such an effect is not run a second time",
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/runtime/nexus/orchestration/orchestration_graph_meaningful_side_effect.py",
        "AFS-W3-22-P9 #1912: the enforcement operation id of a graph slot is the side-effect action itself; the "
        "operation id argument is kept and only validated (the bare value is a legacy id)",
        "tests/unit/runtime/nexus/orchestration/test_p9_graph_slot_enforcement_operation_id.py",
    ),
    (
        _H_20D1D3815,
        "intergrax/runtime/policy/mse_hitl_effect_gate.py",
        "AFS-W3-22-P9 #1912: a continuation persisted with the bare operation id of the same execution and scope is "
        "treated as human-governed, since no grant can cover the new id, so the effect needs a new approval",
        "tests/unit/runtime/policy/test_p9_legacy_bare_slot_operation_id_continuation.py",
    ),
    (
        _H_65020B765,
        "intergrax/contracts/runtime_cost.py",
        "ECS-S5-42-P9 #1892: the aggregate reports unmeasured_executions, the executions whose cost was never "
        "measured; cost and token totals sum only the measured ones, so a nonzero count marks them as a lower bound; "
        "typing modernised",
        "tests/unit/contracts/test_runtime_cost.py",
    ),
    (
        _H_65020B765,
        "intergrax/runtime/nexus/orchestration/task_finisher.py",
        "ECS-S5-42-P9 #1892: the task finisher passes unmeasured_executions of the execution metrics on",
        "tests/integration/runtime/test_nexus_loop_echo.py",
    ),
    (
        _H_65020B765,
        "intergrax/runtime/task/task_contract.py",
        "ECS-S5-42-P9 #1892: the task contract carries unmeasured_executions; the rest is typing modernisation and "
        "import order (the same classes, functions and fields otherwise)",
        "tests/unit/contracts/test_runtime_cost.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/contracts/tools/marketplace_gap_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: new neutral identity of the marketplace gap acquisition strategy, one definition shared "
        "by the marketplace engine and the tools layer (the value is unchanged)",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/marketplace/acquisition/uca_acquisition_strategy.py",
        "AFS-W3-22-P13 #1925: the engine imports the strategy id from the neutral contract instead of defining it; "
        "the rest is format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_capability_binding_provider.py",
        "AFS-W3-22-P13 #1925: the tools layer takes the strategy id from the neutral contract and no longer imports "
        "the marketplace engine; the rest is import order and format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_capability_qualification_provider.py",
        "AFS-W3-22-P13 #1925: the tools layer takes the strategy id from the neutral contract and no longer defines "
        "it; the rest is format",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_tool_execution_intent_preparation.py",
        "AFS-W3-22-P13 #1925: the intent preparation takes the strategy id from the neutral contract; the rest is "
        "import order",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_B24AE8240,
        "intergrax/tools/marketplace_qualified_tool_stage_context_resolver.py",
        "AFS-W3-22-P13 #1925: the stage context resolver takes the strategy id from the neutral contract instead of "
        "defining it",
        "tests/unit/tools/test_marketplace_qualified_capability_binding_provider.py",
    ),
    (
        _H_F6EE098F5,
        "intergrax/runtime/execution/budget/ledger.py",
        "ECS-S5-42-P24 #1926: a reservation holds its amount exclusively on the record that reserves each dimension "
        "(never on a shared parent), holds are rebuilt from the records, children are settled before their parents, "
        "and a consumption already spent is still part of the hold; an over-reservation, a duplicate grant or an "
        "unknown reservation is refused",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_ledger_holds.py",
    ),
    (
        _H_F6EE098F5,
        "intergrax/runtime/execution/budget/persistence.py",
        "ECS-S5-42-P24 #1926: one lock spans mutating the ledger and persisting it, so two threads of one run no "
        "longer persist the same state twice, and a ledger superseded by a newer attempt of the Run is fenced and "
        "never writes",
        "tests/unit/runtime/execution/budget/test_ecs_s5_42_p24_durable_ledger.py",
    ),
    (
        _H_A473A6C87,
        "intergrax/runtime/governance/contracts/stage_approval.py",
        "AHS-XP-07 #1796: new Governance-owned promotion stage approval contracts; an approval reference is an opaque "
        "token and grants nothing alone, authority exists only when verify finds a stored, unexpired, unrevoked "
        "record whose scope equals the requested scope exactly",
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    (
        _H_A473A6C87,
        "intergrax/runtime/governance/sqlite_stage_approval_store.py",
        "AHS-XP-07 #1796: new durable SQLite stage approval store keeping only a hash of the reference; a reference "
        "without a record, in another scope, past its timeout or revoked is refused and records survive a new "
        "instance",
        "tests/unit/runtime/governance/test_sqlite_stage_approval_store.py",
    ),
    (
        _H_2CA908197,
        "intergrax/runtime/nexus/agents/catalog_declarative_invoker.py",
        "ECS-S5-42-P8 #1888 and ECS-S5-39-MRP-F1 #1852: the catalog declarative invoker carries the run policy bundle "
        "and the CatalogHostPolicyBundleCarrier protocol names that carrier apart from the host invoker contract, so "
        "invokers without a bundle still match it",
        "tests/unit/agents/persistence/test_catalog_declarative_invoker.py",
    ),
    (
        _H_5446BE142,
        "intergrax/runtime/vendor_knowledge/sync_runtime.py",
        "AFS-W3-22-P10 #1910: the namespaced document store wrapper of the vendor knowledge sync runtime is level "
        "with the document store contract (typed data equality, sort and cursor paging) and derives its durability "
        "from the wrapped store",
        "tests/unit/runtime/vendor_knowledge/test_sync_runtime_namespaced_store_contract.py",
    ),
)
