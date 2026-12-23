# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P27 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. The evidence files exercise the module and were run on the tree that carries the rows
(AFS-W3-22-P27 phase A, see the record file); a row that names a partial replay says so.
Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

_H_008513A0E: Final[str] = "008513a0e676a01de4e548a419035b394460ef28"  # AFS-W3-22-P23: LKW write app
_H_4E82BE044: Final[str] = "4e82be0448611494d5461d2e80ba57ac991841cb"  # AHS-W5-01: search-wide budge
_H_8880AA57A: Final[str] = "8880aa57a72a6b53e75f9f384cee234704d9767f"  # ECS-S5-42-P34: let contextli
_H_28774F9AC: Final[str] = "28774f9ac3560b18d6681dcd7d82289043697756"  # ECS-S5-42-P35: renew the ide
_H_C15F0263B: Final[str] = "c15f0263b613638363655ce02092a049035326a7"  # ECS-S5-42-P36: renew the tas
_H_CE1D02775: Final[str] = "ce1d02775bf836c8db4fcecffe7c1b01854beb96"  # ECS-S5-42-P37: renew the ide
_H_47B704125: Final[str] = "47b7041253eca4c680373f9f3ba2bbfaa1b8fe96"  # AHS-W3-04: selection robustn
_H_1725EE5AA: Final[str] = "1725ee5aa6b26c6cc9599b192b163d16bdd6d131"  # AHS-W2-03: sequential and pa
_H_99887D1B2: Final[str] = "99887d1b2a1ee5d4740493144e1d5ee077cfdcc8"  # AHS-W3-02 follow-up: raw-pai
_H_736A978D7: Final[str] = "736a978d77fd479d4a3f9b4332d1116a08555a4d"  # AHS-W2-04: composition and m
_H_ACCBAAE90: Final[str] = "accbaae902dc558f725a4f25a215b254aae757a1"  # AHS-W4-01: experience identi
_H_D243C329D: Final[str] = "d243c329dc4483547b5803f6ab5f0eccd40f0efc"  # AHS-W3-03: open-ended task r
_H_9FB93A636: Final[str] = "9fb93a636db40e57b2f60f6c2793b6247c4b77bc"  # AHS-W3-01: multi-criteria se
_H_8F7B2DF6B: Final[str] = "8f7b2df6bbde3e4a0551926dfa9d9a134c48bdb0"  # AFS-W3-22-P61: guard engine_
_H_FB6A773A3: Final[str] = "fb6a773a3c64ca4ae7838718b7a4ddf6cb514935"  # AFS-W3-22-P29F: contain shad
_H_98C38E95A: Final[str] = "98c38e95a093b79f528977f1893ef2709aba13d4"  # AFS-W3-22-P65: EBH-6 typing
_H_E9145DE37: Final[str] = "e9145de37440e7e34468ea1653ad6a9a3584a376"  # ECS-S5-42-P40: trusted exper
_H_4ACC49A34: Final[str] = "4acc49a34a3950a57674a571ce15c61e599394c4"  # AFS-W3-22-P64: schema versio
_H_CA7F09E9B: Final[str] = "ca7f09e9bac6e2a3b9b61c4c6c51276a522727c9"  # AFS-W3-22-P67: schema versio
_H_45171B134: Final[str] = "45171b1349fe75577765b3a70c0ed0825111558b"  # ECS-S5-42-P39: an interrupte
_H_D49E732A4: Final[str] = "d49e732a44360676f28f5cb5a1a467fb12670b53"  # ECS-S5-42-T2-F: LKW intake a
_H_91619FCE9: Final[str] = "91619fce97e82873dd0352b44b061a3505e0e3cd"  # AFS-W3-23-P9: queued work su
_H_D9B3A5464: Final[str] = "d9b3a54649f249ed1998d55f1002103e907733ba"  # AFS-W3-23-P15: bind tool ten
_H_374B0003E: Final[str] = "374b0003e27c2b7bff894ea69c1cb83637f4ffcd"  # AFS-W3-23-P13: scheduler pre
_H_949859CA2: Final[str] = "949859ca273ddada6c829b098055ada127d9f5ae"  # AFS-W3-23-P10: security read
_H_7A44D20AD: Final[str] = "7a44d20ad6e9cf0cde6289634825a2ec3b8512d0"  # ECS-S5-42-A4B: remove the de
_H_267BFA0B2: Final[str] = "267bfa0b2cc2edf7c106dff9070909b262939554"  # AFS-W3-22-P69: version the r
_H_0D9ED5B7A: Final[str] = "0d9ed5b7a3153727cf9f885d9a5ec99624a60e09"  # AFS-W3-23-P12: external work
_H_A6582417C: Final[str] = "a6582417c02e767c622a1713a3c78e274e8c4b9b"  # AFS-W3-22-P70: call bound wi
_H_3E1C1DB4C: Final[str] = "3e1c1db4c8b49a26ffae3d58aaef70979fcc22cf"  # AFS-W2-03-P41: manifest prof
_H_96DF34FC2: Final[str] = "96df34fc272921802c4c938d45b8c46daa6133e3"  # AFS-W3-23-P14: share one tas
_H_1F7073D0A: Final[str] = "1f7073d0a46bd485055686701b3b973141441957"  # AFS-W3-23-P16: a due schedul
_H_A73DC70AA: Final[str] = "a73dc70aa05013a899eaf588137fea2a936a87fa"  # AFS-W3-23-P17: resolve host
_H_47DD076D8: Final[str] = "47dd076d847d353cfccb88a74017ebf4f9c3fe9f"  # AFS-W3-23-P18: attestation_d
_H_BF702C032: Final[str] = "bf702c0328451796db9aee28f636e6db052f63b8"  # AFS-W3-23-P21: repair stale
_H_EE2624951: Final[str] = "ee26249512f83438dfa5ae8ed9fc115a33592881"  # AFS-W3-23-P22: root causes o
_H_2DCE0D34D: Final[str] = "2dce0d34d27c95c990cc35e42660e217e9ce3edc"  # AFS-W3-23-P23: queue index r
_H_C0C9D7514: Final[str] = "c0c9d75143d93384a1e0c70fa32ef739e0b43a39"  # ECS-S5-39-OPP: LKW indexing
_H_B67B8E9C5: Final[str] = "b67b8e9c59cca120089052f3cff9aa2ff42cd6cf"  # ECS-S5-42-T2-I: stale LKW pr
_H_DDE28E714: Final[str] = "dde28e714841049822971dc53705985791576556"  # ECS-S5-42-T2-H2: flagship hy

AFS_W3_22_P27_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_008513A0E,
        _H_4E82BE044,
        _H_8880AA57A,
        _H_28774F9AC,
        _H_C15F0263B,
        _H_CE1D02775,
        _H_47B704125,
        _H_1725EE5AA,
        _H_99887D1B2,
        _H_736A978D7,
        _H_ACCBAAE90,
        _H_D243C329D,
        _H_9FB93A636,
        _H_8F7B2DF6B,
        _H_FB6A773A3,
        _H_98C38E95A,
        _H_E9145DE37,
        _H_4ACC49A34,
        _H_CA7F09E9B,
        _H_45171B134,
        _H_D49E732A4,
        _H_91619FCE9,
        _H_D9B3A5464,
        _H_374B0003E,
        _H_949859CA2,
        _H_7A44D20AD,
        _H_267BFA0B2,
        _H_0D9ED5B7A,
        _H_A6582417C,
        _H_3E1C1DB4C,
        _H_96DF34FC2,
        _H_1F7073D0A,
        _H_A73DC70AA,
        _H_47DD076D8,
        _H_BF702C032,
        _H_EE2624951,
        _H_2DCE0D34D,
        _H_C0C9D7514,
        _H_B67B8E9C5,
        _H_DDE28E714,
    }
)

AFS_W3_22_P27_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        _H_008513A0E,
        "applications/local_workspace_application/host/environment_profile.py",
        'AFS-W3-22-P23 #1999: the host topology also triggers on "local.workspace.synthesize" and maps that '
        "capability to the single node local_synthesizer (capability_nodes)",
        "tests/unit/applications/test_afs_w3_22_p23_capability_nodes.py; "
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_008513A0E,
        "applications/local_workspace_application/serving/fastapi_router.py",
        "AFS-W3-22-P23 #1999: the response metadata of a task result is built in one method (run artifact bundle, LKW "
        "evidence and runtime event summary attached) so the first call and the resume route return the same shape",
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_008513A0E,
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
        "AFS-W3-22-P23 #1999: adds the LKW_PROOF_WRITE_OPERATION constant (the canonical orchestration MSE operation "
        "id of workspace.write_file) used by the live smoke proof; test support, no product behaviour",
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_008513A0E,
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
        "AFS-W3-22-P23 #1999: the live smoke now expects the strict host to pause the MEDIUM-risk shadow write on the "
        "canonical HITL gate (waiting_for_human, no write) and to perform exactly one write after a human approval "
        "through the resume route",
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_008513A0E,
        "applications/local_workspace_application/README.md",
        "AFS-W3-22-P23 #1999: documentation: the pipeline capability pauses for a human approval before the shadow "
        "write on the strict host (first call waiting_for_human, nothing written); no code",
        "applications/local_workspace_application/tests/test_lkw_evidence_live_smoke.py",
    ),
    (
        _H_008513A0E,
        "intergrax/contracts/application_graph_topology.py",
        "AFS-W3-22-P23 #1999: adds the optional capability_nodes mapping (trigger capability to the subset of node "
        "agent ids it runs), a validator that every key is a trigger and every id a roster node, and "
        "effective_topology_for_capability; a capability without an entry runs the whole topology",
        "tests/unit/applications/test_afs_w3_22_p23_capability_nodes.py; "
        "tests/unit/architecture/test_wa_contract_relocation_parity.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/execution/application_graph_spec_to_plan.py",
        "AFS-W3-22-P23 #1999: a resumed task that carries its paused plan id is re-seeded only when the checkpointed "
        "plan snapshot has the same plan id, the graph_spec planner source and exactly the step ids of this topology "
        "(_paused_plan_was_seeded_from); a pre-built plan still blocks seeding",
        "tests/unit/applications/test_afs_w3_22_p23_resume_plan_seeding.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "AFS-W3-22-P23 #1999: the graph spec is narrowed to the nodes of the task capability through "
        "effective_topology_for_capability before planning",
        "tests/unit/applications/test_afs_w3_22_p23_capability_nodes.py; "
        "tests/unit/applications/test_afs_w3_22_p23_resume_plan_seeding.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/human/governed_continuation_grant.py",
        "AFS-W3-22-P23 #1999: a continuation execution id that differs from the resolved one is accepted only when "
        "resume_root_rotated holds (active identity, resolved execution, run and task match); otherwise the mismatch "
        "error is unchanged",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/long_running/coordinator.py",
        "AFS-W3-22-P23 #1999: adds _is_rotated_resume_preparation: a prepared checkpoint of the same run whose root "
        "execution id rotated is treated as the paused one on resume",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "AFS-W3-22-P23 #1999: the execution tree recorder is synced to the task (sync_execution_tree_to_task) so a "
        "checkpoint taken at a pause carries the tree",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/invoker.py",
        "AFS-W3-22-P23 #1999: every invocation runs inside a fresh set of autonomy grant receipts (a context variable "
        "set before _invoke_prepared and reset after)",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/tool_invocation_meaningful_side_effect.py",
        "AFS-W3-22-P23 #1999: passes the new bind_argument_digest flag through to the inner governance decision",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/policy/mse_hitl_effect_gate.py",
        "AFS-W3-22-P23 #1999: an autonomy human requirement is an additional condition on a fresh ALLOW: it composes "
        "the governed continuation request and pause; DENY and MODIFY outcomes keep their previous result",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/applications/_shared/autonomy_middleware.py",
        "AFS-W3-22-P23 #1999: when the effective autonomy level is ASK the BLOCK result carries an "
        "AutonomyHumanRequirement; MANUAL stays a plain refusal",
        "tests/unit/runtime/middleware/test_afs_w3_22_p23_soft_block_fail_closed.py; "
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/contracts/autonomy_human_requirement.py",
        "AFS-W3-22-P23 #1999: new frozen value AutonomyHumanRequirement (tool id, effective autonomy ASK, reason); "
        "never an authorization",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py; "
        "tests/unit/architecture/test_wa_contract_relocation_parity.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/hooks/hook_context.py",
        "AFS-W3-22-P23 #1999: HookResult carries the optional autonomy_human_required value (arbitrary types allowed)",
        "tests/unit/runtime/middleware/test_afs_w3_22_p23_soft_block_fail_closed.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/hooks/tool_hooks.py",
        "AFS-W3-22-P23 #1999: a BLOCK that carries an autonomy requirement becomes the canonical governed pause only "
        "when the caller supplies the invoke and can-honor callbacks; otherwise it is the refusal it was; the same "
        "path also carries the mechanical ruff style changes of AFS-W3-22-P62 #2001 (import order, X | None, "
        "datetime.UTC, joined lines; no behavior change, read in the diff)",
        "tests/unit/runtime/middleware/test_afs_w3_22_p23_soft_block_fail_closed.py; "
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/human/governed_continuation_bridge.py",
        "AFS-W3-22-P23 #1999: the default human request id derives from the continuation request id, so the pause "
        "record and the governance it returns name one request; the same path also carries the mechanical ruff style "
        "changes of AFS-W3-22-P62 #2001 (import order, X | None, datetime.UTC, joined lines; no behavior change, read "
        "in the diff)",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/human/pause.py",
        "AFS-W3-22-P23 #1999: the inline rotation check moves to resume_root_rotated in resume_rotation.py; the "
        "accepted conditions are the same; the same path also carries the mechanical ruff style changes of "
        "AFS-W3-22-P62 #2001 (import order, X | None, datetime.UTC, joined lines; no behavior change, read in the "
        "diff)",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/human/resume_rotation.py",
        "AFS-W3-22-P23 #1999: new resume_root_rotated: a resume mints a new root execution id and is accepted only "
        "with an active identity whose execution is the resolved one and whose run and task are the continuation's",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/long_running/checkpoint_builder.py",
        "AFS-W3-22-P23 #1999: process-local metadata keys (declarative tool invoker, checkpoint store, skill host "
        "wiring, compensation queue store, idempotency store) are left out of the persisted checkpoint; the same path "
        "also carries the mechanical ruff style changes of AFS-W3-22-P62 #2001 (import order, X | None, datetime.UTC, "
        "joined lines; no behavior change, read in the diff)",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/long_running/execution_tree_checkpoint.py",
        "AFS-W3-22-P23 #1999: the execution tree checkpoint carries an optional trace_summary",
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/middleware/pipeline.py",
        "AFS-W3-22-P23 #1999: a hook BLOCK that carries an autonomy requirement is kept as a soft block and the later "
        "hooks still run; a hard block or the registry result is merged with it (fail closed); the same path also "
        "carries the mechanical ruff style changes of AFS-W3-22-P62 #2001 (import order, X | None, datetime.UTC, "
        "joined lines; no behavior change, read in the diff)",
        "tests/unit/runtime/middleware/test_afs_w3_22_p23_soft_block_fail_closed.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/catalog_dispatch.py",
        "AFS-W3-22-P23 #1999: the denied tool response is built with the optional autonomy_human_required value",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/tool_gateway.py",
        "AFS-W3-22-P23 #1999: a deterministic request id is applied when the caller set none (the pause and the "
        "resume produce the same idempotency key); an explicit id is never overridden; adds the "
        "AutonomyHumanRequiredCapableInvoker protocol",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py; "
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/tool_invocation_inner_governance.py",
        "AFS-W3-22-P23 #1999: with bind_argument_digest the side effect scope digest is the canonical sha256 of the "
        "request input",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py",
    ),
    (
        _H_008513A0E,
        "intergrax/runtime/nexus/tools/uaep_tool_gateway.py",
        "AFS-W3-22-P23 #1999: tool call ordinals are kept in the task scoped metadata and the gateway is invoked with "
        "the deterministic request id",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py; "
        "tests/unit/runtime/human/test_afs_w3_22_p23_resume_rotation_and_snapshot.py",
    ),
    (
        _H_008513A0E,
        "intergrax/tools/execution_models.py",
        "AFS-W3-22-P23 #1999: ToolResponse carries the optional autonomy_human_required value; the same path also "
        "carries the mechanical ruff style changes of AFS-W3-22-P62 #2001 (import order, X | None, datetime.UTC, "
        "joined lines; no behavior change, read in the diff)",
        "tests/unit/runtime/nexus/tools/test_afs_w3_22_p23_autonomy_human_required.py; "
        "tests/unit/runtime/middleware/test_afs_w3_22_p23_soft_block_fail_closed.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/llm_adapters/base/base_llm_adapter.py",
        "AHS-W5-01 #1966: the model call methods (generate, stream, tools, structured) are wrapped so each call is "
        "admitted against the bound root execution before dispatch; nothing changes when no bound is active",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/llm_adapters/registry/catalog_capabilities.py",
        "AHS-W5-01 #1966: marks the adapter igx_delegates_model_calls so the call is bounded once, by the adapter it "
        "delegates to",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/llm_adapters/registry/failover_adapter.py",
        "AHS-W5-01 #1966: marks the adapter igx_delegates_model_calls so the call is bounded once, by the adapter it "
        "delegates to",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/llm_adapters/routing/evaluating_adapter.py",
        "AHS-W5-01 #1966: marks the adapter igx_delegates_model_calls so the call is bounded once, by the adapter it "
        "delegates to",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "AHS-W5-01 #1966: the adapter passes the arm cost bound (ABORT enforcement, per-call token ceiling, priced "
        "routes) to the canonical root execution port",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/experiment_budget.py",
        "AHS-W5-01 #1966: adds the CANDIDATES_EXHAUSTED refusal, AdasReservationRecord and the candidate accounting "
        "port",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py",
        "AHS-W5-01 #1966: accepts an optional arm cost bound and hands it to the composition",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "AHS-W5-01 #1966: maps the aggregate CANDIDATES_EXHAUSTED refusal and adds bind_candidate_limit, "
        "reserve_candidate, read_candidates, read_records and read_limits over the canonical aggregate accounting",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "AHS-W5-01 #1966: the W2 search accepts an arm cost bound, derives an AdasSearchEnvelope from the W2 limits "
        "and keeps the AdasSearchBudgetReport of a finished search (budget_report)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "AHS-W5-01 #1966: adds a durable candidate limit per scope (bind_candidate_limit, read_candidates, "
        "reserve_candidate) decided in the same locked step as the reservation, with the CANDIDATES_EXHAUSTED "
        "refusal; replayed from the event log",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/execution/budget/consumption.py",
        "AHS-W5-01 #1966: consumption records note the charged total tokens of a call (note_call_charged)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/task/root_execution_port.py",
        "AHS-W5-01 #1966: a root execution may declare ABORT enforcement, a per-call token ceiling, priced routes and "
        "a call parallelism; an admission refusal reports zero tokens",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py",
        "AHS-W5-01 #1966: the experiment request carries priced routes, a max cost per token and a monetary upper "
        "bound",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/search_envelope.py",
        "AHS-W5-01 #1966: new module: the authorized objective limits of a search written down in one place and the "
        "budget report derived from the aggregate accounting records; it holds no budget",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py",
        "AHS-W5-01 #1966: the SQLite aggregate accounting persists the candidate limit and the candidate flag of a "
        "reservation, migrates an existing schema and returns reservation records",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/adaptive/agent_design_search/trials.py",
        "AHS-W5-01 #1966: the trial runner exposes the search envelope and, once a search ended, the budget report "
        "(envelope versus consumption); it works with the candidate accounting port and the arm cost bound",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_budget_enforcement.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_03_probing.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/execution/budget/call_bound.py",
        "AHS-W5-01 #1966: new module: per-call token bound of one root execution; every model call is admitted before "
        "dispatch through the existing BudgetEnforcer with input upper bound plus output cap reserved until "
        "settlement; failures, cut streams and calls without usage settle at the reserved worst case; non-text "
        "attachments are refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_4E82BE044,
        "intergrax/runtime/nexus/budget/budget_enforcer.py",
        "AHS-W5-01 #1966: adds check_call_worst_case: the admission check of a call worst case against the run grant",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/contracts/frozen_exception.py",
        "ECS-S5-42-P34 #1962: new interpreter_settable decorator: a frozen dataclass exception keeps its declared "
        "fields immutable and hashable but lets the interpreter set __traceback__, __context__, __cause__, "
        "__suppress_context__ and __notes__ (contextlib assigns them)",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/contracts/execution_intake.py",
        "ECS-S5-42-P34 #1962: CanonicalExecutionInvocationFailed is decorated with interpreter_settable; fields, "
        "equality and raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/rag/retrieval/retrieval_errors.py",
        "ECS-S5-42-P34 #1962: the retrieval error class is decorated and its annotations modernised with "
        "interpreter_settable; fields, equality and raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/execution/suspended_operation/pause_required.py",
        "ECS-S5-42-P34 #1962: the pause required error is decorated and one message line is joined with "
        "interpreter_settable; fields, equality and raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/errors/declarative_policy_violation_error.py",
        "ECS-S5-42-P34 #1962: both frozen error classes are decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/errors/output_validation_error.py",
        "ECS-S5-42-P34 #1962: the frozen error class is decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/errors/tool_scope_violation_error.py",
        "ECS-S5-42-P34 #1962: the frozen error class is decorated and its message joined to one line with "
        "interpreter_settable; fields, equality and raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/tools/agent_governance_approval_pause_bridge.py",
        "ECS-S5-42-P34 #1962: the frozen error class is decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/tools/declarative_policy_hitl_bridge.py",
        "ECS-S5-42-P34 #1962: both frozen error classes are decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/nexus/tools/mse_governed_continuation_hitl_bridge.py",
        "ECS-S5-42-P34 #1962: the frozen error class is decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_8880AA57A,
        "intergrax/runtime/sandbox/isolation_errors.py",
        "ECS-S5-42-P34 #1962: the frozen error class is decorated with interpreter_settable; fields, equality and "
        "raise behaviour otherwise unchanged",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_28774F9AC,
        "intergrax/contracts/idempotency_store.py",
        "ECS-S5-42-P35 #1970: the IdempotencyStore contract gains renew_lease_with_claim (fenced renewal of an active "
        "STARTED claim; only the current owner with the current fence and an unexpired lease may renew, a renewal "
        "never resurrects a claim); the two enums keep str mixins under noqa and some raise statements are "
        "reformatted",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py; "
        "tests/unit/contracts/test_persistence_topology_integrity.py",
    ),
    (
        _H_28774F9AC,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "ECS-S5-42-P35 #1970: adds an atomic Lua script renew_lease_with_claim (owner, fence and unexpired lease "
        "checked, the lease end only moves later; codes renewed, missing, stale)",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py",
    ),
    (
        _H_28774F9AC,
        "intergrax/runtime/tools/in_memory_idempotency_store.py",
        "ECS-S5-42-P35 #1970: adds renew_lease_with_claim (positive lease seconds required; stale claims raise "
        "StaleClaimError and write nothing)",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py; "
        "tests/unit/queueing/worker/test_execution.py",
    ),
    (
        _H_28774F9AC,
        "intergrax/runtime/tools/sqlite_idempotency_store.py",
        "ECS-S5-42-P35 #1970: adds renew_lease_with_claim (positive lease seconds required; stale claims raise "
        "StaleClaimError and write nothing)",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py; "
        "tests/unit/queueing/worker/test_execution.py",
    ),
    (
        _H_C15F0263B,
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-S5-42-P36 #1979: the _LeaseHeartbeat class moves out to lease_heartbeat.py; the worker imports it from "
        "there",
        "tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py",
    ),
    (
        _H_C15F0263B,
        "intergrax/queueing/worker/dispatcher.py",
        "ECS-S5-42-P36 #1979: while a durable wake handler runs a lease heartbeat renews the row claim every third of "
        "the lease (lease_heartbeat_interval_seconds overrides it for tests); the beat ends on every exit before "
        "settlement and settlement presents the ownership it returns; a lost claim stays fenced",
        "tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py",
    ),
    (
        _H_C15F0263B,
        "intergrax/queueing/providers/document_store/lease_heartbeat.py",
        "ECS-S5-42-P36 #1979: new module holding _LeaseHeartbeat: one daemon thread per running handler, first "
        "renewal one interval after start, a lost claim ends the beat and is logged once, other renewal errors are "
        "logged and retried",
        "tests/unit/queueing/worker/test_ecs_s5_42_p36_wake_row_lease_renewal.py",
    ),
    (
        _H_CE1D02775,
        "intergrax/queueing/worker/execution.py",
        "ECS-S5-42-P37 #1989: LedgerClaimHeartbeat (P35 #1970 renewal of the idempotency claim while a logical task "
        "handler runs) is now imported from intergrax.runtime.tools; no other change in this PR",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py; "
        "tests/unit/queueing/worker/test_execution.py",
    ),
    (
        _H_CE1D02775,
        "intergrax/runtime/tools/idempotency_pre_effect_coordinator.py",
        "ECS-S5-42-P37 #1989: adds PreEffectClaimRenewal: the claim is renewed while a side-effect tool runs; stop() "
        "ends the beat (idempotent) and returns the claim context for every later ledger call, always before "
        "settlement",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p37_tool_claim_renewal.py",
    ),
    (
        _H_CE1D02775,
        "intergrax/runtime/tools/ledger_claim_heartbeat.py",
        "ECS-S5-42-P37 #1989: LedgerClaimHeartbeat moves here from intergrax.queueing.worker: one daemon thread per "
        "handler, first renewal one interval after start, a lost claim ends the beat for good and is logged once, "
        "transient store errors are retried; the thread only calls the store",
        "tests/unit/queueing/worker/test_ecs_s5_42_p35_ledger_claim_renewal.py; "
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p37_tool_claim_renewal.py",
    ),
    (
        _H_47B704125,
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AHS-W3-04 #1991: the controller takes an optional RobustnessPolicy and a report sink, builds the per-run "
        "selection report (W1 and W2 profiles) and requires a durable report store",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_controller_report.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py",
    ),
    (
        _H_47B704125,
        "intergrax/runtime/adaptive/agent_design_search/candidate_selection.py",
        "AHS-W3-04 #1991: adds the ROBUSTNESS_REJECTED outcome and per-arm findings (left out of the digest when "
        "empty); with a robustness policy the partitions must be disjoint and leaking candidates are rejected",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py",
    ),
    (
        _H_47B704125,
        "intergrax/runtime/adaptive/agent_design_search/multi_criteria.py",
        "AHS-W3-04 #1991: the multi criteria result carries an optional validation run, repeat runs and proposal "
        "inputs",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py",
    ),
    (
        _H_47B704125,
        "intergrax/runtime/adaptive/agent_design_search/selection_report.py",
        "AHS-W3-04 #1991: new module: the sealed per-run selection report (baseline and every candidate with outcome "
        "and reason, rejected candidates kept, negative and adversarial results); a stored report whose digest no "
        "longer matches is refused on read; it grants nothing",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_controller_report.py",
    ),
    (
        _H_47B704125,
        "intergrax/runtime/adaptive/agent_design_search/selection_robustness.py",
        "AHS-W3-04 #1991: new module: per-candidate improvement and leakage checks and a disjoint partition "
        "requirement; a check without evidence is an explicit INSUFFICIENT finding, never a pass",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_04_selection_robustness.py",
    ),
    (
        _H_1725EE5AA,
        "intergrax/runtime/adaptive/agent_design_search/static_gate.py",
        "AHS-W2-03 #1963: the configuration only static candidate gate (W1 and W2 LAB profiles) is a module of its "
        "own in this path",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_01_static_gate.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_03_probing.py",
    ),
    (
        _H_99887D1B2,
        "intergrax/runtime/adaptive/agent_design_search/blinded_comparison.py",
        "AHS-W3-02 follow-up #1990: both outputs are redacted with the union of both arms' identity tokens (a marker "
        "still shows only in an output that held an identifier, which is documented as not equalised); a blank "
        "comparison id, two equal arms and mixed tenants are refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_02_pairwise_comparison.py",
    ),
    (
        _H_99887D1B2,
        "intergrax/runtime/adaptive/agent_design_search/pairwise_comparison.py",
        "AHS-W3-02 follow-up #1990: model consumption follows the rubric assessment path: the comparator hands the "
        "reported usage to a PairwiseUsageSink and the assessor owner drains it; the comparator itself never records "
        "or charges",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_02_pairwise_comparison.py",
    ),
    (
        _H_736A978D7,
        "intergrax/runtime/adaptive/agent_design_search/composition.py",
        "AHS-W2-04 #1965: adds verify_composite_integrity (two deltas on different fields, two distinct sorted "
        "parents) and the CompositionRejected reason",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_04_composition.py",
    ),
    (
        _H_736A978D7,
        "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
        "AHS-W2-04 #1965: a composite is verified with verify_composite_integrity before it is stored",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w2_04_composition.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_w2_search.py",
    ),
    (
        _H_ACCBAAE90,
        "intergrax/runtime/adaptive/agent_design_search/events.py",
        "AHS-W4-01 #1961: adds the agent_design.stage.* event types (baseline resolution, experience retrieval and "
        "the other stage started, completed, stopped members)",
        "tests/unit/runtime/adaptive/agent_design_search/test_events.py; "
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        _H_ACCBAAE90,
        "intergrax/runtime/adaptive/agent_design_search/experience_record.py",
        "AHS-W4-01 #1961: new module: the experience record over the scoped experience reference (same source, "
        "candidate and evidence give the same id; another tenant or workspace another one); references and short "
        "codes only",
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        _H_ACCBAAE90,
        "intergrax/runtime/adaptive/agent_design_search/hooks.py",
        "AHS-W4-01 #1961: adds the human review decision (approve, reject, defer) and the runtime checkable "
        "AgentDesignStageHook protocol",
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        _H_ACCBAAE90,
        "intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py",
        "AHS-W4-01 #1961: new module: maps each stage of the adaptive lifecycle to the stage events, emits them on "
        "the runtime event bus and drives the hook dispatcher (mandatory stage hooks fail closed; the review hook "
        "cannot lift a failed gate)",
        "tests/unit/runtime/adaptive/agent_design_search/test_events.py; "
        "tests/unit/runtime/adaptive/test_ahs_w4_01_events_hooks.py",
    ),
    (
        _H_D243C329D,
        "intergrax/runtime/adaptive/agent_design_search/rubric_assessment.py",
        "AHS-W3-03 #1986: the rubric assessment carries an objective id and a digest, and the verdict a confidence in "
        "[0, 1] with a confidence_measured flag",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_03_rubric_assessment.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_03_assessment_accounting.py",
    ),
    (
        _H_D243C329D,
        "intergrax/runtime/adaptive/agent_design_search/search_policy.py",
        "AHS-W3-03 #1986: the per run policy charges model calls (charge_model_call, with an unpriced call marking "
        "the monetary total unknown) and an unknown monetary total keeps accounting from being complete",
        "tests/unit/runtime/adaptive/agent_design_search/test_search_policy.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_03_assessment_accounting.py",
    ),
    (
        _H_9FB93A636,
        "intergrax/runtime/adaptive/agent_design_search/search_evaluator.py",
        "AHS-W3-01 #1967: new module: multi criteria search evaluation on one frozen partition identified by digest, "
        "a declared sample minimum, a hard safety floor, uncertainty on every criterion; an unmeasured criterion is "
        "unknown, never zero",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_01_search_evaluator.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_01_production_evaluation.py",
    ),
    (
        _H_8F7B2DF6B,
        "intergrax/context/registry.py",
        "AFS-W3-22-P61 #1994: the registry keeps a set of permitted engine refs, filled only by trusted host code "
        "through permit_engine_ref (a malformed ref is refused) and read with is_engine_ref_permitted",
        "tests/unit/runtime/execution/test_context_engine_ref_guard.py; "
        "tests/unit/applications/test_context_engine_wiring.py",
    ),
    (
        _H_8F7B2DF6B,
        "intergrax/runtime/execution/context_engine_resolver.py",
        "AFS-W3-22-P61 #1994: load_context_engine requires a well formed engine_ref that is exactly permitted on the "
        "registry before any import happens, otherwise ContextEngineRefNotPermittedError (not an ImportError)",
        "tests/unit/runtime/execution/test_context_engine_ref_guard.py; "
        "tests/unit/applications/test_context_engine_wiring.py",
    ),
    (
        _H_FB6A773A3,
        "intergrax/utils/contained_path.py",
        "AFS-W3-22-P29F #1983: adds safe_relative_path: empty and NUL paths, any root, drive or anchor in Windows or "
        "POSIX form and any .. are refused on every platform; backslashes are separators; replay: 1 skipped, the OS "
        "refuses link creation",
        "tests/unit/runtime/sandbox/test_sandbox_session.py; tests/unit/runtime/workspace/test_shadow_workspace.py",
    ),
    (
        _H_FB6A773A3,
        "intergrax/runtime/sandbox/session.py",
        "AFS-W3-22-P29F #1983: the private _safe_relative_path is replaced by the shared "
        "contained_path.safe_relative_path",
        "tests/unit/runtime/sandbox/test_sandbox_session.py",
    ),
    (
        _H_FB6A773A3,
        "intergrax/runtime/workspace/shadow_workspace.py",
        "AFS-W3-22-P29F #1983: the private _safe_relative_path is replaced by the shared "
        "contained_path.safe_relative_path; replay: 1 skipped, the OS refuses link creation",
        "tests/unit/runtime/workspace/test_shadow_workspace.py",
    ),
    (
        _H_98C38E95A,
        "intergrax/contracts/frozen_exception.py",
        "AFS-W3-22-P65 #2011: interpreter_settable installs the guarded __setattr__ and __delattr__ with "
        "type.__setattr__ instead of attribute assignment under type: ignore (typing gate fix; same behavior)",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_E9145DE37,
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "ECS-S5-42-P40 #2008: a stored row without lab_only is decoded as LAB-only (setdefault True, fail closed) "
        "instead of taking the contract default False; the schema version comment says the old rows differ in shape",
        "tests/unit/memory/test_sqlite_trusted_experience_store.py",
    ),
    (
        _H_4ACC49A34,
        "intergrax/runtime/adaptive/agent_design_search/selection_report.py",
        "AFS-W3-22-P64 #2012: adds SCHEMA_SELECTION_REPORT_V1 and SelectionReportSchemaError; the stores write the "
        "report with a schema_version key, read a row without the key as the unversioned body and refuse any other "
        "version",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_record_schema_version.py",
    ),
    (
        _H_4ACC49A34,
        "intergrax/runtime/adaptive/agent_design_search/w2_store.py",
        "AFS-W3-22-P64 #2012: adds SCHEMA_ADAS_W2_RECORD_V1 and W2RecordSchemaError; composite and search result rows "
        "are written with a schema_version key, an unversioned row is read as before and another version is refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_record_schema_version.py",
    ),
    (
        _H_CA7F09E9B,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py",
        "AFS-W3-22-P67 #2015: adds SCHEMA_ADAS_TRIAL_JOURNAL_V1 and AdasTrialJournalSchemaError; trial and economic "
        "report payloads are written with a schema_version key, an unversioned row is read as before, another version "
        "is refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_store_schema_versions.py",
    ),
    (
        _H_CA7F09E9B,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        "AFS-W3-22-P67 #2015: adds SCHEMA_ADAS_EXPERIENCE_PROCEDURE_V1 and AdasExperienceSchemaError; the procedure "
        "record envelope is written with a schema_version key, an unversioned row is read as before, another version "
        "is refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_store_schema_versions.py",
    ),
    (
        _H_CA7F09E9B,
        "intergrax/runtime/execution/budget/sqlite_accounting_store.py",
        "AFS-W3-22-P67 #2015: adds SCHEMA_AGGREGATE_ACCOUNTING_EVENT_V1 and AccountingEventSchemaError; event "
        "payloads are written with a schema_version key (the key is reserved), an unversioned row is read as before, "
        "another version is refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_store_schema_versions.py",
    ),
    (
        _H_45171B134,
        "intergrax/runtime/nexus/tools/invoker.py",
        "ECS-S5-42-P39 #2009: a wait that raises something other than a timeout now ends in "
        "_record_broken_wait_terminal; a settled worker future gives the tool's own outcome, an unsettled one records "
        "UNKNOWN (a queued call is cancelled, a running worker keeps its dependency permit) and the caller re-raises "
        "the exception unchanged",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_p39_interrupted_wait.py; "
        "tests/unit/runtime/nexus/tools/test_ecs_s5_42_d6_real_redrive_admission.py",
    ),
    (
        _H_D49E732A4,
        "applications/local_workspace_application/tests/workspaces/test_knowledge_intake_foundation.py",
        "ECS-S5-42-T2-F #2013: the LKW intake fixtures run on a durable document store; test file, no product behavior",
        "applications/local_workspace_application/tests/workspaces/test_knowledge_intake_foundation.py",
    ),
    (
        _H_D49E732A4,
        "applications/local_workspace_application/tests/workspaces/test_web_url_ingestion.py",
        "ECS-S5-42-T2-F #2013: the web URL ingestion fixture runs on a durable document store; test file, no product "
        "behavior",
        "applications/local_workspace_application/tests/workspaces/test_web_url_ingestion.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        "AFS-W3-23-P9 #2034: index rows are written through one _put_index; an enqueue that finds an existing row "
        "re-creates its pending index row (_reindex_pending), recovery decides a stale running-index row "
        "(_running_index_is_stale; a PENDING row gets its pending index rebuilt), and pending_wake_candidates lists "
        "due PENDING rows without claiming them",
        "tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/queueing/providers/document_store/durable_wake_task_queue.py",
        "AFS-W3-23-P9 #2034: adds republish_pending_wakes: the wake of a PENDING row whose publish failed or never "
        "happened is published again; a publish failure is logged and the row stays PENDING; the claim stays a "
        "compare-and-set, so a republish cannot run a task twice",
        "tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/queueing/worker/dispatcher.py",
        "AFS-W3-23-P9 #2034: a wake error that the retry policy retries (lock conflict, retryable handler error) goes "
        "through retry_or_dead_letter instead of mark_failed when a retry_policy is passed; other errors still mark "
        "the row failed",
        "tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/runtime/task/nexus_worker_execution.py",
        "AFS-W3-23-P9 #2034: mark_completed and the return of the result payload move out of the inner try block "
        "(same behavior on the success path; a failure in mark_completed is no longer handled by the block that "
        "guards the task run)",
        "tests/unit/runtime/task/test_afs_w3_23_p9_nexus_worker_completion.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/runtime/task/worker_bootstrap.py",
        "AFS-W3-23-P9 #2034: adds schedule_pending_wake_republish and its trigger name and interval constants: a "
        "Celery beat entry that calls republish_pending_wakes for rows that stayed PENDING for one interval (positive "
        "interval required)",
        "tests/unit/queueing/test_afs_w3_23_p9_queue_crash_recovery.py; "
        "tests/unit/applications/test_ecs_s5_42_p31_queue_worker_wiring_cleanup.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/runtime/vendor_knowledge/sync_runtime.py",
        "AFS-W3-23-P9 #2034: the recovery wake handler no longer swallows every exception around decode and "
        "enqueue_recovery; a failure now reaches the dispatcher retry path (a job of another tenant is still ignored)",
        "tests/unit/runtime/vendor_knowledge/test_sync_runtime.py",
    ),
    (
        _H_91619FCE9,
        "intergrax/applications/_shared/queue_worker_wiring.py",
        "AFS-W3-23-P9 #2034: after the worker app is created the wiring calls "
        "schedule_pending_wake_republish(worker_app, task_queue), so a wake lost at publish is republished from the "
        "PENDING row",
        "tests/unit/applications/test_ecs_s5_42_p31_queue_worker_wiring_cleanup.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/distributed/providers/redis_tenant_key.py",
        "AFS-W3-23-P15 #2036: new module with escape_tenant_key_part (percent first, then colon): the tenant segment "
        "of a Redis key cannot contain the separator, ids without colon or percent keep their key",
        "tests/unit/distributed/test_redis_tenant_key_escaping.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/distributed/providers/redis_idempotency_store.py",
        "AFS-W3-23-P15 #2036: the inline tenant escape is replaced by escape_tenant_key_part (same result as the "
        "immediate predecessor; against the replay base, which did not escape, the Redis key differs for a tenant id "
        "containing ':' or '%')",
        "tests/unit/distributed/test_redis_tenant_key_escaping.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/distributed/providers/redis_kv_store.py",
        "AFS-W3-23-P15 #2036: the key is built with the escaped tenant segment; tenants with colon or percent get a "
        "different Redis key than before, others are unchanged",
        "tests/unit/distributed/test_redis_tenant_key_escaping.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/distributed/providers/redis_rate_limiter.py",
        "AFS-W3-23-P15 #2036: the rate key is built with the escaped tenant segment (as the kv store)",
        "tests/unit/distributed/test_redis_tenant_key_escaping.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/tools/registry/tenant_binding.py",
        "AFS-W3-23-P15 #2036: new module with bound_tenant_id: the tenant of the wiring context is the authority, a "
        "blank context tenant is refused and a differing tool input tenant is refused (moved from the memory tools)",
        "tests/unit/tools/providers/test_tool_tenant_binding.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/tools/providers/cache/service.py",
        "AFS-W3-23-P15 #2036: every tool resolves its tenant through bound_tenant_id(ctx, params.tenant_id) instead "
        "of using the input tenant, so a differing input tenant is refused",
        "tests/unit/tools/providers/cache/test_cache_extensions.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/tools/providers/harness/service.py",
        "AFS-W3-23-P15 #2036: every tool resolves its tenant through bound_tenant_id(ctx, params.tenant_id) instead "
        "of using the input tenant, so a differing input tenant is refused",
        "tests/unit/tools/providers/harness/test_harness_tools.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/tools/providers/hitl/service.py",
        "AFS-W3-23-P15 #2036: every tool resolves its tenant through bound_tenant_id(ctx, params.tenant_id) instead "
        "of using the input tenant, so a differing input tenant is refused",
        "tests/unit/tools/providers/hitl/test_hitl_tools.py",
    ),
    (
        _H_D9B3A5464,
        "intergrax/tools/providers/memory/service.py",
        "AFS-W3-23-P15 #2036: every tool resolves its tenant through bound_tenant_id(ctx, params.tenant_id) instead "
        "of using the input tenant, so a differing input tenant is refused (the local helper moves to tenant_binding)",
        "tests/unit/tools/providers/test_tool_tenant_binding.py",
    ),
    (
        _H_374B0003E,
        "intergrax/integrations/providers/document_store/mongodb/client.py",
        "AFS-W3-23-P13 #2035: a prefix filter is regex-escaped; query pages until the limit is filled with live rows "
        "or the data ends (expired rows are skipped, keyset or row key cursor); an expired row is deleted only while "
        "it still carries the expiry that was read",
        "tests/unit/integrations/providers/document_store/test_mongodb.py",
    ),
    (
        _H_374B0003E,
        "intergrax/runtime/long_running/coordinator.py",
        "AFS-W3-23-P13 #2035: adds ensure_notifier_configured, a pure check that raises IntegrationConfigurationError "
        "when the notifier of a long running task cannot be resolved",
        "tests/unit/runtime/long_running/test_p13_scheduler_config_preflight.py",
    ),
    (
        _H_374B0003E,
        "intergrax/runtime/long_running/paused_row_isolation.py",
        "AFS-W3-23-P13 #2035: new module with read_paused_checkpoints: rows are converted one by one, an unreadable "
        "row is logged by identity (no payload) and skipped, it stays in the store",
        "tests/unit/runtime/long_running/test_p13_list_paused_unreadable_row.py",
    ),
    (
        _H_374B0003E,
        "intergrax/runtime/long_running/postgresql_task_checkpoint_store.py",
        "AFS-W3-23-P13 #2035: list_paused converts its rows through read_paused_checkpoints",
        "tests/unit/runtime/long_running/test_p13_list_paused_unreadable_row.py",
    ),
    (
        _H_374B0003E,
        "intergrax/runtime/long_running/store.py",
        "AFS-W3-23-P13 #2035: the SQLite list_paused converts its rows through read_paused_checkpoints",
        "tests/unit/runtime/long_running/test_p13_list_paused_unreadable_row.py",
    ),
    (
        _H_374B0003E,
        "intergrax/runtime/long_running/scheduler.py",
        "AFS-W3-23-P13 #2035: before a scheduled resume starts, the scheduler builds the resume task and checks the "
        "notifier; a missing notifier hands the claim back (release_claim) and re-raises, so the due row is claimable "
        "at once",
        "tests/unit/runtime/long_running/test_p13_scheduler_config_preflight.py",
    ),
    (
        _H_374B0003E,
        "intergrax/tools/providers/records/service.py",
        "AFS-W3-23-P13 #2035: with a tenant in the wiring context the store partition becomes "
        "intergrax.records.tenant.v1:<tenant>:<key> (tenant percent-encoded) and the caller sees its own key; a "
        "context without tenant keeps the legacy key and refuses the reserved prefix",
        "tests/unit/tools/providers/records/test_records_tenant_scope.py",
    ),
    (
        _H_949859CA2,
        "applications/lab_application/manifest.py",
        "AFS-W3-23-P10 #2030: the manifest lists the capabilities of problem_radar (CAPABILITIES) instead of the "
        "single literal problem_radar.scan",
        "tests/unit/applications/test_lab_manifest_problem_radar_capabilities.py",
    ),
    (
        _H_949859CA2,
        "intergrax/integrations/_shared/p2/factories.py",
        "AFS-W3-23-P10 #2030: the DynamoDB query reads consistently and follows LastEvaluatedKey until the limit is "
        "filled",
        "tests/unit/integrations/providers/document_store/test_dynamodb_query_paging.py",
    ),
    (
        _H_949859CA2,
        "intergrax/integrations/providers/collaboration_suite/google_workspace/tenant_connection_auth.py",
        "AFS-W3-23-P10 #2030: token revocation posts to the Google revoke endpoint (egress checked) without the OAuth "
        "client secret and logs a failure by exception class instead of returning silently",
        "tests/unit/integrations/providers/collaboration_suite/google_workspace/test_tenant_connection_auth_revoke.py",
    ),
    (
        _H_949859CA2,
        "intergrax/integrations/providers/document_store/cassandra/client.py",
        "AFS-W3-23-P10 #2030: adds inclusive upper bound prepared statements so row_key_upper_bound is inclusive (<=) "
        "as in the other stores",
        "tests/unit/integrations/providers/document_store/test_cassandra.py",
    ),
    (
        _H_949859CA2,
        "intergrax/runtime/codecraft/orchestrator.py",
        "AFS-W3-23-P10 #2030: the default static check of generated code refuses everything (False) instead of a "
        "substring test for eval( and exec(; import order only otherwise",
        "tests/unit/runtime/codecraft/test_security_scan_fail_closed.py",
    ),
    (
        _H_949859CA2,
        "intergrax/tools/providers/codecraft/service.py",
        "AFS-W3-23-P10 #2030: the default static check refuses everything; the run resolves ownership first and a "
        "tenant, task or run mismatch returns an abort result (code ending _mismatch) before any trace event; events "
        "use the resolved ownership tenant and task",
        "tests/unit/tools/providers/codecraft/test_codecraft_run.py; "
        "tests/unit/runtime/codecraft/test_security_scan_fail_closed.py",
    ),
    (
        _H_7A44D20AD,
        "applications/dispute_sim_application/host/factory.py",
        "ECS-S5-42-A4B #2029: runtime_events_db_path falls back to the settings value (Path) when no explicit path is "
        "passed",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/legal_application/host/factory.py",
        "ECS-S5-42-A4B #2029: runtime_events_db_path falls back to the settings value (Path) when no explicit path is "
        "passed",
        "applications/legal_application/tests/host/test_legal_host_app.py",
    ),
    (
        _H_7A44D20AD,
        "applications/research_application/host/factory.py",
        "ECS-S5-42-A4B #2029: runtime_events_db_path falls back to the settings value (Path) when no explicit path is "
        "passed",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/dispute_sim_application/host/settings.py",
        "ECS-S5-42-A4B #2029: adds the optional runtime_events_db_path setting; typing imports modernized",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/legal_application/host/settings.py",
        "ECS-S5-42-A4B #2029: adds the optional runtime_events_db_path setting read from RUNTIME_EVENTS_DB_PATH",
        "applications/legal_application/tests/host/test_legal_host_app.py",
    ),
    (
        _H_7A44D20AD,
        "applications/research_application/host/settings.py",
        "ECS-S5-42-A4B #2029: adds the optional runtime_events_db_path setting read from RUNTIME_EVENTS_DB_PATH",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/governed_contractor_application/host/factory.py",
        "ECS-S5-42-A4B #2029: runtime_events_db_path and task_memory_db_path come from the settings when not passed",
        "applications/governed_contractor_application/tests/host/test_af_w3_23_p12_enrichment_failure_host.py",
    ),
    (
        _H_7A44D20AD,
        "applications/governed_contractor_application/host/settings.py",
        "ECS-S5-42-A4B #2029: adds runtime_events_db_path and task_memory_db_path read from RUNTIME_EVENTS_DB_PATH "
        "and TASK_MEMORY_DB_PATH",
        "applications/governed_contractor_application/tests/host/test_af_w3_23_p12_enrichment_failure_host.py",
    ),
    (
        _H_7A44D20AD,
        "applications/local_workspace_application/host/host_runtime_composition.py",
        "ECS-S5-42-A4B #2029: a STRICT host without an explicit runtime events path uses "
        "<sqlite_data_dir>/runtime_events.db",
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/intergrax_assistant_application/README.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id (the default tenant is removed)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/intergrax_assistant_application/docs/BUILD_AND_DEPLOY.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id (the default tenant is removed)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/intergrax_assistant_application/serving/fastapi_router.py",
        "ECS-S5-42-A4B #2029: the request tenant_id is required and non-blank (no default tenant lab)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/poc_template_application/README.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id (the default tenant is removed)",
        "applications/poc_template_application/tests/host/test_poc_template_host_smoke.py",
    ),
    (
        _H_7A44D20AD,
        "applications/poc_template_application/docs/BUILD_AND_DEPLOY.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id (the default tenant is removed)",
        "applications/poc_template_application/tests/host/test_poc_template_host_smoke.py",
    ),
    (
        _H_7A44D20AD,
        "applications/poc_template_application/serving/fastapi_router.py",
        "ECS-S5-42-A4B #2029: the request tenant_id is required and non-blank (no default tenant lab)",
        "applications/poc_template_application/tests/host/test_poc_template_host_smoke.py",
    ),
    (
        _H_7A44D20AD,
        "applications/intergrax_assistant_application/docs/ARCHITECTURE.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id (the default tenant is removed)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/intergrax_assistant_application/tests/host/test_intergrax_assistant_host_smoke.py",
        "ECS-S5-42-A4B #2029: the smoke request carries an explicit tenant_id; test file, no product behavior (the "
        "file itself fails in isolation at the baseline too: catalog slug log not registered; evidence is the A4B "
        "tenant test)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/poc_template_application/tests/host/test_poc_template_host_smoke.py",
        "ECS-S5-42-A4B #2029: the smoke request carries an explicit tenant_id; test file, no product behavior",
        "applications/poc_template_application/tests/host/test_poc_template_host_smoke.py",
    ),
    (
        _H_7A44D20AD,
        "applications/legal_application/tests/host/test_legal_host_app.py",
        "ECS-S5-42-A4B #2029: the dev settings fixture passes a runtime events path under tmp_path; test file",
        "applications/legal_application/tests/host/test_legal_host_app.py",
    ),
    (
        _H_7A44D20AD,
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
        "ECS-S5-42-A4B #2029: the two hosts get a temporary runtime events path; test file",
        "applications/local_workspace_application/tests/host/test_lkw_publication_authority_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
        "ECS-S5-42-A4B #2029: the host gets runtime_events_db_path under tmp_path; test file",
        "applications/local_workspace_application/tests/host/test_local_workspace_tool_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/README.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id and LAB_SANDBOX_TENANT_ID is documented",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/docs/BUILD_AND_DEPLOY.md",
        "ECS-S5-42-A4B #2029: the curl example sends an explicit tenant_id",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/host/settings.py",
        "ECS-S5-42-A4B #2029: adds sandbox_tenant_id read from LAB_SANDBOX_TENANT_ID",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/host/tool_wiring.py",
        "ECS-S5-42-A4B #2029: the hosted sandbox session uses the configured tenant; with a sandbox host and no "
        "tenant it raises HostedSandboxTenantRequiredError instead of using lab",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/mcp/server.py",
        "ECS-S5-42-A4B #2029: default_tenant_id is empty instead of lab",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/serving/fastapi_router.py",
        "ECS-S5-42-A4B #2029: the request tenant_id is required and non-blank (no default tenant lab)",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_7A44D20AD,
        "intergrax/applications/_shared/harness_host_runtime.py",
        "ECS-S5-42-A4B #2029: the host passes task_memory_db_path and the STRICT task memory path "
        "(strict_task_memory_db_path) to the task memory wiring",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "intergrax/applications/_shared/scenario_runtime_baseline.py",
        "ECS-S5-42-A4B #2029: the baseline passes task_memory_db_path and the STRICT task memory path to the task "
        "memory wiring",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "intergrax/applications/_shared/observability_wiring.py",
        "ECS-S5-42-A4B #2029: a STRICT host with runtime events enabled and no explicit path raises "
        "RuntimeEventPersistenceNotConfiguredError",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_7A44D20AD,
        "intergrax/applications/_shared/task_memory_wiring.py",
        "ECS-S5-42-A4B #2029: adds strict_task_memory_db_path (explicit path, else beside the runtime events file) "
        "and a STRICT host that keeps task memory enabled must name db_path (TaskMemoryPersistenceNotConfiguredError)",
        "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py",
    ),
    (
        _H_267BFA0B2,
        "intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py",
        "AFS-W3-22-P69 #2028: stored approvals carry schema_version adas_promotion_approval.v1; an unversioned row is "
        "read as before, another version is refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_persistence_versions.py",
    ),
    (
        _H_267BFA0B2,
        "intergrax/runtime/adaptive/agent_design_search/promotion_journal.py",
        "AFS-W3-22-P69 #2028: stored operations carry schema_version adas_promotion_operation.v1; unversioned rows "
        "read as before, another version refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_persistence_versions.py",
    ),
    (
        _H_267BFA0B2,
        "intergrax/runtime/adaptive/agent_design_search/promotion_registration.py",
        "AFS-W3-22-P69 #2028: stored registrations carry schema_version adas_active_registration.v1; unversioned rows "
        "read as before, another version refused",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_persistence_versions.py",
    ),
    (
        _H_267BFA0B2,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_aggregate_accounting.py",
        "AFS-W3-22-P69 #2028: the store checks PRAGMA user_version before opening (0 or 1 accepted, another version "
        "refused with AdasAccountingError)",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_persistence_versions.py",
    ),
    (
        _H_267BFA0B2,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py",
        "AFS-W3-22-P69 #2028: stored candidate records and evidence bundles are checked against "
        "ADAS_CONTRACT_SCHEMA_VERSION on read; deployment state carries adas_deployment_state.v1",
        "tests/unit/runtime/adaptive/agent_design_search/test_adas_persistence_versions.py",
    ),
    (
        _H_0D9ED5B7A,
        "agents/external_contractor_adapter/external_work_adapter.py",
        "AFS-W3-23-P12 #2032: after a dispatched provider mutation the enrichment is best effort: a failed follow-up "
        "read keeps what was read, reports each failure in metadata enrichment_failures and logs it",
        "tests/unit/agents/external_contractor_adapter/test_af_w3_23_p12_best_effort_enrichment.py; "
        "applications/governed_contractor_application/tests/host/test_af_w3_23_p12_enrichment_failure_host.py",
    ),
    (
        _H_0D9ED5B7A,
        "applications/governed_contractor_application/tests/host/test_af_w3_23_p12_enrichment_failure_host.py",
        "AFS-W3-23-P12 #2032: new host test of the enrichment failure path; test file",
        "applications/governed_contractor_application/tests/host/test_af_w3_23_p12_enrichment_failure_host.py",
    ),
    (
        _H_A6582417C,
        "intergrax/contracts/frozen_exception.py",
        "AFS-W3-22-P70 #2033: the interpreter-owned attribute value is typed (InterpreterOwnedValue) instead of "
        "object; same behavior",
        "tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py",
    ),
    (
        _H_A6582417C,
        "intergrax/llm_adapters/base/base_llm_adapter.py",
        "AFS-W3-22-P70 #2033: the call-bounded marker is a weak set instead of an attribute set by reflection; the "
        "wrapper is installed with type.__setattr__",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound_hygiene.py",
    ),
    (
        _H_A6582417C,
        "intergrax/runtime/execution/budget/call_bound.py",
        "AFS-W3-22-P70 #2033: no reflection, local import or Any: attribute reads go through attribute_access, the "
        "active admission context comes from call_charge_context",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound_hygiene.py",
    ),
    (
        _H_A6582417C,
        "intergrax/runtime/execution/budget/call_charge_context.py",
        "AFS-W3-22-P70 #2033: new leaf module with the active admission context variable (activate_admission, "
        "deactivate_admission, note_call_charged)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound_hygiene.py",
    ),
    (
        _H_A6582417C,
        "intergrax/runtime/execution/budget/consumption.py",
        "AFS-W3-22-P70 #2033: note_call_charged is imported from call_charge_context at the top (no local import)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_w5_01_call_bound_hygiene.py",
    ),
    (
        _H_3E1C1DB4C,
        "intergrax/agents/readiness/scoreboard.py",
        "AFS-W2-03-P41 #2027: an agent module must be located under the repository agents tree (find_spec of the top "
        "package), not only listed in the inventory",
        "tests/unit/agents/readiness/test_scoreboard_agents_tree_authority.py",
    ),
    (
        _H_3E1C1DB4C,
        "intergrax/applications/_shared/import_policy.py",
        "AFS-W2-03-P41 #2027: import_policy_for_manifest takes the environment and a PRODUCT manifest always gets the "
        "guarded import policy",
        "tests/unit/applications/test_a4007_manifest_posture_floor.py",
    ),
    (
        _H_3E1C1DB4C,
        "intergrax/applications/_shared/wiring.py",
        "AFS-W2-03-P41 #2027: the import policy is resolved by import_policy_for_manifest(manifest, environment)",
        "tests/unit/applications/test_a4007_manifest_posture_floor.py",
    ),
    (
        _H_7A44D20AD,
        "applications/lab_application/host/factory.py",
        "ECS-S5-42-A4B #2029: the hosted tool wiring receives settings.sandbox_tenant_id",
        "tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py",
    ),
    (
        _H_96DF34FC2,
        "applications/governed_contractor_application/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and passes the same store to the host "
        "runtime, the scheduler and task control",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/intergrax_assistant_application/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and passes the same store to the host "
        "runtime, the scheduler and task control",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/legal_application/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and passes the same store to the host "
        "runtime, the scheduler and task control",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/poc_template_application/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and passes the same store to the host "
        "runtime, the scheduler and task control",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/research_application/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and passes the same store to the host "
        "runtime, the scheduler and task control",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/attestation_demo/host/factory.py",
        "AFS-W3-23-P14 #2040: the host opens the task checkpoint store once and shares it; the environment declares "
        "the document store execution terminal persistence provider",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py; "
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "intergrax/scaffold/new_application.py",
        "AFS-W3-23-P14 #2040: the generated host opens one checkpoint store and passes it to the runtime composition",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "intergrax/scaffold/new_application_product.py",
        "AFS-W3-23-P14 #2040: the generated product host opens one checkpoint store and passes it to the runtime "
        "composition",
        "tests/unit/applications/test_afs_w3_23_p14_host_checkpoint_store.py",
    ),
    (
        _H_96DF34FC2,
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
        "AFS-W3-23-P14 #2040: new host test of the shared checkpoint store; test file",
        "applications/poc_template_application/tests/host/test_poc_template_checkpoint_store.py",
    ),
    (
        _H_1F7073D0A,
        "intergrax/runtime/long_running/scheduler.py",
        "AFS-W3-23-P16 #2042: a due schedule of a task that waits for a human decision is skipped (claim skipped, "
        "warning logged, no resume), so a timer never approves a pending human gate",
        "tests/unit/runtime/long_running/test_p16_delayed_resume_human_gate.py; "
        "tests/integration/runtime/long_running/test_long_running_scheduler_j4.py",
    ),
    (
        _H_A73DC70AA,
        "intergrax/applications/_shared/notification_wiring.py",
        "AFS-W3-23-P17 #2045: the integration catalog is bootstrapped before the notification adapter is resolved "
        "from the profile",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/factory.py",
        "AFS-W3-23-P17 #2045: a STRICT host requires an explicit tenant (DisputeSimHostConfigurationError) and a "
        "durable continuation store; the operator notification channel and tool admission are declared on the "
        "environment; the tenant is passed to the composition",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py; "
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/settings.py",
        "AFS-W3-23-P17 #2045: adds host_tenant_id read from DISPUTE_SIM_HOST_TENANT_ID (no default tenant)",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/wiring.py",
        "AFS-W3-23-P17 #2045: adds apply_operator_notification_channel, declare_dispute_sim_tool_admission and "
        "DisputeSimHostConfigurationError",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/environment_profile.py",
        "AFS-W3-23-P17 #2045: the STRICT environment profile no longer relies on an implicit notification and tenant "
        "default",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/host_runtime_composition.py",
        "AFS-W3-23-P17 #2045: adds resolve_dispute_sim_memory_admission_evidence (platform durable SQLite memory "
        "qualification, run on a worker thread) and passes the evidence to the composition",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/host/main.py",
        "AFS-W3-23-P17 #2045: the process entry composes the STRICT host with the explicit tenant and continuation "
        "store",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/.env.example",
        "AFS-W3-23-P17 #2045: documents the STRICT host inputs (tenant, OTLP endpoint, runtime events path, sandbox "
        "root, notification channel); configuration example only",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/docs/BUILD_AND_DEPLOY.md",
        "AFS-W3-23-P17 #2045: documents the STRICT host deployment inputs; documentation only",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/tests/dispute_sim_ac3_projection.py",
        "AFS-W3-23-P17 #2045: the projection fixture passes the STRICT inputs; test support",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/tests/host/conftest.py",
        "AFS-W3-23-P17 #2045: new host test fixtures (STRICT inputs, catalog isolation); test support",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
        "AFS-W3-23-P17 #2045: the smoke test builds the host with the STRICT inputs; test file",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py",
    ),
    (
        _H_A73DC70AA,
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py",
        "AFS-W3-23-P17 #2045: the queue worker wiring test builds the host with the STRICT inputs and notification "
        "binding; test file",
        "applications/dispute_sim_application/tests/host/test_dispute_sim_queue_worker_wiring.py",
    ),
    (
        _H_47DD076D8,
        "intergrax/runtime/execution/host_task.py",
        "AFS-W3-23-P18 #2048: a finished direct run without post-run governance records its run trace through the run "
        "trace recorder (best effort: a failure is logged by error type, the task result never depends on it)",
        "tests/unit/runtime/execution/test_host_task_direct_run_trace.py",
    ),
    (
        _H_47DD076D8,
        "applications/attestation_demo/manifest.py",
        "AFS-W3-23-P18 #2048: the manifest carries a policy rules profile (policy/rules/demo.yaml) in ENFORCE mode so "
        "records.put has an applicable rule",
        "tests/unit/runtime/execution/test_host_task_direct_run_trace.py",
    ),
    (
        _H_47DD076D8,
        "applications/attestation_demo/policy/rules/demo.yaml",
        "AFS-W3-23-P18 #2048: new declared rules: records.put allowed for the demo; data file",
        "tests/unit/runtime/execution/test_host_task_direct_run_trace.py",
    ),
    (
        _H_47DD076D8,
        "applications/research_application/tests/research_strict_host_support.py",
        "AFS-W3-23-P18 #2048: the strict research test host carries the declared rule and authorization port; test "
        "support",
        "tests/unit/runtime/execution/test_host_task_direct_run_trace.py",
    ),
    (
        _H_BF702C032,
        "intergrax/runtime/nexus/orchestration/planning_coordination_advisory.py",
        "AFS-W3-23-P21 #2049: the advisory takes the run id and stamps the runtime event identity with it instead of "
        "the task id",
        "tests/integration/runtime/test_planning_decision_record_gate.py",
    ),
    (
        _H_BF702C032,
        "intergrax/runtime/nexus/orchestration/planning_runner.py",
        "AFS-W3-23-P21 #2049: the planning runner reads the execution identity once and passes the run id to the "
        "advisory and the events",
        "tests/integration/runtime/test_planning_decision_record_gate.py",
    ),
    (
        _H_BF702C032,
        "applications/legal_application/tests/host/test_legal_queue_worker_wiring.py",
        "AFS-W3-23-P21 #2049: stale test repaired; test file",
        "applications/legal_application/tests/host/test_legal_required_settings.py",
    ),
    (
        _H_BF702C032,
        "applications/legal_application/tests/host/test_legal_required_settings.py",
        "AFS-W3-23-P21 #2049: stale test repaired; test file",
        "applications/legal_application/tests/host/test_legal_required_settings.py",
    ),
    (
        _H_EE2624951,
        "intergrax/runtime/long_running/checkpoint_builder.py",
        "AFS-W3-23-P22 #2051: a checkpoint of a failed execution node is built as failed even when the execution "
        "status is not FAILED",
        "tests/integration/runtime/test_graph_failure_recovery.py; "
        "tests/unit/runtime/long_running/test_p0c3_recovery_state_authority.py",
    ),
    (
        _H_EE2624951,
        "intergrax/runtime/nexus/orchestration/graph_runner.py",
        "AFS-W3-23-P22 #2051: the graph runner no longer writes a long running checkpoint when a graph fails (the "
        "failed node checkpoint comes from the checkpoint builder)",
        "tests/integration/runtime/test_graph_failure_recovery.py",
    ),
    (
        _H_2DCE0D34D,
        "intergrax/queueing/providers/document_store/document_store_task_queue.py",
        "AFS-W3-23-P23 #2050: index rows carry the write time and a unique token; an index row whose task row is "
        "missing is dropped only after a grace period (a fresh one belongs to an enqueue in flight), an unstamped row "
        "is stamped first, and a stale row is deleted only if it still equals the row that was read",
        "tests/unit/queueing/test_afs_w3_23_p23_index_races.py",
    ),
    (
        _H_C0C9D7514,
        "intergrax/runtime/nexus/tools/invoker.py",
        "ECS-S5-39-OPP #2018: a side effecting tool without an authorization port and without an applicable declared "
        "rule is refused (MeaningfulSideEffectAuthorizationRequiredError, reason no_applicable_rule)",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_39_opp_no_rule_no_port.py",
    ),
    (
        _H_C0C9D7514,
        "intergrax/runtime/policy/declarative_enforcer.py",
        "ECS-S5-39-OPP #2018: adds has_applicable_rule(tool_id) for exact and wildcard rules; formatting changes only "
        "elsewhere",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_39_opp_no_rule_no_port.py",
    ),
    (
        _H_C0C9D7514,
        "intergrax/runtime/policy/side_effect_authorization_errors.py",
        "ECS-S5-39-OPP #2018: adds the failure reason NO_APPLICABLE_RULE",
        "tests/unit/runtime/nexus/tools/test_ecs_s5_39_opp_no_rule_no_port.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/host/indexing_governance.py",
        "ECS-S5-39-OPP #2018: new module: the strict LKW host provisions membership, authority grant, workspace rule "
        "and the operation profile of rag.ingest_document only, with a runtime policy bundle that allows exactly that "
        "operation; an existing row is accepted only with the expected content",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/host/host_runtime_composition.py",
        "ECS-S5-39-OPP #2018: the strict API host opens the collaborative work bundle itself "
        "(own_indexing_governance), provisions the indexing profile per workspace and closes the bundle with the "
        "composition",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/host/factory.py",
        "ECS-S5-39-OPP #2018: on start the host provisions the indexing governance of every known workspace (a "
        "conflict is logged and left unchanged) and on workspace creation",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/serving/workspace_routes.py",
        "ECS-S5-39-OPP #2018: workspace creation calls the provisioning callback of the host",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/workspaces/service.py",
        "ECS-S5-39-OPP #2018: the workspace service calls on_workspace_created after a workspace is created",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/model_runtime_proof/runtime.py",
        "ECS-S5-39-OPP #2018: the model runtime proof composes the host with the indexing authorization",
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py",
        "ECS-S5-39-OPP #2018: adapted to the strict host with the indexing authorization; test support",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/lkw_collaborative_governance_seed.py",
        "ECS-S5-39-OPP #2018: adapted to the strict host with the indexing authorization; test support",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py",
        "ECS-S5-39-OPP #2018: adapted to the strict host with the indexing authorization; test file",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/workspaces/test_managed_workspace_api.py",
        "ECS-S5-39-OPP #2018: adapted to the strict host with the indexing authorization; test file",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/workspaces/test_web_url_end_to_end.py",
        "ECS-S5-39-OPP #2018: adapted to the strict host with the indexing authorization; test file",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
        "ECS-S5-39-OPP #2018: new test of the host indexing governance wiring; test file",
        "applications/local_workspace_application/tests/host/test_lkw_host_indexing_governance_wiring.py",
    ),
    (
        _H_C0C9D7514,
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
        "ECS-S5-39-OPP #2018: new test of the indexing operation profile; test file",
        "applications/local_workspace_application/tests/host/test_lkw_indexing_operation_profile.py",
    ),
    (
        _H_B67B8E9C5,
        "applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py",
        "ECS-S5-42-T2-I #2046: stale profile test updated, catalog isolated; test file",
        "applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py",
    ),
    (
        _H_B67B8E9C5,
        "applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py",
        "ECS-S5-42-T2-I #2046: stale profile test updated, catalog isolated; test file",
        "applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py",
    ),
    (
        _H_DDE28E714,
        "applications/local_workspace_application/docs/proof/GOVERNED_HYBRID_KNOWLEDGE_PROOF.md",
        "ECS-S5-42-T2-H2 #2047: dated proof record of the flagship hybrid knowledge proof on the strict profile; "
        "documentation only",
        "tests/unit/proof_infrastructure/test_governed_hybrid_strict_composition.py",
    ),
)
