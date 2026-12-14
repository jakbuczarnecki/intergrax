# © Artur Czarnecki. All rights reserved.

"""AFS-W3-22-P27 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. The evidence files exercise the module and were run on the tree that carries the rows
(AFS-W3-22-P27 phase A, see the record file);
a row that names a partial replay says so. Path-exact; not an independent replay.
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
)
