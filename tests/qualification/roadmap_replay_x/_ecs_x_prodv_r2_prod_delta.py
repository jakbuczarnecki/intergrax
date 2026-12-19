# © Artur Czarnecki. All rights reserved.

"""ECS-S5-27-N2 (#1734) and ECS-X-PRODV-R2 (#1751) production delta disposition (Nexus production posture)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1751 on `development`; it contains #1734 (4d3accabf33443598ca18034ebb552ca86145bee), and
# the evidence below is part of #1734 or #1751. Path-exact; not an independent replay.
ECS_X_PRODV_R2_QUALIFICATION_HEAD: Final[str] = "a546763ac4f94223ba752bfe156783f85f2717b8"

_EV_N2: Final[str] = "tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py"
_EV_R2: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r2_posture_corrections.py"

ECS_X_PRODV_R2_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/nexus/task_classifier.py",
        "ECS-S5-27-N2 #1734: the classifier takes production_mode, exposes it, and counts only agents the "
        "production router can route; ECS-X-PRODV-R2 #1751: an unsupported capability reports whether agents are "
        "registered but not routable in production or not registered at all (reason text only)",
        f"{_EV_N2}; {_EV_R2}",
    ),
    (
        "intergrax/runtime/nexus/rules_task_classifier.py",
        "ECS-S5-27-N2 #1734: the rules classifier forwards production_mode to its base; ECS-X-PRODV-R2 #1751: it "
        "exposes the production_mode of its inner classifier so a production owner can check it",
        f"{_EV_N2}; {_EV_R2}",
    ),
    (
        "intergrax/runtime/nexus/llm_task_classifier.py",
        "ECS-S5-27-N2 #1734: the LLM classifier takes production_mode and forwards it to its rules fallback "
        "(the rest of the diff is line wrapping); ECS-X-PRODV-R2 #1751: it exposes the production_mode of that "
        "fallback so a production owner can check it",
        f"{_EV_N2}; {_EV_R2}",
    ),
    (
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "ECS-S5-27-N2 #1734: a production engine refuses a UAEP executor not built with production_mode and "
        "passes its posture to its default executor; ECS-X-PRODV-R2 #1751: the refusal reads the posture with "
        "getattr, so an executor that declares none is refused instead of failing with AttributeError",
        f"{_EV_N2}; {_EV_R2}",
    ),
    (
        "intergrax/runtime/nexus/posture_contract.py",
        "ECS-X-PRODV-R2 #1751: new module; require_production_collaborator raises ValueError for a collaborator "
        "that does not declare production_mode is True, used only by a production owner",
        _EV_R2,
    ),
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-X-PRODV-R2 #1751: a production GraphExecutor refuses a retry engine or handoff coordinator that "
        "does not declare production_mode is True, and set_retry_policy refuses a retry engine whose "
        "production_mode is not a bool; a delegated node's request metadata run_id is the active run id "
        "(canonical, shared by the nodes of a run, nodes told apart by graph_node_id) instead of "
        "'<task_id>:<node_id>', which is not a valid RunId (AFS-W2-08-P33; sequential nodes only, parallel "
        "nodes with a context manager are not covered)",
        f"{_EV_R2}; tests/unit/runtime/nexus/test_p33_delegated_request_run_id.py",
    ),
    (
        "intergrax/runtime/nexus/planning/plan_validator.py",
        "ECS-X-PRODV-R2 #1751: validate_nexus_plan takes production_mode (default False, unchanged) and then "
        "also refuses a step naming an agent registered but not routable in production, or a step no routable "
        "agent could serve; the rest of the diff is line wrapping",
        _EV_R2,
    ),
    (
        "intergrax/runtime/nexus/orchestration/planning_runner.py",
        "ECS-X-PRODV-R2 #1751: the planning runner has a production_mode field (default False) and passes it to "
        "validate_nexus_plan",
        _EV_R2,
    ),
)
