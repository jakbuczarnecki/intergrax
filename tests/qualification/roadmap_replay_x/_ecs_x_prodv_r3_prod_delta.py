# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R3 (#1764) production delta disposition (explicit executor posture); also settles the changes
of nexus_loop.py since its ECS-S2-01 RP3 row (ECS-S5-27-N2 #1734, ECS-X-PRODV-R2 #1751, #1764)."""

from __future__ import annotations

from typing import Final

# Squash-merge commit of #1764 on `development`; the evidence below is part of #1734, #1751 or #1764 and was run
# green at the revision this change was written on (which contains #1764). Path-exact; not an independent replay.
ECS_X_PRODV_R3_QUALIFICATION_HEAD: Final[str] = "abe5e85afc7c00070da2d39d469d6832adc6b7b9"

_EV_N2: Final[str] = "tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py"
_EV_R2: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r2_posture_corrections.py"
_EV_R3: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py"

ECS_X_PRODV_R3_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-X-PRODV-R3 #1764: GraphExecutor exposes a production_mode property, the effective posture: the "
        "router's, true only if the retry engine and the handoff coordinator also declare production_mode is "
        "True; no other change in that diff",
        _EV_R3,
    ),
    (
        "intergrax/runtime/nexus/posture_contract.py",
        "ECS-X-PRODV-R3 #1764: new function effective_posture(router, *followers): false unless the router "
        "declares production_mode is True, then true only if every follower does too; the existing "
        "require_production_collaborator is unchanged",
        _EV_R3,
    ),
    (
        "intergrax/runtime/nexus/nexus_loop.py",
        "ECS-S5-27-N2 #1734: a production loop passes production_mode to its default UAEP executor and to its "
        "default classifier; ECS-X-PRODV-R2 #1751: a production loop refuses a supplied classifier, planner or "
        "retry engine that does not declare production_mode is True, and passes production_mode to a further "
        "collaborator it builds; ECS-X-PRODV-R3 #1764: the same refusal also covers a supplied graph executor; "
        "no change when the loop is not in production mode or the caller supplies none",
        f"{_EV_N2}; {_EV_R2}; {_EV_R3}",
    ),
)
