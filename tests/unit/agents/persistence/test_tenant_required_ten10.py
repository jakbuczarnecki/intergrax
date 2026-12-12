# © Artur Czarnecki. All rights reserved.

"""TEN-10 negative tests: no implicit ``default`` tenant on durable or serving paths."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pytest
from intergrax.agents.persistence.compensation_enqueue import (
    enqueue_compensations_for_step_failure,
)
from intergrax.agents.persistence.declarative_tool_executor import execute_declarative_actions
from intergrax.agents.persistence.idempotency_ledger_bridge import should_skip_side_effect_replay
from intergrax.agents.persistence.tool_action_validation import validate_requested_actions
from intergrax.applications._shared.adaptive_wiring import wire_adaptive_profile
from intergrax.applications.contracts.environment_profile import (
    AdaptiveProfile,
    ApplicationEnvironmentProfile,
)
from intergrax.contracts.agent_run_enums import SideEffectMode
from intergrax.llm_adapters.routing.context_bridge import build_routing_context_from_runtime
from intergrax.memory.session_turn_index_service import VectorSessionTurnIndexStore

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BLANK = ["", "   "]


@pytest.mark.parametrize(
    "surface",
    [
        enqueue_compensations_for_step_failure,
        execute_declarative_actions,
        should_skip_side_effect_replay,
        validate_requested_actions,
        wire_adaptive_profile,
        VectorSessionTurnIndexStore,
    ],
)
def test_tenant_has_no_default(surface: Callable[..., Any]) -> None:
    assert inspect.signature(surface).parameters["tenant_id"].default is inspect.Parameter.empty


@pytest.mark.parametrize("tenant_id", _BLANK)
@pytest.mark.asyncio
async def test_async_persistence_paths_reject_blank_tenant(tenant_id: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        await execute_declarative_actions(actions=[], ledger=None, invoker=None, tenant_id=tenant_id)
    with pytest.raises(ValueError, match="tenant_id"):
        await enqueue_compensations_for_step_failure(ledger=None, tool_profiles={}, step_index=0, tenant_id=tenant_id)


@pytest.mark.parametrize("tenant_id", _BLANK)
def test_replay_and_validation_reject_blank_tenant(tenant_id: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        should_skip_side_effect_replay(idempotency_key="key", tenant_id=tenant_id)
    with pytest.raises(ValueError, match="tenant_id"):
        validate_requested_actions(
            requested_actions=None,
            side_effect_mode=SideEffectMode.DECLARATIVE,
            tool_profiles={},
            run_id="run",
            step_index=0,
            ledger=None,
            tenant_id=tenant_id,
        )


@pytest.mark.parametrize("tenant_id", _BLANK)
def test_turn_index_store_rejects_blank_tenant(tenant_id: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        VectorSessionTurnIndexStore(
            embedding_port=object(),  # type: ignore[arg-type]
            vectorstore_port=object(),  # type: ignore[arg-type]
            tenant_id=tenant_id,
        )


@pytest.mark.parametrize("tenant_id", _BLANK)
def test_enabled_adaptive_wiring_rejects_blank_tenant(tenant_id: str, tmp_path) -> None:
    db_path = tmp_path / "adaptive.db"
    env = ApplicationEnvironmentProfile.lab_defaults().model_copy(
        update={
            "adaptive_profile": AdaptiveProfile(
                enabled=True,
                mode="shadow",
                adaptive_profile_db_path=db_path,
                signal_store_path=tmp_path / "signals.db",
            )
        }
    )
    with pytest.raises(ValueError, match="tenant_id"):
        wire_adaptive_profile(env, tenant_id=tenant_id)
    assert not db_path.exists()


def test_unattributed_routing_context_does_not_claim_default_tenant() -> None:
    assert build_routing_context_from_runtime().tenant_id is None
