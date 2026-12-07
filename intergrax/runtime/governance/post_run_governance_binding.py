# © Artur Czarnecki. All rights reserved.

"""Fail-closed post-run governance binding (EC-06): save the run record, then evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass

from intergrax.logging import IntergraxLogging
from intergrax.runtime.governance.governance_evidence_recorder import (
    GovernanceEvidenceRecorder,
)
from intergrax.runtime.governance.post_run_governance_bridge import (
    PostRunGovernanceService,
    invoke_post_run_governance,
)
from intergrax.runtime.governance.production_governance_composition import (
    ProductionGovernanceInputs,
    compose_production_governance_service,
)
from intergrax.runtime.replay.contracts.run_record_dto import RunRecordDTO
from intergrax.runtime.replay.contracts.run_record_store import RunRecordStore
from intergrax.runtime.replay.policy import PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig

# Persisted traces yield no replay steps, so these rules would be judged on empty data.
_STEP_RULES = ("max_total_tokens", "max_llm_call_delta", "min_tool_calls", "max_steps")


class PostRunGovernanceBindingError(ValueError):
    """Raised at composition when the binding cannot be fail-closed."""


@dataclass(frozen=True, slots=True)
class PostRunGovernanceBinding:
    """One post-run governance authority plus the run record store it reads."""

    governance_service: PostRunGovernanceService
    run_record_store: RunRecordStore
    replay_policy_config: ExecutionPolicyConfig

    def __post_init__(self) -> None:
        if not callable(getattr(self.governance_service, "evaluate", None)):
            raise PostRunGovernanceBindingError("governance_service must provide evaluate()")
        if not callable(getattr(self.run_record_store, "save", None)):
            raise PostRunGovernanceBindingError("run_record_store must provide save()")
        # Exact type: a subclass could add step or artifact rules this binding cannot judge.
        if type(self.replay_policy_config) is not ExecutionPolicyConfig:
            raise PostRunGovernanceBindingError("replay_policy_config must be ExecutionPolicyConfig")
        unsupported = [name for name in _STEP_RULES if getattr(self.replay_policy_config, name) is not None]
        if unsupported:
            raise PostRunGovernanceBindingError(
                f"rules need replay steps, which are not persisted: {', '.join(unsupported)}"
            )

    def failure_reason(
        self,
        *,
        tenant_id: str,
        run_id: str,
        agent_id: str,
        started_at: float,
        status: str,
        final_answer: str | None,
        governance_evidence_recorder: GovernanceEvidenceRecorder | None = None,
    ) -> str | None:
        """Return ``None`` only when the run may succeed; any other outcome is a reason."""
        for name, value in (("tenant_id", tenant_id), ("run_id", run_id), ("agent_id", agent_id)):
            if not (value or "").strip():
                return f"post-run governance: blank {name}"
        stage = "run record save"
        try:
            self.run_record_store.save(
                tenant_id,
                RunRecordDTO(
                    run_id=run_id,
                    started_at=started_at,
                    finished_at=time.time(),
                    status=status,
                    final_answer=final_answer,
                ),
            )
            stage = "evaluation"
            evaluation = invoke_post_run_governance(
                self.governance_service,
                tenant_id=tenant_id,
                run_id=run_id,
                agent_id=agent_id,
                governance_evidence_recorder=governance_evidence_recorder,
            )
            if evaluation is None:
                return "post-run governance: no verdict"
            if evaluation.decision.decision == PolicyDecisionType.BLOCK:
                return f"post-run governance: blocked: {evaluation.decision.reasons}"
        except Exception as exc:  # noqa: BLE001 - any failure fails the run
            IntergraxLogging.get_logger(__name__, component="governance").error(
                "post-run governance %s failed for run %s: %s", stage, run_id, type(exc).__name__
            )
            return f"post-run governance: {stage} failed: {type(exc).__name__}"
        return None


def compose_post_run_governance_binding(
    inputs: ProductionGovernanceInputs,
    *,
    run_record_store: RunRecordStore,
) -> PostRunGovernanceBinding:
    """Compose the binding from host-admitted inputs; the config is the one the service uses."""
    return PostRunGovernanceBinding(
        governance_service=compose_production_governance_service(inputs),
        run_record_store=run_record_store,
        replay_policy_config=inputs.replay_policy_config,
    )
