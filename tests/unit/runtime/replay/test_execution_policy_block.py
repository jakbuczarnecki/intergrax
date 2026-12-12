# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import pytest
from intergrax.runtime.replay.metrics import ExecutionMetrics
from intergrax.runtime.replay.policy import ExecutionPolicyEngine, PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.regression import RegressionSignals

pytestmark = pytest.mark.unit


def _decide(config: ExecutionPolicyConfig, *, answer_changed: bool) -> PolicyDecisionType:
    metrics = ExecutionMetrics(
        step_count=0,
        total_llm_calls=0,
        total_tool_calls=0,
        total_artifacts=0,
        total_tokens=0,
        duration=None,
        tool_steps_ratio=0.0,
        llm_steps_ratio=0.0,
    )
    regression = RegressionSignals(final_answer_changed=answer_changed)
    return ExecutionPolicyEngine(config).evaluate(metrics, regression).decision


def test_default_config_never_blocks_or_sets_thresholds() -> None:
    config = ExecutionPolicyConfig()
    assert config.block_on_breach is False
    assert config.max_total_tokens is None and config.max_steps is None
    assert _decide(config, answer_changed=True) == PolicyDecisionType.ALLOW


def test_configured_breach_warns_unless_blocking_is_enabled() -> None:
    warn = ExecutionPolicyConfig(fail_on_answer_change=True)
    block = ExecutionPolicyConfig(fail_on_answer_change=True, block_on_breach=True)
    assert _decide(warn, answer_changed=True) == PolicyDecisionType.WARN
    assert _decide(block, answer_changed=True) == PolicyDecisionType.BLOCK
    assert _decide(block, answer_changed=False) == PolicyDecisionType.ALLOW
