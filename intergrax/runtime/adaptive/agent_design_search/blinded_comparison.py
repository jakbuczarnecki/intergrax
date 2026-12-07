# © Artur Czarnecki. All rights reserved.

"""Origin-blind presentation of arms to an assessor (AHE-W3-02).

A submission carries what is needed to judge the work (scenario input, expectation and
output) under an opaque label. Arm id, arm role, execution and configuration references
stay on the selection side. Known identity tokens are removed from output text; output
that describes its own origin in other words is not detected.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, text_digest
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence

MIN_BLINDING_SALT_BYTES = 16
_REDACTED = "[redacted]"
# Shorter tokens would mangle ordinary text.
_MIN_REDACTED_TOKEN = 8


class BlindedItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    input_payload: dict[str, Any]
    expected: dict[str, Any]
    output_text: str


class BlindedSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    label: str
    items: tuple[BlindedItem, ...]


def blinded_label(*, salt: bytes, tenant_id: str, arm_id: str) -> str:
    """Keyed opaque label: stable for one salt, unrelated to arm order or origin."""
    if len(salt) < MIN_BLINDING_SALT_BYTES:
        raise EvalContractError("blinding salt is too short")
    digest = hmac.new(salt, f"{tenant_id}\x00{arm_id}".encode(), hashlib.sha256).hexdigest()
    return f"option-{digest[:20]}"


def _identity_tokens(arm: ArmEvidence) -> list[str]:
    profile = arm.run.profile
    tokens = {arm.arm_id, profile.ref_id, profile.ref_id.partition(":")[2], profile.revision}
    tokens.add(profile.revision.partition(":")[2])
    return sorted((t for t in tokens if len(t) >= _MIN_REDACTED_TOKEN), key=len, reverse=True)


def blind_submission(
    *,
    salt: bytes,
    tenant_id: str,
    dataset: EvalDataset,
    arm: ArmEvidence,
) -> BlindedSubmission | None:
    """Build a submission, or ``None`` when the arm has no output for every scenario.

    Output text must match the digest the eval run recorded, so an assessor never judges
    something other than what the rule evaluators judged.
    """
    recorded = {item.scenario_id: item.output_digest for item in arm.run.telemetry}
    tokens = _identity_tokens(arm)
    items: list[BlindedItem] = []
    for scenario in sorted(dataset.scenarios, key=lambda s: s.scenario_id):
        output = arm.outputs.get(scenario.scenario_id)
        if output is None:
            return None
        if recorded.get(scenario.scenario_id) != text_digest(output):
            raise EvalContractError("arm output does not match the evaluated output digest")
        for token in tokens:
            output = output.replace(token, _REDACTED)
        items.append(
            BlindedItem(
                scenario_id=scenario.scenario_id,
                input_payload=scenario.input_payload,
                expected=scenario.expected,
                output_text=output,
            )
        )
    return BlindedSubmission(
        tenant_id=tenant_id,
        label=blinded_label(salt=salt, tenant_id=tenant_id, arm_id=arm.arm_id),
        items=tuple(items),
    )
