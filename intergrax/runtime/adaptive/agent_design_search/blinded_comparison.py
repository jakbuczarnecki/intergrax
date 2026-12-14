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
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, text_digest
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence

MIN_BLINDING_SALT_BYTES = 16
_REDACTED = "[redacted]"
# One or two characters (for example revision "1") cannot be told from ordinary content.
_MIN_REDACTED_TOKEN = 3
# From this length a token is replaced anywhere; shorter ones only as whole words.
_SUBSTRING_TOKEN = 8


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
    run = arm.run
    tokens = {arm.arm_id}
    for ref in (run.profile, run.agent, run.model, run.prompt):
        # The reference as a whole, and its parts, so a route id inside a longer ref is caught too.
        tokens.update({ref.ref_id, ref.revision})
        tokens.update(part for source in (ref.ref_id, ref.revision) for part in source.split(":"))
    return sorted((t for t in tokens if len(t) >= _MIN_REDACTED_TOKEN), key=len, reverse=True)


def _redact(text: str, tokens: list[str]) -> str:
    for token in tokens:
        if len(token) >= _SUBSTRING_TOKEN:
            text = text.replace(token, _REDACTED)
        else:
            # Short identifiers match as whole words only, so ordinary words are not mangled.
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", _REDACTED, text, flags=re.IGNORECASE)
    return text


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
        output = _redact(output, tokens)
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
