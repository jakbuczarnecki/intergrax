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
from collections.abc import Iterable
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


def blinded_label(*, salt: bytes, tenant_id: str, arm_id: str, scope: str = "") -> str:
    """Keyed opaque label: stable for one salt and scope, unrelated to arm order or origin.

    A non-empty ``scope`` (one per comparison) gives a label that differs between comparisons,
    so a stateful assessor cannot follow one arm across them.
    """
    if len(salt) < MIN_BLINDING_SALT_BYTES:
        raise EvalContractError("blinding salt is too short")
    digest = hmac.new(
        salt, (f"{tenant_id}\x00{arm_id}" + (f"\x00{scope}" if scope else "")).encode(), hashlib.sha256
    ).hexdigest()
    return f"option-{digest[:20]}"


def identity_tokens(arm: ArmEvidence) -> list[str]:
    run = arm.run
    tokens = {arm.arm_id}
    for ref in (run.profile, run.agent, run.model, run.prompt):
        # The reference as a whole and its parts (split on ":" and "/"), so a route id or a
        # model name inside a longer reference is caught too.
        for source in (ref.ref_id, ref.revision):
            tokens.add(source)
            tokens.update(part for part in re.split(r"[:/]", source) if part)
    return sorted((t for t in tokens if len(t) >= _MIN_REDACTED_TOKEN), key=len, reverse=True)


def _redact(text: str, tokens: Iterable[str]) -> str:
    for token in sorted(set(tokens), key=len, reverse=True):
        escaped = re.escape(token)
        if len(token) >= _SUBSTRING_TOKEN:
            pattern = escaped
        else:
            # Short identifiers match as whole words only, so ordinary words are not mangled.
            pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        text = re.sub(pattern, _REDACTED, text, flags=re.IGNORECASE)
    return text


def blind_submission(
    *,
    salt: bytes,
    tenant_id: str,
    dataset: EvalDataset,
    arm: ArmEvidence,
    extra_tokens: Iterable[str] = (),
    scope: str = "",
) -> BlindedSubmission | None:
    """Build a submission, or ``None`` when the arm has no output for every scenario.

    Output text must match the digest the eval run recorded, so an assessor never judges
    something other than what the rule evaluators judged.
    """
    recorded = {item.scenario_id: item.output_digest for item in arm.run.telemetry}
    tokens = [*identity_tokens(arm), *extra_tokens]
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
        label=blinded_label(salt=salt, tenant_id=tenant_id, arm_id=arm.arm_id, scope=scope),
        items=tuple(items),
    )


def blind_pair(
    *,
    salt: bytes,
    tenant_id: str,
    dataset: EvalDataset,
    left: ArmEvidence,
    right: ArmEvidence,
    comparison_id: str,
) -> tuple[BlindedSubmission, BlindedSubmission] | None:
    """Blind two arms for one comparison, or ``None`` when either lacks an output.

    Both outputs are redacted with the union of both arms' identity tokens, so the same set of
    identifiers is removed from each. A marker still appears only in an output that contained an
    identifier; that residual signal is not equalised. Labels are scoped to ``comparison_id``, which must be
    unique per comparison; the same arm then has a different label in every comparison.
    """
    if not comparison_id.strip():
        raise EvalContractError("comparison_id must not be blank")
    if left.arm_id == right.arm_id:
        raise EvalContractError("a comparison needs two different arms")
    if left.run.tenant_id != tenant_id or right.run.tenant_id != tenant_id:
        raise EvalContractError("a comparison needs one tenant")
    union = {*identity_tokens(left), *identity_tokens(right)}
    first = blind_submission(
        salt=salt, tenant_id=tenant_id, dataset=dataset, arm=left, extra_tokens=union, scope=comparison_id
    )
    second = blind_submission(
        salt=salt, tenant_id=tenant_id, dataset=dataset, arm=right, extra_tokens=union, scope=comparison_id
    )
    if first is None or second is None:
        return None
    return first, second
