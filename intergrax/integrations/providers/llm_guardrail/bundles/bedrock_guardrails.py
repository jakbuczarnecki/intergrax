# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from intergrax.integrations.contracts.llm_guardrail import (
    GuardrailContext,
    GuardrailRiskLevel,
    GuardrailScanResult,
    LlmGuardrailBackend,
)
from intergrax.integrations.providers.llm_guardrail._vendor_opens import engine_error_result
from intergrax.integrations.providers.llm_guardrail.bundles._base import BaseGuardrailAdapter
from pydantic import BaseModel, ConfigDict


class BedrockGuardrailOptions(BaseModel):
    """Bedrock guardrails provider-owned configuration."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str | None = None


def _parse_bedrock_options(
    provider_options: Mapping[str, Any] | None,
) -> BedrockGuardrailOptions:
    if provider_options:
        return BedrockGuardrailOptions.model_validate(provider_options)
    return BedrockGuardrailOptions()


def _bedrock_policy_id(options: BedrockGuardrailOptions) -> str | None:
    if options.policy_id:
        return options.policy_id
    return os.environ.get("INTERGRAX_BEDROCK_GUARDRAIL_POLICY_ID", "").strip() or None


def _bedrock_scan(text: str, *, mode: str, policy_id: str | None) -> GuardrailScanResult | None:
    if not policy_id:
        return None
    from intergrax.integrations.providers.llm_guardrail.bedrock_guardrails.opens import (
        bedrock_apply_guardrail,
    )

    try:
        response = bedrock_apply_guardrail(text, policy_id=policy_id, mode=mode)
    except Exception as exc:  # noqa: BLE001 — vendor boundary
        return engine_error_result("bedrock_guardrails", exc)
    action = str(response.get("action", ""))
    if action.upper() not in {"NONE", "GUARDRAIL_INTERVENED", "BLOCKED"}:
        return engine_error_result("bedrock_guardrails", "unknown_response_shape")
    blocked = action.upper() in {"GUARDRAIL_INTERVENED", "BLOCKED"}
    if blocked:
        return GuardrailScanResult(
            allowed=False,
            risk_level=GuardrailRiskLevel.HIGH,
            categories=("bedrock_guardrails",),
            matched_rules=(f"bedrock:{policy_id}",),
            detail="AWS Bedrock Guardrails intervened",
            audit_payload={"engine": "bedrock_guardrails", "policy_id": policy_id, "action": action},
        )
    return GuardrailScanResult(
        allowed=True,
        detail="bedrock_guardrails pass",
        audit_payload={"engine": "bedrock_guardrails", "policy_id": policy_id},
    )


class BedrockGuardrailsAdapter(BaseGuardrailAdapter):
    def __init__(
        self,
        *,
        slug: str,
        bedrock_options: BedrockGuardrailOptions,
        allow_pattern_fallback: bool = False,
    ) -> None:
        super().__init__(slug=slug, allow_pattern_fallback=allow_pattern_fallback)
        self._bedrock_options = bedrock_options

    def scan_input(self, text: str, *, context: GuardrailContext | None = None) -> GuardrailScanResult:
        vendor = _bedrock_scan(
            text,
            mode="input",
            policy_id=_bedrock_policy_id(self._bedrock_options),
        )
        if vendor is not None:
            return vendor
        return self._pattern_fallback(text, mode="input")

    def scan_output(
        self,
        text: str,
        *,
        context: GuardrailContext | None = None,
        prompt: str | None = None,
    ) -> GuardrailScanResult:
        vendor = _bedrock_scan(
            text,
            mode="output",
            policy_id=_bedrock_policy_id(self._bedrock_options),
        )
        if vendor is not None:
            return vendor
        return self._pattern_fallback(text, mode="output")


def create_bedrock_guardrails_backend(
    *,
    provider_options: Mapping[str, Any] | None = None,
    allow_pattern_fallback: bool = False,
) -> LlmGuardrailBackend:
    return BedrockGuardrailsAdapter(
        slug="bedrock_guardrails",
        bedrock_options=_parse_bedrock_options(provider_options),
        allow_pattern_fallback=allow_pattern_fallback,
    )
