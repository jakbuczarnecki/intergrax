# © Artur Czarnecki. All rights reserved.

"""Vendor SDK boundary for LLM guardrail providers (M.12)."""

from __future__ import annotations

import os
from typing import Any

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.llm_guardrail import (
    GuardrailRiskLevel,
    GuardrailScanResult,
)


def llm_guard_scan_input(text: str) -> GuardrailScanResult | None:
    try:
        from llm_guard import scan_prompt
        from llm_guard.input_scanners import PromptInjection, Toxicity
    except ImportError:
        return None

    scanners = [PromptInjection(), Toxicity()]
    sanitized, results_valid, results_score = scan_prompt(scanners, text)
    blocked = any(not valid for valid in results_valid.values())
    categories = [name for name, valid in results_valid.items() if not valid]
    return GuardrailScanResult(
        allowed=not blocked,
        risk_level=GuardrailRiskLevel.HIGH if blocked else GuardrailRiskLevel.LOW,
        categories=tuple(categories),
        matched_rules=tuple(categories),
        sanitized_text=sanitized,
        detail="llm-guard scan_prompt",
        audit_payload={"engine": "llm_guard", "scores": dict(results_score)},
    )


def llm_guard_scan_output(text: str, *, prompt: str = "") -> GuardrailScanResult | None:
    try:
        from llm_guard import scan_output
        from llm_guard.output_scanners import Sensitive, Toxicity
        from llm_guard.vault import Vault
    except ImportError:
        return None

    vault = Vault()
    scanners = [Sensitive(vault), Toxicity()]
    sanitized, results_valid, results_score = scan_output(scanners, prompt or text, text)
    blocked = any(not valid for valid in results_valid.values())
    categories = [name for name, valid in results_valid.items() if not valid]
    return GuardrailScanResult(
        allowed=not blocked,
        risk_level=GuardrailRiskLevel.HIGH if blocked else GuardrailRiskLevel.LOW,
        categories=tuple(categories),
        matched_rules=tuple(categories),
        sanitized_text=sanitized,
        detail="llm-guard scan_output",
        audit_payload={"engine": "llm_guard", "scores": dict(results_score)},
    )


def presidio_scan_text(text: str) -> GuardrailScanResult | None:
    try:
        from presidio_analyzer import AnalyzerEngine
    except ImportError:
        return None

    engine = AnalyzerEngine()
    results = engine.analyze(text=text, language="en")
    if not results:
        return GuardrailScanResult(
            allowed=True,
            sanitized_text=text,
            detail="presidio clean",
            audit_payload={"engine": "presidio"},
        )
    categories = tuple(sorted({item.entity_type for item in results}))
    return GuardrailScanResult(
        allowed=False,
        risk_level=GuardrailRiskLevel.MEDIUM,
        categories=categories,
        matched_rules=tuple(f"presidio:{item.entity_type}" for item in results),
        detail="presidio PII detected",
        audit_payload={"engine": "presidio", "count": len(results)},
    )


def guardrails_ai_validate(text: str) -> GuardrailScanResult | None:
    try:
        from guardrails import Guard
        from guardrails.hub import DetectPII, ToxicLanguage
    except ImportError:
        return None

    guard = Guard().use(ToxicLanguage(), DetectPII())
    outcome = guard.validate(text)
    if outcome.validation_passed:
        return GuardrailScanResult(
            allowed=True,
            sanitized_text=outcome.validated_output or text,
            detail="guardrails-ai pass",
            audit_payload={"engine": "guardrails_ai"},
        )
    return GuardrailScanResult(
        allowed=False,
        risk_level=GuardrailRiskLevel.HIGH,
        categories=("guardrails_ai",),
        matched_rules=("guardrails_ai:validation_failed",),
        detail=str(outcome.error or "guardrails-ai validation failed"),
        audit_payload={"engine": "guardrails_ai"},
    )


def engine_error_result(slug: str, exc: BaseException | str) -> GuardrailScanResult:
    """Blocking verdict for a configured engine that could not scan the content."""
    return GuardrailScanResult(
        allowed=False,
        risk_level=GuardrailRiskLevel.HIGH,
        categories=("engine_error",),
        matched_rules=(f"{slug}:engine_error",),
        detail=f"{slug} engine error: content blocked",
        engine_degraded=True,
        audit_payload={"engine": slug, "engine_error": exc if isinstance(exc, str) else type(exc).__name__},
    )


def http_guardrail_scan(
    *,
    slug: str,
    text: str,
    mode: str,
    env_prefix: str,
    default_path: str,
    endpoint_url: str | None = None,
) -> GuardrailScanResult | None:
    api_key = os.environ.get(f"{env_prefix}_API_KEY", "").strip()
    base_url = endpoint_url or os.environ.get(f"{env_prefix}_BASE_URL", "").strip()
    if not base_url:
        if api_key:
            raise IntegrationConfigurationError(f"{slug!r} requires an endpoint: set {env_prefix}_BASE_URL")
        return None
    try:
        import httpx
    except ImportError:
        return None

    url = base_url.rstrip("/") + default_path
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload: dict[str, Any] = {"text": text, "mode": mode}
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=10.0)
        response.raise_for_status()
        body = response.json()
    except Exception as exc:  # noqa: BLE001 — vendor boundary
        return engine_error_result(slug, exc)
    allowed = body.get("allowed", body.get("safe")) if isinstance(body, dict) else None
    if not isinstance(allowed, bool):
        return engine_error_result(slug, "missing_verdict")
    categories = tuple(str(item) for item in body.get("categories", body.get("blocked_categories", ())))
    return GuardrailScanResult(
        allowed=allowed,
        risk_level=GuardrailRiskLevel.HIGH if not allowed else GuardrailRiskLevel.LOW,
        categories=categories,
        sanitized_text=body.get("sanitized_text") or body.get("redacted_text"),
        detail=f"{slug} http scan",
        audit_payload={"engine": slug, "response": body},
    )


def vendor_engine_ready(slug: str) -> bool:
    """Return True when the primary vendor engine is configured/importable for ``slug``."""
    if slug == "llm_guard":
        try:
            import llm_guard  # noqa: F401
        except ImportError:
            return False
        return True
    if slug == "presidio":
        try:
            import presidio_analyzer  # noqa: F401
        except ImportError:
            return False
        return True
    if slug == "guardrails_ai":
        try:
            import guardrails  # noqa: F401
        except ImportError:
            return False
        return True
    if slug == "bedrock_guardrails":
        return bool(os.environ.get("INTERGRAX_BEDROCK_GUARDRAIL_POLICY_ID", "").strip())
    if slug == "nemo_guardrails":
        return bool(os.environ.get("INTERGRAX_NEMO_COLANG_CONFIG_PATH", "").strip())
    if slug == "llama_guard":
        return bool(os.environ.get("INTERGRAX_LLAMA_GUARD_INFERENCE_URL", "").strip())
    if slug in {"openguardrails", "lakera", "azure_content_safety"}:
        prefix = {
            "openguardrails": "INTERGRAX_OPENGUARDRAILS",
            "lakera": "INTERGRAX_LAKERA",
            "azure_content_safety": "INTERGRAX_AZURE_CONTENT_SAFETY",
        }[slug]
        return bool(os.environ.get(f"{prefix}_BASE_URL", "").strip())
    return True
