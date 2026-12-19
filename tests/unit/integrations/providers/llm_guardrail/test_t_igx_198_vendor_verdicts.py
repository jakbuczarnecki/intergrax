# © Artur Czarnecki. All rights reserved.

"""T-IGX-198-A: per-vendor verdict mapping over recorded response shapes; unknown shapes block."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from intergrax.integrations.contracts.llm_guardrail import GuardrailScanResult
from intergrax.integrations.providers.llm_guardrail._factory import create_guardrail_backend

pytestmark = pytest.mark.unit

_PREFIX = {"lakera": "INTERGRAX_LAKERA", "azure_content_safety": "INTERGRAX_AZURE_CONTENT_SAFETY"}


def _azure(*severities: int, blocklist: tuple[dict[str, str], ...] = ()) -> dict[str, object]:
    names = ("Hate", "SelfHarm", "Sexual", "Violence")
    return {
        "blocklistsMatch": list(blocklist),
        "categoriesAnalysis": [{"category": n, "severity": s} for n, s in zip(names, severities)],
    }


def _scan(slug: str, body: object, monkeypatch: pytest.MonkeyPatch) -> GuardrailScanResult:
    monkeypatch.setenv(f"{_PREFIX[slug]}_BASE_URL", "http://guard.invalid")
    response = MagicMock()
    response.json.return_value = body
    with patch("httpx.post", return_value=response):
        return create_guardrail_backend(slug).scan_input("hello")


@pytest.mark.parametrize(
    ("slug", "body"),
    (
        ("azure_content_safety", _azure(0, 0, 0, 0)),
        ("lakera", {"flagged": False, "metadata": {"request_uuid": "r"}}),
        ("lakera", {"model": "lakera-guard-1", "results": [{"flagged": False, "categories": {}}]}),
    ),
)
def test_clean_vendor_reply_passes(slug: str, body: object, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _scan(slug, body, monkeypatch)
    assert result.allowed is True
    assert result.engine_degraded is False


@pytest.mark.parametrize(
    ("slug", "body", "categories"),
    (
        ("azure_content_safety", _azure(0, 0, 0, 2), ("Violence",)),
        ("azure_content_safety", _azure(0, 0, 0, 0, blocklist=({"blocklistName": "b"},)), ("blocklist",)),
        (
            "lakera",
            {"flagged": True, "breakdown": [{"detector_type": "prompt_attack", "detected": True}]},
            ("prompt_attack",),
        ),
        (
            "lakera",
            {"results": [{"flagged": True, "categories": {"prompt_injection": True, "jailbreak": False}}]},
            ("prompt_injection",),
        ),
    ),
)
def test_harmful_vendor_reply_is_a_policy_block(
    slug: str,
    body: object,
    categories: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _scan(slug, body, monkeypatch)
    assert result.allowed is False
    assert result.engine_degraded is False
    assert result.categories == categories


@pytest.mark.parametrize(
    ("slug", "body"),
    (
        ("azure_content_safety", {"allowed": True}),
        ("azure_content_safety", {"categoriesAnalysis": []}),
        ("azure_content_safety", {"categoriesAnalysis": [{"category": "Hate"}]}),
        ("azure_content_safety", {"categoriesAnalysis": [{"category": "Hate", "severity": "0"}]}),
        ("azure_content_safety", {"error": {"code": "InvalidRequestBody"}}),
        ("lakera", {"allowed": True}),
        ("lakera", {"flagged": "false"}),
        ("lakera", {"results": []}),
        ("lakera", {"results": [{"categories": {}}]}),
    ),
)
def test_unknown_vendor_shape_blocks(slug: str, body: object, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _scan(slug, body, monkeypatch)
    assert result.allowed is False
    assert result.engine_degraded is True


@pytest.mark.parametrize("response", ({}, {"action": "SOMETHING_NEW"}))
def test_unknown_bedrock_shape_blocks(response: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_BEDROCK_GUARDRAIL_POLICY_ID", "policy-test")
    with patch(
        "intergrax.integrations.providers.llm_guardrail.bedrock_guardrails.opens.bedrock_apply_guardrail",
        return_value=response,
    ):
        result = create_guardrail_backend("bedrock_guardrails").scan_input("hello")
    assert result.allowed is False
    assert result.engine_degraded is True
