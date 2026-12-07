# T-IGX-198-A | Guardrail and vision stub fail-closed (follow-up of T-IGX-043-C review)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

An independent review failed `T-IGX-043-C`. Three fixes:

1. HTTP guardrails: an API key with no endpoint is a configuration error (no placeholder host); an engine error blocks.
   Llama Guard uses `INTERGRAX_LLAMA_GUARD_INFERENCE_URL` as its endpoint, as the readiness check already assumed.
2. Bedrock and NeMo guardrails: an engine error blocks with `engine_degraded=True`, in every posture.
   An HTTP reply without a boolean `allowed`/`safe` verdict is an engine error. Bedrock uses the
   `bedrock-runtime` client.
   Verdicts are mapped per vendor: Azure `categoriesAnalysis` (any severity above 0 or a blocklist match blocks; no
   threshold setting exists in the configuration) and Lakera `flagged`. OpenGuardrails and Llama Guard keep the
   generic `allowed`/`safe` contract (vendor shape not confirmed). Unknown shapes, also from Bedrock, block.
3. Vision stub: reachable only through `VisionProfile.lab_stub()` (typed `LabSelectorOptIn`); an environment variable
   or a plain profile mapping no longer enables it.

## Test contract

- Red-first, then green: `uv run pytest tests/unit/integrations/providers/llm_guardrail/test_t_igx_198_engine_errors_block.py tests/unit/model_inference/test_t_igx_198_vision_stub_lab_only.py`
- Regression: `uv run pytest tests/unit/integrations/providers/llm_guardrail tests/unit/model_inference`
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-198-A.md`
- `intergrax/integrations/providers/llm_guardrail/_vendor_opens.py`
- `intergrax/integrations/providers/llm_guardrail/bedrock_guardrails/opens.py`
- `intergrax/integrations/providers/llm_guardrail/bundles/bedrock_guardrails.py`
- `intergrax/integrations/providers/llm_guardrail/bundles/llama_guard.py`
- `intergrax/integrations/providers/llm_guardrail/bundles/nemo_guardrails.py`
- `intergrax/integrations/providers/llm_guardrail/nemo_guardrails/opens.py`
- `intergrax/model_inference/registry/vision_profile.py`
- `tests/unit/integrations/providers/llm_guardrail/test_http_guardrail_smoke.py`
- `tests/unit/integrations/providers/llm_guardrail/test_t_igx_198_engine_errors_block.py`
- `tests/unit/integrations/providers/llm_guardrail/test_t_igx_198_vendor_verdicts.py`
- `tests/unit/model_inference/test_fc3_vision_fail_closed.py`
- `tests/unit/model_inference/test_model_inference_registry.py`
- `tests/unit/model_inference/test_t_igx_198_vision_stub_lab_only.py`
- `tests/unit/model_inference/test_vision_profile.py`

## Out of scope

New vendor integrations, live vendor calls, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 3ffdc8dd965fba34f0bc817c13b07157a40b924e
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
