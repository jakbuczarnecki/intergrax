# ECS-S3-02 Vendor SDK boundary residue - evidence record

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md
Baseline revision: a3ca484201a870039925a07d756c21c3fc34400a (development). Gap class G-DEF.

## Delivered

1. Gate: `scripts/maintenance/check_integration_vendor_imports.py` (entry shim `scripts/check_integration_vendor_imports.py`)
   gained `scan_llm_sdk_boundary`, covering `ollama`, `anthropic`, `google.genai`, `mistralai`, `cohere`
   across `intergrax/`, `agents/`, `applications/`. Sanctioned: `intergrax/llm_adapters/providers/**` and the
   cohere rerank `opens.py`. Handles `import x`, `from x import y` and `from google import genai`.
   The gate was extended, not duplicated (one owner, I-3); no new vendor.
2. Image loader: `intergrax/multimedia/image_smart_loader.py` already captions only through
   `resolve_image_captioner(...).describe_image(...)` (delivered earlier by T-IGX-209-A, #1044). At this baseline no
   provider-specific branch exists, so a red-first run is not possible; the finding is a stale baseline. A guard test
   (AST scan for provider tokens) and a vendor-neutral adapter test now pin the state. No product edit was needed.

## Commands and results

- `python scripts/check_integration_vendor_imports.py` -> exit 0 ("OK: no vendor imports outside approved boundary modules.")
- `uv run pytest tests/qualification/enterprise_campaign/s3_02 tests/unit/integrations/test_vendor_import_governance.py tests/unit/multimedia/test_image_smart_loader.py -q` -> exit 0, 26 passed
- Negative controls (one per SDK, `test_seeded_import_outside_sanctioned_provider_is_rejected[...]`): seeded import
  makes `scan_llm_sdk_boundary` report it and `main()` return non-zero; sanctioned-path seeds are accepted.

## EQOA-A4-018 disposition

Delivered fix: captioning goes through the adapter contract with no provider branch (loader unchanged here, state
proven by tests), and the ban gate now covers all five SDKs with negative controls.
