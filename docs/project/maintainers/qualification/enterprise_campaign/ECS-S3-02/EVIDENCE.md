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

## Fail-closed parse handling (follow-up on PR #1452)

Defect: both collectors (`_collect_imports`, `_collect_sdk_imports`) did `except Exception: return []`, so an
unparseable or undecodable file was treated as clean (fail-open). Fix: a shared `_parse` raises
`UnparseableSource` (only `SyntaxError`, `ValueError`, `UnicodeDecodeError`, `OSError`); the scanners report
`unparseable source (<ErrorClass>: <message>)` with the file path as a violation, so `main()` exits 1.
Red first: the four new tests failed before the fix (4 failed, 15 passed), then passed after it.

## V-GATE

Revision: branch `worktree-agent-ae10760dbdef8f0f3` on top of 6b05dba7c (the fix commit follows it).

| Control | Command / test | Result |
| --- | --- | --- |
| Product run | `python scripts/check_integration_vendor_imports.py` | exit 0 |
| Seeded `ollama` outside sanctioned provider | `test_seeded_import_outside_sanctioned_provider_is_rejected[ollama]` | non-zero (main() != 0) |
| Seeded `anthropic` | same test, `[anthropic]` | non-zero |
| Seeded `google.genai` | same test, `[google.genai]` | non-zero |
| Seeded `mistralai` | same test, `[mistralai]` | non-zero |
| Seeded `cohere` | same test, `[cohere]` | non-zero |
| Syntactically invalid `.py` | `test_unparseable_source_fails_the_gate_and_names_the_file[syntax-SyntaxError]` | non-zero, path and `SyntaxError` named |
| Undecodable bytes | `...[bytes-UnicodeDecodeError]` | non-zero, path and `UnicodeDecodeError` named |
| Collector level | `test_each_collector_reports_unparseable_source[...]` | both collectors raise `UnparseableSource` |
| Captioning provider-neutral | `test_image_loader_has_no_provider_specific_branch`, `test_captioning_goes_through_neutral_adapter_contract` | pass |
| Targeted run | `uv run pytest tests/qualification/enterprise_campaign/s3_02 -q` | exit 0, 19 passed |

V-PROD: the product gate run above exits 0 after the fail-closed change, so every product `.py` under
`intergrax/`, `agents/`, `applications/` parses and decodes.

## Operator merge (C8)

`scripts/maintenance/check_integration_vendor_imports.py` is outside `agent_mergeable` (guard class C8), so this PR
needs an Operator merge; no agent performs it. The Operator should check:

1. The sanctioned list is only `intergrax/llm_adapters/providers/` and the cohere rerank `opens.py`.
2. The exception handling is narrow (the four types in `_parse`) and fail-closed in both collectors.
3. `python scripts/check_integration_vendor_imports.py` exits 0 on the base.
4. The s3_02 tests pass (19) and the seeded controls fail the gate.
5. The PR changes no file other than the gate, its tests and this record.
