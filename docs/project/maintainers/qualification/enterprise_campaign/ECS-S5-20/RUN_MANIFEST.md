# ECS-S5-20 (WB06) EXE and EVD manifest

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-20 WB06)
Preregistration: `PREREGISTRATION.md`, sha256 `8fe328a2704f66bf9a121e26029c0f1df0a073dc816f134143c3c6301f82f1f1`, committed and pushed in `c9dfa5b8099f029438244fe2e5e69f3c5896cb70` before any probe ran.
Run revision: `c9dfa5b8099f029438244fe2e5e69f3c5896cb70` (parent `2a8cef17bef7222a3e9161e38c066abf2a5febae` = `origin/development` at run start; the DES commit adds only files under this directory, so product and test code equals `2a8cef17b`). `origin/development` had advanced to `3f2dc796e0d253b0ec39c2f52bad8a0e918f0567` when the manifest was written; the AUD/DRV stage decides whether that move invalidates the pin.
Run date 2026-12-10, Windows 11, Python 3.12.11, `uv`, one pytest process at a time, no xdist.
Deviation: P3a and P3b added `-rs` (skip reasons in the report); it changes no test selection.

| Probe | Command | Exit | Result | Output file | Output sha256 |
|---|---|---|---|---|---|
| P1 | `uv run pytest tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -q --tb=line` | 0 | 118 passed, 0 skipped (399 s) | `runs/P1.txt` | 74cc7bf768c774d64854d8ae1536b067f85469544941bcd22b201f3b39d4f5ef |
| P2 | `uv run pytest tests/unit/globals/test_global_settings_neutral_defaults.py -q --tb=line` | 0 | 1 passed | `runs/P2.txt` | 4b5c292f1c5d1b8a55b35a5cbaf582ec92c0a4dbb4679f6aa1d8ced87ffd132d |
| P3a | `uv run pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line -rs` | 0 | 25 passed, 13 skipped (`google.genai`, `langchain_core` absent) | `runs/P3a.txt` | 5a10ab9469edd0b4925908ab22786e90d85cede8ef8e4e07f9c07593d9eba081 |
| P3b | `uv run --extra llm-gemini --extra llm-langchain-ollama pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line -rs` | 0 | 38 passed, 0 skipped | `runs/P3b.txt` | 93b66ddbe94b82e7f85e62e13e4a702f4ca8284ba8e74005833a6040d420a844 |

Exit files `runs/P*.exit` each contain `0` (sha256 `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa`, the digest of "0\n").
