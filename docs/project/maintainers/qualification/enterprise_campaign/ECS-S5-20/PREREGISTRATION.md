# ECS-S5-20 (WB06) preregistration

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (block ECS-S5-15 .. ECS-S5-26)
Area: WB06, configuration and neutrality. Gap class G-IQ. Stage: DES (fixed before EXE).
Run conditions: one `uv run pytest` process at a time, no xdist, `-q --tb=line`, run at current `origin/development`, tracked tree clean.
Prior non-binding reference: `docs/project/maintainers/qualification/EC17_EVIDENCE_RUNS.md` (earlier SHA `aff421fa9`). This run supersedes it for ECS-S5-20.

| Probe | Finding | Command | Oracle (pass condition) |
|---|---|---|---|
| P1 | EQOA-A4-025 | `uv run pytest tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -q --tb=line` | exit 0, 0 failed, 0 errors, 0 skipped: every `os.environ`/`os.getenv` access under `intergrax/runtime` is classified and none stale; vendor-slug default scan is green. Any failure = confirmed defect for COR. |
| P2 | EQOA-A4-042 | `uv run pytest tests/unit/globals/test_global_settings_neutral_defaults.py -q --tb=line` | exit 0, 0 failed, 0 skipped: global settings defaults carry no vendor-specific value. Failure = confirmed defect. |
| P3a | EQOA-A5-002 | `uv run pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line` | exit 0 with 0 skipped = evidenced PASS. Exit 0 with skips: skipped cases are not evidenced (environment). Failure = confirmed defect. |
| P3b | EQOA-A5-002 | `uv run --extra llm-gemini --extra llm-langchain-ollama pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line` | exit 0 and 0 skipped caused by `google.genai` / `langchain_core` absence. Run only if P3a skipped; if the extras cannot be installed the finding gets an exact blocker (missing input, owner). |

Disposition rule (DIS): PASS with oracle met -> disposition "met by probe at run revision, pending independent AUD". Failure -> "confirmed defect, routed to COR" (no fix in this task). Skips or install failure -> exact blocker naming missing input and owner. No Operator decision is taken.
Stages AUD, COR, DRV, CLS: pending, written as stubs; AUD is done by a separate independent verifier on the run revision.
