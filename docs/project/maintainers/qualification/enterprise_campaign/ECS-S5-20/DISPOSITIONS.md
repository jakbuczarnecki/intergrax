# ECS-S5-20 (WB06) dispositions (DIS)

Evidence: `RUN_MANIFEST.md`, run revision `c9dfa5b8099f029438244fe2e5e69f3c5896cb70`. All dispositions are producer dispositions, pending independent AUD; none is closed here. No product defect was found, so there is no input for COR. No Operator decision was taken.

| Finding | Probe | Oracle met | Disposition |
|---|---|---|---|
| EQOA-A4-025 | P1 | yes (exit 0, 118 passed, 0 skipped) | Met by probe: ambient `os.environ`/`os.getenv` reads under `intergrax/runtime` are classified, none stale; vendor-slug default scan green. Note: per `EC17_EVIDENCE_RUNS.md` the AMBIENT sites are recorded, not removed. The gate evidences classification, not removal; whether that satisfies the finding is for AUD. |
| EQOA-A4-042 | P2 | yes (exit 0, 1 passed) | Met by probe: neutral global-settings defaults. Single test; AUD should judge its breadth. |
| EQOA-A5-002 | P3a, P3b | P3a partly (13 skipped), P3b yes (38 passed, 0 skipped) | Met by probe with extras `llm-gemini` and `llm-langchain-ollama`; the P3a skips were environment only and are resolved by P3b. No blocker. |
