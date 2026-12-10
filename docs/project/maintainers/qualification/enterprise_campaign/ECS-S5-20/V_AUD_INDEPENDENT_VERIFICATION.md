# ECS-S5-20 (WB06) independent verification (V-AUD)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (block ECS-S5-15 .. ECS-S5-26, ECS-S5-20, stage AUD)
Verifier: independent of the producer run (PR 1491, head `0fb060ce687150a285ff2642f1ed9cef608ab1c8`). Findings re-derived from the original finding text; no product code changed.

## 1. Preregistration integrity

- `PREREGISTRATION.md` read from the PR head: sha256 recomputed `8fe328a2704f66bf9a121e26029c0f1df0a073dc816f134143c3c6301f82f1f1`; equals `PREREGISTRATION.sha256` and the manifest value.
- Ordering: DES commit `c9dfa5b80` (2026-12-10T18:37:57+01:00) precedes the run commit `0fb060ce6` (18:48:18+01:00) that first contains the logs. The run revision is the DES commit; it adds only dossier files, so product and test code equals its parent `2a8cef17b`.
- Caveat: the DES commit was pushed on a producer worktree branch; the "pushed before any probe ran" claim is not provable from commit times alone (commit time is not push time). The hash and commit order are consistent with it.

## 2. Re-run

Detached checkout of `c9dfa5b8099f029438244fe2e5e69f3c5896cb70`, Windows 11, Python 3.12, one pytest process at a time, no xdist.

| Probe | Command | Exit | Result (mine) | Producer |
|---|---|---|---|---|
| P1 | `uv run pytest tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py -q --tb=line` | 0 | 118 passed, 0 skipped | 118 passed |
| P2 | `uv run pytest tests/unit/globals/test_global_settings_neutral_defaults.py -q --tb=line` | 0 | 1 passed | 1 passed |
| P3a | `uv run pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line -rs` | 0 | 25 passed, 13 skipped (`google.genai` x7, `langchain_core` x6) | 25 passed, 13 skipped |
| P3b | `uv run --extra llm-gemini --extra llm-langchain-ollama pytest ... -q --tb=line -rs` | 0 | 38 passed, 0 skipped | 38 passed, 0 skipped |

All exit codes and counts match.

## 3. Deviations

- `-rs` on P3a/P3b: reporting only, changes no selection; counts are identical with it. Benign, recorded.
- P3b extras `llm-gemini`, `llm-langchain-ollama`: the preregistered P3b command already names exactly these extras, so this is not a deviation. They supply `google.genai` and `langchain_core`, the modules whose absence caused every P3a skip. Benign.

## 4. Per-finding verdict

**EQOA-A4-025 (MEDIUM): CONFIRMED_SCOPED.** Original text: the closed-world env scan is bounded by the inventory; about 25 ambient `os.environ`/`getenv` reads in `intergrax/runtime` (interactions, notifications, sandbox, workspace, observability, capacity, events, task_memory) are outside its stated scope. The finding is an evidence deficiency (scope of the scan), not a call to remove reads. The runtime gate now enumerates every `os.environ`/`os.getenv` access under `intergrax/runtime`, requires a classification (e.g. `AMBIENT`) and fails on both unclassified and stale entries, with a scanner self-test for each access form. That closes the "outside the scan" deficiency for the runtime tree: classifying, not removing, satisfies it. Scope limits: (a) the gate covers `intergrax/runtime` only, not other tiers; (b) classification as AMBIENT records that these reads select backends, webhooks or secrets from process env without an argument override; it does not show that each is appropriate or documented. Whether ambient selection is acceptable is a CONFIG-X owner design question, not part of this finding.

**EQOA-A4-042 (LOW): CONFIRMED_SCOPED.** Original text: `intergrax/globals` has no owner and hardcodes Poland-specific import-time defaults (`pl`, `pl-PL`, `pl-PL`, `Europe/Warsaw`) read from `INTERGRAX_DEFAULT_*`, a silent default outside the documented configuration reference. One test is sufficient for the neutrality claim: with the four env vars removed and the module reloaded, `GlobalSettings()` yields `en`, `en-US`, `en-US`, `UTC`; the source (`intergrax/globals/settings.py` lines 35-41) agrees. It is not sufficient for the whole finding. Exact residual: (1) no owner is assigned to `intergrax/globals` (ownership claim untouched by any probe); (2) no probe shows the `INTERGRAX_DEFAULT_*` variables are in the configuration reference; (3) the env-override path is untested (a set variable must win), and no test covers the other 12 importing modules' behaviour with the neutral defaults. All three are documentation or ownership items of LOW severity, routed to COR/CLS as scoped residual rather than defect.

**EQOA-A5-002 (MEDIUM): CONFIRMED.** Original text: Gemini, OpenAI Responses and LangChain Ollama stream paths bypassed the provider guard at the cert SHA; commit `8a9c1f797` routes all streams through it; "not high today". With extras installed, the 38 tests cover the guard (deny before SDK, quota, transport register/close, permit release exactly once including mid-stream failure and early close), the `stream_with_tools` paths of OpenAI Responses and Gemini, and a source gate that every provider stream method goes through `_execute_streaming`, with a negative self-test. Skips in P3a are environmental only and fully resolved by P3b. Out of scope and not evidenced: the finding's note that the resilience part of the repair (N-D3-1) is read as E1; this probe verifies guard routing, not resilience.

## 5. Overall verdict

CONFIRMED_SCOPED. Producer probes reproduce exactly; the producer dispositions hold as stated ("met by probe at run revision"), with the scoped residuals above. No defect found.

## 6. Needs from later stages

- COR: no defect fix required. Optional low-severity items: A4-042 residual (1)-(3) (owner, documentation of `INTERGRAX_DEFAULT_*`, override test); A4-025 limit (a) and the AMBIENT acceptability question if the CONFIG-X owner wants more than classification; A5-002 N-D3-1 resilience is a separate claim.
- DRV: `git diff --stat c9dfa5b80 origin/development` (at `e0707da88`) over probed paths (the four test files, `intergrax/runtime`, `intergrax/globals`, `intergrax/llm_adapters`, `pyproject.toml`) shows product changes: `intergrax/llm_adapters/providers/ollama_adapter.py` (+5, AFS-W3-04 "Ollama stream retry cap", directly on the P3 subject; P3b must be re-run), `intergrax/runtime/architecture/golden_dataset_admission.py` (+24 -2) and `intergrax/runtime/events/schema_guard.py` (+29 -x); no `os.environ`/`getenv` added in `intergrax/runtime` in that diff, so P1 is expected unchanged but should be re-run if DRV requires. The four probed test files and `intergrax/globals` are unchanged, so P2 stands. `intergrax/contracts/evaluation_contracts.py` also changed (not probed).
- CLS: close A5-002 only after DRV re-runs P3b at current development; A4-025 and A4-042 may close as CONFIRMED_SCOPED with the residuals recorded.
