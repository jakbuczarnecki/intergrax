# EC-25 BLOCKS findings receipt

Mandate: `M-003`. Base revision: `development` after PR #1220. Complements
[EC25_EVIDENCE_RECEIPT.md](EC25_EVIDENCE_RECEIPT.md). It changes no BLOCKS impact and accepts no
limitation; those stay with the Operator.

## Verdicts

| ID | Verdict | Basis |
|---|---|---|
| `EQOA-A1-017` | Open: Operator (label). Product defects named by the audit are fixed. | The roadmap still labels TOOL-LIFE-X `CLOSED — INDEPENDENTLY ACCEPTED`. The `C-1` and `C-2` tests of the HIST-01 audit pass. The `H01-F015` submit-failure guard is present in `RuntimeToolInvoker._execute_once`. This run is not independent exact-SHA evidence. |
| `EQOA-A2-017` | Status snapshot outdated; BLOCKS kept until the Operator changes it. | `PDC_SHA_LADDER.md` records `GLOBAL_AUDITED_SHA` (`PASS_SCOPED`) and `FINAL_CLOSURE_PUBLICATION_SHA` `feaa2a87d` (PR #603). `PDC_INDEPENDENT_AUDIT.md` records `G-01` (HIGH) as `VERIFIED_FIXED`. Documents read; no PDC gate re-run. Update 2026-12-26 (OPD-122): gate re-run at `8c9cbd383e`, not green (3 impact-map tests fail); commands and counts in [ECS-S5-40](./enterprise_campaign/ECS-S5-40/BLOCKS_VERIFICATION_RECORD.md). |
| `EQOA-A3-021` | Confirmed open. No product defect. | All 42 `FRZ-OBS/RPL/SEC/REL/REG` rows of the freeze checklist are `OPEN`. Promotion needs independent evidence (ARCH-FREEZE). |
| `EQOA-A7-005` | Confirmed open. No product defect. | `FRZ-DEBT-01..06` are `OPEN`. `FIND-VBN-PARTIAL` independent acceptance (`PT-VBN`) is recorded as not started. |
| `EQOA-A7-029` | Partly outdated; `OD-ARCH-FREEZE-01` open: Operator. | In `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` the other six decisions are now `COMPLETE`, `EXECUTED`, `SUPERSEDED` or `COMPENSATING` (`OD-ENT-02`: live enforcement not in place). The rows have leading pipes. |

## Defect found during verification and fixed

`import intergrax.runtime.hooks.hook_context` (and the tool invoker) raised `ImportError` in a fresh
interpreter: `hook_context` imports `runtime.events`, whose `platform_families` payload imported
`HookAction` back from `hook_context`. The `H01-F015` test module could not be collected on its own.
`HookAction` now lives in `intergrax/contracts/middleware_hook_action.py`; the runtime import path
still works. Regression test: `tests/unit/runtime/hooks/test_hooks_events_import_order.py`.

## Tests

- `test_tools_side_effect_safety.py` and `test_mcp_catalog_f3_streamable_http_physical_l3.py`
  (`--extra mcp`, before the fix): 42 passed.
- After the fix: `test_hooks_events_import_order.py`,
  `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py` and `test_tool_engine_bootstrap.py`:
  15 passed.
- Whole `tests/unit/runtime/hooks` with the last two modules: 17 passed, 4 failed
  (`test_hook_parity_b06.py` twice: `NexusLoop.handle_task` needs `run_id`;
  `test_tool_and_selection_hooks.py` twice: missing execution identity, beta `inmemory` vector store
  under strict composition). The errors do not involve the moved enum; they were not run on the base
  revision and are not fixed here.

Not run: `KR-11` (owned by ARCH-FREEZE), other known-red rows, qualification gates.
