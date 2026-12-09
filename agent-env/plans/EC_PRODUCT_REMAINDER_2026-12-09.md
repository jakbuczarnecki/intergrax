# Enterprise Campaign product remainder (2026-12-09)

Read pin: `development` @ `62d5e9b24`. Source: three read-only code verification passes against
`ENTERPRISE_CAMPAIGN_ROADMAP.md` rows EC-05..EC-25 and the latest EC receipts. Product functionality only.
Already done in code (no work): EC-10, EC-13, EC-20 (tests present), EC-21 Q1-Q15 code.
Excluded: KR-13 (ARCH-FREEZE P4, PR #1354 in flight), Operator-blocked A4-031/A4-027/A8-020/A4-039/A4-047,
ARCH-FREEZE-reserved A4-040/WL-K1-B-04, independent acceptances, governance/document settlement.

## Packages (disjoint write sets, run in parallel)

- [x] E1 (Operator-merged PR #1361 @ 75128ba94; 1007 passed) EC-06/EC-07 post-run governance fail-closed: reject configured history thresholds
  (`step_spike_ratio`, `tool_drop_ratio`, `llm_spike_ratio`) and `fail_on_answer_change` at composition
  (`post_run_governance_binding.py` `_unsupported_rules`); strict composition requires `block_on_breach=True`
  when any threshold is set; record "no thresholds configured" in the composition evidence/log; Nexus loop run
  record `started_at` = real start; tests: UAEP agent BLOCK -> terminal failure, foreign tenant with real SQLite
  stores fails before metrics read/save, history window == 20, each new rejection negative; fix copy-pasted
  STATE-X `evidence` text of the replay-store classification.
- [x] E2 (merged PR #1359 @ 58e35789d; notify precedence lives in scheduler only) Scheduler residuals (EC-17 WL-K1-A-05, EC-21): SQLite and PostgreSQL schedule stores implement
  `UncertainScheduleSource` (`uncertain_reconciler.py`); task `notify_channel` wins over the host-resolved
  notification adapter; lower-level scheduler wiring accepts an adapter; direct idempotency test (same
  occurrence/resume token scheduled twice runs once).
- [x] E3 (merged PR #1360 @ 30426dae7) Active-work wiring (EC-17 WL-K1-A-07): wire `BackgroundActiveWorkController` into product hosts via
  `QueueWorkerWiring.active_work_sources`; tests prove a host composes it.
- [x] E4 Gates and layering (merged PR #1358 @ 56e331e5f; EBH-4-R1 gate already green, no product change) (EC-11, EC-21c): vendor-SDK gate scans only git-tracked files (no gitignored
  `docker/runtime-context` copies); fix production Nexus imports outside EE flagged by
  `test_ebh_4_r1_production_nexus_imports_outside_ee_are_zero` (`memory_builtin_qualification.py`,
  `intergrax/runtime/task/worker_bootstrap.py`) so that gate is green.
- [x] E5 (merged PR #1357 @ 846e7fa1b; staging deferred after read incl. production binding) EC-22 TRACE-X P4 residual: KV store builds candidate staging after the store read; test interleaving
  concurrent writers.
- [x] E6 (E1-E5 merged) Merge E1-E5 via `igx_gov merge`; record outcome here.
