# ARCH-FREEZE product remainder (2026-12-09)

Read pin: `development` @ `a6de11ff3`. Source: code verification of the open rows in the G2 account,
the 2026-12-05 accounting and PLAN_T-IGX-076-A (three read-only Explore passes, no tests run).
Scope: product functionality only. Out of scope (Operator-reserved or governance-only): W-16 TYP-05
ratchet baseline re-pin (051-G baseline), W-10 retention scope for non-LKW/Legal hosts, ladder rungs,
FRZ promotions, known-red register refresh, independent reviews.

## Packages (disjoint write sets, run in parallel)

- [x] P1 Posture-keyed supply and tool admission: SEC-06/PLG-05 provenance keyed on `wiring_fails_closed(env)` - merged PR #1353 @ 4f59ea9ba
  instead of STRICT (`environment_wiring.py`); PLG-07 runtime `allowed_tools is None` fails closed on
  fail-closed postures (`tool_access_policy.py`, `tool_runtime.py`); TEN-10 LKW tenant authority keyed on
  `wiring_fails_closed` (`local_workspace_application/host/factory.py`); D5 skill-bridge tenant check
  compared against host scope (`skill_bridge_wiring.py`). Red-first tests for each.
- [x] P2 PRD-05 governed serving entrypoint: legal and research hosts serve through the hosted runtime - merged PR #1351 @ 4e0307e3e
  (pattern of `local_workspace_application/hosting/runtime.py`) instead of direct `uvicorn.run`;
  census allowlist in `test_wb_serving_bind_defaults.py` shrinks accordingly and is green.
- [x] P3 Worker topology and side-effect guard: B7 worker opens its own ledger and a durable skill pin - merged PR #1352 @ be9a09d79
  store (`queue_worker_wiring.py`, `worker_bootstrap.py`); B2 test for in-memory CAS store refusal;
  F3 runtime guard so a handler declared without external side effects cannot perform egress
  (`queueing/worker/execution.py`, `registry.py`).
- [!] P4 W-12/KR-13 AI incident investigation scenario: fix `platform.nexus_loop` access in - PR #1354 @ 6832f4d80 green locally (333 passed, 9 skipped) - review FAIL @ 6832f4d80 (B1 whole-graph rerun, B2 rerun outcome unchecked, B3 revision state not in Decision System) - waiting: executor igx-implementer fixes, then re-review, then Operator merge
  `platform_proofs/scenarios/ai_incident_investigation/application/scenario.py`, diagnose and fix
  `incident_terminal_state_not_accepted`; suite `tests/unit/platform_proofs/scenarios/ai_incident_investigation/` green.
- [x] P6 Legal registry trust admission: `test_build_legal_registry_materializes_default_agent` fails NOT_COMPOSED on development (post-#1342); compose revision trust admission in the legal registry/fixture; also `test_sandbox_code_exec_and_list_operations` (execution_environment_authority_unavailable, pre-existing) - merged PR #1355 @ ffc97e52c
- [x] P7 Pre-existing red: `test_environment_wiring_without_llm_selection_does_not_materialize_adapter` fails on development ("OTLP export requires non-empty otlp_export_endpoint"); PR #1356 (+3 sibling environment_* reds) - merged @ 62d5e9b24
- [!] P5 Merge P1-P4 via `igx_gov merge`; record outcome. - waiting: executors P1-P4 (P1-P3 merged; P4 open) - waiting: Operator merge of #1354
