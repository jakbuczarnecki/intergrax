# ECS-S4-02 TRACE-X residual disposition - independent audit report (V-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S4-02; contracts C-AUD, C-DSP).
Legacy refs: EC-22, EC-P-21 (TRACE-X part), EQOA-A1-010.

## 1. Revision and scope

- Audited revision: `a3ca484201a870039925a07d756c21c3fc34400a` (tree `e49a518328a4ce5de3cec26b458fc97cd7800cd3`), an ancestor of `origin/development` at the time of the audit (`git merge-base --is-ancestor HEAD origin/development` exit 0; `origin/development` was `e01fa8458`). `git diff --name-only a3ca48420 origin/development` lists no path under `intergrax/`, `agents/` or `applications/` and none matching `trace_x`, `TRACE_X`, `integrations` or `intent`, so the audited code, tests and lock documents are identical on `e01fa8458`.
- Scope: the two OPEN RESIDUAL - READY FOR AUDIT rows of `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (EQOA-A1-010):
  - `TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1` (row A)
  - `TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1` (row B)
- Method: located the claimed change and its evidence, bound it to the revision, reran the cited TRACE-X tests by explicit path, compared each claim with code and tests.
- No product code, test code or trace mechanism was changed or added (I-3). The only change of this audit is this report directory.

## 2. Independence statement (Q2)

The auditor did not author or review any of the audited work: the lock documents (`5f348257e`, `215f82f85`, `fcfd59e37`, `62d4331c6`), the implementing changes (#1089 `163da2ce0`, #1357 `846e7fa1b`, #1381), the EC21/EC22 evidence receipt, or the EC-Q1 verification receipt. The auditor is a fresh agent session with no prior role in TRACE-X. The prior receipts were read as evidence, not as acceptance (Q5): every result below is a rerun on the audited revision.

## 3. Run records (Q5, V-RUN)

Environment: Windows 11, Python 3.12.11, `uv run pytest -q`, no xdist, one run per package, junit XML under `.tmp/session/s4-02/` (not committed). Recorded with `igx_goal test-claim` and `test-record` (goal `enterprise-campaign`, epoch 1). Exit codes are the real pytest process exit codes.

Run 1, package `tests/qualification` (exit 0, 75 passed, 0 skipped):
`uv run pytest -q` on
- `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r1_r1_r1_r1_r1_r1_binding_target_intent_architecture_gates.py`
- `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r1_r1_r1_r1_r1_r1_r1_final_reconciliation_gates.py`
- `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r2_configured_negative_e2e.py`
- `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r2_implementation_gates.py`
- `tests/qualification/trace_x/test_trace_x_p5_r2_p3_r2_no_bypass_gates.py`
- `tests/qualification/trace_x/test_trace_x_p5_r2_p4_r1_r1_r1_r1_r1_r1_ambiguous_pin_outcome_architecture_gates.py`

Run 2, package `tests/unit` (exit 0, 156 passed, 3 skipped), `uv run pytest -q -rs` on
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p4_pin_concurrent_writers.py`
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p4_r1_r1_r1_r1_r1_r1_pin_ambiguous_outcome_contract.py`
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p4_r2_r1_integrity_matrix.py`
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p4_r2_r1_production_requirement_wiring.py`
- `tests/unit/applications/integrations/test_trace_x_p5_r2_p2_persistence.py`
- `tests/unit/runtime/events/test_event_id_persistence_semantics.py`
- `tests/unit/contracts/test_execution_integration_configuration_provenance.py`
- `tests/unit/runtime/execution/test_trace_x_p5_r2_p4_r2_requirement_spine.py`
- `tests/unit/runtime/observability/reconstruction/test_trace_x_p5_r2_p4_integration_configuration_provenance.py`
- `tests/unit/tools/test_marketplace_configured_execution_target_correlation_handler.py`
- `tests/unit/tools/test_marketplace_tool_execution_intent_v1_projection.py`
- `tests/unit/integrations/test_trace_x_p5_r2_p3_configured_relational_execution.py`

The 3 skips are all `redis package not installed` (environment): the contract test `test_ambiguous_pin_docker_backed_write_recovery` and two real-Redis cases in `test_trace_x_p5_r2_p4_r2_r1_production_requirement_wiring.py` (lines 444, 510). They are not counted as passes. The unit-package session gate for the P4 integrity matrix (`tests/unit/conftest.py`) was satisfied because the full matrix module set was selected (exit 0).

## 4. Row A - `TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1` (target compatibility and intent identity)

Source: `TRACE_X_P5_R2_P3_R1_R1_R1_R1_R1_R1_R1_TARGET_COMPATIBILITY_AND_INTENT_IDENTITY_FINAL_RECONCILIATION.md`, START_HEAD `5f348257e`, production delta 0 (docs and gates only). The behaviour the lock specifies was later implemented by the accepted successors TRACE-X-P5-R2-P3-R2 and P3-R2-R1 and the #1089 projection tests.

| Claim in the lock | Code and test evidence at the audited revision | Result |
|---|---|---|
| Target is runtime handoff only; no target v1 reader, mapper or fallback (s3-s5) | `intergrax/contracts/capability_qualification/qualified_capability_binding.py:30,79` defines schema `qualified_capability_execution_target.v2` only; grep for `execution_target.v1` in `intergrax/` returns 0 hits; gates q04-q08 pass | Holds |
| Routing is by `execution_handler_id` only (s5) | `execution_bound_capability_execution_runtime_delegate.py:50`, `qualified_capability_execution_runtime_delegate.py:58` resolve by `request.execution_target.execution_handler_id`; handler rejects a foreign id (`marketplace_qualified_capability_execution_handler.py:116`) | Holds |
| Deterministic opaque configured target reference, no UUID, no capability identity in the string (s6) | `intergrax/tools/marketplace_tool_execution_routing.py:28-42`: `marketplace-configured-tool:v1:` + SHA-256 of the binding operation id; gate q11 and `test_marketplace_configured_execution_target_correlation_handler.py` pass | Holds |
| `capability_identity` stored exactly once on the common intent; provenance thin and without identity (s7-s11) | `intergrax/contracts/tools/marketplace_tool_execution_intent.py`: `MarketplaceToolExecutionIntent.capability_identity` once; `Uca...` and `Configured...Provenance` carry no `CapabilityIdentityKey`; `extra="forbid"`, closed discriminated union; gates q09, q10 pass | Holds |
| One intent repository with bounded UCA-only v1 read to v2 projection (s12) | `intergrax/tools/qualified_marketplace_tool_execution_intent_repository.py:65-154` (`_project_v1_uca_intent_to_v2`, fails closed without the staged release); `test_marketplace_tool_execution_intent_v1_projection.py` (3 tests incl. 2 fail-closed negatives) pass; gate q13 passes | Holds |
| New semantic mechanism = 0 (s1, s16) | No new mechanism found: one handler registry, one repository, one target model | Holds |

Findings:
- A-F1 (LOW, documentation): the lock header still states `P5-GAP-04 IMPLEMENTATION IN PROGRESS` and s14 describes the delta as "future", while the delta is implemented. The lock is a historical record and must not be rewritten (Q1); the roadmap row status is where the disposition should be published.
- A-F2 (LOW, open question, no defect): `ConfiguredMarketplaceToolExecutionProvenance.configuration_adoption_identity` exists although s11 allows it "only if durable intent truly requires it". No test or document shows that necessity (the EC21/EC22 receipt left this undetermined). It is a typed, non-secret correlation string, not a second capability identity, so no invariant is broken. Owner action: confirm the need or record it as accepted.
- A-F3 (INFO): `execution_target_correlation` on the intent and the target reference are derived by the same digest function (`marketplace_tool_execution_routing.py:45-49`). This is consistent with s6 (one derivation) and not a duplicate mechanism.

Verdict row A: ACCEPTED. All checked claims hold at `a3ca48420`; 42 P3-family gate and handler tests and the 3 projection tests pass, no skips. No red test path is needed.
Disposition (1.8): justified no-action for the lock itself; its specified behaviour is delivered by P3-R2 / P3-R2-R1 (supersession by lineage). No new work, no new trace mechanism.

## 5. Row B - `TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1` (ambiguous pin outcome, staging timestamp)

Source: `TRACE_X_P5_R2_P4_R1_R1_R1_R1_R1_R1_AMBIGUOUS_PIN_OUTCOME_STAGING_TIMESTAMP_SEMANTICS.md`, FINAL_COMMIT `fcfd59e37`, production delta 0 in the lock. The lock described a design; the code that realises it landed later in #1089 (`163da2ce0`) and #1357 (`846e7fa1b`). The EC21/EC22 receipt recorded that the row was not met on its base revision; the audit therefore checked the current code, not the lock's own commit.

| Claim in the lock | Code and test evidence at the audited revision | Result |
|---|---|---|
| Reconcile-before-pin: read the row first; if present reuse stored staging; never submit a fresh local candidate against a stored row (s7, s10) | `intergrax/integrations/execution_integration_configuration_pin_reconciliation.py:33-98` (`reconcile_requirement_recovery_staging_for_pin`, `pin_with_reconcile`); wired in production at `execution_bound_integration_resolution.py:211`; contract tests 1, 2, 5, 6 pass | Holds |
| Semantic mismatch is `CONFLICT`; divergent staging on an explicit `pin` is `CONFLICT`; identical replay is idempotent (s8, s10) | `persistence.py:684-692` `_assert_idempotent_pin_record_or_conflict` on KV (`:720-771`), DocumentStore (`:895-932`) and in-memory (`:1153-1179`) stores; contract tests 3, 4, 5 pass | Holds |
| New candidate only when no row exists; candidate not rebuilt when a row exists (s4) | Candidate is a callable evaluated after the read (`reconcile...:70`); `active_execution_requirement_recovery_staging.py:43-77` captures identity now and builds on call; `test_candidate_staging_is_derived_after_the_store_read` and `test_candidate_staging_not_built_when_row_exists` pass. This closes the "built before the store read" deviation the EC21/EC22 receipt left open. | Holds |
| Timestamp field is `requirement_boundary_prepared_at`, tz-aware UTC, not "pin-success" (s5) | `pin_record.py:32,61-65` (tz-aware check), `persistence.py:229,256-261` (write and decode use the new key only), `active_execution_requirement_recovery_staging.py:71`; no `requirement_boundary_recorded_at` in `intergrax/` | Holds |
| Concurrent first writers: one CAS winner, loser reconciles to winner staging; no last-write-wins (s9) | `test_interleaved_writers_do_not_lose_the_first_update` (index CAS loop `persistence.py:594-636`) and contract test 3 pass. This closes the "no test interleaves concurrent writers" gap of the receipt. | Holds |
| Crash between index write and subject row must not block the retry (receipt: not met on base) | `persistence.py:742-754` writes the index, then CAS on the row; reconcile reads the subject row (`read_pin_record`), not the index; `test_kv_provenance_crash_after_index_is_repaired_by_reconciled_retry` and `..._fails_closed_then_repair` pass. Bulk readers (`read_pin_records`, `read_all`) fail closed with `CORRUPT_RECORD` on an orphan index entry until the retry repairs it: this is tested and intentional. | Holds |
| No second durable staging store (s4, s13) | contract test 7 (static gate) and the architecture gates pass | Holds |
| Adapter parity KV, DocumentStore, in-memory (s13) | contract and persistence tests run against the in-memory and KV/DocumentStore fixtures and pass; the real Redis variants did not run (see B-F1) | Holds, with the redis exception |

Findings:
- B-F1 (MEDIUM, evidence gap, not a defect): 3 tests need the `redis` package and were skipped, including `test_ambiguous_pin_docker_backed_write_recovery` (lock s14 item 8). The real-Redis durability of the ambiguous-write recovery is unverified in this environment. Not converted into a pass. Unblock: a qualification environment with `redis` and a reachable Redis (D-4 territory: no Docker or new vendor in this task). Owner: ARCH-FREEZE or the S5 qualification campaign.
- B-F2 (LOW, documentation): the lock s14 says the contract tests "skip until extended pin API lands"; they now run and pass. The lock also still says P4 chain BLOCKED. Historical record, not to be rewritten (Q1); the roadmap row is the place for status.
- B-F3 (LOW): the lock s5 allows decoding the legacy `requirement_boundary_recorded_at` key only under an explicit migration lock; none exists and decode (`persistence.py:256`) requires the new key. Rows written under the old key would raise `TypeError` on decode. No evidence that such durable rows exist; recorded as an accepted default of the lock.

Verdict row B: ACCEPTED SCOPED (PASS_SCOPED) at `a3ca48420`, limited to the named gate tests and the non-Redis stores; the Redis variants remain unverified (B-F1). No red test path is needed: no defect was found.
Disposition (1.8): completed requalification (independent rerun on an exact revision). The Redis caveat is an exact blocker for the Redis-only sub-claim and is not counted as a pass.

## 6. Disposition table (C-DSP, V-DSP)

| Item | Verdict | Disposition | Severity of findings | Revision |
|---|---|---|---|---|
| `TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1` | ACCEPTED | justified no-action / supersession by P3-R2 and P3-R2-R1 (behaviour delivered and gated) | LOW (A-F1, A-F2), INFO (A-F3) | `a3ca48420` |
| `TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1` | ACCEPTED SCOPED (PASS_SCOPED) | completed requalification; Redis variants blocked on environment | MEDIUM (B-F1), LOW (B-F2, B-F3) | `a3ca48420` |

2 rows in, 2 rows dispositioned, 0 unaccounted, 0 double. EQOA-A1-010 refers to exactly these two rows, so it is covered by the same two dispositions.

## 7. Limits and follow-ups (not taken by this audit)

- Signed closure of the roadmap rows (EQOA-A1-010: "until explicit signed closure publication or supersession with SHA") and the ARCH-FREEZE counters are owned by the roadmap owner and the deciding authority (I-8). This audit supplies the independent disposition and the revision; it does not edit the roadmap, the lock documents or any counter. The qualification gate q14 asserts that the roadmap still names the row A lock, the parent row and the text `BLOCKED / SUPERSEDED BY CHILD`, so a roadmap status edit must keep that gate green (or update it) by its owner.
- FRZ-TRC-11 stays OPEN until the owner publishes closure; this report does not change it.
- Held-path rule (I-6): no product path was touched.
