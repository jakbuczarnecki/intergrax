# ECS-S5-42-V2 independent verdict on five cross-cutting rows

Status: FINAL (verifier record). Verified revision: `20d1d3815909e8fdf940003f31c231f9c7b2f31f` (origin/development, branch `ecs-s5-42-v2`).
Specification: `docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-42). Rows: `CROSS_CUTTING_REGISTER.json`.
Method: I wrote none of the reviewed material and fixed nothing. Producer records and PR text were not taken as proof. Every mutation was applied to a working-tree file, run against the named tests, and restored with `git restore` (`git status` clean after each). No product, test, register or governance file is changed by this PR.

## Verdicts

| Row | Verdict |
|---|---|
| DSX-F9 (dimension J evidence contract) | SETTLED WITH RESIDUE |
| TLXV3-NV-4 (tool invocation boundary races) | SETTLED WITH RESIDUE |
| TLXV3-NV-5 (budget, delegated execution, queue, persistence read) | NOT SETTLED as a complete read (partial read, explicit unread list) |
| V5-R5-2 (A4-015, A2-027 blocker texts) | SETTLED WITH RESIDUE |
| S2-F8-P46 (rows 18, 21, 22, 52, 57, 58, 59) | SETTLED WITH RESIDUE (row 52 NOT pinned) |

## 1. DSX-F9

Files: `tests/qualification/dist_scale_x/p5_j_evidence_contract.py` (113 lines), `test_dist_scale_x_l2_evidence_contract_gates.py` (242 lines).

- Register defect: the named test `test_dist_scale_x_l2_evidence_contract_gates.py` does not test the J contract (it covers evidence schema, manifest and catalog digest). The J contract is pinned by `tests/qualification/dist_scale_x/test_dist_scale_x_review_defects.py` (`test_reuse_evidence_anchors_resolve_to_tests_at_their_sha`, `test_p5_j_history_check_is_not_run_when_history_is_missing`).
- Contract: `J_REUSE_EVIDENCE` lines 16-37 (5 entries); `reuse_evidence_violations` lines 51-75 checks `git merge-base --is-ancestor sha HEAD` (55-62), `git show sha:path` (63-72) and a substring `def <name>(` (73). A missing history is a skip labelled "NOT RUN, not a pass" (lines 78-84).
- All five cited SHAs are ancestors of HEAD and the cited test names exist at them; they still exist at HEAD.
- Mutations (test set: contract + the 2 review_defects tests, 8 tests, 8 passed unmutated):

| ID | Mutation in `p5_j_evidence_contract.py` | Outcome |
|---|---|---|
| M1 | ancestor check replaced by `if False:` | SURVIVES (exit 0) |
| M2 | test-name check removed | caught |
| M3 | name matched on `test_name[:3]` | caught |
| M3b | bare substring `test_name in source` instead of `def name(` | SURVIVES |
| M4 | `source.returncode != 0` check removed | SURVIVES (redundant, equivalent in practice) |
| M5 | module path altered | caught |
| M7 | skip guard removed | caught |
| M8a | J-01 SHA swapped to a non-ancestor SHA that holds the test, ancestor check on | caught |
| M8b | same swap, ancestor check off | SURVIVES |

Findings:
- DSX-F9-1 (MEDIUM): rejection of a foreign (non-ancestor) SHA works in the contract (M8a) but no test pins it (M1, M8b survive). A regression would be silent.
- DSX-F9-2 (LOW): the name check is a bare substring (M3b), so a comment or string can satisfy it.
- DSX-F9-3 (LOW): the contract proves a test name existed at a SHA and that the SHA is an ancestor. It does not prove the test still exists unchanged at HEAD or that it passed; "stale" evidence (the test file changed after the SHA) is not rejected.
- DSX-F9-4 (INFO): in a shallow clone the check is skipped, honestly labelled NOT RUN.
Runs: baseline 25 passed (run behind a pipe by mistake, a rule breach; pass count seen, exit not independently read). Mutation runs `uv run pytest <3 files> -x -q`, exit codes in the table (0 = survived, 1 = caught).

## 2. TLXV3-NV-4

Read: `intergrax/runtime/nexus/tools/invoker.py` (`close` ~267-292, `with_idempotency_store` ~296-336, `_drain_and_retire_for_swap` ~337-362, `_submit_physical_attempt` ~1985-2008, `_record_physical_failure_terminal` 1965-1980, `_execute_once` ~2011-2175), all of `intergrax/runtime/resilience/dependency_attempt_execution_boundary.py`, and `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py` (it lives under `agents/`, not `tools/`).
Baseline: 6 test files (swap_drain_failure, boundary drain_idle_predicate, cancel_during_late_failure_branch, boundary suite, tool_life_x_independent_review_defects, dependency_admission): 83 passed, exit 0.

| Interleaving | Pinned by |
|---|---|
| call after completed close / started close (NOT_STARTED) | named tests in the review_defects and dependency_admission files |
| swap racing with calls | `test_swap_racing_with_calls...` (MD caught) |
| failed swap keeps accepted attempts | `test_failed_swap_does_not_cancel_accepted_attempts` |
| swap retires without waiting for pending | MA caught |
| late failure after cancel (#1870) | `test_tool_invoker_cancel_during_late_failure_branch.py` (MH caught) |
| drain idle predicate (M5, #1870) | `test_dependency_attempt_boundary_drain_idle_predicate.py` |
| submit failure releases permit | MM caught |
| `close()` sets admission stopped | MB caught |
| inflight add vs swap pending check window | NOT pinned (MC survives) |
| timeout, never-started cancel (boundary branch) | NOT pinned (MG survives) |
| close timeout cancels queued futures (`cancel_futures`) | NOT pinned (ML survives) |
| `begin_shutdown` in `close()` | not pinned, near-equivalent (MI survives) |
| concurrent `close()` vs `with_idempotency_store` | no test; reading only: replacement shares the boundary, a concurrent close shuts it down |

Defects:
- TLXV3-NV-4-D1 (LOW/MEDIUM, reproduced): `_drain_and_retire_for_swap` iterates `self._inflight_attempts` under `_inflight_lock`, while the future done-callback `discard` runs in the worker thread without that lock. Probe (`sys.setswitchinterval(1e-6)`, 1500 futures): 8 of 60 trials raised `RuntimeError: Set changed size during iteration`. With the default interval, 300 trials: 0. The failure leaves the old invoker intact (safe), but the swap fails spuriously. `close()` copies with `set(...)`.
- D2 (LOW, reading): `boundary._wait_for_detached_releases` is an unbounded `while True`; a leaked attempt record (for example `_schedule_permit_release` raising in `_release_attached` before the `try`) would hang `drain_and_close`. "Close is bounded" holds only for the worker drain.
- D3 (INFO): the no-boundary timeout branch discards a result that completed between timeout and cancel (reported unknown); the boundary branch returns it. Conservative asymmetry.
- D4 (LOW, reading): `catalog_declarative_invoker.py`: `async def invoke` calls the sync `invoke_catalog_tool_request`, which blocks the event loop; `bind_run` mutates the shared `self.binding.user_id`, so concurrent runs share user attribution.
- MM note: with `release_after_submit_failure` removed the test failed but the pytest process hung at exit (non-daemon boundary thread, permit leak). I killed that process (PID 29096) and restored the file.

Mutations table (invoker.py unless noted): MA caught, MB caught, MC SURVIVES, MD caught, MG SURVIVES, MH caught, MI SURVIVES, MK caught, ML SURVIVES, MM caught.

## 3. TLXV3-NV-5

Selection: `git diff --name-only f3ae49ef4170dfcb3452483bccac1096dfdc1bcf 202c4e8b8c16e0e4d6d3c71981e16563f4fe5826` gives 1448 paths, 208 under `intergrax/` (confirms the 208-file set). I filtered those with `grep -iE "budget|delegated_execution|queue|queueing|persistence|checkpoint|compensation|colocated|in_flight|store|stage_approval|postgres"`, giving about 48 candidates. I read at HEAD (20d1d3815), which differs from 202c4e8b.

Read in full: `intergrax/runtime/execution/budget/aggregate_accounting.py`, `sqlite_accounting_store.py`, `owner_accounting_factory.py`, `execution_usage_records.py`, `price_table.py`, `intergrax/applications/_shared/queue_active_work.py`, `intergrax/fastapi_core/execution/adapters/in_flight_adapter.py`, `intergrax/runtime/governance/sqlite_stage_approval_store.py`. Read in part: `intergrax/queueing/providers/document_store/colocated_worker.py` (105-340, 386-426 and the diff), `intergrax/runtime/execution/delegated_execution/service.py` (60-303), `intergrax/background_tasks/active_work.py` (controller only).

Defects:
- QW-1 (MEDIUM, reproduced): `colocated_worker.py:405-418` `_run_loop` has no exception handling around `_drain_if_open`. Probe: `claim_pending` raised once; result `claim_pending calls: 1, consumer thread alive: False, in_flight: 0`. Nothing restarts the thread, so one transient store error silently stops queue consumption. Same for `_settle_exception` raising.
- AA-1 (LOW, reproduced): `aggregate_accounting.py:399-401` `_emit` appends to the log, then applies. `ModelUsage.__post_init__` (line 116) does not reject NaN and `_record_from_payload` (line 359) does `int(u[1])`. With `InMemoryAccountingEventLog` a NaN usage raises after persisting, and a new accounting over that log raises on replay (poison event). The SQLite log refuses NaN before the INSERT (`sqlite_accounting_store.py:71`, `allow_nan=False`), so the durable path is protected. Fractional float tokens truncate silently.
- AA-2 (LOW, reproduced): `reserve` (line 444) checks only reservations; `record_model_call` (line 649) checks records and reservations. Reserving an id already used by a model call was accepted (asymmetric id namespace).
- IF-1 (LOW, reading): `in_flight_adapter.py:56-68` `shutdown()` calls the inner shutdown before marking released and running release callbacks; if the inner shutdown raises, release callbacks never run. It does not stop intake, and release exceptions are swallowed.
- QW-2 (INFO, reading): no lease renewal inside `_drain` (grep for renew/heartbeat found none), so a handler over the 300 s lease can be reclaimed; a `TaskDeliveryMismatchError` `continue` leaves the row RUNNING until the lease.
- Accounting design note (INFO): two processes sharing one SQLite log keep separate in-memory books, so there is no cross-process admission serialization; "durable" means restart-safe, not multi-process-safe.
- Stage approval store (`sqlite_stage_approval_store.py`): a grant is multi-use until expiry or revocation (probe: verify twice both pass; that is the documented contract, not a defect). Self-approval check is exact string equality (`alice` vs `Alice `, probe accepted); LOW. `price_table.py` and the owner factory looked correct and fail-closed. `delegated_execution/service.py` 60-303: no defect found.

Not read (explicit): `delegated_execution/` `continuation_service`, `correlation_*`, `durable_control_service`, `local_provider`, `status_service`, `context_projection`; `contracts/delegated_execution_*`; `service.py` lines 1-60 and 303-end; `provider_invocation_store.py`, `sqlite_provider_invocation_store.py`; `sqlite_trusted_experience_store.py`; the `postgresql/adapter.py` diff; `compensation_queue_store.py`; `checkpoint_store.py`; `sqlite_decision_checkpoint_persistence.py`; `sqlite_idempotency_store.py`; `redis_idempotency_store.py` (redis package not installed); other sqlite/memory stores; `queue_worker_wiring.py`; `unwired_queue_worker_refusal.py`; `human/store.py`; `long_running/store.py`; `experiment_budget.py`; `subprocess/provider.py`; other document_store adapters; budget `consumption.py`, `ledger.py`, `models.py`, `persistence.py`, `policy.py`. About 25 of the ~48 candidates, plus about 160 of the 208 files that did not match my filter, were not read. Verdict is therefore NOT SETTLED as a complete in-depth read; the defects above are new inputs.

## 4. V5-R5-2

Sources: `ECS-S5-27/INDEPENDENT_VERDICT_5.md` line 172 (R5-2) and `ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl` (A4-015 line 15 region, A2-027). Both have `verdict_covers_disposition=False`, as R5-2 says.
- A4-015: the blocker names rows 8 and 46 (`intergrax/runtime/events/store.py:57`, `intergrax/runtime/task_memory/store.py:54`): "an ambient environment variable can redirect strict persistence" absent an explicit path decision (A or B). At HEAD, `resolve_runtime_event_persistence` and `resolve_task_memory_persistence` with `production_mode=True` never read the env variable and raise when neither an implementation nor `db_path` is given (events `store.py` 57-95, task_memory `store.py` 54-90). Only `NexusLoop` (`nexus_loop.py:318,324`) passes the posture; `debug/store.py:79,113`, `observability_wiring.py:82`, `integration_profile_wiring.py:145` and `task_memory_wiring.py:42,51` do not, and still read the env path. The pin `tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py::test_persistence_resolver_callers_without_the_posture_are_a_named_set` (line 307) names exactly that set. The blocker text is TRUE to the code: the resolvers support option B, the non-posture callers keep the ambient path, and the decision is open. Line numbers `:57` and `:54` point to the function head area (the functions start a few lines earlier); minor staleness. The text does not mention that `NexusLoop` already passes the posture; the later "merged since dossier" rows do. I did not re-judge the other 12 class-R rows.
- A2-027: the blocker text (SKILL-X inventory run once at the ECS-S6-01 joint revision, plus Operator confirmation of AF-PKG2-D07, a transcription) is consistent with the record: DW3 result CONFIRMED_SCOPED at `95d52d254` is bound to a different revision, and `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` is cited as the B2 input. I did not run the SKILL-X inventory (it needs the joint revision) and did not check the SKILL-X files. The row stays open; this is not verifiable now.
Residue: the A2-027 inventory, and the A4-015 option decision, are reserved inputs, not verifiable here.

## 5. S2-F8-P46

Numbering: `AFS_W2_08_P46_PROD_DELTA_ROWS` in `tests/qualification/roadmap_replay_x/_afs_w2_08_p46_prod_delta.py` holds 59 tuples (head, path, disposition, evidence); row N is the Nth tuple in module order, 1-based. The register names `test_ec03_prod_delta_disposition.py`; it checks the registration, not the cited behaviour tests, so the cited behaviour test in column 4 is what I mutated.

| Row | Path | Cited test | Mutation | Outcome |
|---|---|---|---|---|
| 18 | `intergrax/runtime/sandbox/unconfigured_manager.py` | `test_uaep_executor_sandbox_manager_posture.py`, `test_uaep_executor_context_assembly_posture.py` | `open_or_create` returns None instead of raising | caught (1 failed) |
| 21 | `intergrax/runtime/nexus/tools/invoker.py` | `test_tool_life_x_p6_terminal_classification_symmetry.py` | cooperative-cancellation branch disabled (`if False`) | caught (1 failed) |
| 22 | `intergrax/runtime/task/root_execution_port.py` | `tests/unit/runtime/task/test_root_execution_port.py` | per-execution nonce fixed | caught (1 failed, 7 passed) |
| 52 | `intergrax/applications/_shared/harness_host_runtime.py` | `test_harness_task_control_wiring.py` | `security_audit_trail=None` forced | SURVIVES (exit 0) |
| 57 | `.../profile_resolution/execution_admission.py` | `test_effective_profile_revision_adoption.py` | predecessor re-pin branch disabled (`if False`) | caught (1 failed) |
| 58 | `intergrax/runtime/resilience/dependency_attempt_execution_boundary.py` | `test_dependency_attempt_execution_boundary.py` | `shutdown_won` forced False in the cancelled-wait path | caught (1 failed) |
| 59 | `applications/poc_template_application/host/factory.py` | `test_harness_task_control_wiring.py` | catalog bootstrap line replaced by `pass` | caught (UnknownIntegrationError 'log') |

Finding S2-F8-P46-D1 (MEDIUM): row 52 evidence does not pin the behaviour. The cited test (3 tests, 3 passed unmutated) has no reference to the security audit trail (grep for `security_audit` in the test: none), and forcing `security_audit_trail=None` leaves it green. The disposition claim "the host composes the durable security audit trail and exposes it" is untested by its cited evidence. Row 52 NOT pinned; the other six are pinned (one mutation each, not exhaustive).
Row 58 note: mutated once; the rest of the boundary suite also caught MA-MM mutations in the row 2 work (shared tests).

## 6. Defect summary

MEDIUM: QW-1 (consumer thread dies), DSX-F9-1 (foreign-SHA rejection unpinned), S2-F8-P46-D1 (row 52 unpinned). LOW/MEDIUM: NV-4-D1 (swap iteration race). LOW: AA-1, AA-2, IF-1, DSX-F9-2, DSX-F9-3, NV-4-D2, NV-4-D4, approver equality. INFO: QW-2, D3, accounting multi-process note.

## 7. Runs

- Row 1 baseline: 3 files, 25 passed, behind a pipe (breach; exit not read directly). Mutations: `uv run pytest <contract + 2 review_defects tests> -x -q`, exit 0 or 1 per table.
- Row 2 baseline: 6 files, 83 passed, exit 0; mutation runs `-x`, exit codes caught = 1.
- Row 3: probes only (`.tmp/probes/p_iter.py`, `p_acct.py`, `p_worker.py`, `p_sa.py`), no pytest.
- Row 5: baseline `test_harness_task_control_wiring.py` 3 passed, exit 0; mutation runs `-x -q` exit 1 (rows 18, 21, 22, 57, 58, 59) and exit 0 (row 52). One extra mutation (a name error in a 12-space `except` clause of the boundary) was meaningless and is not counted.
- Every mutation restored; final `git status` clean.

## 8. Not verified

- All of row 3 listed unread files; the rest of the 208-file set.
- A2-027 SKILL-X inventory at the joint revision; A4-015 other 12 class-R rows.
- Physical or Docker runs, redis (package missing), PostgreSQL adapter behaviour.
- `close()` racing `with_idempotency_store` (reading only); concurrent two-thread `close()` (40 trials, 0 errors, not exhaustive).
- Whether a stale J-contract test fails at HEAD (the contract does not run it).
- Other P46 rows beyond the seven named; behaviour of rows 18-59 beyond one mutation each.
- Another worker edits `tests/qualification/roadmap_replay_x/` elsewhere; I did not compare with their state.
