# IIAC Session B audit - ARCH-FREEZE RB-2 round g9

| Field | Value |
|---|---|
| Role | independent-quality-auditor (Session B) |
| auditor_session_id | `a72fedbe2adc2de34` |
| Audited commit | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Audited tree | `94974dc4f2505c42326b859f217c6225c450f12a` |
| Previous audited G (g8) | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Replay head | `924360fe6139d3e9dbb49d865108dfbc734cca14` (differs from the audited commit under `docs/` only) |
| Pin state | G2 pinned by the delegate under OD-AF-51 (record OD-AF-99); not ratified by the Operator; merged to `development` as `7f6de042208e7b643574bd4dbd73933fe78269f2` |
| Policy | IIAC-2026-11-05.1 (IIAC-GOV-1) |
| Verdict | **PASS** (current, section 13; Session B only, not certification). Earlier: FAIL after the first and second replays (sections 6 and 11), CONDITIONAL after the segments (section 12) |

## 1. Authority and independence

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (1.8a, 1.8b phase C, AFS-W4-02). Scope of this session: step 11 of `FINAL_CERTIFICATION_RUNBOOK_G9.md` only.

The auditor is a sub-agent launched by the orchestrator session, in its own worktree. It did not write the audited product change, is not the certifier and is not the activation delegate. Assurance level is `process_enforced`: the launching session also coordinates the campaign, and commits carry no session ids, so independence cannot be proven from the repository. The implementation session recorded in PR 2357 and PR 2361 is `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`.

The launching brief states that the Operator consented on 2026-12-28 to exactly one targeted local replay, to be recorded as OD-AF-100. That record is not in the repository at the replay head; the consent is relayed and was not verified by the auditor.

Deviation from the brief and from `test_matrix.txt`: `IGX_OPERATOR_HEAVY_TESTS=1` was not set. The repository guard does not let an agent set Operator-mode variables. All 41 targets are test files, which `testing_support/pytest_admission.py::heavy_run_reason` admits without the variable (only directory targets count as multi-area). The file list and the other options are those of the matrix.

## 2. Scope and method

Only the changed scope (spec 1.8a rule 2). The write set is every held-path file changed between the two G2 pins, listed in `audit_scope.json`: 55 files, +957/-140 (intergrax 39, applications 16; 5 added, 50 modified, none deleted or renamed). `scripts/`, `agents/`, `.github/`, `pyproject.toml` and `uv.lock` do not differ.

Reading method: the net diff `75879377..4d605cc0` over `intergrax` and `applications` was read line by line (product files first, then the application test files), followed by targeted searches and partial reads of unchanged callers, factories and tool services. The reading is of the net diff, not commit by commit. Unchanged code was read only where a lead required it.

## 3. Commit by commit

14 non-merge commits touch held paths. The table lists them with the change each one delivers; the judgment is made on the net diff, so "holds" refers to the state at the audited commit, not to each intermediate commit.

| # | Commit | Files | Subject | Effect in the net diff | Holds / weakens |
|---|---|---|---|---|---|
| 1 | d02f5d3acc | 9 | bind RAG tool tenant to the run tenant (fail-closed) | RAG handlers take the tenant from the run | holds |
| 2 | 7be44796b8 | 7 | refuse wired-store tools and job-key reuse across tenants | foreign tenant refused before the store | holds |
| 3 | ab2b225b47 | 7 | bind message bus, interaction, notify and trajectory tools to the run tenant | `RunTenantBoundToolHandler`: input may only repeat the run tenant | holds |
| 4 | 56fc54fb5c | 2 | refuse tool calls of a run whose tenant differs from the wiring tenant | invoker check on both call paths | holds; inactive without a wired tenant (F-G9-03) |
| 5 | b3eacb8fcc | 6 | tenant-bind records, vector store, SQL, graph, document and codecraft tools | run tenant replaces or is checked against the input | holds |
| 6 | f7cb7cc146 | 1 | serve cloud task status and result only for a recorded tenant owner | owner check before the result cache | holds, fail closed (F-G9-05) |
| 7 | af309f5fe4 | 3 | bind Celery by-id operations to the tenant task index | status, result and cancel need an index entry | holds, fail closed (F-G9-05) |
| 8 | 1d22698ff1 | 18 | one host serves one tenant (M1, M2) | host tenant admission in hosts and routers | holds for hosts that name a tenant |
| 9 | a1c5cb6d0f | 11 | bind the host tenant in the host layer, outside the execution core | `TenantBoundHostTaskExecution` | holds: the 25 parent fields are all carried over |
| 10 | 2ff335eab4 | 19 | gate self-composed worker runs, application-owned tools, contractor hosts and /runs admission on the host tenant | workers pass the bound execution; registry copies keep the wiring tenant | holds |
| 11 | 899f4ec6b6 | 2 | gate a keyless strict contractor host on its composed host tenant | keyless strict host is gated | holds |
| 12 | 4998e71681 | 1 | serve same-instance cloud task status from the recorded owner when no store is composed | same-instance owner record used | holds |
| 13 | 770a679a04 | 6 | fail closed in the vector store gate, exercise the real host binding in tests | missing run tenant refused | holds |
| 14 | fc9a64f51b | 1 | gate vector store health and collection listing on the run tenant | both operations gated | holds |

## 4. Security, boundaries, gates

- `TenantBoundHostTaskExecution` (`intergrax/runtime/task/host_tenant_gate.py`) overrides `execute` only; `with_skill_pinning_store` uses `dataclasses.replace`, which keeps the bound class and tenant.
- The 12 added `noqa` lines were judged: 11 are lint or formatting suppressions in product files (`celery_task_queue.py` 5, `tools/registry/runtime.py` 4, `records/handlers.py` 1, `application_owned_tool_conformance.py` 1) and one is `F401` on a fixture import in `test_lkw_host_tenant_gate.py`. None suppresses a security check or changes behaviour.
- One added `pytest.skip` (POSIX-only) in `tests/qualification/prod_q/test_prod_q_p0_integrity.py`. No test file was deleted.
- Test changes under `applications/*/tests` follow the one-tenant rule: the legal test now expects 403 for a second tenant where it expected 201 before. This is the intended behaviour change, not a weakened assertion.
- FRZ-SEC-06: none of the 55 held paths is under `intergrax/core/plugins`.

## 5. Evidence consumed

The diff, the files named here, `audit_scope.json`, `test_matrix.txt`, the g8 round files (as the model only) and the replay of section 6. `PT_Q02_W4_01_REPORT_DRAFT_G9_4d605cc0.md` is a draft without a verdict and was not used as evidence; runbook step 10 (PT-Q02) was therefore not complete when this audit was written. No g8 result is carried forward.

## 6. Test matrix

One run of the 41 files of `test_matrix.txt` at replay head `924360fe6139d3e9dbb49d865108dfbc734cca14`, sequential, under `igx_bounded` with a 2400 s limit (the limit named in the brief). It was not repeated.

| Item | Value |
|---|---|
| Started / ended (UTC) | 2026-12-28T05:49:21Z / 2026-12-28T06:29:21Z |
| Duration | 2400.5 s |
| State / exit code | timeout / 124 |
| Results printed | 658: 654 passed, 1 failed, 3 skipped |
| Not reported | about 465 of about 1121-1129 tests (total derived from the printed percentages) |
| Summary line, failure traceback, JUnit | none: the run was stopped before pytest wrote them |

The failure is result number 222 in the progress output (line 4, sixth character). Its test name was not established: quiet output names no test, no JUnit file exists, and a second pytest run was not permitted. It is not classified as new, pre-existing or environmental. The first skip is at position 69; the other two are at 267 and 271.

The progress output and the log path are recorded in `test_matrix.txt`. The 394 s plus 154 s measured for the IIAC replay at G7 did not bound this run: the added changed-scope files include large parametrized suites, and the 2400 s limit was too small for the list.

## 7. Findings

Machine-readable form: `IIAC_ARCH_FREEZE_RB2_G9_SESSION_B_FINDINGS.json`. Counts: BLOCKER 0, CRITICAL 0, MAJOR 2, MINOR 2, INFO 1.

| Id | Severity | Finding | Location |
|---|---|---|---|
| F-G9-01 | MAJOR | The Session B replay is incomplete (timeout, exit 124), so the replay condition is not met at this G2. | `.tmp/proof/rb2-g9/rb2-g9-replay.log` |
| F-G9-02 | MAJOR | One test failed (result 222) and is not identified or classified. | `.tmp/proof/rb2-g9/rb2-g9-replay.log:4` |
| F-G9-03 | MINOR | A host that names no tenant has neither the execution gate nor the tool gate: both skip on an empty tenant. Hosts composed without a `tenant_id` argument accept tasks of any tenant. The unauthenticated non-strict mode of the governed contractor is the disclosed case of the same rule. | `intergrax/runtime/task/host_tenant_gate.py:33`; `intergrax/runtime/nexus/tools/invoker.py:685-687`; `intergrax/applications/_shared/harness_host_runtime.py:857-861`; `applications/intergrax_assistant_application/host/factory.py:64`; `applications/poc_template_application/host/factory.py:62`; `intergrax/applications/harness/app.py:170` |
| F-G9-04 | MINOR | Outside the delta (unchanged since g8): the cost budget tool reads tenant-scope decisions for the tenant named in the tool input, and the feature flag tool passes that tenant to the backend. Neither is bound to the run tenant; the new invoker check compares run and wiring tenant only. | `intergrax/tools/providers/cost/service.py:42-46`; `intergrax/tools/providers/platform/service.py:103-107` |
| F-G9-05 | INFO | Fail-closed availability limit: cloud queue status and result are refused across instances and restarts without a store, and Celery by-id operations are refused without a KV store (disclosed in OD-AF-99). | `intergrax/integrations/_shared/cloud_task_queue.py:79-80`; `intergrax/queueing/providers/celery/celery_task_queue.py` |

By reading, no defect was found that lets a tenant pass a gate the delta adds on a host that names its tenant. That is a reading result, not a test result.

## 8. Points stated open in OD-AF-99

| Point | Session B position |
|---|---|
| Cloud queue status and result refused across instances, processes and restarts without a store | confirmed by reading; fail closed (F-G9-05) |
| Celery by-id paths refused without a KV store | confirmed by reading; fail closed (F-G9-05) |
| Unauthenticated non-strict local mode of the governed contractor not gated | confirmed by reading (F-G9-03) |
| `document_parser.py` COMPAT-X entry pending; OD-AF-90 and OD-AF-93 hits | not examined beyond the source-path read allowlist of the document handlers |
| 56 replay-X rows PENDING VERIFICATION | not examined |
| Only full CI run of the package red (run 52156543680 at `82c0e98eeb`) | not examined; no CI was dispatched |
| No row auditor has read the held delta (OD-AF-51 point 5) | unchanged by this audit, which is not the row audit (runbook step 9) |

## 9. Not verified and limits

- Reading covers the net held-path diff; intermediate commit states were not audited.
- The tool invocation paths outside `invoker.py` (for example the MCP server engine) were not traced end to end.
- Whether every strict application host refuses to start without a tenant was checked for the Research host only.
- Scaffold templates that compose a host were not examined.
- No behaviour was exercised beyond the single replay. No CI, no other pytest run, no `verify_iiac_policy_activation` run.
- No certifier record, no session manifest and no change to `IIAC_POLICY_ACTIVATION_RECORD.json`.

## 10. Addendum 2026-12-28 (Session B, same auditor)

Added after review of PR 2368 at `43f4f93a27`. The text above is kept as written, apart from six corrected finding citations (section 3, commits 4, 6 and 7; section 8, cloud queue, Celery and contractor rows). The verdict stays **FAIL**.

Identification by collection only: the matrix command was run with `--collect-only -q`, a separate `--basetemp` and no `--junitxml`. No test was executed. Output: `.tmp/proof/rb2-g9/collect.txt` (not committed).

- Collected: 1124 tests.
- Result 222 (F-G9-02): `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py::test_host_execution_serves_only_the_host_tenant`. The position is derived from collection order, which matches the three skip positions of the replay. The file is added in the audited delta.
- Timeout: at result 658/659. Projected full duration at the observed pace: about 4100 s (a rough figure; the unmeasured tests were not timed).
- No shard of CI run 52233897973 (at `924360fe61`) runs `applications/*/tests`, so that run gives no result for this test.
- Cause of the failure: not determined. F-G9-01 and F-G9-02 stay open.

## 11. Second replay 2026-12-28 (AFS-W4-02-P381)

Sections 1 to 10, including the first replay and its FAIL, stay as history.

**Authority.** Relayed by the orchestrator: the Operator consented on 2026-12-28 to one second full local replay for this G2, being recorded as OD-AF-101. That record is not in the repository at the replay head and the auditor did not verify the consent. OD-AF-100 covers the first replay only. The Operator-mode heavy-test variable was not set: the consent is the Operator's own act and an agent does not set it.

**Head and environment.** Replay head `886c25762a32ae13bf083ad886615fc153e47075`; every path that differs from G2 is under `docs/`. Installed first: `uv sync --frozen --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --extra vector-chroma --extra llm-ollama --extra llm-langchain-ollama --extra parsing-web --group platform-proofs-vpi-dataset` (the sync installed `ollama` and `langchain-ollama`, which were absent before). `qdrant_client`, `celery`, `ollama`, `mcp`, `chromadb`, `langchain_ollama`, `langchain_core`, `bs4`, `psycopg` and `pyarrow` imported afterwards.

**Command.** The 41 files of `test_matrix.txt`, in order, once: `python scripts/hooks/igx_bounded.py run --name rb2-g9-replay-2 --limit 7200 --dir .tmp/proof/rb2-g9-2 -- uv run --no-sync pytest <41 files> -q -rfEs --basetemp .tmp/pt/rb2g9-2 --junitxml=.tmp/proof/rb2-g9-2/junit.xml`.

| Item | Value |
|---|---|
| Started / ended (UTC) | 2026-12-28T09:38:13Z / 2026-12-28T11:38:14Z |
| Duration | 7201.0 s |
| State / exit code | timeout / 124 |
| Results printed | 661 of 1124: 658 passed, 0 failed, 0 errors, 3 skipped |
| Not reported | 463 tests (results 662 to 1124) |
| Summary, `-rfEs` lines, JUnit | none: the run was stopped before pytest wrote them |

Failed or errored nodes: none among the 661 printed results, so there is no traceback to give.

Skips (node by position in the collection of section 10; reason read from the source, because `-rfEs` printed nothing):

- 69 `tests/unit/governance/test_iiac_activation_gate.py::test_act_n14_symlink_escape`: symlink creation is unavailable.
- 267 `tests/qualification/prod_q/test_prod_q_p0_integrity.py::test_prod_q_p0_int_d7_owned_pgid_is_popen_pid_without_getpgid_lookup`: POSIX-only process-group check.
- 271 `tests/qualification/prod_q/test_prod_q_p0_integrity.py::test_prod_q_p0_int_d7_timeout_terminates_owned_child_after_parent_exits`: on Windows, descendant termination cannot be verified without a job object.

**Result 222** (`test_lkw_host_tenant_gate.py::test_host_execution_serves_only_the_host_tenant`) passed this time. With `ollama` newly installed, this agrees with the diagnosis of AFS-G2-01-P379 relayed by the orchestrator (see `continuation/AFS_G2_01_LIGHT_EVIDENCE_G9_4d605cc0.md`): an environment miss in the first replay's venv. The first traceback was never captured, so the cause of that red stays an inference.

**Where it stopped.** Result 662, by collection order `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py::test_real_ledger_without_the_rp7_rows_is_red_for_exactly_their_paths`, was running. From file times: results up to about 656 took about 67 minutes (about 35 minutes in the first replay); results 657 to 661, which read the real repository history, took about 45 minutes; the last result was written about 7 minutes before the stop. Seven pytest runs of other sessions were on the machine when this one started (5.9 GB free); this audit ran nothing else alongside. The cause of the slowness was not determined.

**Never executed in either replay:** the last three tests of the freshness file and all 25 files that follow it in the matrix, among them the run-tenant binding, tool isolation gate, message bus, RAG, Celery queue and host tenant bound execution tests of the delta.

**Findings after the second replay** (ids of section 7):

| Id | Severity | State |
|---|---|---|
| F-G9-01 | MAJOR | open: the replay is incomplete again (exit 124 at 7200 s) |
| F-G9-02 | MAJOR | not reproduced: result 222 passed; closed as an environment miss by inference |
| F-G9-03 | MINOR | open, unchanged |
| F-G9-04 | MINOR | open, unchanged |
| F-G9-05 | INFO | unchanged |
| F-G9-06 | MINOR | new: the matrix did not finish within 7200 s on this machine; the real-ledger tests of the freshness file take minutes each |

Open: BLOCKER 0, CRITICAL 0, MAJOR 1, MINOR 3, INFO 1.

**Verdict of the second replay: FAIL.** Nothing that reported was red, and that is not a PASS: 463 of 1124 tests gave no result, so the replay condition of runbook step 11 is not met at this G2. No third run was made.

## 12. Segments A and B 2026-12-28 (AFS-W4-02-P383)

**Authority.** Relayed by the orchestrator: after the second replay the Operator consented in chat on 2026-12-28, in substance to continue autonomously to the end without waiting for further consents; being recorded as OD-AF-102. That record is not in the repository at the head of these segments and the auditor did not verify it. OD-AF-101, which records the consent to the second replay, is in the repository at this head. The Operator-mode heavy-test variable was not set.

**Head.** `fc9519902616f9195cc7382af756571713f06754`. It differs from G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, from the first replay head and from the second (`886c25762a32ae13bf083ad886615fc153e47075`) under `docs/` only, so product and test trees were identical in every run that counts here. The virtual environment is the one synced for the second replay (`uv run --no-sync`, same extras).

**Runs.** Two bounded background runs, one after the other, each once, no xdist, `-q -rfEs`, JUnit under `.tmp/proof/rb2-g9-3/` (not committed). Other sessions' pytest runs were on the machine (eight at the start of segment A, 5.7 GB free).

| Segment | Content | Started / ended (UTC) | Duration | Exit | Passed | Failed | Errors | Skipped |
|---|---|---|---|---|---|---|---|---|
| A | the 25 matrix files after the freshness file, matrix order, limit 7200 s | 2026-12-28T14:51:49Z / 2026-12-28T15:00:53Z | 543.5 s | 0 | 460 | 0 | 0 | 0 |
| B | nodes 662-664 of the freshness file by node id, limit 2400 s | 2026-12-28T15:01:40Z / 2026-12-28T15:24:47Z | 1387.0 s | 0 | 3 | 0 | 0 | 0 |

Failed or errored nodes: none. Skips: none. The JUnit cases of each segment equal, in number, identity and order, the collected nodes 665-1124 (A) and 662-664 (B).

**Coverage.** Positions are those of the collection of section 10 (1124 distinct nodes). Results 1-661 of the second replay have no JUnit: their identity rests on collection order.

| Nodes | Count | File | Reported by | Head |
|---|---|---|---|---|
| 1-20 | 20 | `tests/unit/governance/test_iiac_negative_guards.py` | replay 2 | `886c25762a` |
| 21-51 | 31 | `tests/unit/governance/test_e05_role_separation_identity.py` | replay 2 | `886c25762a` |
| 52-89 | 38 | `tests/unit/governance/test_iiac_activation_gate.py` | replay 2 | `886c25762a` |
| 90-118 | 29 | `tests/unit/governance/test_held_paths.py` | replay 2 | `886c25762a` |
| 119-200 | 82 | `tests/unit/governance/test_iiac_new_verifiers.py` | replay 2 | `886c25762a` |
| 201-205 | 5 | `applications/dispute_sim_application/tests/host/test_dispute_sim_host_smoke.py` | replay 2 | `886c25762a` |
| 206-216 | 11 | `applications/governed_contractor_application/tests/host/test_strict_factory_post_run_governance.py` | replay 2 | `886c25762a` |
| 217-220 | 4 | `applications/legal_application/tests/host/test_legal_host_app.py` | replay 2 | `886c25762a` |
| 221-221 | 1 | `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` | replay 2 | `886c25762a` |
| 222-223 | 2 | `applications/local_workspace_application/tests/host/test_lkw_host_tenant_gate.py` | replay 2 | `886c25762a` |
| 224-225 | 2 | `applications/research_application/tests/host/test_research_host_tenant_gate.py` | replay 2 | `886c25762a` |
| 226-228 | 3 | `tests/integration/applications/test_unified_execution_entry_j3.py` | replay 2 | `886c25762a` |
| 229-254 | 26 | `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | replay 2 | `886c25762a` |
| 255-291 | 37 | `tests/qualification/prod_q/test_prod_q_p0_integrity.py` | replay 2 | `886c25762a` |
| 292-648 | 357 | `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py` | replay 2 | `886c25762a` |
| 649-661 | 13 | `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py` | replay 2 | `886c25762a` |
| 662-664 | 3 | `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py` | segment B | `fc95199026` |
| 665-679 | 15 | `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py` | segment A | `fc95199026` |
| 680-684 | 5 | `tests/unit/applications/test_fc2_queue_worker_fail_closed.py` | segment A | `fc95199026` |
| 685-688 | 4 | `tests/unit/applications/test_host_tenant_bound_execution.py` | segment A | `fc95199026` |
| 689-695 | 7 | `tests/unit/applications/test_queue_worker_active_work_wiring.py` | segment A | `fc95199026` |
| 696-751 | 56 | `tests/unit/contracts/test_ecs_s5_42_p34_frozen_exception_interpreter_attributes.py` | segment A | `fc95199026` |
| 752-847 | 96 | `tests/unit/governance/test_igx_goal_spec.py` | segment A | `fc95199026` |
| 848-870 | 23 | `tests/unit/queueing/providers/test_celery_task_queue.py` | segment A | `fc95199026` |
| 871-881 | 11 | `tests/unit/runtime/architecture/test_gr10_r12_r2_worker_continuation_durability_mode.py` | segment A | `fc95199026` |
| 882-902 | 21 | `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py` | segment A | `fc95199026` |
| 903-911 | 9 | `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py` | segment A | `fc95199026` |
| 912-918 | 7 | `tests/unit/runtime/background_execution/test_background_execution_bootstrap.py` | segment A | `fc95199026` |
| 919-919 | 1 | `tests/unit/runtime/background_execution/test_ue_11e_redelivery_recovery.py` | segment A | `fc95199026` |
| 920-932 | 13 | `tests/unit/runtime/background_execution/test_ue_9a_background_identity_redelivery.py` | segment A | `fc95199026` |
| 933-941 | 9 | `tests/unit/runtime/capacity/test_capacity_events_gate.py` | segment A | `fc95199026` |
| 942-951 | 10 | `tests/unit/runtime/execution/deadline_authority/test_harness_02_r1a_qualification.py` | segment A | `fc95199026` |
| 952-963 | 12 | `tests/unit/runtime/long_running/test_pba_fix_a_checkpoint_port_consumption.py` | segment A | `fc95199026` |
| 964-967 | 4 | `tests/unit/runtime/nexus/test_ecs_x_prodv_r2_production_paths.py` | segment A | `fc95199026` |
| 968-972 | 5 | `tests/unit/runtime/task/test_nexus_worker_governance_admission.py` | segment A | `fc95199026` |
| 973-986 | 14 | `tests/unit/testing_support/test_npsc5f_final_protected_drift.py` | segment A | `fc95199026` |
| 987-988 | 2 | `tests/unit/tools/core/test_handler.py` | segment A | `fc95199026` |
| 989-1028 | 40 | `tests/unit/tools/core/test_run_tenant_bound_tools.py` | segment A | `fc95199026` |
| 1029-1047 | 19 | `tests/unit/tools/core/test_tool_tenant_isolation_gates.py` | segment A | `fc95199026` |
| 1048-1052 | 5 | `tests/unit/tools/providers/message_bus/test_message_bus_extensions.py` | segment A | `fc95199026` |
| 1053-1067 | 15 | `tests/unit/tools/providers/rag/test_rag_retrieve.py` | segment A | `fc95199026` |
| 1068-1124 | 57 | `tests/unit/tools/providers/rag/test_rag_run_tenant_binding.py` | segment A | `fc95199026` |

Total: each of the 1124 nodes is reported exactly once: 1121 passed, 3 skipped (69, 267, 271; reasons in section 11), 0 failed, 0 errors.

**This is segmented evidence, not one complete replay.** It was produced by three runs at two heads; the first of them was stopped at its limit.

**Ruling on runbook step 11.** Step 11 as written is not satisfied: it names the single command of `test_matrix.txt` and the Operator-mode flag set by the Operator, and neither was met. The substance is met in my judgement: every node of the matrix has a result on an identical product and test tree, and none is red. The limits of that judgement: no single process ran the whole list, so order or state effects across the two boundaries were not exercised, and 661 results are identified by position only. Accepting segmented evidence in place of the single command changes a requirement. That is the Operator's decision, not the auditor's.

**Verdict: CONDITIONAL.** It is not a PASS and it is not activation authority (`iiac_activation_gate.py` refuses CONDITIONAL, ACT-N05). The condition, either of:

- the Operator records, naming G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, that this segmented evidence satisfies step 11; or
- one complete run of the single command at a head with the same product and test tree reports all 1124 nodes with none red (the Operator's act; at the observed pace the eight real-ledger tests alone need about an hour).

I found no other reason to withhold a PASS; the open MINOR findings do not block one in my judgement. A change of verdict after the condition is met needs a new dated entry by a Session B auditor.

**Findings after the segments.**

| Id | Severity | State |
|---|---|---|
| F-G9-01 | MAJOR | open as the condition above: every node now has a result, but not from one complete run of the single command |
| F-G9-02 | MAJOR | closed: not reproduced (section 11) |
| F-G9-03 | MINOR | open, unchanged |
| F-G9-04 | MINOR | open, unchanged |
| F-G9-05 | INFO | unchanged |
| F-G9-06 | MINOR | open: slow, not hung. The three nodes of segment B passed in 1380 s. `_row_head_freshness.py:69-84` starts up to four git processes for one row head and path. No workflow under `.github/` names the file |

Open: BLOCKER 0, CRITICAL 0, MAJOR 1, MINOR 3, INFO 1.

## 13. Final verdict 2026-12-28 (AFS-W4-02-P387)

**New input.** `arch_freeze_program/operator_decisions/OD-AF-103-RB2-G9-SEGMENTED-EVIDENCE-SATISFIES-STEP-11-2026-12-28.md`, in the repository at head `5f882096f4406e19890f25b515efee3e3b23b122` (merged by PR 2374). It quotes the Operator's chat statement of 2026-12-28, in Polish, which names G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` and accepts that the segmented evidence satisfies runbook step 11; the complete single-command run is not performed. The record states the limits: no JUnit for results 1-661, no single process, the Operator-mode flag not set.

**How far the record is verified.** I read the file at this head. It is a transcription made by an agent (AFS-W4-02-P386, on the orchestrator's instruction) of a chat answer whose transcript I did not see. The repository does not prove that the Operator wrote the sentence. Assurance level: `process_enforced`, as for the rest of this round. The certifier should confirm the statement with the Operator if a stronger basis is needed.

**Condition of section 12.** Met by its first branch: the Operator's statement, recorded with the G2 SHA, accepts the segmented evidence as satisfying step 11. The statement does not mention the Operator-mode flag separately; it accepts step 11 as a whole, and the record lists the unset flag among the limits it was given with. The requirement was changed by its owner for this G2 only. It does not turn the three runs into one complete replay.

**Pin.** `git diff --name-only 4d605cc0ce7ed1a469ee4b9a42441a91e411d999 5f882096f4406e19890f25b515efee3e3b23b122` lists nothing outside `docs/`, so the audited product and test tree is unchanged.

**Activation record at this head.** `uv run python -m scripts.governance.verify_iiac_policy_activation` exits 0: IN_FORCE @ IIAC-2026-11-05.1 from `70e2f27fbc`; product qualification at head: IN_FORCE_PRODUCT_NOT_CERTIFIED (55 product paths since `7587937793`). The record still binds the previous G; this round does not move it.

**Verdict: PASS.** It is the Session B verdict on G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`: the reading of the held delta found no bypass of an added tenant gate on a host that names its tenant, every one of the 1124 matrix nodes has a result (1121 passed, 3 skipped, 0 failed), and the one requirement not met as written has an Operator disposition. It replaces the CONDITIONAL of section 12. The FAIL verdicts of sections 6 and 11 stay as history. No pytest and no CI was run for this section.

**What the PASS rests on and does not cover.**

- The replay part is segmented evidence at two heads, 661 results identified by collection position only.
- The reading limits of section 9 stand (not traced or not examined there is not covered here).
- The three skips and the open MINOR findings are not accepted by OD-AF-103; in my judgement they do not block a Session B PASS.
- It is not certification, not OD-AF-12 activation, not ENTRY, admission or CLOSED. `iiac_activation_gate.py` still needs the certifier record, the session manifest and the activation record.
- It is not PT-Q02. `PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md`, filed since the first audit, reads **NOT PASS (evidence incomplete)**: no blocking finding, 50 of 98 obligations not evidenced. AFS-W4-02 names AFS-W4-01 PASS as an evidence input, so RB-2 activation has an open input that this verdict does not close. This also leaves the runbook order (step 10 before 11) unmet as a PASS.

**Findings, final.**

| Id | Severity | State |
|---|---|---|
| F-G9-01 | MAJOR | closed by the Operator's disposition (OD-AF-103), not by a complete run |
| F-G9-02 | MAJOR | closed: not reproduced (section 11) |
| F-G9-03 | MINOR | open |
| F-G9-04 | MINOR | open |
| F-G9-05 | INFO | unchanged |
| F-G9-06 | MINOR | open |

Open: BLOCKER 0, CRITICAL 0, MAJOR 0, MINOR 3, INFO 1.
