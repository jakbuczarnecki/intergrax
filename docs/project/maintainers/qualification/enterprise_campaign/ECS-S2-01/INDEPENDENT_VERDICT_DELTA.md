# ECS-S2-01 Exact compat-membership delta - independent delta verdict

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S2-01; rules 1.6 Q6, 1.8a, 1.8b)
- Candidate judged: `6a7888927e7b29e7e33d122019b6bfc8416358ad` (branch `ecs-s2-01-delta`)
- Basis: `FINAL_INDEPENDENT_VERDICT.md` (all four clauses met at `957adb4496` with 28 added / 2 removed)
- Proposed clause text: pull request 2365, head `3f3e80ff97ffc20bd876bc639cf512bfa5d39638`, state OPEN, not merged
- Date: 2026-12-28
- Verifier: an AI session, not an external audit. It wrote none of the work under review and changed no product code,
  test, gate, fixture or existing record.

## Verdict per clause

| Clause of the Acceptance | Verdict at `6a7888927e` |
|---|---|
| 1. Recorded delta equals exactly the reviewed member list | **MET, WAITS FOR the Operator's merge of pull request 2365**. Against the text at the candidate (28 added, 2 removed) it is not met: the live delta is 34 added, 2 removed. |
| 2. Classifier logic unchanged from the baseline | **MET** |
| 3. Each negative control fails the gate | **MET** |
| 4. COMPAT-X gates exit 0 | **MET** |

## Clause 1 - membership

Computed at the candidate with the unchanged classifier (`build_closed_world_report`, discovery kind `compat.shim`)
and compared by name (session script, `.tmp/session/s2-01-delta/members.py`, exit 0).

- 474 historical candidates, 534 current; against the historical pin: 63 added, 3 removed.
- Against the accepted members of the basis record (29 added, 1 removed): **34 added, 2 removed**.
- `COMPAT_EXACT_DELTA.json` member entries: 34 and 2, all unique. Live but not recorded: none. Recorded but not
  live: none.
- The accepted fixture equals the live delta against the pin; the reconciliation gate returns no violation.
- Since `957adb4496` the fixture and the record each gained exactly six names and lost none; the removed set is equal.
  The six are the six of the proposed clause text:
  `intergrax/tools/providers/rag/run_tenant.py`, `intergrax/tools/providers/database/handlers.py`,
  `intergrax/tools/providers/document/handlers.py`, `intergrax/tools/providers/graph/handlers.py`,
  `intergrax/tools/providers/records/handlers.py`, `intergrax/applications/_shared/host_tenant_refusal.py`.
- The other 28 and the 2 removed were judged by name in the basis verdict; that result is reused (same names).
- The proposed text adds up: 3+2+5+2+12+1+2+1+6 = 34 added, 1+1 = 2 removed. Its diff against the candidate changes
  one line of the specification.
- Attribution to pull requests: `rag/run_tenant.py` arrived with `120b41a11f` (PR 2357); `b3eacb8fcc` and `2ff335eab4`
  are ancestors of `7f6de04220` (PR 2361).

Decisions, read in the repository:

| Decision | Paths it names | Result |
|---|---|---|
| OPD-139 | `rag/run_tenant.py` only, on condition of an independent confirmation | Named exactly. The condition is recorded as met in `INDEPENDENT_SHIM_CHECK_RUN_TENANT.md` (finding F5). |
| OD-AF-90 | the five tool files (database, document, graph, rag, records) | Named exactly, by full path. |
| OD-AF-93 | `applications/_shared/host_tenant_refusal.py` only | Named exactly. |

OD-AF-90 and OD-AF-93 accept the paths as heuristic false hits. Neither amends the member list of ECS-S2-01; that act
is the merge of pull request 2365.

## Clause 2 - classifier

- `_compat_x_ast_signals.py`, `_compat_x_classifiers.py`, `_compat_x_discovery.py`, `_compat_x_shim_authority.py`:
  blob ids equal at `c44eadcab`, `957adb4496` and the candidate (`2047e4f790`, `f50480340a`, `8d3c5e9344`,
  `275c735fa4`).
- `_compat_x_closed_world.py`: `8c2464c91c` at the baseline, `2165a102de` at `957adb4496` and at the candidate. The
  `git patch-id` of `c44eadcab..6a7888927e` for the file equals that of `b7b6dce70`
  (`b72e3969fa7425ad7587c4800f42ad83e1a03a7e`).
- `git log c44eadcab..HEAD` over the five files and `testing_support/relocated_application_modules.py` lists only
  `b7b6dce70`.

## Clause 3 - negative controls

- `test_ec04_compat_exact_delta_negative_controls.py`: exit 0, 13 passed (inside the run below).
- Own in-memory seeds against the live set (nothing written into the tree): unseeded 534 paths, 0 violations; one extra
  path, 1 violation naming it; one hidden removal (`intergrax/agent_distribution/__init__.py`), 1 violation naming it;
  balanced substitution (still 534), 2 violations naming both; dropping the new member `host_tenant_refusal.py`,
  1 violation.
- New since the basis verdict: the test holds the later members by name and has a joint-edit negative. This closes F3
  of the basis verdict.

## Clause 4 - COMPAT-X gates

### Own run at the candidate

One pytest process, through `igx_bounded.py` (name `s2v-six`), exit 0, **115 passed**, 150.9 s:
`uv run --no-sync pytest <six files> -q -rfEsx` over `test_compat_x_pdc_x_p7_repin_delta.py`,
`test_compat_x_event_evolution_r3_r1_gates.py`, `test_compat_x_rp4_pin_negatives.py`,
`test_compat_x_versioning_r1_r3_identity_gates.py`,
`test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py`,
`test_ec04_compat_exact_delta_negative_controls.py` (all in `tests/qualification/compat_x/`).

### Reused runs (implementer, worktree `ec-rp15`, read only)

| Run | Files | Exit | Result | Ended (UTC) |
|---|---|---|---|---|
| `rp15-b1` | 9 | 0 | 150 passed | 2026-12-27T22:50:26Z |
| `rp15-b2` | 9 | 0 | 159 passed | 2026-12-27T22:44:29Z |
| `rp15-b3` | 9 | 0 | 127 passed | 2026-12-27T23:02:02Z |

- Coverage: the 27 file names of the three commands equal the 27 `test_*.py` files of
  `tests/qualification/compat_x/` at the candidate. 436 tests.
- Revision: `ac98db7051310c1c9e4a671bfcfb82aea0689d3f`. The task files record **no revision and no tree hash**. The
  binding is indirect: the reflog of `ec-rp15` shows HEAD at `ac98db7051` from 23:31:51 to 00:13:16 local time, all three
  runs started and ended inside that window, the worktree is clean now, and no file under `intergrax`, `agents`,
  `applications`, `tests`, `testing_support`, `scripts`, `governance`, `pyproject.toml` or `uv.lock` has a modification
  time after 23:32. An edit made and reverted during a run cannot be excluded.
- Tree equality: `git diff --stat ac98db7051 6a7888927e -- . ':(exclude)docs'` is empty.
- Docs difference (23 files): COMPAT-X code reads `docs/project/capabilities/architecture/COMPAT_X_CONTRACT_SCHEMA_EVOLUTION.md`,
  the `eqo_closure` basis record and the campaign `COMPAT_EXACT_DELTA.json`. None of the three differs; the only file
  of the campaign that differs is `REPIN_15.md`. The reuse therefore holds under 1.6 Q6.

## Re-pins RP12 to RP15: no weakening found

- `tests/qualification/compat_x` and its two fixtures: counters, fingerprint, measurement SHA, two evidence line
  numbers, group names, six reviewed members, ledger tickets. Exclusion ids: 14 removed and 17 added, being 14 line
  moves and 3 new calls (`run_tenant_handler.py`, document handlers, vector store handlers), which matches
  5507 to 5510. No candidate or surface id was removed. The EC04 test is stricter than before.
- `tests/qualification/roadmap_replay_x`: ledger modules and their registration; `_row_head_freshness.py`
  (window base `d0f2a205eb`) has no diff; known-pending sets are unchanged. One RP10 row
  (`partial_results.py`) is removed; the path has no net diff against the window base. One test was added to the
  mechanical exit gates.
- `tests/qualification/trace_x`: one comment and one inventoried path
  (`intergrax/runtime/task/host_tenant_gate.py`, class A, with its reason).
- `_without_p27_rows_for` (RP13, RP14, RP15 and also RP12): called only by the seeded negative tests.
  `test_real_ledger_matches_the_exact_known_set` uses the whole ledger, so the gate sees all rows.
- Commit `00349f4ae3`: the product change makes `schedule_resume` stricter (exact tenant id on a bound host) and edits
  one docstring; the pins it carries are six line moves, a measurement SHA, the record entry and the ledger module.
  Nothing hides an unreviewed change (finding F6).
- RP15 ledger: for all 16 rows every named cause commit is an ancestor of the row head and touches the path, the path
  has no diff from the row head `00349f4ae3` to the candidate, and the witness file exists. Diffs read against the
  description and found to match: `paused_row_isolation.py`, `model_runtime_proof/stages.py`,
  `lab_application/host/factory.py`, `nexus_execution_bound_catalog_tool_invoker.py`, `scheduled_resume.py`,
  `wiring.py`, `scheduler.py`.

## Findings

| Id | Severity | File and line | Finding |
|---|---|---|---|
| F1 | MEDIUM | `arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md:215` and `:270`; `operator_decisions/OD-AF-90-...md:35`; `OD-AF-93-...md:30`; `ECS-S2-01/REPIN_15.md` ("stays pending"); against `OD-AF-64-SCOPE-RULINGS-2026-12-25.md:30` and `ECS-S2-01/EVIDENCE.md:264-265` | The records disagree on `intergrax/integrations/contracts/document_parser.py`. The clause cites OD-AF-64 point 10 and OD-AF-67 as its acceptance, and the basis verdict found it so. Later records (OD-AF-90 to OD-AF-99, DF-257, REPIN_15) still call it pending. The membership verdict rests on OD-AF-64 and OD-AF-67. The Operator should settle this when merging pull request 2365, and the stale side should be corrected by its owner. |
| F2 | LOW | `ECS-S2-01/COMPAT_EXACT_DELTA.json`, fields `counts` and `measured_at_sha` | The member entries are complete (34, 2), but `counts` still says 528 current, 57 added against the pin and 28 against the basis, measured at `76083e9643`. Live: 534, 63, 34. No gate reads these fields as far as the EC04 test shows. |
| F3 | LOW | `ECS-S2-01/EVIDENCE.md:14`, `:29`, `:38` | The text still states 28 added as the current delta and as the specification text. |
| F4 | INFO | `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`, `freeze_label` and `repin_additions_ecs_s2_01_rp14` | They say the specification member list is not amended; that becomes stale when pull request 2365 merges. |
| F5 | INFO | `OPERATOR_DECISIONS_2026-12-26.md:141`; `INDEPENDENT_SHIM_CHECK_RUN_TENANT.md` | The confirmation OPD-139 requires is an advisory static reading by an AI session without a scanner run; this verification ran the scanner and it reports the same path. The decision records are orchestrator transcriptions of chat answers, which this session cannot verify. |
| F6 | INFO | commit `00349f4ae3`; `_ecs_s2_01_rp15_prod_delta.py` | At `00349f4ae3` the ledger and COMPAT-X records pointed at `2ce3be06a4`, the commit before an amend; `ac98db7051` moved them. Product fix and first part of the re-pin share one commit. |
| F7 | INFO | `rp15-b1..b3.task.json` | Reused runs carry no revision or tree hash (see clause 4). |

## Not checked

- Whether each member is semantically a shim or only a heuristic hit; the `TRANSLATION_ONLY` reviews were not repeated,
  and I did not search for an independent semantic reading of the four tool handler hits.
- The Operator's chat messages behind the decision records.
- The other 22 COMPAT-X files were not run by this session (reused). The roadmap_replay_x and trace_x tests and the
  product tests of RP12 to RP15 were not run.
- Ledger rows of RP12, RP13, RP14 and of ARCH-FREEZE were not checked row by row.
- The product changes of PR 2357 and PR 2361 (including findings RT-1 and RT-2 of the shim check) are not reviewed here.
- No negative control with a real extra or missing module in the tree. No CI run, no `prepush`.
- The runs were not registered with `igx_goal test-claim` or `test-record`.
- The R10 register status and any qualification status: this file sets none.

Verifier: AI session, not an external audit
