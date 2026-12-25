# WP-F preparation read: FRZ-FRZ-08 completeness at candidate 14db7353

Item: AFS-W7-05-P189. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.
Candidate: `14db7353cbb8aa74cf25cd76210d3f368e660809` (not pinned, not merged). This is a preparation read, not a verdict. It counts for nothing until a verdict at a pinned M3.
Completes `WP_F_CONFIRM_PKG2_CANDIDATE_14db7353.md`, section 4 ("Not verified: the other mark lists of the composition manifest and its module inventory"). Earlier files are unchanged.

## 1. Result

One further fact that by itself fails FRZ-FRZ-08 (section 2). The repair unit on the generator cannot close it.
EX-L-04 and EX-L-14 stay as recorded in the confirmation read and are not counted again here.
No further fact found that fails FRZ-FRZ-05, -06 or -07 (section 5 gives the limits of that statement).

## 2. Failing fact

Cause key `composition-question-hitl-store-answer-false`. Severity MEDIUM.

The PASS condition (`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:590`) names two open composition-root questions, and line 1030 lists `A4-015 and A4-037` as what blocks the row. The composition manifest quotes both as open (`open_composition_questions_quoted`). The answer on file for the second one is `AFS_W5_08_MANIFEST_FREEZE_RECORD.md:55`. It says: "The two call sites that set the acknowledgement are `intergrax/applications/harness/app.py:179` and `intergrax/applications/_shared/scenario_runtime_baseline.py:593`."

That is false. There are eight. The six not named are application host factories, each with a hard-coded `disable_human_decision_persistence=True`:

| Site | Strict posture reachable in that file |
|---|---|
| `applications/governed_contractor_application/host/factory.py:417` (file is in the strict production roots) | yes (`:170`) |
| `applications/local_workspace_application/host/host_runtime_composition.py:271` | yes (`:241`) |
| `applications/research_application/host/factory.py:151` | yes (`:83`) |
| `applications/legal_application/host/factory.py:191` | yes (`:127`) |
| `applications/dispute_sim_application/host/factory.py:132` | yes (`:92`) |
| `applications/lab_application/host/factory.py:139` | not traced |

- No file under `applications/` (tests excluded) passes `human_decision_store=` to the runtime, and none names `SQLiteHumanDecisionStore` or its openers. The shared wiring only passes the parameter on (`harness_host_runtime.py:447,701`). `create_sqlite_runtime_persistence_bundle` builds a durable store (`sqlite_composition.py:119`), and `lab_application/host/integration_wiring.py` uses that module, but the lab factory does not hand the store to the runtime.
- With the acknowledgement set, `NexusLoop(production_mode=True)` accepts a missing store, and `persist_human_decision` returns without writing (`intergrax/runtime/nexus/orchestration/human_response.py:91-92`). Its callers include the REJECT and ESCALATE paths (`hitl_runner.py:183,208`). So "HITL store not injected" still describes the shipped hosts, and for them the refusal the record relies on refuses nothing.
- `OD-037-GUARD=A` authorizes tests that lock the guard (`EQO_OPERATOR_UNLOCK_PACKET.md:72`). It does not accept this host posture. No decision under `arch_freeze_program/operator_decisions/` that names A4-037 or the human decision store was found.
- The six sites are also present at G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53`. An earlier M3 row read (`RE_C_ROW_REAUDIT_VERDICT_M3.md:34`) accepted the answer on the two-site premise. My earlier reads did not check it either.

Smallest closing action, one of:

1. Correct the answer (all eight sites) and record an Operator decision that the hard-coded acknowledgement in shipped hosts is accepted, or is a RESIDUAL. Records only, no held path. The acceptance is a reserved decision; a corrected text without it leaves the question open.
2. Wire a durable store in the host factories and remove the flag. Touches the held path `applications/`, so it must be in the candidate before the pin.

The choice between 1 and 2 has to be made before the pin, because after it only option 1 is free of a new cycle.

Not verified: for each host, whether a task can actually reach a human pause (the hosts may not enable the HITL tool bundle; `harness_host_runtime.py:452-463` refuses that together with the flag). This affects severity, not the falsity of the record.

## 3. Statements of the composition manifest

| Statement | Result |
|---|---|
| `reopen_trigger_occurred` (EX-L-10) | Holds. Cap 5 is at `scheduler.py:63`; no shipped host passes `recurrence_rules=`. |
| `strict_production_roots` and source | 7 entries; each file and top-level symbol exists. `run_governed_contractor_hosted_strict_production_application` (`hosting/__init__.py:19`) is not listed; it is called only from the listed package-B command root, so not a missing root. |
| `composition_modules`, `is_strict_production_root_file` | Recomputed independently from tracked files: 227 and 227, no difference. 2 flagged. |
| `module_kind_counts` | Sums to 227. |
| `selection_rule` | Matches the generator code (`check_arch_freeze_manifest_drift.py:961-1031`). |
| `artefact_definition` | True of what is listed. It will need an edit if the repair unit removes the PENDING entries ("states PENDING"). |
| `open_composition_questions_quoted` | The quote is exact and the note dates its "none exists" clause. Question 1 is closed: no `RuntimeContext(` construction in `agents/` or `intergrax/agents/`, gate test green. Question 2: section 2. |
| `FINAL_SUMMARY.md`, composition lines | Agree with the manifest (7, 227, 10 with 2 PENDING, 1). The PENDING count changes with the repair unit. |
| `not_composed` | As in the confirmation read: EX-L-04 and EX-L-14 false, the other 8 gated. |

Not failing, LOW (held path: none):

- `applications/*/hosting/` entry points (for example `local_workspace_application/hosting/__main__.py`, which only exits with code 1) and `host/single_node_profile_v1_admission_gate.py`, `host/continuation_state.py` mains are not in the module list. The `selection_rule` states the pattern and that it is not a reachability proof.
- `AFS_W5_08_MANIFEST_FREEZE_RECORD.md:55` cites `nexus_loop.py:374-385`; the guard now sits a few lines lower.

## 4. Other mark lists (derived from the residual document)

- `claim_exclusions` (contract manifest): four entries give a whole directory in `affected_paths` while the register excludes one item: EX-D2-04 (`intergrax/context`, only `CitationChainLink`), EX-D5-04 (`intergrax/eval`, only `EvalComparison`), EX-D4-02 (`intergrax/hosting`, only OS child watch), EX-D5-01 (`intergrax/eval`, only groundedness). For D2-04 and D5-04 the entry does not name the item at all. LOW, not failing: the contract roots are `intergrax/contracts` and `intergrax/applications/contracts`, so no listed module is affected. Risk: ECAP (`...ASSURANCE_PROTOCOL.md:1129`) reads these exclusions as the definition of frozen scope, so an auditor at M3 could read more into them. Closing action, cheap and inside the repair unit's file: one sentence in the contract manifest that `affected_paths` locates the item and does not extend the exclusion to the path, plus the register's PATH text per entry. No held path.
- `unmarked_operator_decisions` (4): claim no mark, so nothing false. Later facts of the register are not quoted there. LOW.
- TRANSFER and BOUNDED entries: no paths, quotes only. Nothing found.

## 5. What is relied on without checking

- That the census in `_prod_q_r1_r7_q_p1_strict_reachability.py` is complete. A missing strict root would make "the strict production roots" false and could fail the row at M3.
- The limits of the closed-world gate (dynamic dispatch, `getattr`, `**kwargs`, definition sites exempt) for the 8 gated entries. A composition through one of these could fail the row.
- FRZ-FRZ-06 and -07 rest on the earlier reads; nothing was re-read for them here.
- Committed generated manifests, `FINAL_INDEX.json` pins and the drift gate are not judged before the pin (the drift check is red on the pull request at this candidate).
- The record's ci run id for the Tier-2 gate (question 1) was not opened; the test was run here instead.

## 6. Run

Manifests from the confirmation read (generate, exit 0) were reused at the same candidate.
`uv run --no-sync pytest -q` on `test_rw_bnd05_runtime_context_construction.py`, `test_od_037_guard_human_decision_persistence.py`, `test_fc1_nexus_loop_persistence_posture.py`, `test_fc1_harness_strict_persistence_wiring.py`: 38 passed, exit 0, JUnit sha256 `ac2a7b96a2954abbe3b799cccfc1694647e7613639785b11da72afa78d1917f1`. `igx_goal test-claim` refused the call (`bad goal id ''`), so the run is not claimed there.
