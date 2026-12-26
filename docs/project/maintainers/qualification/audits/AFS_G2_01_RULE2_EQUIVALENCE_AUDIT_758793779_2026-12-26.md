# AFS-G2-01: section 1.8a rule 2 equivalence audit for evidence taken at heads other than G2

- Item: AFS-W7-05-P261. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-G2-01; sections 1.8a rule 2 and 1.8b).
- Role: independent reviewer, read-only. No test and no CI run was executed for this report.
- Final G2: `75879377930b61c29c420ae3ab7aad2db47abc4e`. Records read at `dabed5f82d55a7c868725f2472e23faa306c574e`.
- This report records equivalence only. It declares no G2 PASS, no checkpoint PASS, no waiver and no decision.

## 1. Verdicts

| Item | Evidence | Verdict |
|---|---|---|
| A | `ci full` 51865523492 at `4e074fd845` | **NOT EQUIVALENT**, limited to the NPSC-5F protected-drift sentinel nodes; the rest of the run carries |
| B | 21 executed PT-B01/PT-B02 rows at `f80f04b6e2` | **EQUIVALENT** (inputs). R17 is red (`STALE`), so no pass carries for it |
| C | Rows 2 and 4 of the readiness record at `96e72d1696` | **EQUIVALENT** |
| D | Replay-gate files under `tests/qualification/roadmap_replay_x/` | **NOT EQUIVALENT** |

## 2. Common basis

`git diff <G2> <SHA> -- intergrax agents applications scripts .github pyproject.toml uv.lock` is empty for `96e72d1696`, `f80f04b6e2` and `4e074fd845`; G2 is their ancestor. Product code, scripts, workflow definitions, project file and lock file are therefore identical for every item. Only `tests/`, `testing_support/` and `docs/` can differ.

Differences from G2 outside `docs/` (all modifications of existing files):

| Path | `96e72d1696` | `f80f04b6e2` | `4e074fd845` |
|---|---|---|---|
| `tests/qualification/roadmap_replay_x/_afs_w7_05_p233_prod_delta.py` | differs | differs | differs |
| `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py` | differs | differs | differs |
| `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py` | differs | differs | differs |
| `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py` | differs | differs | differs |
| `tests/unit/governance/test_igx_goal_spec.py` | same | differs | differs |
| `tests/unit/runtime/capacity/test_capacity_events_gate.py` | same | differs | differs |
| `testing_support/npsc5f_final_evidence_plane_drift.py` | same | same | differs |
| `testing_support/npsc5f_r3_h1_upstream_event_drift.py` | same | same | differs |
| `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py` | same | same | differs |
| `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py` | same | same | differs |
| `tests/unit/testing_support/test_npsc5f_final_protected_drift.py` | same | same | differs |

`conftest.py` files: no difference at any of the three heads.

Documents: `96e72d1696` has no `docs/` difference from G2. `f80f04b6e2` differs in 12 files: the Operator decision register, the SHA ladder, `held_path_freeze.v1.json`, seven files under `arch_freeze_program/manifests/` (`FINAL_INDEX.json`, `FINAL_SUMMARY.md`, `README.md`, composition, contract, layer and ownership manifests), and the added OD-AF-74 and OD-AF-75 records. `4e074fd845` differs in the same files plus `HARDENING_9_NPSC5F_PROTECTED_DRIFT_REQUALIFICATION_V8.md`.

## 3. Item A: `ci full` 51865523492

Run facts: `workflow_dispatch`, head `4e074fd845151799299c94334b71129343fc4fd5`, attempt 1, success.

### Paths that do not affect the result

- **Documents.** A search of `tests/unit`, `testing_support` and the CI script directories for the differing documents found one gate-selected test that reads them from the real repository: `test_committed_record_is_active_and_structurally_valid` in `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` (freeze record and ladder). It asserts structure only. I evaluated its conditions on the G2 versions: status `ACTIVE`, phase `FREEZE_HOLD`, no exception, every history decision file present, the recorded pin `1ff543331f` an ancestor, and the ladder G2 row equal to it. It holds on both inputs. The other matches are not gate-selected, work on synthetic repositories, read only workflow files, or name the document in a comment.
- **Replay-gate files (4).** The run selects nothing under `tests/qualification/`, and the nested NPSC-5F matrix names no such path.
- **`test_igx_goal_spec.py`.** No `gate` marker, so not selected. For information: it replaces hard `after` edges with `soft` edges and adds assertions on the remaining hard edges, which follows the specification change already inside G2.
- **`test_capacity_events_gate.py`** (selected). Pure additions (imports and new tests); no G2 line changed or removed. Stricter than G2; the G2 tests ran as a subset. The green result carries.

### Paths that affect the result

`testing_support/npsc5f_final_evidence_plane_drift.py` and `testing_support/npsc5f_r3_h1_upstream_event_drift.py` move the sentinel baseline constants from `7f1bb9865c` to `aec0d221e5`. No other logic changes. Three test files update the asserted literal to match.

- Literal assertions: neutral.
- Sentinels: **weaker than G2**. The interval `7f1bb9865..aec0d221` is no longer examined.
- The green of these nodes does not carry. The G2 versions of these files were run unchanged at `f80f04b6e2` (run 51861745311) and four nodes failed: `test_npsc5f_final_mandatory_regression_matrix_passes`, `test_npsc5f_final_predecessor_drift_sentinels_empty`, `test_npsc5f_final_qualification_gate`, `test_npsc5f_r3_h1_integrated_head_pin_recorded` (node list and cause as stated in the candidate gates record). The sentinels compare the baseline with `origin/development`, so they stay red for G2 inputs while that branch contains the G2 changes.

### What I verified about the cause

The protected diff `7f1bb9865..G2` (prefixes `intergrax/runtime/events/`, `intergrax/runtime/observability/` and the two exact contract files) is exactly five paths: a comment line in `event_catalog.py`, deletion of `phase_coverage.py` and of `observability/functional_validation_evidence.py`, and an import change in `schema_guard.py` and `trace_bridge.py`. This matches the V8 record and supports its statement that there is no product drift. It is a supporting observation, not identity of test inputs: whether the rebound sentinels are accepted for condition 6 is a disposition that rule 2 equivalence does not supply.

All other nodes of the run: inputs identical or equivalent to G2.

## 4. Item B: PT-B rows at `f80f04b6e2`

Differences in play: the 6 test files of the `f80f04b6e2` column and the 12 documents.

| Rows | Inputs examined | Effect |
|---|---|---|
| R00, R21 | `verify_arch_freeze_plan_traceability.py` reads the checklist, acceptance matrix, WBS, gap register, qualification plan, certification protocol, activation record and the existence of listed paths | None of these differ |
| R01a, R20 | `verify_rw_plan_phase_check3.py` reads `rw_plan.v1.json`, red-first evidence files and named test sources | Unchanged. The plan refers to the decision register 13 times; the check only requires the reference to be a non-empty string |
| R01b | reads `agents/` | Held path |
| R02 | plan traceability unit test, same document set | Not affected |
| R03 | `arch_freeze_b1_closed_world_inventory.py`: `git ls-files`, data documents under `testing_support/change_safety`, a dispositions JSON | Same file set (modifications only); differing test files classify as test-only by path; data files unchanged. The recorded `execution_sha` stays `f80f04b6e2` |
| R05 | IIAC activation record and `IIAC_OD_ACTIVATION_*.md` | OD-AF-74/75 do not match the pattern |
| R06, R09, R10, R12, R13, S01, S02 | searched the row test paths for the differing files | No reference found |
| R07, R11, R14 | state inventory support imports `_prod_delta_disposition` | Only the constant `REPLAY_X_L2_QUALIFICATION_HEAD` is imported there; it is unchanged |
| R22 | `test_roadmap_replay_x_scoped_path_net_zero.py` imports the changed disposition module | All 8 tests use synthetic repositories and replace the ledger; the added branch applies to two other paths |
| R23 | documentation domain pairs (architecture and plan documents) | No differing document in scope |
| R17 | EBH-7 matrix renderer and its canonical inputs | Inputs unchanged; the result is exit 1 (`STALE`). Equivalence carries a red row, not a pass |

R04, R24 and R25 were not run: there is nothing to carry. Verdict for the 21 executed rows: **EQUIVALENT**. This says their inputs match G2; exit codes and counts are taken from the results record, not verified against logs.

## 5. Item C: rows 2 and 4 at `96e72d1696`

Against G2 this head differs in the four replay-gate test files only, and in no document. The record's note that documents changed since refers to changes after G2 and after `96e72d1696`; those do not separate the run from G2.

- Row 2, `verify_rw_plan_phase_check3 --pre-g2`: the plan and evidence files contain no reference to the four files. **EQUIVALENT**.
- Row 4, `strict-certify`: the file set is the same; the four files are test-only by path classification and do not enter production dispositions. **EQUIVALENT**.

Both results rest on the statement in OD-AF-74 and on logs that are not committed. Equivalence of inputs does not verify those outputs.

## 6. Item D: replay-gate files

| File | Change from G2 to evidence head | Relative strength |
|---|---|---|
| `_afs_w7_05_p233_prod_delta.py` | adds disposition rows, including rows naming G2 itself (`75879377`) and the FRZ-DEBT-03 commit, and a new two-path settled head | Data needed to pass; a G2 tree cannot contain rows naming its own hash |
| `_prod_delta_disposition.py` | accepts one more qualification head for exactly two settled paths | **Weaker** (an added exception, path and head exact) |
| `test_ec03_prod_delta_disposition.py` | adds negative and positive cases for that exception | Stricter (bounds the exception; does not offset it) |
| `test_roadmap_replay_x_row_head_freshness.py` | adds a seeded negative on the real ledger; updates expected counts (155 to 156, 3 to 4) and the victim path | Mixed: one added test, rebaselined literals |

These files are executed by one carried result: the R15 node of PT-B01 (`test_replay_x_closure_counters_computed`, run 51835542491 at `96e72d1696`), whose counter calls `historical_evidence_invalidation_violations`.

- G2 has no disposition row for `intergrax/tools/providers/issues/contracts.py` or `intergrax/tools/providers/jira/contracts.py`, both changed by the G2 commit.
- PT-B01 run 51830323264, checkout `2faaf6edf6` (G2 plus added rows in the data file and literal edits in the freshness test), failed this node with `assert 2 == 0`. The G2 data is a strict subset of that data.
- I therefore infer that the node is red on G2 test inputs. The green at `96e72d1696` does not carry: **NOT EQUIVALENT**.

The `tenant_x`, `dup_x` and `trace_x` sets of the same PT-B01 run are not affected. The `ci full`, PT-B02 and PT-V03 runs do not execute the four files, so the exclusion in the PT-Q02 confirmation changes nothing for them. I found no recorded run that carries a result of `test_ec03_prod_delta_disposition.py` or of the freshness test as G2 evidence.

## 7. Consequences for the record (information, not a decision)

- "Still owed" item 1 can be closed for the PT-B rows run at `f80f04b6e2` and for rows 2 and 4.
- Two results do not transfer by equivalence: the sentinel nodes of condition 6 and the R15 node of PT-B01. A new run at G2 test inputs would be red for both, so a run at the candidate is not by itself a remedy. They need an explicit disposition by the party that holds that authority.

## 8. Limits of this audit

- No test, gate or CI job was executed. Run conclusions, pass counts and exit codes come from the records and, where stated, from run metadata; I read the failure line of run 51830323264 and its checkout step, not full logs of the other runs.
- Readers of differing files were located by text search and by reading the relevant parts of the matched files. A reader that builds a path dynamically or walks a directory without naming it could be missed; I did not read every test selected by `ci full`.
- I did not read the full closed-world inventory script, the full rework plan check or the content of the manifests and decision records; I read their input listings.
- The list of four red nodes in run 51861745311 is taken from the candidate gates record.
- External inputs (the state of `origin/development`, runner images, package index) are outside the tree comparison, except where stated for the sentinels.
- The V8 record was checked only for the five-path claim.
- The order named `qualification/audits/`; the earlier PT-Q02 reports are under `arch_freeze_program/audits/`.
