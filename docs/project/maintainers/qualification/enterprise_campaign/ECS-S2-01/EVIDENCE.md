# ECS-S2-01 Exact compat-membership delta - evidence record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-01)
- Requirement: R10
- Inventory measured at `1de775f89` (development) with the ECS-S2-01 re-pin; the gates ran on it,
  This package changes no classifier or product source.
- Record: `COMPAT_EXACT_DELTA.json` (this directory).
- Operator decision 2026-12-11: a separate re-pin is approved, and the recorded delta may depart from "exactly
  three added and one removed" by the attributed later changes. The specification wording is amended in a
  separate Operator-tier pull request.

## Membership delta

The live `compat.shim` delta against the accepted basis is **34 added and two removed** (measured at `1fe71d7667`,
branch `ecs-s2-01-rp16`: 474 historical and 534 current candidates, 63 added and 3 removed against the historical pin). Every member is listed
in the record with its origin commit:

| Origin | Added | Removed | Record section |
|---|---|---|---|
| R10 membership (accepted by `179e25822`) | 3 | 1 | `r10_membership` |
| T-IGX-236-A (`2d599ce3f`) | 2 | 1 | `later_membership` |
| AFS-W3-22 KR-15 (`2b94ab4a2`) | 5 | 0 | `later_membership` |
| AFS-W3G-09 (`b7b6dce70`) | 2 | 0 | `later_membership` |
| AFS-W3-22-P19 (Operator, 2026-12-14) | 12 | 0 | `later_membership` |
| AFS-W3-22-P27 (Operator, 2026-12-14) | 1 | 0 | `later_membership` |
| AFS-W7-05-COMPAT-REPIN (OD-AF-49) | 2 | 0 | `later_membership` |
| AFS-W7-05-P126 (OD-AF-64 point 10, ratified by OD-AF-67) | 1 | 0 | `later_membership` |
| ECS-S2-01 RP13 (OPD-139) | 1 | 0 | `later_membership` |
| ECS-S2-01 RP14 (OD-AF-90) | 4 | 0 | `later_membership` |
| ECS-S2-01 RP15 (OD-AF-93) | 1 | 0 | `later_membership` |

The record holds **34 added / 2 removed**. **Correction 2026-12-28:** the Acceptance text of the specification at this
revision still names **28 added / 2 removed**; the six further members are those of the RP13, RP14 and RP15 rows. The
text changes with pull request 2365, which is open and not merged. The acceptance is not claimed as met.

**Update 2026-12-31:** pull request 2365 is merged (`b54522df57`) and the Acceptance text names 34 added / 2 removed.
The clauses were checked again at `d5f5bf2734`, an unpublished candidate: see `ACCEPTANCE_CHECK_AFTER_PR_2365.md`, which
states who judged each clause and the limits of the result. It supersedes the correction above.

When the record held 28 added members, the Acceptance text named **24 added / 2 removed** (finding V-1 of
`REPIN_8_INDEPENDENT_VERDICT.md`).

The AFS-W3G-09 membership list moved from an inline constant of the negative-control file into the record, so the
record is the single source the test compares with the accepted fixture.

**Note 2026-12-26:** the difference above and the "Not met" row under Acceptance describe the earlier state. The
specification then named 28 added / 2 removed (OPD-125, PR 2347); the verdict per clause on that text is in
`FINAL_INDEPENDENT_VERDICT.md`. Since its finding F3 the negative-control test also holds the reviewed later members
by name, so the record is no longer the only source of that comparison.

## Re-pin

The shim membership did not change since the previous re-pin (AFS-W3G-09, measured at `06db0425a`). The remaining
drift was in the closed-world candidate inventory and its exclusions and is listed id by id in `inventory_repin`:

- one added candidate and surface, `_ListIndexUpdatePlan.record_version` (`aaf3bdb0c`);
- 18 wire exclusion ids that moved by line number only, per module with origin commits. The AFS-W3G-09 pins still
  listed 15 of them as added at earlier lines;
- counters: raw 7582 to 7583, remainder 7581 to 7582, surfaces 2083 to 2084, legacy-projected 1986 to 1987,
  exclusions 5499 unchanged; remainder fingerprint re-pinned.

Changed pins: `_compat_x_semantic_identity_reconciliation.py`, `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`,
and the attribution group set of `test_compat_x_pdc_x_p7_repin_delta.py`. No gate, assertion or negative control
is removed or relaxed.

## COMPAT-X gates

Each file was named on the `uv run pytest` command line (a directory run is refused for agents).

- All 20 files of `tests/qualification/compat_x/` (365 tests), first run on the previous `development` head: exit
  code 1; 364 passed, 1 failed (`test_compat_x_pdc_x_p7_repin_delta.py`, 12 exclusion ids at stale lines).
- `development` kept moving: further ids moved by line (`invoker.py`, `execution_binding.py`,
  `governed_execution_result.py`), all recorded in `inventory_repin` and fixed in the fixture.
- Final run on `1de775f89`, the five files that read the changed pins, fixture or record (the repin-delta file,
  the negative-control file, `test_compat_x_inventory_gates.py`, `test_compat_x_deprecation_r5_p0_gates.py`,
  `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py`): exit code 0; 122 passed.
- The other 15 files do not read the changed files; their first-run result (all passed) stands. They were not rerun
  on the final head.

## Classifier

The acceptance clause (amended by PR #1595, merged as `a93c9bf74`) requires four byte-identical classifier sources and
`_compat_x_closed_world.py` differing only by AFS-W3G-09 (`b7b6dce70`). Checked at `a93c9bf74` against the baseline
`c44eadcab` by git blob identity: `_compat_x_ast_signals.py`, `_compat_x_classifiers.py`, `_compat_x_discovery.py` and
`_compat_x_shim_authority.py` are identical. `_compat_x_closed_world.py` differs (12 added, 10 removed lines): the
relocated application modules join the discovery roots, the file walk uses `python_files`, one unused local is removed
and three expressions are reformatted. `git log c44eadcab..HEAD` for the file lists only `b7b6dce70`. This package
changes no classifier source. The clause is **met**.

## Negative controls

`tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py` seeds an extra path, a hidden
removal and a balanced substitution into the live candidate set; the gate reports violations for each and none on
the unseeded tree.

## Acceptance

| Criterion | State |
|---|---|
| Recorded delta equals the reviewed member list | Met at `d5f5bf2734` (34 added, 2 removed, text of pull request 2365); see `ACCEPTANCE_CHECK_AFTER_PR_2365.md` |
| Classifier source byte-identical to the baseline | Met under the amended clause (four sources identical; `_compat_x_closed_world.py` differs only by `b7b6dce70`) |
| Each negative control fails the gate | Met |
| COMPAT-X gates exit 0 | Met on the five affected files (122 passed); the other 15 files passed on the earlier head. Re-run at `a93c9bf74`: the negative-control and repin-delta files pass |

## AFS-W3-22-P19: re-pin of twelve shim members (Operator accepted 2026-12-14)

Status: **ACCEPTED by the Operator on 2026-12-14**: the eleven paths of the table below, by name, on condition of an independent
TRANSLATION_ONLY confirmation of `stage_lifecycle.py` and keeping all negative controls (the confirmation was given, see
Independent review); and, by a further decision the same day, a twelfth member, `search_evaluator.py` (PR 1967), listed below the
table. The decision therefore names twelve members. It also moves the ECS-S2-01 acceptance total to 24 added / 2 removed (12 + 12),
which is recorded in the Enterprise Campaign delivery specification by PR 1985 (an Operator-tier file, so not in this PR).

Measured at `ce4c11303` with `production_shim_set_delta()` against `accepted_shim_delta_for_current_reconciliation()`:
52 added / 3 removed measured, 41 / 3 accepted. The eleven extra members are all heuristic hits: class
`TRANSLATION_ONLY`, "heuristic hit, not a compatibility shim". No removed path differs. The classifier is unchanged.

| Module (under `intergrax/runtime/`) | Evidence kind | Introduced by |
|---|---|---|
| `adaptive/agent_design_search/canonical_execution_adapter.py` | `path.marker:_adapter` | `78197ad3d` |
| `adaptive/agent_design_search/experience_port_adapter.py` | `path.marker:_adapter` | `40b235740` |
| `adaptive/agent_design_search/experience_strategy.py` | `source.contains:adapter` | `b4dc2315e` |
| `adaptive/agent_design_search/lab_experience_composition.py` | `source.contains:adapter` | `577e62b78` |
| `adaptive/agent_design_search/owner_accounting_adapter.py` | `path.marker:_adapter` | `b2d31edc1` |
| `adaptive/agent_design_search/search_controller.py` | `source.contains:adapter` | `4cb2ce92d` |
| `adaptive/agent_design_search/stage_lifecycle.py` | `source.contains:adapter` | `accbaae90` |
| `adaptive/agent_design_search/w2_search.py` | `source.contains:adapter` | `e58a6b920` |
| `execution/budget/execution_usage_records.py` | `source.contains:adapter` | `67b261562` |
| `observability/reconstruction/bundleless_policy_decisions.py` | `source.contains:adapter` | `564af5d48` |
| `task/root_execution_port.py` | `source.contains:adapter` | `78197ad3d` |

Read of the modules: none re-exports or forwards an old name, none defines an alias, `__getattr__` or a deprecation
warning, and none carries a second authority; the word "adapter" names a port adapter (ADAS over Execution ports),
an import of one, or a comment. All eleven are ordinary new code.

Records: the accepted fixture `accepted_shim_delta_replay_x_05549f9.json` (`added_paths` and
`pending_repin_additions`), `COMPAT_EXACT_DELTA.json` `later_membership` entry `AFS-W3-22-P19`, and the id-exact
`repin_pdc_x_p7_delta.json` (`shim_heuristic_hits`, `repinned.shim_delta_added_paths`); the p7 test count 16 becomes 28.

### Independent review (read-only reviewer who did not write the change)

- Result: TRANSLATION_ONLY confirmed for all eleven, including `stage_lifecycle.py`.
- Limit: the label comes from the keyword fallback ("adapter" in the text, `_compat_x_classifiers.py:77-78`), not from a semantic
  analysis. Three modules are real translators (`canonical_execution_adapter`, `experience_port_adapter`, `owner_accounting_adapter`);
  the other eight are new native code whose only available compat class is TRANSLATION_ONLY.
- No alias, re-export, deprecation, old-schema read, dual path or fallback was found in any of the eleven.
- The reviewer ran no test.
- The gate's parallel-authority check does not inspect these paths, so its 0 is no evidence for them.

### Twelfth member: `search_evaluator.py`

`intergrax/runtime/adaptive/agent_design_search/search_evaluator.py` (PR 1967, `9fb93a636`, evidence `source.contains:adapter`) is the
twelfth member. It was measured on `development` at `9fb93a636` and approved by the Operator on 2026-12-14 together with the
criterion change. Read-only review: the label TRANSLATION_ONLY comes only from the keyword fallback (its one trigger is the import on
line 42); by meaning it is new native evaluation code. No alias, deprecation, old-format read, dual path or fallback was found. It
overlaps `AgentCandidateEvaluator` and is not wired into a product caller. The same limit applies: the gate's parallel-authority
check does not inspect it.

No further unlisted member is known; the inventory counters are unchanged (they are re-measured once, at the stabilization point).

## AFS-W3-22-P27: thirteenth member `call_bound.py` (Operator approved 2026-12-14)

Decision text (quoted): "COMPAT-X: zatwierdzam call_bound.py po niezależnym potwierdzeniu klasyfikacji TRANSLATION_ONLY."
English: "COMPAT-X: I approve call_bound.py after the independent confirmation of the TRANSLATION_ONLY classification."
The independent read-only reviewer confirmed the classification at `85521d1e9`.

Member: `intergrax/runtime/execution/budget/call_bound.py` (PR 1966, `4e82be044`), evidence `source.contains:adapter`; the
only trigger is the word "adapter" in a comment on line 45. It is added by name, exactly as the twelfth member was:
`accepted_shim_delta_replay_x_05549f9.json` (`added_paths`, `repin_additions_p27`), `COMPAT_EXACT_DELTA.json`
`later_membership` entry `AFS-W3-22-P27`, `repin_pdc_x_p7_delta.json` (`shim_heuristic_hits` 29,
`repinned.shim_delta_added_paths`), and the p7 test count 28 becomes 29. The counts block of `COMPAT_EXACT_DELTA.json`
(24 added, 2 removed of the Enterprise Campaign) and every negative control are unchanged.

Limits recorded with the approval:

- The label comes from the keyword fallback (keyword hit on "adapter", heuristic hit), not from a semantic analysis. It is
  not a compatibility shim; by meaning it is native code.
- The gate's parallel-authority check does not inspect this path, so its 0 is no evidence for it.
- Unlike the earlier members, this module makes budget decisions and keeps an in-flight reservation counter outside the
  ledger. The module docstring ("no budget counter of its own") is inaccurate on that point; no product change here.
- Cyclic, over-deep or undumpable input is charged a fixed 100000 tokens, which may under-count.
- A failed settlement of a dropped stream is only logged.

## AFS-W7-05: two shim heuristic hits and counter re-pin (OD-AF-49)

Status of both paths: **ACCEPTED by the Operator by name on 2026-12-22 (OD-AF-49)**. The decision names exactly these two paths and
accepts nothing else. Negative controls and the classifier are unchanged.

| Path | Trigger | Introduced by |
|---|---|---|
| `intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py` | `source.contains:adapter` (imports of the two engine adapters) | `57a4b66a2` |
| `intergrax/tools/core/run_tenant_handler.py` | `source.contains:adapter` (import of `invocation_wiring_adapter`) | `88d3b8981` |

Read by the author of the re-pin (not an independent review): neither module defines an alias, a re-export of an old name, a
deprecation, an old-format read, a dual path, a fallback or a second authority. The first is composition wiring that was moved
from `intergrax/autonomous_work` (no re-export left behind); its sync and async dispatch are two call surfaces, not old and new.
The second repeats `ServiceToolHandler.execute` and adds the run tenant; it uses the same handler-visible wiring context as
that base class. No semantic analysis and no independent TRANSLATION_ONLY confirmation exists for these two.
Update 2026-12-31: `REVIEW_SEVEN_MEMBERS.md` is the independent static review of both. It corrects the sentence on the second
module: it has two handler bases, and the second refuses a missing or different tenant.

Records: `accepted_shim_delta_replay_x_05549f9.json` (`added_paths`, `repin_additions_w7_05`), `COMPAT_EXACT_DELTA.json`
(`later_membership`, `AFS-W7-05-COMPAT-REPIN`), `repin_pdc_x_p7_delta.json` (`shim_heuristic_hits` 31); the p7 test counts
29 becomes 31. `compat.shim` candidates 525 to 527.

Repeating the re-pin after a later product change (from a clean checkout of the branch, then review `git diff`):
`uv run python <session-dir>/compat_repin/repin.py`. It compares the inventory with the last commit that changed the pin
fixture and stops on any shim path that is not recorded.

### Re-pin at `7054c4def` (base `29b8ab4e3`)

Counters: raw 7640 to 7642, remainder 7639 to 7641, surfaces 2130 to 2132, legacy-projected 2033 to 2035, exclusions 5510 to 5510; remainder fingerprint `43c50d400450a8c2cdfff7e4edfc7b709b87f89c98e2a415781c27a5217300dc`.
Real exclusion additions: 0, removals: 0. Raw additions: 2, removals: 0.

Moved by line, same call by syntax tree (44); old id (module::scope:line:ordinal), new line, re-keyed in the fixture:

| Old id | New line | Pinned |
|---|---|---|
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:119:1` | 122 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:120:2` | 123 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:254:3` | 258 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:259:4` | 263 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:318:5` | 322 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:323:6` | 327 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:405:7` | 419 | yes |
| `intergrax.applications._shared.harness_task_routes.py::module_level.model_dump:410:8` | 424 | yes |
| `intergrax.applications.cli.doctor_diff_app.py::module_level.model_dump:73:1` | 65 | yes |
| `intergrax.applications.cli.doctor_health_app.py::module_level.model_dump:71:1` | 63 | yes |
| `intergrax.applications.cli.doctor_health_app.py::module_level.model_dump:78:2` | 70 | yes |
| `intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:94:1` | 91 | no |
| `intergrax.runtime.attestation.boundary_emitter.py::module_level.model_dump:99:2` | 96 | no |
| `intergrax.runtime.execution.host_task.py::module_level.model_dump:222:1` | 233 | yes |
| `intergrax.runtime.human.pause.py::module_level.model_dump:586:1` | 721 | yes |
| `intergrax.runtime.nexus.agents.runtime_request_bridge.py::module_level.model_validate:71:1` | 67 | no |
| `intergrax.runtime.nexus.orchestration.long_running_bridge.py::module_level.model_dump:154:1` | 173 | no |
| `intergrax.runtime.nexus.orchestration.run_artifact_bundle_builder.py::module_level.model_validate:57:1` | 61 | yes |
| `intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump:1364:2` | 1372 | yes |
| `intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump_json:2559:1` | 2568 | yes |
| `intergrax.runtime.task.task.py::module_level.model_dump:215:1` | 216 | yes |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:390:6` | 477 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:402:7` | 489 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:406:8` | 493 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:416:11` | 503 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:420:1` | 507 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:509:10` | 592 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:528:12` | 610 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_dump:540:2` | 621 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:103:3` | 109 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:200:4` | 198 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:209:13` | 207 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:213:14` | 210 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:215:15` | 211 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:223:16` | 219 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:291:5` | 369 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:436:9` | 523 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:469:18` | 555 | no |
| `intergrax.runtime.task.task_metadata_bridge.py::module_level.model_validate:476:17` | 560 | no |
| `intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:105:2` | 108 | no |
| `intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:119:3` | 122 | no |
| `intergrax.runtime.task.task_run_bridge.py::module_level.model_dump:122:4` | 125 | no |
| `intergrax.runtime.task.task_run_bridge.py::module_level.model_validate:64:1` | 75 | no |
| `intergrax.tools.execution_models.py::module_level.model_dump_json:77:1` | 79 | yes |

### Re-pin at `11cd4d3eb` (base `0d59e480a`)

Counters: raw 7642 to 7642, remainder 7641 to 7641, surfaces 2132 to 2132, legacy-projected 2035 to 2035, exclusions 5510 to 5510; remainder fingerprint `43c50d400450a8c2cdfff7e4edfc7b709b87f89c98e2a415781c27a5217300dc`.
Real exclusion additions: 0, removals: 0. Raw additions: 0, removals: 0.

Moved by line, same call by syntax tree (1); old id (module::scope:line:ordinal), new line, re-keyed in the fixture:

| Old id | New line | Pinned |
|---|---|---|
| `intergrax.runtime.human.pause.py::module_level.model_dump:721:1` | 772 | yes |

## AFS-W7-05-P126: one shim heuristic hit and counter re-pin (accepted, OD-AF-64 point 10)

Status of the path: **ACCEPTED by name as a heuristic hit**: OD-AF-64 point 10 (decided by the delegate under OD-AF-61),
ratified by the Operator on 2026-12-25 (OD-AF-67). When this re-pin was made the decision was still pending. The
acceptance did not by itself add the path to the Acceptance member list of the specification; pull request 2365
(merged 2026-12-31) names it, see `ACCEPTANCE_CHECK_AFTER_PR_2365.md`.
Negative controls and the classifier are unchanged. Measured at `fca028eaa196ae85e531a765109afaaebdbe738c`.

| Path | Trigger | Introduced by |
|---|---|---|
| `intergrax/integrations/contracts/document_parser.py` | `source.contains:translate` (method name `translate_audio` of `MediaTranscriber`) | `725e71e123` |

Read by the author of the re-pin (not an independent review): the file is a new protocol contract. `translate_audio` names
the speech translation operation. The public function of the same name in `intergrax/multimedia/audio_loader.py` existed
before and now delegates to this contract; the contract keeps no old name, parameter or path alive. No semantic analysis
and no independent TRANSLATION_ONLY confirmation exists for this path.
Update 2026-12-31: `REVIEW_SEVEN_MEMBERS.md` is the independent static review of this path.

Records: `accepted_shim_delta_replay_x_05549f9.json` (`added_paths`, `repin_additions_p126`), `COMPAT_EXACT_DELTA.json`
(`later_membership`, `AFS-W7-05-P126`), `repin_pdc_x_p7_delta.json` (`shim_heuristic_hits` 32); the p7 test counts
+30 and 32 hits. `compat.shim` candidates 527 to 528.

## ECS-S2-01-RP8: counter re-pin after the alias removals (producer record)

This is a producer record, not an acceptance. The classifier, discovery, tolerances, negative controls and the shim
membership lists are unchanged. `document_parser.py` was still marked pending when this record was written; it is
accepted by OD-AF-64 point 10, ratified by OD-AF-67.

Measured at `b17684c8a6` (integration branch) and compared id by id with a fresh measurement at
`fca028eaa196ae85e531a765109afaaebdbe738c`, which reproduced the previous pins exactly.

| Counter | Previous pin | New pin |
|---|---|---|
| raw candidates | 7643 | 7640 |
| remainder raw candidates | 7642 | 7639 |
| semantic surfaces | 2133 | 2133 |
| legacy-projected surfaces | 2036 | 2036 |
| exclusions | 5510 | 5507 |
| remainder fingerprint | `d8c5c8a55664eb3ea72283440c60acf8680223b3da19dff4bb4805ed2bf4d8d4` | `9f3d067b38085bfa37d48e3706012b3d13d1325b9e3a3f7c98970942b4b7a5b6` |

### Public export ids

Each is one raw candidate (`public.export`) and one exclusion (`export_list_requires_semantic_classification`).

| Change | Id | Commit |
|---|---|---|
| removed | `export.intergrax.agent_distribution.__init__.py::FanOutExecutorContractError` | `8d5b8a6c83` |
| removed | `export.intergrax.marketplace.__init__.py::hard_marketplace_tenant_isolation` | `9d0e184a1d` |
| removed | `export.intergrax.runtime.integrations.__init__.py::build_contract_registry` | `8d5b8a6c83` |
| removed | `export.intergrax.runtime.vendor_knowledge.__init__.py::LiveCapabilityHandlerProtocolV1` | `8d5b8a6c83` |
| added (rename of `build_contract_registry`) | `export.intergrax.runtime.integrations.__init__.py::build_contract_registry_snapshot` | `8d5b8a6c83` |

### Wire exclusion ids moved by line

Same call by syntax tree (16). The pinned ids were re-keyed in the fixture; the others are baseline ids.

| Old id (module::scope:line:ordinal) | New line | Pinned | Commit |
|---|---|---|---|
| `intergrax.contracts.context_assembly.py::module_level.model_dump:95:1` | 87 | no | `8d5b8a6c83` |
| `intergrax.contracts.context_assembly.py::module_level.model_validate:67:2` | 59 | no | `8d5b8a6c83` |
| `intergrax.contracts.context_assembly.py::module_level.model_validate:81:3` | 73 | no | `8d5b8a6c83` |
| `intergrax.contracts.external_operation_redrive_effect_binding.py::module_level.model_dump:59:1` | 53 | no | `c7a7fffc04` |
| `intergrax.integrations.registry.factory.py::module_level.model_validate:30:1` | 29 | no | `088c969ddf` |
| `intergrax.runtime.long_running.partial_results.py::module_level.model_validate:105:1` | 115 | no | `ea7018d1f7` |
| `intergrax.runtime.nexus.agents.runtime_request_bridge.py::module_level.model_validate:67:1` | 70 | no | `088c969ddf` |
| `intergrax.runtime.nexus.agents.uaep_step_bridge.py::module_level.model_dump:119:3` | 118 | yes | `088c969ddf` |
| `intergrax.runtime.nexus.agents.uaep_step_bridge.py::module_level.model_dump:121:4` | 120 | yes | `088c969ddf` |
| `intergrax.runtime.nexus.agents.uaep_step_bridge.py::module_level.model_dump:229:2` | 228 | yes | `088c969ddf` |
| `intergrax.runtime.nexus.agents.uaep_step_bridge.py::module_level.model_validate:82:1` | 81 | no | `088c969ddf` |
| `intergrax.runtime.nexus.tools.tool_loop.py::module_level.model_dump:295:3` | 289 | yes | `8d5b8a6c83` |
| `intergrax.runtime.nexus.tools.tool_loop.py::module_level.model_dump:309:1` | 303 | yes | `8d5b8a6c83` |
| `intergrax.runtime.nexus.tools.tool_loop.py::module_level.model_dump_json:287:2` | 281 | yes | `8d5b8a6c83` |
| `intergrax.runtime.nexus.tools.tool_planning_service.py::module_level.model_validate:300:1` | 297 | yes | `8d5b8a6c83` |
| `intergrax.runtime.nexus.tools.tool_planning_service.py::module_level.model_validate:432:2` | 429 | yes | `8d5b8a6c83` |

Commits: `088c969ddf`, `8d5b8a6c83`, `9d0e184a1d` (AFS-W7-05 FRZ-DEBT-03), `c7a7fffc04` (AFS-W7-05-P230),
`ea7018d1f7` (integration branch only, not in development `ef79ae447d`).
### Pin source after the merge of `development` `277d417a70`

`development` re-pinned the same counters for the same removals (AFS-W7-07, PR 2350, measured at `524805e7c0`). All
counter values and the remainder fingerprint equal the ones above; its exclusion id lists add seven line-only moves that
the RP8 lists did not name (part of finding V-4). The integration branch takes the `development` fixture and constants
unchanged, so the measurement SHA is now `524805e7c0`. The row `partial_results.py:105:1` to line 115 above stays an
integration-branch move that no fixture list names; it does not change a counter.

## ECS-S2-01 RP13: one shim heuristic hit and counter re-pin (accepted by OPD-139)

PR 2357 (`120b41a11f`) entered the campaign branch with the merge of `development` (`0c66c7aa1d`) and adds two
candidates. Measured in a fresh process with the unchanged classifier (`build_closed_world_report`) at `c5ebb39363`
and at `94d271afc2`:

| Candidate | Kind |
|---|---|
| `shim.intergrax.tools.providers.rag.run_tenant.py` | `compat.shim`, class `TRANSLATION_ONLY` |
| `wire.intergrax.tools.core.run_tenant_handler.py::module_level.model_dump:65:1` | `wire.persistence` |

The shim entry is a heuristic hit: the signal `source.contains:adapter` fires on line 11, the import of
`effective_wiring_for_request` from `invocation_wiring_adapter`. The module is new code that keeps no old name,
parameter or path alive. **The Operator accepted it by name on 2026-12-27
(OPD-139)** on condition of an independent confirmation, given in `INDEPENDENT_SHIM_CHECK_RUN_TENANT.md`. The class
`TRANSLATION_ONLY` is only the scanner's keyword fallback; the file enforces tenant binding and does not only translate.

Counters: raw 7640 to 7642, remainder 7639 to 7641, semantic surfaces 2133 to 2134, legacy-projected 2036 to 2037,
exclusions 5507 to 5508, `compat.shim` 528 to 529. The other five differences between the two exclusion sets are
line moves of this package's edits, re-pinned on identical statement text (see `REPIN_13.md`).

## ECS-S2-01 RP14: four shim heuristic hits and counter re-pin (accepted as heuristic false hits, OD-AF-90)

ARCH-FREEZE PR 2361 entered the campaign branch at `73273e4316` (merge `d79cf0743e`). Measured in a fresh process with
the unchanged classifier (`build_closed_world_report`) on the combined tree (head `a1e90e91b2`, which differs from
`d79cf0743e` only in one test file). `b3eacb8fcc` adds six candidates:

| Candidate | Kind |
|---|---|
| `shim.intergrax.tools.providers.database.handlers.py` | `compat.shim`, class `TRANSLATION_ONLY` |
| `shim.intergrax.tools.providers.document.handlers.py` | `compat.shim`, class `TRANSLATION_ONLY` |
| `shim.intergrax.tools.providers.graph.handlers.py` | `compat.shim`, class `TRANSLATION_ONLY` |
| `shim.intergrax.tools.providers.records.handlers.py` | `compat.shim`, class `TRANSLATION_ONLY` |
| `wire:intergrax/tools/providers/document/handlers.py:module_level:model_dump:1` (line 26) | `wire.persistence` |
| `wire:intergrax/tools/providers/vector_store/handlers.py:module_level:model_dump:1` (line 37) | `wire.persistence` |

Each shim entry is a heuristic hit, not a compatibility shim:

| File (`intergrax/tools/providers/`) | Line that fires `source.contains:adapter` | What the file does |
|---|---|---|
| `database/handlers.py` | 6: `from intergrax.integrations.relational_store_execution_adapter import RelationalStoreExecutionAdapter` | Database tool handlers that refuse raw SQL on the platform's profile store. |
| `document/handlers.py` | 8: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Document tool handlers that confine `source_path` to the wired read allowlist. |
| `graph/handlers.py` | 13: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Graph tool handlers that refuse raw Cypher on the graph RAG store and return a tenant's node to its runs only. |
| `records/handlers.py` | 11: `from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request` | Records tool handlers that reach only the run tenant's partitions. |

**The Operator accepted these four paths and `rag/run_tenant.py` by name as heuristic false hits, OD-AF-90**
(`arch_freeze_program/operator_decisions/OD-AF-90-COMPAT-X-FIVE-FALSE-HITS-2026-12-27.md`); `rag/run_tenant.py` also
keeps the RP13 record above (OPD-139). The member list in the ECS-S2-01 acceptance text of the specification includes
these members since pull request 2365 (merged 2026-12-31), see `ACCEPTANCE_CHECK_AFTER_PR_2365.md`. The ARCH-FREEZE block `repin_additions_p353` is kept with its own
status text. `core/run_tenant_handler.py` keeps its earlier record (evidence line 13 in this tree). A new hit outside
these five paths stays PENDING OPERATOR DECISION.

Counters: raw 7642 to 7648, remainder 7641 to 7647, semantic surfaces 2134 to 2138, legacy-projected 2037 to 2041,
exclusions 5508 to 5510, `compat.shim` 529 to 533. Two exclusion ids of `intergrax/runtime/nexus/tools/invoker.py`
moved by line on identical statements (`model_dump` 1453 to 1501, `model_dump_json` 2683 to 2733; `56fc54fb5c`,
combined by `cf36761df2`). See `REPIN_14.md`.
