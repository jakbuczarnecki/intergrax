# Preparation read at the candidate head of repair package 2 (not a verdict)

Work package WP-D1 (FRZ-EXE, FRZ-GOV, FRZ-REC; 27 rows). Item AFS-W7-05-P171. Independent row auditor.

This read counts for nothing until a verdict is stated at a pinned M3. It rates no open Operator point.

- Head read: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317,
  not merged, not pinned).
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`. No read was made at that G2 by this auditor.
- "Result at G2" below is the last recorded state of this auditor: the verdict at
  `9d91c8120c83b6de36e1d7f164f78e351ee97002` (all 27 rows PASS).
- Two deltas are mapped: D1 = `ac333eac83..f8085e40f4` (64 held paths; same product tree base as `9d91c812`),
  D2 = `f8085e40f4..f8aae0177b`.

## Point 2: rows rated WOULD FAIL earlier

| Row | Fact label | Still true | File and line | Closing action | Held path |
|---|---|---|---|---|---|
| none | none | - | - | - | - |

No fact that by itself would fail one of the 27 rows at `S` was found, within the limits below.

## Facts common to both deltas

- The 47 test files that the verdict at `9d91c812` names are all present at `S` and none of them changed.
  Every test name the verdict quotes still resolves. All 70 proof nodes of the GR-12 catalog resolve at `S`.
- No path under `agents/`, `intergrax/queueing`, `intergrax/runtime/human`, `intergrax/runtime/background_execution`,
  `intergrax/runtime/governance`, `tests/unit/queueing`, `tests/qualification/state_x`,
  `tests/qualification/sched_01` or `tests/qualification/governance/gov_x2` changed.
- Under `intergrax/runtime/execution` only `authority/registry.py`, `budget/registry.py` and
  `host_runtime_config.py` changed (D1): a policy named by entry-point id must now pass plugin provenance
  admission before import; the default requires it. The default policies are unchanged.
- The checklist rows FRZ-EXE, FRZ-GOV, FRZ-REC and the STATE-X R5 and R6 certification documents did not change.

## Point 3: all 27 rows

"At M3" for every row: green `ci full` on the M3 product tree (the row's unit nodes), the row's qualification
runs where its evidence is under `tests/qualification`, and the checklist citation refresh (document record).

| Row | Result at G2 | Result at S | Places read | Reason | Confirm at M3 in addition |
|---|---|---|---|---|---|
| FRZ-EXE-01 | PASS | WOULD PASS | authority and budget `registry.py`, `host_runtime_config.py` | D1 adds admission before a configured policy plugin is imported; no new execution authority | launcher and authorization nodes |
| FRZ-EXE-02 | PASS | untouched | held path lists D1, D2 | untouched: no entry or admission path for executable work changed | - |
| FRZ-EXE-03 | PASS | WOULD PASS | `runtime/nexus/tools/*` (D1), D2 list | D1 passes admission settings inside Nexus; no new public Nexus surface seen | EBH-4 and EBH-2B gates; `harness_01` Nexus import inventory names a changed path |
| FRZ-EXE-04 | PASS | untouched | held path lists | untouched: nothing under `agents/` or agent authoring changed | - |
| FRZ-EXE-05 | PASS | WOULD PASS | authority and budget `registry.py` | child policies are unchanged; only entry-point loading is gated | child admission nodes |
| FRZ-EXE-06 | PASS | untouched | held path lists, `scaling_wiring.py` | untouched: identity and tenant binding files unchanged | - |
| FRZ-EXE-07 | PASS | WOULD PASS | `capacity/scheduler.py`, `provisioner.py`, `scaling_wiring.py` | D2 renames only in the capacity scheduler; it still mutates capacity through the governed executor and runs no agent work | EE-B1.3 and SCHED-01 gates |
| FRZ-GOV-01 | PASS | untouched | `GOVERNED_EXECUTION.md` diff | untouched: no governance or decision side-effect code changed; the renamed symbol in the document exists | - |
| FRZ-GOV-02 | PASS | WOULD PASS | `governed_capacity_mutation.py`, `control_plane_governance.py`, `scheduler.py` | D2 renames types and methods; request, authorization and apply stay separate steps | capacity governance nodes |
| FRZ-GOV-03 | PASS | WOULD PASS | authority `registry.py` | child subset rule unchanged; loading of a named policy is narrowed | child authority policy nodes |
| FRZ-GOV-04 | PASS | WOULD PASS | authority and budget `registry.py` | same as FRZ-GOV-03 | child authority policy nodes |
| FRZ-GOV-05 | PASS | WOULD PASS | `scheduler.py` resume path, `provisioner.py` | resume still parses the authorized revision, re-reads the live state and rebuilds the request before apply | capacity stale-state nodes |
| FRZ-GOV-06 | PASS | WOULD PASS | `scheduler.py`, `control_plane_governance.py` | D2 changes names only on the capacity approval path; the HITL code of the row is unchanged | capacity HITL nodes, invariant 27 |
| FRZ-GOV-07 | PASS | untouched | held path lists | untouched: evidence persistence and the side-effect boundary unchanged | - |
| FRZ-GOV-08 | PASS | WOULD PASS | `policy/contribution.py`, `production_capacity_control_plane_policy_wiring.py`, bundle evaluator 113-115, 141-143 | the capacity bundle rules changed while its version string stays `1.0.0`; the canonical digest is recorded on decisions, so the revisions remain distinguishable | P5-R1 provenance nodes |
| FRZ-GOV-09 | PASS | WOULD PASS | `core/plugins/admission.py`, `first_party.py`, `decision_plugin_pre_load.py`, policy and tool loaders, pin record OD-AF-58 | D1 only narrows which entry points are imported | pluginability and admission nodes |
| FRZ-GOV-10 | PASS | WOULD PASS | capacity control-plane files, policy wiring, GR-12 catalog and A1 test | mutation types renamed together in request builders, allow rules and catalog; an unmatched type is not allowed; no new mutation path seen | GR-12 runs, `test_ecp_control_plane_governance.py`, control-plane mutation policy nodes |
| FRZ-REC-01 | PASS | untouched | held path lists | untouched: queueing, scheduling and recovery code unchanged | - |
| FRZ-REC-02 | PASS | untouched | held path lists | untouched: restart, worker and HITL recovery code unchanged | - |
| FRZ-REC-03 | PASS | untouched | held path lists | untouched: resume and identity code unchanged | - |
| FRZ-REC-04 | PASS | untouched | held path lists | untouched: replay code unchanged | - |
| FRZ-REC-05 | PASS | untouched | R6 certification document | untouched: fork semantics and their document unchanged | - |
| FRZ-REC-06 | PASS | WOULD PASS | `distributed/contracts/kv_store.py`, `redis_kv_store.py` | durability mechanism members renamed; attestation is a typed object, its acceptance logic is unchanged | KV durability nodes |
| FRZ-REC-07 | PASS | WOULD PASS | `redrive_trusted_effect_bindings.py` (35, 45-49, 167-169, 229-290), redrive authority and dispatch admission | the binding check moved from contracts to runtime; the set of contract ids requiring full physical identity is the same single id | redrive nodes under `tests/unit/runtime/external_operations` |
| FRZ-REC-08 | PASS | untouched | R5 certification document, search for the old mechanism values under `docs` | untouched: the supported semantics and the document are unchanged | - |
| FRZ-REC-09 | PASS | untouched | held path lists | untouched: restore-relevant code unchanged | - |
| FRZ-REC-10 | PASS | untouched | held path lists | untouched: corruption detection families unchanged | - |

## Fingerprint pins

- None of the qualification test files that the verdict at `9d91c812` relies on names a changed product file.
- Files under `tests/qualification` that name changed product files and are related to these families, not checked
  for a digest or line pin: `harness_01/nexus_import_inventory.py` and `catalog.py` (FRZ-EXE-03),
  `governance/gr12/test_gr12_a4_residual_control_plane_surface_qualification.py` (FRZ-GOV-10),
  `trace_x/test_trace_x_p4_*` closed-world gates (FRZ-GOV-07, FRZ-GOV-08).
- `roadmap_replay_x/_afs_w7_05_final_pkg_prod_delta.py` line 350 still names the old redrive contract path. It is a
  production delta pin, moved after the G2 pin.

## Observations that fail no row here

- Capacity revision tokens, resource scopes and mutation types changed their string form. An approval left pending
  from before the upgrade cannot be parsed on resume; the parse precedes any mutation, so it does not apply.
- CI at `S`: `held-path-freeze` and `arch-freeze-manifest-drift` fail on pull request 2317 (pin-time items). The
  statement that the `full` profile failed two governance jobs on one getattr finding was not verified here.
  A green run is needed at M3.

## Limits

- No test was run at `S` and nothing was executed from its tree.
- D1 was read by diff for the plugin admission, execution authority, budget, policy loader and redrive paths, and by
  keyword scan for the host wiring files; the remaining D1 files (memory, RAG, vendor knowledge, media, local
  workspace wiring) were mapped by path and by the pin record, not read line by line.
- D2 observability, web search, document parser and scaling-policy provider files were mapped by path only; no
  EXE, GOV or REC input was identified in them.
- Implementer notes of the package units were not used as evidence. The PT-Q02 report, the RB-2 g7 findings and
  deferred findings DF-177 to DF-220 were not re-read for this file.
- The candidate head is expected to move once more before the pin. That delta is not covered.
