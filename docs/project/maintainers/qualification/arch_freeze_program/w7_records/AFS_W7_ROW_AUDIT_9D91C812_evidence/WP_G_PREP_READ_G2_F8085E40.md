# Preparation read at G2 f8085e40 (not a verdict)

Item: AFS-W7-05-P139. Package: WP-G. Row read: FRZ-SEC-06 only. Date: 2026-12-25.
Tree read: `G2` = `f8085e40f474460bf00fa8cc0357d539f4cecd53`, compared with `ac333eac83a428f0db1f986fe63234cfb826320f` (same product tree as `9d91c8120c`).

This is a preparation read. It counts for nothing until a verdict is stated at a pinned M3. It changes no verdict, register or checklist, and it does not ratify `G2`.

## Result

| Row | Verdict at `9d91c812` | Result of this read |
|---|---|---|
| FRZ-SEC-06 | NOT DETERMINABLE (E) | WOULD PASS at this tree |

### Places read at G2

- Admission: `intergrax/core/plugins/admission.py` (`admit_entry_point_specs`, `require_entry_point_admitted`, `PluginProvenanceAdmission`), `intergrax/core/plugins/first_party.py`, `intergrax/core/plugin_env.py`, `intergrax/core/plugins/discovery.py`.
- Loaders: memory store discovery; RAG entry-point loading and the chunking, retriever and reranker bootstraps; policy rule and definition loaders; the four decision plugin loaders; execution authority and budget registries; tool selection and invocation pattern registries; vendor knowledge contribution catalog and compositions; integration, tool and skill catalog bootstrap; context bootstrap; security defense loader.
- Roots: the application wiring under `intergrax/applications/_shared/`, the local workspace connected-source and vendor composition, the governed contractor strict factory.
- A search of `intergrax`, `applications` and `agents` for `entry_points()` and `.load()` found one enumeration point, in `core/plugins/discovery.py`.

### Reason

The leg 1 and leg 2 gap was that only security defenses, context and the tool and skill catalog had provenance admission. At `G2` every entry-point loader listed above decides admission before import and requires provenance by default, or receives the root's `wiring_fails_closed` value (product profile or strict execution mode). Without a supplied admission, a root that requires provenance refuses or does not discover a third-party entry point. No shipped product or application code constructs a `PluginProvenanceAdmission`, so none admits third-party code by its own choice. The same search for other places of the defect found no runtime loader without admission that a product caller uses.

The scope exclusion X-2 (E2B, Modal, Daytona) is not counted for or against this result.

### Limits of the tree (recorded, not rated as failures by this read)

1. A host that supplies `AgentPackageTrustPolicy(forbid_unsigned_or_unqualified=False)` in a strict composition admits unsigned plugins. This is an explicit host policy; no shipped composition does it.
2. `load_entry_point_plugins`, `load_plugin_types` and `register_plugins` in `core/plugins/discovery.py` apply no admission. They are exported, and no product caller was found.
3. `bootstrap_catalogs`, `bootstrap_context_catalog` and `register_plugins_with_report` default to not requiring provenance; the product callers read pass the posture. The custom-host recipe in `applications/TIER3_READINESS.md` (lines 67-77) calls `bootstrap_catalogs(discover_entry_points=True)` without a posture, so a host that copies it admits unsigned plugins. Class D-IN: state the posture in the recipe.
4. The re-hash of installed files is composed by `wire_application_environment`; a direct builder given a raw admission checks the version only.
5. First-party recognition does not detect a distribution that writes files into the platform package, or code already in the process (limit as OD-AF-58 states it).
6. The lab posture admits an unattested third-party entry point, by design.

Limits 1-3 are the ones a later verdict has to weigh. This read finds that they do not contradict the row, because the composed strict and product roots are fail closed and ADR-PDC-06 (OD-PDC-SCOPE-07) asks for refusal in strict profiles.

## What must be confirmed at M3

1. The M3 product tree equals `G2` (or any difference is re-read).
2. Needs run at M3, all nodes passed, none skipped:
   - `tests/unit/runtime/security/test_sec_06_decision_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_sec_06_execution_policy_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_sec_06_memory_rag_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_sec_06_policy_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_sec_06_tool_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_supply_host_helper_entry_point_provenance.py`
   - `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py`
   - `tests/unit/core/plugins/test_sec_06_entry_point_admission_step.py`
   - `tests/unit/core/plugins/test_sec_06_first_party_recognition.py`
   - `tests/unit/applications/test_sec_06_root_provenance_forwarding.py`
   - `tests/unit/runtime/vendor_knowledge/test_contribution_catalog.py`
   - the leg 1 plugin trust nodes, including `tests/qualification/pdc_x/d6/test_d6_amendment1_gap_closures.py` (`test_d6_r016_*`)
3. Of the `test_sec_06_*` files, only the root forwarding file carries the `gate` marker. A `-m gate` lane does not select the others, so the success of `ci full` is not evidence for them; the run must name the files. The two JUnit artifacts of the push run at the merge commit (`governance-fast`, `adas-tests`) show none of the `sec_06`, provenance or vendor knowledge classes.
4. The record and pin of M3.

## Other WP-G rows this delta may disturb (names only, not rated)

| Row | Path of the delta |
|---|---|
| FRZ-SEC-03 | `intergrax/runtime/nexus/tools/tool_loop.py` |
| FRZ-SEC-08 | `intergrax/runtime/nexus/tools/tool_loop.py`, `intergrax/applications/_shared/context_wiring.py` |
| FRZ-SEC-09 | memory wiring under `intergrax/applications/_shared/`, `intergrax/memory/resolver/discovery.py` |
| FRZ-TEN-04 | `intergrax/rag/bootstrap/`, memory wiring, `intergrax/applications/_shared/harness_host_runtime.py` |

The list comes from the overlap between the delta paths and the subjects of each row's relied tests. It is not a trace of each node.

## Limits of this read

- No test was run. CI results were not used as evidence for the SEC-06 nodes (see above).
- Not every changed test file was read; node names and trust assertions were searched.
- The PT-Q02 report section 6.3, the DF rows that name SEC-06 and the RB-2 g7 finding F-G7-03 were read as pointers only; their ratings were not adopted.
- `scripts/` was not searched for entry-point loading. Loading of code by mechanisms other than package entry points was not searched for, apart from the context engine reference check (import only after the permitted-reference check).
- No dependency of this row on an open Operator question was found.
