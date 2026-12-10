# AFS-W2-04 - closed-world register, BND-03B reconciliation, typing measurement

Specification: [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md), task AFS-W2-04. Candidate SHA: `1cced0ea363babffc65abdffae30df7e40786980` (development at task start). This record promotes no FRZ row; the final strict-certify run stays in AFS-G2-01.

## 1. Closed-world strict-certify

Command: `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/w2-04/b1` - exit code `0` (output kept under `.tmp/session/w2-04/`, untracked).

| Field | Value |
|---|---|
| `execution_sha` | `1cced0ea363babffc65abdffae30df7e40786980` |
| `strict_pass` / `strict_fail_reasons` | `true` / `[]` |
| `closed_world_gates_pass` | `true` |
| `mandatory_undisposed_count` | `0` (was 7 in `CLOSED_WORLD_RERUN_EVIDENCE.md`) |
| `unresolved_mandatory_pairs` / `unknown_modules` | `0` / `0` |
| `extractor_unknown_nodes` | `17`, all carrying a mandatory disposition |
| `inventory_digest` | `8405e8dfd44daed66b3b7b97c4804bcfec0a7680b92e0d696c7ece0657f994bd` |

## 2. Closed-world gap register for architecture scope

Source: [`ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`](./ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md). The register is parsed by `verify_arch_freeze_plan_traceability.py` and its rows are point-in-time records, so no status column is edited; the dispositions live here. Result: every row is CLOSED or ASSIGNED to a named AFS task; rows without a disposition: 0; rows whose owner is not a W3 task: 9 (see status below). CLOSED for -01, -02 and -22 means the code or gate finding is resolved at `1cced0ea3`; promotion still needs independent acceptance at the FREEZE SHA. -23 is closed at the plan-naming level only: 8 negative-test files are still to be created. None of this is an FRZ promotion; independent acceptance stays with the W7 family promotions.

### 2a. Wave-1 rows (first table)

| Rows | Disposition |
|---|---|
| FIND-PRECHECKLIST-HEAD .. FIND-B1-SHA-PAYLOAD (11) | CLOSED: DISPOSITION recorded in the register; strict-certify green (section 1) |
| FIND-CW-EXTRACTOR-UNKNOWNS, FIND-CW-UNRESOLVED-IMPORTS | CLOSED: `mandatory_undisposed_count=0`, `unresolved_mandatory_pairs=0` (section 1) |
| FIND-BND03-DEBT-STALE | CLOSED: section 3 |
| FIND-DEBT-REG | ASSIGNED AFS-W3-14 (scope DEBT-04, REG-09: debt/registry rows), with AFS-W2-03 (register freeze preparation) and FIND-AF2-15 |
| FIND-VBN-PARTIAL | ASSIGNED AFS-W5-10 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): no W3 task covers the VBN dossier; the open item is the independent acceptance of the dossier at the G2 tree, a documentation and audit deliverable that a W3 task cannot produce before the tree is final |
| FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE | CLOSED per the register currency note (B6 SHA and `accepted_baseline_sha` recorded); status owner: roadmap |
| FIND-PATHB-LIVE, FIND-PROD-REACH-DEFERRED | CLOSED: INFO rows, historical, no action |

### 2b. FIND-AF2-01..23 (MEP-AF2 section F)

| Row | Disposition and evidence |
|---|---|
| -01 runtime to applications imports | CLOSED (code): `grep -rnE "(from\|import) intergrax\.applications" intergrax/runtime` finds no import (one docstring mention in `runtime/wiring/llm_resolver.py:6`); `scripts/maintenance/check_intergrax_no_applications_imports.py` exit 0; `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py` 8 passed. CI enforcement of the gate: AFS-W3G-04 and AFS-W4E-03 |
| -02 agents imports (DP-14) | CLOSED (code): `check_agent_registry_bypass.py` OK and `check_agents_no_tier3_imports.py` OK. Placement and AST gates remain in AFS-W3-01; enforcement AFS-W4E-03 |
| -03 roadmap RM@499 independence | ASSIGNED AFS-W2-01 and AFS-W7-22 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): no W3 task covers the RM@499 entry and independence record |
| -04 required checks on `development` | ASSIGNED AFS-W4E-01 (with AFS-W2-10 and AFS-W4E-03) - SPEC CONTRADICTION (requirement says W3; escalated to Operator): repository settings and enforcement, no W3 task covers them |
| -05 Regression gate red at HEAD | ASSIGNED AFS-W3-22 (known-red product fixes) and the AFS-G2-01 candidate run (green CI at the candidate SHA) |
| -06 historical PASS replay | ASSIGNED AFS-W7-05 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): requalification needs the final tree, no W3 task covers it |
| -07 checklist vocabulary | ASSIGNED AFS-W5-04 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): checklist documentation, no W3 task covers it |
| -08 package consistency, validator hard-codes | ASSIGNED AFS-W2-06 (T-AF2-VALIDATOR-AMEND, per `arch_freeze_program/ARCH_FREEZE_NODE_AFS_DISPOSITION.md:120`) and AFS-W2-01 (T-AF2-SSOT-RECONCILE-B, the register and matrix statuses) - SPEC CONTRADICTION (requirement says W3; escalated to Operator): no W3 task covers validators or SSOT reconciliation |
| -09 tenant | ASSIGNED AFS-W3-18 |
| -10 supply chain | ASSIGNED AFS-W3-13 |
| -11 trust boundary | ASSIGNED AFS-W3-12 |
| -12 runtime and recovery | ASSIGNED AFS-W3-10 and AFS-W3-11 |
| -13 dormant capability contract marks | ASSIGNED AFS-W3-14 and AFS-W3G-05 (manifest drift gate), final manifests AFS-W5-08 |
| -14 claimed missing features (DS-EXC) | ASSIGNED AFS-W3-23 (absorbed scope: each item landed or dispositioned VOID/SUPERSEDED/RESIDUAL; residual decision OD-AF-10), with the DS-EXC scope decision in AFS-W2-12 |
| -15 DEBT-04/05 partial and deferred rows | ASSIGNED AFS-W3-14 (DEBT-04, REG-09) and AFS-W2-03 (register), with the RW train tasks AFS-W3-10..13 |
| -16 known-red classes | ASSIGNED AFS-W2-05 (classification) and AFS-W3-22 (fixes) |
| -17 C10/C15 limits (DIST-SCALE-X envelope) | ASSIGNED AFS-W5-10 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): a documentation of limits (C10/C15 are operator-freeze exclusions, spec X-6); no W3 task covers it |
| -18 ACT-N11 fragility, product change voids activation | ASSIGNED AFS-G2-01 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): a process constraint of the legacy RW train; no W3 task covers it, the candidate SHA is re-audited at AFS-G2-01 |
| -19 workflow source probe | CLOSED (FALSE), already per the register |
| -20 freeze manifests | ASSIGNED AFS-W3G-05 and AFS-W5-08 - SPEC CONTRADICTION (requirement says W3; escalated to Operator): W3G is a separate stage from W3 and AFS-W5-08 is W5; no W3 task covers the final freeze manifests |
| -21 single plan | CLOSED, already per the register (OD-AF-00) |
| -22 TYP-02..05 feasibility | CLOSED for the measurement: section 4 (baseline exists, gate exit 0, negative tests green). Reduction work: AFS-W3-16 and AFS-W3-17 |
| -23 18 CODE_FIX findings without negative tests | CLOSED: T-AF2-RW-PLAN maps to AFS-W2-12 (done). `rw_plan.v1.json` `audit_ids_18` lists 18 rows, each with a named negative test (`NT-ROW-001..018`), and `code_fix_inventory` has 39/39 entries with `negative_test_id`; `uv run python scripts/governance/verify_rw_plan_phase_check3.py` exit 0: `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`. 8 of the 18 named test files are `state: new` (A4-011, A4-006, A3-008, A6-001, A6-002, A6-006, A5-001, A3-018); their owning tickets create them in W3 |

Count for FIND-AF2-01..23: CLOSED 6 (-01, -02, -19, -21, -22, -23); ASSIGNED to a W3 task 9 (-05, -09, -10, -11, -12, -13, -14, -15, -16); ASSIGNED outside W3 with SPEC CONTRADICTION 8 (-03, -04, -06, -07, -08, -17, -18, -20). With FIND-VBN-PARTIAL from the wave-1 table the contradiction rows are **9**.

**Status: AFS-W2-04 partially met: 9 gaps pending an Operator disposition of the W3-only requirement** (spec line 230: every gap closed or assigned to a W3 task; no W3 task's scope covers FIND-VBN-PARTIAL, FIND-AF2-03, -04, -06, -07, -08, -17, -18, -20). Their owner tasks are named above; they are not claimed as met.

## 3. BND-03 / HIST-F-BND-03B reconciliation (DP-21)

- HIST-F-BND-03B claimed Tier-0 dynamic imports of Tier-3 product manifests in `intergrax/applications/_shared/product_manifest_registry.py`. At this SHA the module has static imports only and a `register_product_manifest` / `iter_product_manifests` registry that Tier-3 catalog wiring fills (`applications/shipped_product_manifest_catalog.py`, commit `01b3e1961`, T-IGX-034-B). The stale closed-world entry `unknown:dynamic:...product_manifest_registry.py:30` no longer matches a node.
- Evidence: `tests/unit/architecture/test_bnd03b_product_manifest_registry_gate.py` green; the L2-BND reconciliation of `intergrax/runtime/execution/{debug_lab_nexus_loop,host_observability_composition}.py` is in [`ARCH_FREEZE_B2_BND03_EVIDENCE_RECONCILIATION.md`](./ARCH_FREEZE_B2_BND03_EVIDENCE_RECONCILIATION.md); this strict run (section 1) has no Tier-0 to Tier-3 closed-world failure.
- Disposition: HIST-F-BND-03B is remediated in code and reconciled. FRZ-BND-03 stays OPEN until independent PASS at the freeze SHA (AFS-W7-08); AFS-W3-01 owns any remaining reverse-dependency work.

## 4. Typing measurement baseline (TYP-02/04/05, OD-AF-11)

The machine-readable baseline already exists and is consumed; this task adds no duplicate.

- Baseline JSON: `governance/qualification/typ_ratchet_baseline.v1.json` (`metrics` for any/object/getattr/setattr/hasattr; `typ05.totals` for string-key dispatch). Operator choice P-1b (2026-12-04) is recorded in `baseline_metadata`; no open decision blocks the measurement.
- Consumer: `scripts/maintenance/check_frozen_contract_typ_ratchet.py` (measurers `measure_frozen_contract_typ.py`, `measure_frozen_contract_typ05.py`); exit 0 `TYP_RATCHET_PASS` at this SHA.
- Referenced by: AFS-W3-16 (ratchet baseline = TYP-MEASURE count; "a new Any/object fails") and AFS-W3-17 (refreshed baseline). Negative tests: `test_rw_typ_ratchet_new_any_fails.py`, `test_rw_typ_ratchet_new_object_fails.py`, and new `test_afs_w2_04_typ_baseline_consumed.py` (schema, gate pass, seeded TYP-05 regression fails).

| Metric | Measured now | Baseline ceiling |
|---|---|---|
| any | 138 | 138 |
| object | 352 | 358 |
| getattr (typ gate) | 0 | 13 |
| hasattr | 3 | 3 |
| string_keyed_dispatch_tables | 24 | 24 |
| string_key_subscripts / getattr_string_key / dispatch_hint_tokens | 364 / 0 / 178 | 364 / 12 / 178 |

The ceilings for object and getattr are looser than the measurement; tightening them is the baseline refresh of AFS-W3-17, not changed here.
