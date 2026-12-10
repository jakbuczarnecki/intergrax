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

Source: [`ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`](./ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md). The register is parsed by `verify_arch_freeze_plan_traceability.py` and its rows are point-in-time records, so no status column is edited; the dispositions live here. Result: every row is CLOSED, ASSIGNED to a named AFS task, or OUT with a reason; rows without a disposition: **0**. Closing a row here is a code or gate finding at `1cced0ea3`, not an FRZ promotion; independent acceptance stays with the W7 family promotions.

### 2a. Wave-1 rows (first table)

| Rows | Disposition |
|---|---|
| FIND-PRECHECKLIST-HEAD .. FIND-B1-SHA-PAYLOAD (11) | CLOSED: DISPOSITION recorded in the register; strict-certify green (section 1) |
| FIND-CW-EXTRACTOR-UNKNOWNS, FIND-CW-UNRESOLVED-IMPORTS | CLOSED: `mandatory_undisposed_count=0`, `unresolved_mandatory_pairs=0` (section 1) |
| FIND-BND03-DEBT-STALE | CLOSED: section 3 |
| FIND-DEBT-REG | ASSIGNED AFS-W2-03 (debt register freeze preparation), together with FIND-AF2-15; no new evidence is claimed here |
| FIND-VBN-PARTIAL | ASSIGNED AFS-W5-10 (VBN dossier final; legacy T-AF2-VBN-DOSSIER maps there). Not W3: the open item is the independent acceptance of the VBN dossier at the G2 tree, a documentation and audit deliverable with no product-code change; a W3 task cannot produce it before the tree is final |
| FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE | CLOSED per the register currency note (B6 SHA and `accepted_baseline_sha` recorded); status owner: roadmap |
| FIND-PATHB-LIVE, FIND-PROD-REACH-DEFERRED | OUT: INFO, historical |

### 2b. FIND-AF2-01..23 (MEP-AF2 section F)

| Row | Disposition and evidence |
|---|---|
| -01 runtime to applications imports | CLOSED (code): `grep -rnE "(from\|import) intergrax\.applications" intergrax/runtime` finds no import (one docstring mention in `runtime/wiring/llm_resolver.py:6`); `scripts/maintenance/check_intergrax_no_applications_imports.py` exit 0; `tests/unit/runtime/architecture/test_hardening_3_layer_boundary_gate.py` 8 passed. CI enforcement of the gate: AFS-W3G-04 and AFS-W4E-03 |
| -02 agents imports (DP-14) | CLOSED (code): `check_agent_registry_bypass.py` OK and `check_agents_no_tier3_imports.py` OK. Placement and AST gates remain in AFS-W3-01; enforcement AFS-W4E-03 |
| -03 roadmap RM@499 independence | ASSIGNED AFS-W2-01 (RM@499 entry record) and AFS-W7-22 (ENTRY L499 check). Non-W3: it is an entry-condition and independence record, not a product change |
| -04 required checks on `development` | ASSIGNED AFS-W2-10 (S01-S03 settings) and AFS-W4E-01 (programmatic enforcement, S04) and AFS-W4E-03 (S06). Non-W3: repository settings and enforcement wave |
| -05 Regression gate red at HEAD | ASSIGNED AFS-W3-22 (known-red product fixes) and the AFS-G2-01 candidate run (green CI at the candidate SHA) |
| -06 historical PASS replay | ASSIGNED AFS-W7-05 (historical-PASS requalification). Non-W3: requalification needs the final tree |
| -07 checklist vocabulary | ASSIGNED AFS-W5-04 (checklist A/B split), non-W3: documentation |
| -08 package consistency, validator hard-codes | ASSIGNED AFS-W2-01 (SSOT reconciliation) |
| -09 tenant | ASSIGNED AFS-W3-18 |
| -10 supply chain | ASSIGNED AFS-W3-13 |
| -11 trust boundary | ASSIGNED AFS-W3-12 |
| -12 runtime and recovery | ASSIGNED AFS-W3-10 and AFS-W3-11 |
| -13 dormant capability contract marks | ASSIGNED AFS-W3-14 and AFS-W3G-05 (manifest drift gate), final manifests AFS-W5-08 |
| -14 claimed missing features (DS-EXC) | ASSIGNED AFS-W2-12 (scope decisions DS-1..DS-4, DS-EXC); an Operator decision, not code |
| -15 DEBT-04/05 partial and deferred rows | ASSIGNED AFS-W2-03 (register) and AFS-W3-14 (debt/registry rows), with the RW train tasks above |
| -16 known-red classes | ASSIGNED AFS-W2-05 (classification) and AFS-W3-22 (fixes) |
| -17 C10/C15 limits (DIST-SCALE-X envelope) | ASSIGNED AFS-W5-10 (VBN dossier carries the scoped envelope). Non-W3: documentation of limits |
| -18 ACT-N11 fragility, product change voids activation | OUT of architecture scope: a process constraint of the legacy RW train (development hold, plan section K); under the AFS ordering the candidate SHA is re-audited at AFS-G2-01 |
| -19 workflow source probe | CLOSED (FALSE), already per the register |
| -20 freeze manifests | ASSIGNED AFS-W3G-05 and AFS-W5-08 |
| -21 single plan | CLOSED, already per the register (OD-AF-00) |
| -22 TYP-02..05 feasibility | CLOSED for the measurement: section 4 (baseline exists, gate exit 0, negative tests green). Reduction work: AFS-W3-16 and AFS-W3-17 |
| -23 18 CODE_FIX findings without negative tests | ASSIGNED AFS-W3-24 (OP-B red-first settlement) |

Count: rows closed here or in the register 9 of the AF2 table plus wave-1 closures; every other row is ASSIGNED (W3 unless justified above) or OUT. **0 rows lack a disposition.**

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
