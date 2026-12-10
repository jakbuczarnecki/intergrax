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

Source rows: [`ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`](./ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md) (rows are parser-read and unchanged). Open in architecture scope: **0**.

| Register rows | State at this SHA | Closure |
|---|---|---|
| FIND-PRECHECKLIST-HEAD .. FIND-B1-SHA-PAYLOAD (11 rows) | DISPOSITION recorded; closed-world gates and strict run green (section 1) | closed |
| FIND-CW-EXTRACTOR-UNKNOWNS, FIND-CW-UNRESOLVED-IMPORTS | `mandatory_undisposed_count=0`, `unresolved_mandatory_pairs=0` | closed |
| FIND-BND03-DEBT-STALE | section 3 | closed |
| FIND-DEBT-REG | debt register reconciliation (AFS-W2-03 scope) | closed here, owner AFS-W2-03 |
| FIND-VBN-PARTIAL | independent acceptance at the freeze SHA | assigned: AFS-W5-10 |
| FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE | B6 SHA and `accepted_baseline_sha` recorded (register currency note); not closed-world gaps | closed (status owner: roadmap) |
| FIND-PATHB-LIVE, FIND-PROD-REACH-DEFERRED | INFO, historical | not a gap |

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
