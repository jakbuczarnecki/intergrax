# T-IGX-046-G — ARCH-FREEZE node PT-G02 (W2): FRZ evidence surface gates and STATE-X citation repair (RC-1 scaffold)

Mandate: governance/mandates/M-002.yaml

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

History: preserve

## Scope

PT-G02 from WP-12: inventories/gates for BND-05/06, TYP-05, PLG/OWN/CTR/DEBT rows (WP-4 section C script/test part) and STATE-X citation repair. Ticket scaffold only in RC-1; depends on `T-AF2-TYP-MEASURE` replay for TYP-05 rows.

Sensitivity: UNVERIFIED (per WP-12 draft). Target branch: `arch-freeze/rw-train`.

## Plan digest

Plan digest: 4bf05b13d58fc76fcc0ee362d978d705666353dcc6140ee4eb1661f490e76cd6

Canonical plan: `governance/tickets/plans/PLAN_T-IGX-046-G.md` (to be added after sensitivity review).


## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-046-G.md`
- `tests/qualification/test_g02_frz_row_evidence_inventory.py`

## Review

Pending: independent reviewer session, different from the implementer session above.

Review: PASS @ 6759e9db4b9f03b2c79e0a7b4b891665ade72d2d
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

## Out of scope

Product-path remediation (rides W-F tickets); roadmap and FRZ checklist edits.

## RW traceability (GA.2R)

Traceability only (RW-PLAN-AUDIT finding M7, ticket T-IGX-078-B). This section grants no write authority and changes no scope, plan, plan digest, approval or lifecycle state.

This ticket owns no row of the RW CODE_FIX inventory.

| Audit row | Campaign A finding | Negative test named in the RW plan |
|---|---|---|
| NT-ROW-009 | A3-008 | NT-G02-01 |
| NT-ROW-016 | A3-018 | NT-G02-02 |

Binding: `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_bindings.v1.json`. Lane, hard predecessors, merge position and mandatory tests of this ticket are in the live plan `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`.

## AF-W3-BATCH-15-19 — bounded evidence reconciliation (2026-11-28)

Actual executor: Codex. Position 17 remains **draft / NO_PLAN**: `governance/tickets/plans/PLAN_T-IGX-046-G.md` is absent. Write set: this checkpoint only. No new gate, owner obligation, plan, approval or certification is created.

The existing inventory `governance/qualification/frz_evidence_surface_inventory.v1.json` and its presence tests `tests/unit/architecture/test_pt_g02_frz_evidence_surface_inventory.py` were published by ancestor `5b100965f42858816c1099664efd2eb48addfef4`. They inventory paths; existence does not prove complete FRZ coverage or current runtime enforcement.

| Obligation | Existing owner / evidence surface | Present / absent and remaining dependency |
|---|---|---|
| BND-05 | T-IGX-043-H; `test_rw_bnd05_runtime_context_construction.py` and `test_rw_bnd05_provider_switch_gate.py` under `tests/unit/architecture/`; RW-PLAN RED_AT_PREFIX record | Both gate files present; retain their scoped mechanism and published evidence, without transferring ownership |
| BND-06 | T-IGX-043-J; `tests/unit/architecture/test_rw_gates_transport_semantics.py` | Canonical gate absent; OP-B EVIDENCE_MISSING; the hosting/queue/HTTP regression is narrower evidence, not this gate |
| TYP-05 | T-IGX-051-G; `scripts/maintenance/measure_frozen_contract_typ05.py`, `tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py` | Measurement and baseline guard present; `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py` absent. T-AF2-TYP-MEASURE replay and the owner's reduction evidence remain required; no replay is claimed here |
| PLG | CODE_FIX owners remain T-IGX-043-J (01/02/06/07) and T-IGX-043-A (05); published `tests/qualification/ebh_6/_family_l9_evidence.py` | Family evidence module present. PLG-05 remains EVIDENCE_MISSING; PLG-02/07 keep RED_FIRST_OUT. The inventory does not assign a ticket owner or a new obligation for PLG-03/04/08 |
| OWN | CODE_FIX owners remain T-IGX-043-J (02), T-IGX-043-H (03/05); same EBH-6 family evidence module | Present, historically scoped evidence; the module explicitly limits its owner-matrix witness and does not prove a current whole-platform duplicate-owner scan. No new owner assigned for OWN-04 |
| CTR | CODE_FIX owner T-IGX-051-D (01/02/06); same EBH-6 family evidence module | Present; published evidence covers selected contract-purity/import guards, not an exhaustive current census. CTR-04 is not a CODE_FIX row; no new owner obligation is inferred |
| DEBT | T-IGX-051-H (02/03), T-IGX-051-F (04); `tests/qualification/ebh_6/test_ebh_6_mechanical_exit_gates.py` | Mechanical exit file present. DEBT-02/03 seeded-red evidence remains due to its existing owner; `tests/unit/architecture/test_rw_gates_partial_inventory.py` is absent for DEBT-04 |
| STATE-X citation | PT-G02; inventory `state_x_citation_repair`, finding A3-018 | Both cited roots exist: `tests/qualification/state_x/test_state_x_p0_baseline.py` and `_state_x_final_support.py`. This proves target existence only; the canonical NT-G02-02 file is absent |

Canonical bindings are unchanged: **NT-ROW-009 / A3-008 / NT-G02-01** -> `tests/qualification/test_g02_frz_row_evidence_inventory.py` (**absent**); **NT-ROW-016 / A3-018 / NT-G02-02** -> `tests/qualification/state_x/test_g02_citation_targets_exist.py` (**absent**). The existing presence-test file is not substituted for either binding.

`TERMINAL_DISPOSITION: EVIDENCE_RECONCILED_PLAN_REQUIRED`. Position 17 is not closed. PT-G02 plan preparation remains with the architecture authority; T-IGX-043-J, T-IGX-051-G and T-IGX-051-F retain their respective implementation scopes. This missing plan does not block independent authorized SUPPLY/TRUST qualification. No OP-B settlement, RB2 or FRZ promotion is performed.

Existing inventory-presence qualification: **9 passed** in `tests/unit/architecture/test_pt_g02_frz_evidence_surface_inventory.py`, execution SHA `a10324df78fa0b0749c35c03f3e7f7404560001c`, end SHA `57e8bf769a53c2858b49a48702103c0855625f67`. Shared log `.tmp/session/codex/af-w3-15-19/ptwf-trust-g02/pytest.log`, SHA256 `e475a385fedec95bc97df9abeb1bf8a2a0c4aba15a9cfd1b6395c301b6134ccb`; process exit **1** is due to 15 separate PT-WF failures. These nine passing presence assertions do not replace the two absent canonical NT-G02 bindings and do not alter draft lifecycle or terminal disposition.

## AF-W3-DIRECT-FUNCTIONAL-DELIVERY-07 — NT-G02-01 evidence-reference convergence (2026-11-30)

**F06-01..03:** 	ests/qualification/test_g02_frz_row_evidence_inventory.py — Markdown table-row anchor validation (F06-01), GA2R status consistency for canonical RED_FIRST_GA2R_RESULT.json refs (F06-02), AST-based pytest node resolution (F06-03). Focused negative and positive controls per plan digest 4bf05b13d58fc76fcc0ee362d978d705666353dcc6140ee4eb1661f490e76cd6.

**Witnesses:** G02 qualification batch **74 passed** exit **0**; ruff check/format exit **0**. PT-G02 remains **open** pending TYP-MEASURE; no ledger edits or FRZ promotion.

## T-AF2-TYP-MEASURE replay and NT-G02-01 repair (M-002)

Replayed at `origin/development` `8cde53913` with the tracked scripts (they replace the untracked session scripts named in `RC0_EVIDENCE.md`):
`uv run python -m scripts.maintenance.measure_frozen_contract_typ --json` and `..._typ05 --json`.

| Metric (788 files) | Value |
|---|---|
| `Any` | 138 |
| `object` | 358 |
| `getattr` / `hasattr` / `setattr` | 13 / 3 / 0 |
| TYP-05 string-keyed dispatch tables | 24 |
| TYP-05 string-key subscripts | 364 |
| TYP-05 `getattr` with string key | 12 |
| TYP-05 dispatch hint tokens | 178 |

Observation for the Operator-reserved 051-G `Any`/`object` decision (nothing decided here): `object` 358 is above both the mechanical pin (352) and the pending Operator packet (357) recorded in `typ_ratchet_baseline.v1.json`.

NT-G02-01: two controls failed on `development` because they required the live GA2R snapshot to still hold an unresolved row. They now seed their own `EVIDENCE_MISSING` row. The four 046-G / ratchet test files: 75 tests, all pass after the repair. This record promotes no FRZ row.

