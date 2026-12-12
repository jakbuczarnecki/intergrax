# AFS-W3-20 regression gates and FRZ evidence surface

Record of results for block AFS-W3-20 of the ARCH-FREEZE delivery specification. It routes evidence only: it promotes
no FRZ row and changes no qualification status.

## What already existed

- PT-G02 family inventory (`governance/qualification/frz_evidence_surface_inventory.v1.json`) and its gates
  (`test_pt_g02_frz_evidence_surface_inventory.py`, `test_g02_frz_row_evidence_inventory.py`,
  `test_g02_citation_targets_exist.py`). The inventory file is unchanged.
- FRZ-PLG-08 regression with seeded refusals (`test_rw_plg08_dynamic_registration_scope.py`).
- PT-T01 posture matrix and tracked negatives (`tests/unit/campaign_b/`).

## Added

- Per-row gate map with a completeness gate:
  `tests/unit/architecture/test_pt_g02_frz_regression_gate_map.py`. It binds every FRZ-OWN, FRZ-CTR and FRZ-PLG row
  to a collected seeded red case or to a pinned residual, including FRZ-OWN-01, FRZ-CTR-03, FRZ-CTR-05, FRZ-PLG-01
  and FRZ-PLG-02, which the family inventory does not list.
- FRZ-PLG-03 gate: `tests/unit/architecture/test_rw_plg03_provider_discovery_owner.py`. Only
  `intergrax/core/plugins/discovery.py` reads installed entry points.
- Seeded red case for the NT-PLG-01 probe (`tests/unit/applications/test_nt_plg_red_first_probes.py`).

- FRZ-CTR-03 gate: `tests/unit/architecture/test_rw_ctr03_pseudo_contract_dicts.py`, with seeded violations. A
  pseudo-contract dict is a `dict`, `Dict`, `Mapping` or `MutableMapping` that is bare or `[str, Any|object]`, in a
  parameter, return, annotated attribute or type alias under `intergrax/contracts`. The existing 140 sites in 56
  modules are pinned per module and are not accepted contracts; the pin moves only with the count.
- FRZ-OWN-04 (PDC-D1-R004): seeded second `AgentRegistry` and seeded shadow registry cases in
  `tests/qualification/pdc_x/d1/test_d1_adversarial_lifecycle.py`.
- Map bindings for FRZ-PLG-01 (`test_r005_duplicate_and_non_contract_registration_rejected`) and FRZ-PLG-02
  (`test_external_chunker_entry_point_uses_normal_splitter_and_profile`, a positive witness with mutation evidence in
  `AFS_W3_07_RED_GREEN_RECORD.md`).

Each map entry states its scope. A mapped gate covers that scope only, not the whole row.

## Residuals

| Item | State |
|------|-------|
| FRZ-OWN-01 | No gate: the ownership manifest is a draft until its final form is accepted. |
| FRZ-CTR-05 | No gate: no accepted, testable cohesion criterion; stating one changes the requirement. |
| FRZ-CTR-03, FRZ-CTR-04, FRZ-OWN-04, FRZ-OWN-05, FRZ-PLG-01 | Partial gates; scope stated in the map. |
| FRZ-PLG-02 | Disposition under X-3 is unchanged by this block. |
| FRZ-PLG-08 (T-IGX-078-E) | Regression present; the scope decision (DP-37) stays reserved. |
| T-IGX-065-A held rows NT-04b, NT-07 | Reserved Operator decision Q-T01-01. |
| T-IGX-065-A NT-15e, NT-08 | Conditional on their owning work (Q-WF-15, PT-WD). |

## Verification

Targeted files only (the two new modules, the changed probe, the existing PT-G02 inventory gate and the mapped gate
modules), 14 files in one run with `--extra dev-ci`: 131 passed on 2026-12-11. Independent audit and any row
promotion are not part of this block.

Follow-up on 2026-12-11: only the added or changed gate files were run (the CTR-03 gate, the D1 adversarial module and
the gate map).
