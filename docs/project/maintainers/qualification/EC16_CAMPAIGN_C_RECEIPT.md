# EC-16 / R16 Campaign C receipt, second pass (M-003)

Revision: `development` `c184d0573` (includes EC-24 and EC-17 receipts). Supersedes the replay results of `EC15_EC16_EVIDENCE_RECEIPT.md`. Windows, Python 3.12. Not an independent audit; no acceptance is claimed. No ledger, pin, fixture or assertion was changed.

## Preregistered inputs (sha256 taken before any run)

| Test module | sha256 |
|---|---|
| compat_x/test_compat_x_deprecation_r5_p0_gates.py | `3dd6c72e76b62cb8326b52ae874349bfbaa8acb4c11e672e875c56a3b70f75f8` |
| compat_x/test_compat_x_deprecation_r5_shim_reconciliation_pure.py | `775400a0208845e1ace809f7c08d23b4ce079e6b70c6d27180b40303537c7f28` |
| roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py | `2b2d3db09e2af0e4ada5d46d29dd4fd4c46ae621844e90b27dc62f0b27c3f9eb` |
| roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py | `fef51e78a613ca8f6b94ce7698e55f23ad7df7c65a126698a2c4df84dec18b23` |
| control_planes/ctrl_x/test_ctrl_x_proof_replay_gates.py | `cedabd90630bc999f21252b76f70e616f391221415bb8392f8b02bef9b9be578` |
| dup_x/test_dup_x_mechanical_exit_gates.py | `3fbed4fc8c9b72d55c1133e0277ded44eff0309d7b2580fe49d86d318d1d9b63` |
| unit/governance/test_pdc_x_inventory.py | `55afe9201bcef3b26edeb9915a3ca23340f6cc9331ea2f2006b4c58b9cd8a2d7` |
| unit/governance/test_pdc_x_requirements.py | `9fbf7d202702f3219b008409afe737bf7ff06ba70c1b9418becd7526c374b72c` |
| unit/governance/test_pdc_x_wbs.py | `2fb312f1ec3da9e52748aea85d2d7d3d3d1399ce5977cab842ae04c2378838bf` |

## Surfaces (18/18 classified, no UNKNOWN; `campaign_c_requalification` exit 0 without replay)

| Surface | Class | Owner gate | Result at this revision |
|---|---|---|---|
| CTRL-X, DUP-X, PDC-X | TARGETED_REPLAY | PT-Q12 / PT-Q05 / PT-Q13 | Replay green: 45 passed (CTRL-X, DUP-X, PDC-X together). Classification record is INVALIDATED (1652 product input paths changed); owner must reclassify. |
| COMPAT-X | TARGETED_REPLAY | PT-Q12 | 41 passed, 1 failed (19m39s). Blocker B1. |
| ROADMAP-REPLAY-X | TARGETED_REPLAY | PT-Q05 | Whole directory 65 passed, 5 failed; 3 in the layer witness. Blocker B2. |
| TOOL-LIFE-X, SKILL-X, DIST-SCALE-X, TENANT-X, CONFIG-X, GOV-X, TRACE-X, STATE-X, EBH-5/6/7, ENT-AUDIT-X, IIAC, MCP-SERVER-X | FULL_REQUAL_REQUIRED | PT-Q08, Q12, Q09, Q07, Q12, Q12, Q06, Q06, Q11, Q13, Q11, Q07 | INVALIDATED; formal requalification stays with the PT-Q owner gate (a replay never settles it). |
| CODEOWNERS_DELTA | NO_PRODUCT_DELTA | PT-Q13 | INVALIDATED at the record revision; owner reconfirms. |

## Exact blockers (Operator or owner)

- B1 (COMPAT-X, `test_r5_p0_closed_world_gate_passes_on_current_head`): three added shim candidates are not in `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`: `intergrax/runtime/adaptive/agent_design_search/{promotion_approvals,promotion_owner_adapters,sqlite_experience_store}.py` (AHE-W6, #1131). They are ordinary modules detected only because their source contains the word "adapter" (`promotion_owner_adapters` also by path marker). Fix needs an owner decision: accept the three paths into the delta fixture, or change the detector. The accepted delta is an acceptance record, so not decided here.
- B2 (ROADMAP-REPLAY-X): `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero` (plus `test_r2_reconciliation_clean_at_head`, `test_r2_ecap_counter_matches_mechanical_counters` outside the witness). All follow from production paths changed since the DUP-X acceptance pin without a disposition (`_prod_delta_disposition.py`); counters read 3 vs 0. Needs the owner's re-pin or disposition of the delta.
- B3: formal PT-Q05..PT-Q13 gates and independent audit of the 13 non-replay layers.

## Findings

- EQOA-A6-004: already stated by the audit coverage artifact (`intergrax/platform/enterprise_audit/digests.py`); disposition recorded by ENT-AUDIT-X, unchanged.
- EQOA-A3-004: open; re-judging the three disputed HIST-85 rows needs the owner and an independent audit.

Result: R16 not met. Product defects fixed: 0 (both red replays are stale acceptance records, not runtime defects). Open: B1, B2, B3, A3-004.
