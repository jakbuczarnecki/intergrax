# ECS-S5-30 surface classification record (Campaign C, R16)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-30; R16; C-DOC, C-RUN; V-RUN, V-DOC).

Product revision (the one base for the whole classification): `5da1f1462bfc8168581bba5ccc2b21e5b0f11160`. `6dad587fa` (PR 1710) and `8120018b3` (PR 1717) are ancestors of it (`git merge-base --is-ancestor`, checked at the start).

This record was written by the implementer of ECS-S5-30. It is not an independent verification; a separate agent verifies it.

## Counting: 18 surfaces

The specification lists 20 tokens. `EBH-5`, `EBH-6` and `EBH-7` are one surface, one id `EBH-5/6/7` in `CAMPAIGN_C_LAYER_IDS` (`intergrax/core/qualification/campaign_c_requalification.py`), so the list yields 18 rows. The EBH row has three parts, each with its own qualified revision. A test checks that the ids of the JSON equal `CAMPAIGN_C_LAYER_IDS`.

## Method

1. Qualified revision: for each surface the last qualification record was found with `git grep` and the revision it names was bound; every revision is verified with `git cat-file -t` (commit) and `git merge-base --is-ancestor <rev> <base>`. Roadmap and EQO line numbers are stale and were not used as the record.
2. Path set: derived from the gate files tracked at the base (a regex per surface). The imports and path string literals of each gate module are resolved to product files or directories; an anchor regex adds the surface's own modules. This is the defining source, not a guess from names.
3. Delta: `git diff --name-status -M <qualified revision> <base>` over `intergrax`, `agents`, `applications`, `scripts`, `.github`, `tests`, filtered by path-set membership (old or new name); commits from `git log` over the same range.
4. Change kind per path (AST comparison with docstrings removed): `added`, `deleted`, `moved` (identical blob), `textual` (AST equal), `behaviour` (AST differs), `record_text` (md and txt), `data` (non-Python).
5. Impact judgement: per path group, written in `SURFACE_JUDGEMENTS.json` and merged by the builder. A judgement says what area changed and which qualified claim it can touch; it is not a reading of every diff.
6. Class rules: `NO_PRODUCT_DELTA` needs zero behaviour-bearing changes (textual and record text only; `moved` does not count). `TARGETED_REPLAY` needs a mechanical, recomputable claim and an exact existing witness. `FULL_REQUAL_REQUIRED` is a formal certification over behaviour the delta touches, a claim that already failed, or a missing binding. No class was lowered for cost or feasibility. PT-Q gates stay with their ARCH-FREEZE owner; EC binds them and never reruns them.

Files: `build_surface_classification.py` (`--write`, `--check`), `SURFACE_CLASSIFICATION.json` (18 rows), `SURFACE_JUDGEMENTS.json` (human input). `--check` recomputes every git-derived part at the pinned base (about 1 to 2 minutes) and fails on any difference; the run also validates the required fields, the class set and the class-versus-delta rules.

## Result

Count per class: `NO_PRODUCT_DELTA` 1, `TARGETED_REPLAY` 3, `FULL_REQUAL_REQUIRED` 14, `UNKNOWN` 0.

| Surface | Class | Qualified revision | Record (names the revision) | Owner gate |
|---|---|---|---|---|
| TOOL-LIFE-X | FULL_REQUAL_REQUIRED | 1548640708 | TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md | PT-Q08 |
| SKILL-X | FULL_REQUAL_REQUIRED | 552e379845 | SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md | PT-Q12 |
| DIST-SCALE-X | FULL_REQUAL_REQUIRED | df485a9626 | DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md | PT-Q09 |
| TENANT-X | FULL_REQUAL_REQUIRED | 5ccb72fccd | TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md | PT-Q07 |
| CONFIG-X | FULL_REQUAL_REQUIRED | fac9a43f3b | CONFIG_X_CONFIGURATION_PROVIDER_VENDOR_ACTIVATION_CERTIFICATION.md | PT-Q12 |
| GOV-X | FULL_REQUAL_REQUIRED | b233c61b12 | GOV_X2_GOVERNANCE_EXECUTION_E2E_CERTIFICATION.md | PT-Q12 |
| CTRL-X | FULL_REQUAL_REQUIRED | 318a4d8355 | CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md | PT-Q12 |
| TRACE-X | FULL_REQUAL_REQUIRED | 69d8b111e8 | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md | PT-Q06 |
| STATE-X | FULL_REQUAL_REQUIRED | bd54941d93 | STATE_X_FINAL_CURRENT_HEAD_CERTIFICATION.md | PT-Q06 |
| DUP-X | TARGETED_REPLAY | a7d83925b3 | DUP_X_CLOSURE_MATRIX.md | PT-Q05 |
| COMPAT-X | FULL_REQUAL_REQUIRED | 84b8739b8b (re-pin 1de775f897) | COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md | PT-Q12 |
| EBH-5/6/7 | FULL_REQUAL_REQUIRED | 33ecf19cc0 / 3c8e6122d4 / dc18e36d97 | EBH_5 reconciliation, EBH_6 ledger, EBH_7 ECAP audit report | PT-Q11 |
| ROADMAP-REPLAY-X | TARGETED_REPLAY | 7b85af7aea (older 5a3a05347a) | ECS-S5-36 A5_007_DISPOSITION_RECORD.md | PT-Q05 |
| ENT-AUDIT-X | FULL_REQUAL_REQUIRED | 32a9633440 | ent_audit_x/ENT_AUDIT_X_ARCH_FREEZE_HANDOFF.md | PT-Q13 |
| IIAC | FULL_REQUAL_REQUIRED | f8c29fb8df | IIAC_GOVERNANCE_OD01_ACTIVATION_TERMINAL_REPORT.md | PT-Q11 |
| MCP-SERVER-X | FULL_REQUAL_REQUIRED | eadb1c2116 | mcp_server_x/MCP_SERVER_X_FINAL_CLOSURE_REPORT.md | PT-Q07 |
| PDC-X | TARGETED_REPLAY | feaa2a87d4 | SCOPE_PREDECESSOR_INDEX.md (M1 row) | PT-Q13 |
| CODEOWNERS_DELTA | NO_PRODUCT_DELTA | 258bbf6abb | EQO_C_DRIFT.jsonl | PT-Q13 |

Delta counts per surface (changed paths by kind, commits since the qualified revision) are in `SURFACE_CLASSIFICATION.json` under `delta`; they are not repeated here so that one source stays authoritative.

## Replay list for ECS-S5-31

All run in the original Windows environment (no Docker, no new vendor). Each is the exact existing witness; this item did not run them.

- DUP-X: `tests/qualification/dup_x/test_dup_x_mechanical_exit_gates.py`, `test_dup_x_parent_closure_mechanical_gates.py`, `test_dup_x_closed_world_integrity.py`.
- ROADMAP-REPLAY-X: the six `tests/qualification/roadmap_replay_x/test_*.py` files of the ECS-S5-36 command plus `all_counters()` from `_closure_counters.py`; B1 must be scoped in the same run.
- PDC-X: `tests/unit/governance/test_pdc_x_inventory.py`, `test_pdc_x_requirements.py`, `test_pdc_x_wbs.py`.
- First steps (not a class reduction) for surfaces whose class stays FULL_REQUAL_REQUIRED: CTRL-X `test_ctrl_x_proof_replay_gates.py`; GOV-X `tests/qualification/governance/gov_x2`; COMPAT-X the two r5 files (after RP2); EBH-7 the whole `tests/qualification/ebh_7/` directory (A2-030 d).

CODEOWNERS_DELTA needs no replay.

## Carried blockers and findings

- B1 (unscoped `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py`, `b7cc95a8b`): carried into ROADMAP-REPLAY-X, TOOL-LIFE-X and STATE-X; ECS-S5-31 owns the scoping.
- B2 (962-path window, 951 paths without evidence): carried into every FULL_REQUAL_REQUIRED surface and DUP-X, PDC-X; this classification does not close it.
- B3 (counters 0 at FCS), B4 (independent acceptance of the register closure), B5 (roadmap line 574 text), B6 (`unresolved_replay_blockers` vacuous): B3 and B6 are carried into ROADMAP-REPLAY-X; B4 and B5 are not changed by this item.
- A2-030: b, c and d are carried into ROADMAP-REPLAY-X and EBH-5/6/7. A2-001, A2-002 and ECS-S5-34 D-1 into TOOL-LIFE-X; the COMPAT-X F1 failure into COMPAT-X.

## Parallel work

COMPAT-X and ROADMAP-REPLAY-X are re-pinned by ECS-S2-01-RP2 (branch `ecs-s2-01-rp2`). They are classified at this base only; none of that item's files were touched. Re-evaluate both rows when it merges.

## Limits and weakest judgements

- Path sets are over-approximations: gate scan roots such as `intergrax/runtime/` pull whole directories in, so changed counts for TENANT-X, CONFIG-X, CTRL-X, TRACE-X, STATE-X, COMPAT-X, EBH and PDC-X are upper bounds. References are resolved one level; indirect imports are not followed.
- `behaviour` means the AST differs after removing docstrings. It does not say the change is a defect, and the judgement per group is not a review of each diff.
- `delta.commits` is capped at 200 per surface; `commit_count` is the full count.
- EQO bindings corrected or disclosed: MCP-SERVER-X `c228799785` in the EQO row is the campaign baseline, the audited implementation is `eadb1c2116`; IIAC `f8c29fb8df` is a policy activation SHA, so verifier qualification is unbound; DIST-SCALE-X `df485a9626` is an operator scoped tip before publication; EBH needs three records. The terminal MCP verification report is on `mcp-p8-closure`, not on development.
- Classes raised against `EQO_C_DRIFT` / EC16: CTRL-X (gates changed, 542 behaviour changes) and COMPAT-X (F1 failure). The weakest judgements are the three TARGETED_REPLAY rows (ROADMAP-REPLAY-X because of B1 and B2, PDC-X because 61 gate files changed, DUP-X because two gate files changed) and GOV-X (smallest FULL delta; an Operator decision on whether the gov_x2 suite suffices is outside this item).
- TOOL-LIFE-X review at `889c64e6e` is NOT ACCEPTED (ECS-S5-34); nothing here changes that.
- Replays were not run (ECS-S5-31). No qualification status is changed by this record.
