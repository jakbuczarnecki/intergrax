# ECS-S5-31 part 1: requalification bindings (Campaign C)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S5-31; contract C-RUN; R16).
- Base revision: `cee8531e6b5f5fafca20ce15b47c2d618cd861a4` (contains PR 1726, the ECS-S5-30 classification).
- Machine-readable form: `REQUALIFICATION_BINDINGS.json`; checked by
  `tests/qualification/enterprise_campaign/s5_31/test_ecs_s5_31_requalification_bindings.py`.
- Meaning: this record **binds** surfaces to owner tasks or exact blockers. It is not a requalification, changes no
  qualification status and reruns no PT-Q gate. PT-Q gates stay with their ARCH-FREEZE owner.

## Why every owner task is open or planned

`ARCH_FREEZE_SHA_LADDER.md` lines 26-29: G2, R, FCS and M3 are all `NOT SET`. `KNOWN_RED_REGISTER.md` line 80 holds KR-08
EXPECTED-RED-UNTIL AFS-W4-02. `git log origin/development` shows no merge for AFS-W4-01..04, W5-01, W6-03..13 or W7-*
(only #1634 and #1537 match `AFS-W[4-7]`). The goal state outside Git was not available to this session.

## Binding table (14 FULL_REQUAL_REQUIRED surfaces)

Spec lines are in `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

| Surface | Binding | Owner task(s) | Proof (file:line) |
|---|---|---|---|
| TOOL-LIFE-X | BOUND | AFS-W6-03, W6-13, W7-17 | spec 1004 "TOOL-LIFE-X RA-1 independent re-audit at a pinned SHA"; FRZ-REL-01 spec 1489 |
| SKILL-X | **BLOCKED** | none | spec 1095 names it only as a legacy ref of AFS-W6-13 |
| DIST-SCALE-X | BOUND | AFS-W6-03, W6-13 | spec 1004 "DIST-SCALE-X independent audit at the scoped ceiling (no 14400 s soak)" |
| TENANT-X | BOUND | AFS-W6-06, W5-01, W7-06 | spec 1031, 859; WBS line 56 |
| CONFIG-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05 | FRZ-CFG-01 spec 1471 |
| GOV-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05 | FRZ-EXE-01 spec 1409; FRZ matrix line 353 |
| CTRL-X | rows bound, surface blocked | W6-05, W6-07, W7-02, W7-05, W7-12, W7-17 | spec 1426, 1489; FRZ matrix line 482 |
| TRACE-X | BOUND | AFS-W6-05, W5-01, W7-12 | spec 1022 "STATE-X and TRACE-X requalified"; 1426 |
| STATE-X | BOUND | AFS-W6-05, W5-01, W7-05 | spec 1022; 859 |
| COMPAT-X | rows bound, surface blocked | AFS-W2-05, W7-07, W7-05 | WBS line 58 T-B7-CMP-REVAL (PLANNED) |
| EBH-5/6/7 | EBH-7 bound; EBH-5, EBH-6 blocked | AFS-W6-11 (EBH-7, this pin is M3), W6-13 | spec 1076; FRZ-RPL-01 spec 1405 |
| ENT-AUDIT-X | BOUND | AFS-W6-08, W6-07, W7-02 | spec 1052 "ENT-AUDIT-X CLOSED per N3"; 1040 |
| IIAC | BOUND | AFS-W4-01, AFS-W4-02 | spec 775 "IIAC IN_FORCE bound to G2"; KR-08 line 80 |
| MCP-SERVER-X | BOUND | AFS-W6-06, W6-13 | spec 1031 "MCP-SERVER-X delta qualified" |

A gate id in the classification was not taken as proof; each row above was re-found in the ARCH-FREEZE sources.

### Exact blockers

| Surface | Missing input | Owner | Revision | Unblocking input |
|---|---|---|---|---|
| SKILL-X | no task produces an independent SKILL-X verdict; AFS-W6-13 depends on W6-03, 04, 06, 08, 11, none audits SKILL-X; MEP-AF2 fix lists (lines 71, 350) hold no SKILL-X gate | ARCH-FREEZE program owner (Operator decision) | review accepted with residuals at `91a3b0bad`; base `cee8531e6` | a task or Operator statement naming who audits SKILL-X at M3 (roadmap line 412: G-SKILL is a scoped limitation) |
| CONFIG-X, GOV-X, CTRL-X | tasks accept FRZ rows by family; none accepts the surface verdict | ARCH-FREEZE program owner | M3 (NOT SET) | W7-05 / W7-02 results naming the surface, or an Operator decision that row acceptance equals surface acceptance |
| COMPAT-X | F1: 11 red event-evolution gates (`intergrax/skills/host_lifecycle.py:66`, origin `3bf1fa0af`); RP2 verdict FAIL on `origin/ecs-s2-01-rp2` (`31ac76471`) | ECS-S2-01, then ECS-S5-31-RR | `d2e2a6797` or later | the 15 compat-x files green at a revision with #1714, then AFS-W7-07 |
| EBH-5, EBH-6 | no task requalifies them as a surface (26 and 17 FRZ rows only) | ARCH-FREEZE program owner | M3 (NOT SET) | a surface-level task or Operator decision |
| EBH-5/6/7 (A2-030 b, d) | lost B6 R2 audit zip and 44/480/32 logs; whole `ebh_7` directory (42 files) never green recently (tracked runs 14 failed/365 passed, 16 failed/341 passed) | Operator / CI | pinned revision at M3 | originals with digests, or a CI or Operator-mode run of `tests/qualification/ebh_7/` |

## Classes I doubt (classes unchanged)

1. SKILL-X: S5-30 owner "PT-Q12" is unsupported (AFS-W6-07 is family suites). S5-34 `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md`
   (ACCEPTED with residuals, `91a3b0bad`) is not reflected; only 2 product files changed in its path set since.
2. TOOL-LIFE-X: "review NOT ACCEPTED (D-1)" is stale; re-review ACCEPTED at `f3ae49ef4` (D-1..D-6 closed). 2 product files
   changed in the path set since. The formal PT-Q08 gate is still open, so the class may be high on delta basis only.
3. DIST-SCALE-X: "WL-7 14400 s run evidence" conflicts with AFS-W6-03 (scoped ceiling, no soak). Review NOT ACCEPTED at
   `889c64e6e`; 1 product file (`intergrax/runtime/nexus/tools/invoker.py`) changed in its path set since.
4. MCP-SERVER-X: the P8 terminal verification report is on `development` (`051178472`), not only on `mcp-p8-closure`;
   that branch is not on origin.
5. IIAC owner is AFS-W4-01/W4-02, not PT-Q11. ENT-AUDIT-X owner is AFS-W6-08, not only PT-Q13.
6. EBH-5, EBH-6: no surface-level task (see blockers). GOV-X, CONFIG-X, CTRL-X: owner "PT-Q12" covers rows, not surfaces.

## Carried blockers B1-B6 and A2-030

| Id | Carrier | State | Owner or next step |
|---|---|---|---|
| B1 | ROADMAP-REPLAY-X (also listed on TOOL-LIFE-X, STATE-X, SKILL-X) | path settled, residual open | see below |
| B2 | all FULL surfaces, DUP-X, PDC-X | open (962-path window, 951 paths without evidence) | ECS-S5-31-RR, ECS-S6-01 |
| B3 | ROADMAP-REPLAY-X | open (counters 0 at FCS) | ECS-S6-01 and the FCS owner (AFS-W4-04, AFS-W6-04) |
| B4 | ROADMAP-REPLAY-X | open | separate verifier after B1-B3 |
| B5 | ROADMAP-REPLAY-X | open (roadmap line 574 text; roadmap is Operator-only) | roadmap owner after B1 |
| B6 | ROADMAP-REPLAY-X | open (`unresolved_replay_blockers` vacuous over 0 rows) | gate owner; not changed here |
| A2-030 a | DUP-X | done: see `REPLAY_1.md` (32 passed, exit 0) | - |
| A2-030 b | EBH-5/6/7, ROADMAP-REPLAY-X | exact blocker (above) | ARCH-FREEZE / Operator |
| A2-030 c | ROADMAP-REPLAY-X | open | ECS-S5-31-RR on a current revision |
| A2-030 d | EBH-5/6/7 | exact blocker (above) | Operator / CI |

### B1 scoping (assigned to ECS-S5-31)

`intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` (`b7cc95a8b`) already has a row at
`tests/qualification/roadmap_replay_x/_afs_w2_09_prod_delta.py` lines 12-18 (head `68e4100e7912ab8858d9359d3d256e1e835580ba`,
evidence `tests/unit/runtime/enterprise_reliability/test_afs_w3_18_provider_invocation_tenant.py`), added by `e62ffb538`
(#1664), after the ECS-S5-36 record. The ECS-S5-36 premise is overtaken for this path.

A static set difference (not the replay gate, no PASS claimed) of `git diff --name-only 4cc2afcb9..HEAD` against
`REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS` leaves 10 unscoped paths, listed in the JSON (`unscoped_production_paths_at_base`):
5 under `intergrax/runtime/nexus/` (`933af5845` #1715, `6ea648946` #1708) and 5 under
`applications/local_workspace_application/` (`b1d6fa20b`, #1725). Needed edit (part 2, files held by another worker):
add batch rows (path, disposition, regression-evidence test) in a new `_*_prod_delta.py` module in
`tests/qualification/roadmap_replay_x/`, add its qualification-head constant, and wire both into
`_prod_delta_disposition.py` (rows aggregation near `_AFS_W2_09_ROWS` and `_ALLOWED_QUALIFICATION_HEADS`).

## ROADMAP-REPLAY-X and PDC-X: open, not run here

To be replayed in ECS-S5-31-RR after ECS-S2-01-RP2 is merged (PR #1693 is merged, but the verdict on `origin/ecs-s2-01-rp2`
is FAIL on F1; the RR order must follow the orchestrator's merge state).

- ROADMAP-REPLAY-X (after the 10 paths are scoped):
  `uv run python scripts/hooks/igx_bounded.py run --name <unique> --limit 900 -- uv run pytest tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_b6_r2_reconciliation.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_closure_counter_integrity.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_repin_window.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -v -rs`,
  then `all_counters()` from `tests/qualification/roadmap_replay_x/_closure_counters.py`. Last green run: `7b85af7ae`,
  82 passed (ECS-S5-36); not current.
- PDC-X: `uv run pytest tests/unit/governance/test_pdc_x_inventory.py tests/unit/governance/test_pdc_x_requirements.py tests/unit/governance/test_pdc_x_wbs.py`
  (no `-n`, once). PT-Q13 (AFS-W7-02) keeps the gate; EC binds the result.

## Not verified

Independence of the S5-30 classification; the goal state outside Git; the 10-path list only by static recomputation;
no PT-Q gate, ROADMAP-REPLAY-X, PDC-X, COMPAT-X or EBH run.
