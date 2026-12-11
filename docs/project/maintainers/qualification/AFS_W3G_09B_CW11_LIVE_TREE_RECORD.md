
# AFS-W3G-09b: CW-11 live-tree classification (follow-up to AFS_W3G_09_PT_G01_GATE_SET_RECORD.md, PR #1428)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Branch `afs-w3g-09b-cw11-live-tree`, from `development` at 2c3c6b23f. Logs: `.tmp/session/w3g-09b/` (not committed).

All 228 findings at the base were `FORBIDDEN_TIER_IMPORT`. Grouped by rule and source:

| Rule | Source package | Target | Count | Class |
|---|---|---|---|---|
| agents-import | `intergrax/agents/*` | `intergrax.agents.*` (authoring, persistence, uaep_protocol, ...) | 129 | gate defect (self-import inside Tier-0) |
| agents-import | `intergrax/runtime/*` (Tier-1) | `intergrax.agents.*` | 53 | gate defect (Tier-1 importing Tier-0 is legal) |
| agents-import | `intergrax/harness`, `intergrax/dev_support` | `intergrax.agents.agent_contract` | 2 | gate defect |
| applications-import | `intergrax/cli` | `intergrax.applications.{_shared,contracts}` | 10 | real, open |
| applications-import | `intergrax/harness` | same | 16 | real, open |
| applications-import | `intergrax/scaffold` | same | 15 | real, open |
| applications-import | `intergrax/debug` | `intergrax.applications._shared.harness_{auth,principal}` | 2 | real, open |
| applications-import | `intergrax/agent_distribution/sqlite_stores.py` | `intergrax.applications._shared.registry_projection_descriptor` | 1 | real, open |

Totals: 184 agents-import (129 + 53 + 1 + 1 = 184) (gate defect) + 44 applications-import (real) = 228.

Fixed (gate defect): `forbidden_tier_import_rule` in `testing_support/change_safety/discovery/closed_world.py` treated any `intergrax.agents*` target as the Tier-2 `agents/` package. Only the top-level `agents` package is Tier-2; `intergrax/agents/` is Tier-0 by `_PACKAGE_TIER_RULES`. The rule now checks `top == "agents"` only. Seeded red: `tests/unit/architecture/test_closed_world_tier_gate.py::test_tier_rule_distinguishes_top_level_agents_from_intergrax_agents`.
- RED (old rule): `uv run pytest -q ... -k distinguishes` gave 2 failed, 4 passed.
- GREEN (fixed rule): 6 passed; whole file 16 passed. The `applications-import` and top-level `agents` cases still report, so the gate is not weakened.

Open (not fixed, architecture decision): the 44 Tier-0 to `intergrax.applications` imports (`intergrax/cli`, `harness`, `scaffold`, `debug`, `agent_distribution`). Fixing needs a placement decision (move those packages up to Tier-3, or move the shared helpers and contracts down). Owner: FIND-AF2-01 in `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` (OPEN; "12 runtime to applications" is already 0 for `intergrax/runtime`; the remainder is these 44) with PT-WA / PT-G01 / PT-S06 as correction nodes. The nine W2-04 gaps are unaffected.

Live-tree result after the change (`uv run python scripts/maintenance/check_closed_world_tier_gate.py`): exit 1, `CW-11: findings=44` (`.tmp/session/w3g-09b/cw_tier_after.log`). Still NOT green. `check_seam_ledger.py` is green (exit 0) and `check_agent_registry_bypass.py` is green (exit 0, already in CI).

CI wiring: not done. The tier gate is red, so it must not be wired. `.github/` is Operator-tier in `governance/merge_policy/protected_paths.yaml` (entry `.github/`), so `check_seam_ledger.py` is not wired here either; wiring it (and the tier gate once its 44 findings close) needs an Operator-merged workflow change.

### Authority check: is `intergrax.applications` a sanctioned Tier-0 package?

Checked after review of PR #1432. Result: no. It is declared Tier-3, so the 44 findings stay open and the rule is not relaxed.

- `intergrax/applications/README.md` line 3: "Tier-3 **application composition engine** - manifests, typed agent bindings, and registry materialization."
- `_PACKAGE_TIER_RULES` in `closed_world.py` classifies `intergrax/applications/` as `tier3` (longest prefix wins over `intergrax/` = `tier0`), mirroring the README.
- `arch_freeze_program/MEP-AF2_v2.1.md` line 69 (SYS-INV-01): "The gate `scripts/maintenance/check_intergrax_no_applications_imports.py` fails: 12 `intergrax/runtime/**` files import `intergrax.applications.*`. The gate is in no CI profile [A4-003 BLOCKER]. Fix: PT-WA (DP-13)." The authority therefore treats `intergrax.applications` imports from lower tiers as violations to fix, not as a Tier-0 peer.
- Same file, section on negative tests (line 403): "an AST gate fixture that imports `intergrax.applications` from Tier-0/1 must fail;". Relaxing the rule would contradict this.
- Gap register row FIND-AF2-01: "12 runtime to `intergrax.applications` imports ... PT-WA; PT-G01; PT-S06 ... OPEN."

The `agents` case differs: `intergrax/agents/` has no Tier-2 declaration and the rule table puts it in Tier-0, so the target-name match was a defect. For `applications` the rule table and README agree on Tier-3, so the match is correct. No facade-removal row was found; the placement decision (relocate the 44 importing Tier-0 modules, or move the shared pieces down) remains open under FIND-AF2-01, PT-WA. `check_intergrax_no_applications_imports.py` exits 0 on the live tree (`.tmp/session/w3g-09b/noapp.log`); it covers the `intergrax/runtime` scope of the original finding, not `cli`, `harness`, `scaffold`, `debug` and `agent_distribution`.

## Placement decision and correction of the 44 (AFS-W3G-09 follow-up)

No record reserves the placement decision to the Operator; the correction follows DP-13 (`docs/project/architecture/PLATFORM_FOUNDATION.md`): neutral Tier-0 contracts, Tier-3 builds, no allowlist.

| Source | Count | Correction |
|---|---|---|
| `intergrax/debug` | 2 | HTTP authentication primitives moved down to `intergrax/http_auth/`. |
| `intergrax/scaffold` | 6 | Neutral helpers moved down (`intergrax/application_runtime_graph.py`, `intergrax/scaffold/{build_deploy_doc,docker_templates}.py`). |
| `intergrax/scaffold` | 9 | `package.json` emission moved to `intergrax/applications/scaffold_support/`, bound to the Tier-0 port `intergrax/scaffold/package_writer.py`. |
| `intergrax/cli` | 10 | `apps`, `envs`, `init`, `doctor diff-app`, `doctor health-app` moved to `intergrax/applications/cli/`, bound to the Tier-0 port `intergrax/cli/command_set.py`. |
| `intergrax/harness` | 16 | `HarnessApplication`, `lab_fastapi`, YAML loader and the external project template moved to `intergrax/applications/harness/`; `intergrax.harness` keeps `ApplicationHost`. |
| `intergrax/agent_distribution` | 1 | The SQLite descriptor store takes the record decoder from Tier-3; the store bundle no longer holds it. |

The two ports are bound by `pyproject.toml` entry points and resolved by `intergrax/core/plugins/first_party.py`, which accepts only the platform distribution and fails closed. The gate rule is unchanged. `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` also rejects `intergrax.applications` imports from the rest of `intergrax/`, including function-local ones.

Result: `uv run python scripts/maintenance/check_closed_world_tier_gate.py` reports OK (44 findings before, 0 after). Still open: wiring of the tier gate and of `check_seam_ledger.py` into the workflows (`.github/` is Operator-tier, Operator merge needed). FIND-AF2-01 status is unchanged; it closes only by independent acceptance.
