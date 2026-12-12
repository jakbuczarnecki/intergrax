# T-AF2-CLOSED-WORLD — B1 strict re-run and diagnosis (T-IGX-115-H)

A run result only: no PASS, no FRZ promotion, no requalification of any T-B1 node.

## Run

HEAD `e9d1a87a2846ad35747a47b24ce4e6ea6679bb24`: development `3da2fec104c019ac64356009a0e2681261e20e63` plus the T-IGX-115-C to G commits (one product change among them: the two MongoDB document-store modules). `git status --porcelain` was empty before the run.

```text
uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/session/T-IGX-115-H/b1
```

Exit code `1`, summary written.

| Field | Value |
|---|---|
| `execution_sha` | `"e9d1a87a2846ad35747a47b24ce4e6ea6679bb24"` |
| `audit_baseline_sha` | `"a0624e28ff77b061e83f3e10aab4c2a9083ee1b4"` |
| `inventory_implementation_sha` | `"7274f537c16faa9ca9dc2870ed4bc26c1f7c9f3c"` |
| `inventory_digest` | `"d340812da36e8e2346e9dfc98f03a8d4acabc593499b287eacff014a1811d03b"` |
| `strict_certify` | `true` |
| `strict_pass` | `false` |
| `strict_fail_reasons` | `["undisposed_mandatory:7"]` |
| `closed_world_gates_pass` | `true` |
| `closed_world_gate_failures` | `[]` |
| `extractor_unknown_nodes` | `21` |
| `unresolved_mandatory_pairs` | `0` |
| `mandatory_disposition_count` | `21` |
| `mandatory_undisposed_count` | `7` |
| `unknown_modules` | `0` |

| Output file (untracked) | SHA-256 |
|---|---|
| `ARCH_FREEZE_B1_INVENTORY_RUN.md` | `c8af20bed6e9f56aa09a276c2d05e53c31b77b6664e96396c11e87c879b23a0e` |
| `arch_freeze_b1_inventory_summary.json` | `7d744547d0de5b27af8d8a7caa5674cb73bbc8f4fb9842cae623242a79b9dbc4` |
| `arch_freeze_b1_module_inventory.jsonl` | `a7652bc8caa2c53cb60ae14f453dfbf7aa71607ca3624b70363babc617cb57b5` |

## Gate tests

`uv run pytest tests/qualification/evol_x/gates/test_evol_x_closed_world_gates.py tests/unit/governance/test_arch_freeze_b1_closed_world_inventory.py`: 19 passed.

## Undisposed keys

Derived with an untracked helper over `build_closed_world_inventory` and the tracked dispositions file; the derived count (7) equals `mandatory_undisposed_count`. All are `unknown:dynamic`. The dispositions JSON also holds 7 entries that no longer match any node. The dispositions JSON was not edited.

| Undisposed key (path under `intergrax/`) | Source line | Moved or new | Proposed disposition |
|---|---|---|---|
| `agents/readiness/scoreboard.py:86` | `importlib.import_module(import_path)` | moved from :57 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/agent_resolution.py:61` | `importlib.import_module(module_path)` | moved from :42 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/agent_resolution.py:129` | `importlib.import_module(contract_module_name)` | moved from :99 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/mcp_import_guard.py:76` | `import_module(import_path)` | moved from :52 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/migration_wiring.py:349` | `importlib.import_module(manifest_module)` | moved from :337 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/wiring.py:83` | `importlib.import_module(module_path)` | moved from :64 (pairing by file and order) | carry the paired entry's `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` to the new line after a reviewer confirms it is the same call |
| `applications/_shared/mcp_server_engine.py:164` | `exec(source, namespace)` | new | no disposition proposed from line pairing: it is `exec`, not an import; the owner must assess the bounded signature mirror |

Stale entry without a successor: `unknown:dynamic:intergrax/applications/_shared/product_manifest_registry.py:30` (propose removal).

## Ownership

9181 inventory rows. `UNASSIGNED`: 468 paths; SHA-256 of the sorted, newline-joined list: `4016f36bd1dcb26ae6dd26e02eb7f14010c9f77768f7601c3af1c95fa1a6288e`.

| `semantic_owner` | Modules |
|---|---|
| `EVOL-X-I` | 7082 |
| `EVOL-X-P` | 702 |
| `EVOL-X-PP` | 667 |
| `UNASSIGNED` | 468 |
| `EVOL-X-A` | 216 |
| `EVOL-X-Q` | 46 |

## Shadow and composition scans

Shadow scan: `NOT_DEFINED`. Composition scan: `NOT_DEFINED`. No tracked method was found; no substitute heuristic is presented.

## Comparison with RC-1

| | RC-1 (`--report-only`) | This run (`--strict-certify`) |
|---|---|---|
| execution SHA | `4ee0de46e4acae2ff9ba355144c95e9559f46f01` | see above |
| `inventory_digest` | `cc0a0b9a2d5161fdbc114b9aed53709942294205fd281b13014b5d7e81a0a603` | differs |
| `mandatory_undisposed_count` | 7 | 7 |
| `extractor_unknown_nodes` | 21 | 21 |
| `PRODUCTION_ELIGIBLE_UNVERIFIED` / `LAB_ONLY` / `PRODUCTION_EFFECTIVE` | 8422 / 673 / 12 | 8496 / 673 / 12 |

## Limits and follow-ups

BASELINE-PIN state not verified (plan Q2). Dispositions need a separate ticket (Q3). S1.6d stays open until the shadow and composition scan method exists (Q4).
