# T-IGX-046-H — PT-G01 G2-only: non-product gate set (EC-02/P1)

## Scope

ARCH-FREEZE node PT-G01 (roadmap section 5.3): non-product gates with a seeded red case each, green at the G2 candidate. First slice (landed, PR #837): AST enforcement of DP-14 in `scripts/maintenance/check_agent_registry_bypass.py` (EQOA-A4-004). Second slice (this package): the gates whose meaning tracked repository text defines.

| Gate | Definition source |
|---|---|
| Seam ledger closed world (A4-011, NT-ROW-004) | `PT-G01_GAP_DIAGNOSIS.md` row S10; `PLATFORM_FOUNDATION.md` plan TL-FIX-A (unclassified fails closed, relative-import cases) |
| EBH-3 scan extension (A5-001, NT-ROW-015) | diagnosis row; finding EQOA-A5-001 recommendation (extend with an allowlist) |
| Profile parity (S4a) | DP-17; `PLAN_T-IGX-043-H.md` sections 4.B and 9 |
| Direct-serving count (S7a) | DP-19; `PLAN_T-IGX-043-H.md` sections 4.D and 9 |
| Importlib prefix check (S11) | DP-21; seam ledger `dynamic_import`; `PLAN_T-IGX-043-H.md` sections 4.E and 9 |

The construction gate (S9) was not part of this package; it is built under `T-IGX-211-A` (see the section below). FRZ-BND-05 keeps the `RuntimeContext` scan of OD-AF-W3-BND05-01 variant A (`T-IGX-043-H`) and the FC-1 construction gate (`T-IGX-043-A`). Target branch: `development`. Sensitivity: NONPRODUCT.

## Authorization

Mandate: governance/mandates/M-002.yaml

History: preserve

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-046-H.md`](plans/PLAN_T-IGX-046-H.md) (amendment A1, section 9). The legacy delegate approval block (plan digest `eddd4a78...`, 2026-12-04) is historical under M-002 and was dropped per `governance/mandates/README.md` (Migration); it did not approve `f364202f0` and `d80ed0875`.

## Write set

- `scripts/maintenance/seam_ledger_lib.py`
- `tests/unit/architecture/test_g01_seam_ledger_closed_world.py`
- `tests/unit/architecture/test_g01_ebh3_scan_roots.py`
- `tests/unit/architecture/test_g01_profile_parity.py`
- `tests/unit/architecture/test_g01_direct_serving_count.py`
- `tests/unit/architecture/test_g01_import_loader_prefix_check.py`
- `governance/tickets/plans/PLAN_T-IGX-046-H.md`
- `governance/tickets/T-IGX-046-H.md`

## Test contract

Plan section 9: one `uv run pytest` over the five new test files plus `test_seam_ledger_gate.py` and the EBH-3 gate; `check_seam_ledger.py` exit 0; `igx_gov ticket`.

## Out of scope

Product paths, `governance/architecture/seam_ledger.yaml`, `.github/`, `pyproject.toml`, `uv.lock`, FRZ and roadmap, the construction gate (S9), a package-to-tier classifier (TL-FIX-A), importlib seams outside `intergrax/applications/_shared` and the readiness scoreboard (Q-WB-07).

## Construction gate S9 (delivered under T-IGX-211-A)

Constructor set: `RuntimeContext(...)`, `RuntimeContext.build`, `NexusLoop(...)` over `intergrax/`, `agents/`, `applications/` (tests excluded), closed world with a reasoned allowlist: `tests/unit/architecture/test_rw_gates_construction_ownership.py`. The FRZ-BND-05 Tier-2 scan also detects the Nexus re-export. Independent review of `T-IGX-211-A` is pending.

## Implementer session

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Lifecycle state

quality_gate

## Review

Independent reviewer: open. The implementer does not review this work.

Review: PASS @ 4a9a61880a60a17498f8c0b8d87c3fe3a4942ff4
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

## Verification evidence

### Second slice (amendment A1)

Implementer record, not an independent review. Red runs were taken before the fix or with the closed list emptied.

| Gate | Commit | Red | Green |
|---|---|---|---|
| Seam ledger closed world | `68af23402` | 7 failed, 3 passed (before the library fix) | 18 passed with `test_seam_ledger_gate.py` |
| EBH-3 extra roots | `a4c55ab0c` | 24 findings with an empty census | 28 passed with the EBH-3 gate |
| Profile parity | `5715f30ca` | seeded cases: missing pair, diverged field, lenient target | 4 passed |
| Direct-serving count | `49d6dc92d` | 8 findings with an empty list | passed (10 together with parity) |
| Importlib prefix check | `9647b1548` | 1 failed, 6 passed with an empty exemption | 8 passed |

Test contract at `9647b1548`: 64 passed, `check_seam_ledger.py` OK.

### First slice

Implementer record (plan section 7), not an independent review. Red SHA `719f87c2e`, implementation SHA `3b2853c50`. Logs (local, untracked): `.tmp/proof/T-IGX-046-H/20261204T132411/` in worktree `af-impl-046h`; each log starts with the SHA it ran at. The red log was captured by a re-run in a temporary detached worktree at the red SHA.

| Plan section 6 command | SHA | Result |
|---|---|---|
| 1, red (`cmd1-red-719f87c2e.log`) | `719f87c2e` | 1 failed, 31 passed (`UnicodeDecodeError` escaped the gate), exit 1 |
| 1, green (`cmd1-green-3b2853c50.log`) | `3b2853c50` | 32 passed, exit 0 |
| 2, `check_agent_registry_bypass.py` (`cmd2-3b2853c50.log`) | `3b2853c50` | exit 0 |
| 3, `check_intergrax_no_applications_imports.py` (`cmd3-3b2853c50.log`) | `3b2853c50` | exit 0 |
| 4, `igx_gov ticket` (`cmd4-3b2853c50.log`) | `3b2853c50` | exit 0 |
