# ECS-S5-03 - EQO-W2-02 / T-IGX-043-G product-change verification

Contract C-RUN, C-DSP. Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-02 .. ECS-S5-14). Reuse: nothing REUSED; all re-executed.

## Change location

T-IGX-043-G (PT-WA: boundary inversion of 12 `intergrax/runtime` modules, Tier-2 agent seams, KR-18).

| Commit | Content |
|---|---|
| `05699b633` (PR #642) | PT-WA merge into the train |
| `d55314ea5`, `98aaa31c1` | amendment 1 (profile-bound roster) and NT-WA-23 stabilization; execution head `ae93859a5` per ticket settlement (2026-11-27) |
| `10db2bee6` (PR #827) | integrate/af-batch-1 into development |

All ancestors of `origin/development` `1054041b5`. Ticket lifecycle: `implemented_pending_pt_q02`.

## Test run

Revision `6fb11eca95792df302a5bea468a824ee09cda503`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `uv run pytest tests/unit/agents/test_wa_agent_import_rule.py tests/unit/agents/web_search_qualifier/test_wa_search_provider_injection.py tests/unit/applications/test_wa_lkw_roster_search_provider.py tests/unit/applications/test_wa_wiring_port_inversion.py tests/unit/architecture/test_wa_contract_relocation_parity.py tests/unit/architecture/test_wa_integrations_shared_leakage.py tests/unit/architecture/test_wa_kr18_contract_root_no_shared_import.py tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py -q` | 1 | 24 passed, 1 failed: `test_wa_23_default_lkw_roster_builds_without_web_search_qualifier` (`ModuleNotFoundError: qdrant_client` -> `IntegrationConfigurationError`) |
| 2 | `uv run --extra dev-ci --extra dev-ci-rag pytest tests/unit/applications/test_wa_lkw_roster_search_provider.py -q` | 0 | 3 passed |
| 3 | `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` | 0 | `tier-3 applications import audit: OK` |

The row 1 failure is environmental: the default venv lacks the optional `qdrant-client` extra (the AFS W3 verification record states the same requirement). The test passes with the extras (row 2); it is not a product defect. All 25 tests are green across rows 1-2.

## Routed findings (C-DSP)

Gate run: `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-33/GATE_RUN_RECORD.md` (PASS, exit 0 @ `a29a917f6`: import audit exit 0, `test_wa_boundary_inversion_gate.py` + `test_wa_agent_import_rule.py` 7 passed, registry-bypass check exit 0). Re-confirmed here at `6fb11eca9` (rows 1-3).

| Finding | Severity | Disposition | Evidence |
|---|---|---|---|
| EQOA-A4-003 (12 runtime modules import `intergrax.applications`) | BLOCKER | delivered fix | PT-WA Parts A/B (#642); import audit exit 0 at `a29a917f6` (ECS-S5-33) and `6fb11eca9` (row 3); NT-ROW-001 gate test passes (row 1) |
| EQOA-A4-004 (Tier-2 agent seams) | HIGH | delivered fix | PT-WA Part C; `test_wa_agent_import_rule.py` and `test_wa_search_provider_injection.py` pass (rows 1-2); registry-bypass check exit 0 (ECS-S5-33) |

Scope limits: independent audit PT-Q02 is pending; 15 product files outside the gate roots and six contract-leaf files remain for PT-G01 (ticket out-of-scope list). The dispositions claim delivery of the ticket's firm write set, not closure of those residuals.

## Verdict

Met.
