# AFS-W7-06 FRZ-TEN independent row audit at M3''''

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-06).

## Subject

M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04` (FCS = M3'''', Operator addendum, PR #2249). Family: FRZ-TEN, rows FRZ-TEN-01 to FRZ-TEN-12.

## Evidence used

CI runs at `62568be1`:

- ci full `50658054834` (unit profile full).
- pt_b01 `50658058501` (tenant_x run as a whole).
- pt_b02 `50658062121`.
- pt_v03 `50658065644`.
- ENT-AUDIT FULL `50658069016`.
- ENT-AUDIT FREEZE `50658072582` (certifying, 91/91).
- Section 1.8 gates `50657969259`, `50657969292`, `50657969205`, `50657969218`, `50657969225`.

Local runs at tree `2299d6c0`. It differs from `62568be1` only in `tests/unit/governance/test_claude_surface_unchanged.py`.

In the table, `CI_FREEZE` means pt_b01 `50658058501` (tenant_x run as a whole) plus ENT-A-TEN-01/02/03 exit 0 in ENT-AUDIT FREEZE `50658072582`.

## Auditor

Independent read-only audit agent (not the producer of the evidence), 2026-12-20.

## Verdict table

| FRZ_ID | Verdict | Evidence | Gap class and note |
|---|---|---|---|
| FRZ-TEN-01 | PASS | P7 tenant_x 222 passed; `CI_FREEZE`. NT-TEN-01: P8_ci3_ten `test_nt_ten_01_canonical_tenant_identity_where_tenant_scope_applies`. G-09 fix: `intergrax/applications/_shared/evaluation_assembly_resolver.py:51-52`, with tests `tests/unit/applications/test_runtime_config_bridge.py:83,90` (ci full). PDC-D5-R015: `intergrax/runtime/architecture/online_evaluation_registry.py:68-100` | Note: the PDC matrix still lists D5-R015 as PARTIAL (D, does not block) |
| FRZ-TEN-02 | PASS | Propagation gate repaired: `tests/unit/scripts/test_check_runtime_event_tenant_propagation.py:46-54` (emitter moved to `runtime/nexus/uaep/uaep_executor.py`, `main()==0`; ci full); P7; `CI_FREEZE` | none |
| FRZ-TEN-03 | PASS | P7 222 passed; the tenant_x inventory is a scan of the current tree (`_discovery.py:3`), so it covers every change after 5ccb72fc; `CI_FREEZE` | none |
| FRZ-TEN-04 | PASS | A8-017 (R1, option b): `intergrax/applications/_shared/runtime_config_bridge.py:267,271-287`. Negative test `test_runtime_config_bridge.py:99`, positive test `:111` (ci full); P7 | none |
| FRZ-TEN-05 | PASS | P7; `CI_FREEZE`; PDC-D3-R018 and D4-R018 PRESENT | none |
| FRZ-TEN-06 | PASS | P7; pdc_x d6 run in P4_ci with no d6 failure (R006/R009); the "not on L66" statement is in matrix l.621 | none |
| FRZ-TEN-07 | PASS | NT-TEN-07 MCP fail-closed (P8_ci3_ten); propagation gate as in TEN-02; D5-R015 code as in TEN-01; P7 | Same PDC D5-R015 label note as TEN-01 |
| FRZ-TEN-08 | PASS | P7; `CI_FREEZE`; PDC-D7-R017 PRESENT | none |
| FRZ-TEN-09 | PASS | P7 (inventory scan of the current tree); `CI_FREEZE` | none |
| FRZ-TEN-10 | PASS | NT-TEN-10: P8_ci3_ten `test_nt_ten_10_...`. NT-TEN-10-3 detector: 4 tests in P8_ci2. Principal tests in P8_ci2 (`test_afs_w3_18_*`). Fail-closed tenant resolution: `applications/dispute_sim_application/serving/fastapi_router.py:56-84`; the attestation, lab and assistant routers require a tenant (`Field(min_length=1)`) | none |
| FRZ-TEN-11 | GAP | P7 green; NT-TEN-07 MCP probe green | OPEN - E: PDC-D6-R017 (MCP exposure security) has not been run at M3''''. `tests/qualification/mcp_server_x` is not in any local run or CI job. `PDC_EXCEPTION_REGISTER.md:157` (EX-D6-04) still asks for a re-run with the `mcp` extra. |
| FRZ-TEN-12 | GAP | P7 delta-gate tests green; pdc_x/xd tests ran in P4_ci with no failures | OPEN - T + D. **T**: `tests/qualification/tenant_x/_final_production_delta.py:74` pins `TENANT_X_DELTA_PIN_SHA = 4ca3faaa` (M3'), so the production delta 4ca3faaa..62568be1 is not classified. That delta includes the TEN-01/A8-017 tenant changes. **D**: PDC-D6-R019 shows ABSENT at `pdc_x_requirements.py:1700` even though the xd cross-tenant tests exist and pass. |

## Open GAP rows and closing actions

- **FRZ-TEN-11, OPEN - E.** At M3'''', run `tests/qualification/mcp_server_x` with `--extra mcp`, or the R017 nodes, and record the result against EX-D6-04.
- **FRZ-TEN-12, OPEN - T + D.**
  - T (back to W6/W7 under I-2): move `TENANT_X_DELTA_PIN_SHA` to `62568be1` and classify the 4ca3faaa..62568be1 tenant-text paths. Then rerun tenant_x, plus pt_b01 or local P7.
  - D: change PDC-D6-R019 to point at the passing pdc_x/xd tests.

## Totals

FRZ-TEN totals: 10 PASS, 0 EXCLUDED, 2 GAP (12 rows).

Row audit line: `ROW AUDIT W7-06: 10/12 PASS, 0 EXCLUDED, 2 GAP at 62568be1ca2cd33e0d5365ce842372a41a72ce04`.

## Acceptance status

**NOT MET.** FRZ-TEN-11 and FRZ-TEN-12 are open GAP rows. No GAP is upgraded in this record.

Pending Operator decision that applies (escalation 2026-12-20): item 8, the TEN-12 delta pin. The test change re-pins M3.
