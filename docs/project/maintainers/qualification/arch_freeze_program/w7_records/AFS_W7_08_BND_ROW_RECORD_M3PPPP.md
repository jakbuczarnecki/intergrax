# AFS-W7-08 FRZ-BND row record at M3''''

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-08).

## Subject

M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04` (FCS = M3'''', Operator addendum, PR #2249). Family: BND. Rows: FRZ-BND-01 to FRZ-BND-06.

## Evidence used

CI runs at 62568be1:

- ci full 50658054834
- pt_b01 50658058501
- pt_b02 50658062121
- pt_v03 50658065644
- ENT-AUDIT FULL 50658069016
- ENT-AUDIT FREEZE 50658072582 (certifying, 91/91)

Section 1.8 gates: 50657969259, 50657969292, 50657969205, 50657969218, 50657969225.

Local runs were made at tree 2299d6c0, which differs from 62568be1 only in `tests/unit/governance/test_claude_surface_unchanged.py`.

## Independent row audit verdict

Auditor: independent read-only audit agent (not the producer of the evidence), 2026-12-20. The BND rows are copied from the audit report of the W7-08/13/20 audit (auditor a5b2cfc0).

| FRZ_ID | verdict | evidence at M3'''' | gap class + note |
|---|---|---|---|
| FRZ-BND-01 | PASS | ENT-A-BND-01/02/03 green in FULL 50658069016 and FREEZE 50658072582; boundary-gates 50657969292. A4-011 fixed: `PLATFORM_FOUNDATION.md` l.102, 297-319, 352 and 369; the three docs are on the allowlist at `verify_ebh7_p03_immutable_evidence.py:38-41`, exact paths, no wildcard. A3-028 is already corrected (`ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:348`) | none (the R4 record l.6 still says "PENDING REVIEW"; this audit covered its three reviewer checks) |
| FRZ-BND-02 | PASS | Same evidence as BND-01; "Dependency Direction (Strict)" is now the one authoritative statement | none |
| FRZ-BND-03 | PASS | OD-AF-28 R5, scope A. Both gates it names are green: P16_bnd03.xml (exit 0, `test_tier0_has_no_static_upward_imports`, `..._dynamic_...` plus negative controls); ENT-A-BND-03 "agents tier-3 import audit: OK" in FULL and FREEZE; P17_tier3 exit 0; boundary-gates | none |
| FRZ-BND-04 | GAP | NT-BND-04 extended to agents/applications: `test_wa_integrations_shared_leakage.py:19` (ci full) | O: `_DEMO_PROOF_EXCEPTIONS` (l.24-30) lets 5 `applications/` modules import `integrations._shared`, "until PT-G01 owns the exception list (Q-WA-10)". No ruling found for Q-WA-10 |
| FRZ-BND-05 | PASS | NT-BND-05-1 `test_rw_bnd05_runtime_context_construction.py` and NT-BND-05-2 provider-switch gate plus negative control (ci full); `test_rw_gates_construction_ownership.py` (boundary-gates, A3-026); A4-015 posture P8c_fc1 exit 0; A4-020 handled by R20 and OD-AF-35 O3 plus the PLG04 inventory | none |
| FRZ-BND-06 | GAP | NT-BND-06 `test_rw_gates_transport_semantics.py` covers queueing, hosting, message_bus and mcp/http patterns (ci full) | O: A8-022 MCP-SERVER-X FRZ mapping/owner is still OWNER_DECISION_REQUIRED (`ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md:456`) |

Weakness noted by the auditor: the new gate tests under `tests/unit/architecture` (including `test_wa_integrations_shared_leakage.py` and `test_rw_*`) have no local JUnit. Their only M3'''' evidence is the green ci full run 50658054834.

Final line:

> ROW AUDIT W7-08/13/20 (BND): 4/6 PASS, 0 EXCLUDED, 2 GAP at 62568be1ca2cd33e0d5365ce842372a41a72ce04

## Open gaps and closing actions

- FRZ-BND-04: `OPEN - O`. Closing action: the Operator rules Q-WA-10. Either the 5 demo/proof modules stay as a named exception (record, class D), or they are moved off `integrations._shared` (class C, which re-pins).
- FRZ-BND-06: `OPEN - O`. Closing action: the Operator decides A8-022. Either MCP-SERVER-X gets an FRZ mapping and owner (WP12-Q16 recommends A, which needs the X-A8-022 check plus an audit), or it is ruled outside BND-06.

## Family totals

BND: 4 PASS, 0 EXCLUDED, 2 GAP (BND-04, BND-06).

## Acceptance status

NOT MET. FRZ-BND-04 and FRZ-BND-06 are open. The pending Operator decisions (escalation 2026-12-20) that apply are items 2 and 3.
