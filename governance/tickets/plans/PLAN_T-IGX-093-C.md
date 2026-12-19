# PLAN T-IGX-093-C — ACC-01 PDC impact coverage settlement

Batch: AHE-ACC-01-PDC-IMPACT-01. Owner boundary: PDC-X / ENT-AUDIT-X Part E (T-IGX-043-M).

Base integration candidate: a1a4d34f1cb24a0f3cb2fd35fac26b7ce9073521. Target: development. Integration branch: integrate/ahe-w1-b01-cross-01.

Preserve T-IGX-093-B and the eight previously qualified integration blobs without modification.

Add exactly two entries to WAVE_DIFF_FULL_IMPACT_PREFIXES in intergrax/platform/enterprise_audit/impact_map.py: intergrax/fastapi_core/app_factory.py and intergrax/runtime/adaptive/agent_design_search.

Regenerate intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json with uv run --no-sync python scripts/enterprise_audit/build_impact_map.py --emit-ssot.

These are the only two implementation paths. Use existing explicit FULL coverage (all 91 manifest check IDs), not invented narrow mappings. Preserve longest-prefix selection, all existing mappings, invariant floor, fail-closed behavior, manifest, and NO_CHECK_REQUIRED_RULES. Do not edit tests.

Validate exact added mappings and unchanged prior mappings; validate deterministic generator output and 91-ID coverage for all five previously unmapped modules. Require no remaining unmapped modules in the three pinned PDC wave-diff tests.

Run one sequential pytest batch over tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py, tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py, tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py, tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py, and tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py. Run Ruff on impact_map.py and the mandatory governance ticket gate after a normal commit with Ref: governance/tickets/T-IGX-093-C.md.

Reuse the existing red evidence and unchanged ADAS/EBH-5 evidence; no redundant full Enterprise FAST run locally. Report exact test results, SHA, tree, delta and elapsed time inline.

Register the approved ticket and plan on development through the authorized Operator procedure before implementation. Preserve concurrent changes. Require owner acceptance, exact plan digest approval and authorized integration-branch publication. Preserve published history; no force push, hook bypass, AI attribution, test weakening, merge or production activation.

Publish the successor through the authorized integration procedure; verify remote SHA. The candidate must retain the eight prior integration blobs and contain only the two new implementation paths in addition to the prior eight-file delta against the approved development base. Final IIAC audited rebind covers the actual full product delta, including both new audit-map paths, after the final product tree is established. Existing Enterprise, EVOL-X and adjacent residuals remain owner-controlled; no waiver. B01-D and W1-B02 remain gated by the canonical roadmap.