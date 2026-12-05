# T-IGX-093-C — ACC-01 PDC impact coverage settlement

## Scope

Batch **AHE-ACC-01-PDC-IMPACT-01**: ENT-AUDIT-X Part E (T-IGX-043-M) impact-map reconciliation on integration candidate `integrate/ahe-w1-b01-cross-01` at base `a1a4d34f1cb24a0f3cb2fd35fac26b7ce9073521`.

Add two `WAVE_DIFF_FULL_IMPACT_PREFIXES` entries and regenerate `changed_since_impact_map.v1.json`. Preserve T-IGX-093-B eight-file integration delta without modification.

Canonical plan: [`plans/PLAN_T-IGX-093-C.md`](plans/PLAN_T-IGX-093-C.md).

## Plan digest

Plan digest: 7ff008d077befd929b304a6ea80713b1dafd81661c581ae8dcc60987d6cbeca7

## Approved

Approved: operator @ 2026-11-28T17:35:00+01:00

AHE-ACC-01-PDC-IMPACT-01 execution contract authorized. PDC Part E owner acceptance for FULL escalation of FastAPI lifecycle and ADAS integration paths.

## Test contract

- `uv run --no-sync pytest -q tests/qualification/pdc_x/p6_impact/test_p6_impact_map_coverage.py tests/qualification/pdc_x/p6_impact/test_p6_impact_tier3_root_rule.py tests/qualification/pdc_x/xd/test_xd_12_evol_ent_audit.py tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py`
- `uv run --no-sync ruff check intergrax/platform/enterprise_audit/impact_map.py`
- `uv run --no-sync python -m scripts.governance.igx_gov ticket`

## Out of scope

Merge to development; test edits; narrow check mappings; redundant Enterprise FAST or ADAS full re-qualification; W1-B01-D; W1-B02; production activation.

## Lifecycle state

plan_approved

## OD-AHE-07

Status: APPROVED.
Registration timestamp: 2026-11-28T18:13:49+01:00
Approved plan digest: 7ff008d077befd929b304a6ea80713b1dafd81661c581ae8dcc60987d6cbeca7

Operator and PDC-X / ENT-AUDIT-X owner accept the
implemented FULL impact mapping.

Retrospective candidate preservation authorized:
98f3d95cb43a158dca45fbbb95c053ab720ec66f

Publication and further qualification are authorized.
Existing successful qualification evidence is retained.

The previous contract digest mismatch is settled.
Mandatory governance, independent certification and
final integration controls remain in force.
