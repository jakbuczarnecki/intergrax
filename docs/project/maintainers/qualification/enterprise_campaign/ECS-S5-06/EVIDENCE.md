# ECS-S5-06 evidence (EQO-W2-05, T-IGX-043-I)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md. Evidence: V-RUN, V-DSP. Routed findings: none. Reuse: nothing REUSED (ECS-S5-01 classification), re-executed.

## Change location

Product change: ENT-AUDIT-X engine fixes (W-D): CHANGED-SINCE default-deny, evol_x tree mapping, FRZ family attribution, FAST promotion disclosure, PDC wave-diff impact-map coverage. Merged via PR #669 (c2a88c344) and PR #1000 (0a88d8119).

| Commit | Content |
| --- | --- |
| 94411240a | negative tests (CHANGED-SINCE default-deny, evol_x mapping, FRZ attribution, FAST disclosure) |
| 14a85f843 | parts A and B: default-deny and evol_x tree mapping |
| 9e00819f6 | parts C and D: FRZ attribution, FAST disclosure |
| 2c6ae5f06 | wave-diff mapping of touched product groups |
| a806a09cc, 0a88d8119 | five unmapped PDC wave-diff modules mapped (PR #1000) |

Ancestry: `git merge-base --is-ancestor` exit 0 for 14a85f843, 2c6ae5f06, a806a09cc, 0a88d8119 against origin/development = 1054041b5a90488042e80fbc4239f78363ae28ab.

## Test run

| Revision | Command | Exit | Counts |
| --- | --- | --- | --- |
| 1054041b5 | `uv run pytest tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py tests/qualification/ent_audit_x/unit/test_wd_evol_x_tree_mapping.py tests/qualification/ent_audit_x/unit/test_wd_fast_promotion_disclosure.py tests/qualification/ent_audit_x/unit/test_wd_frz_family_attribution.py -q` | 0 | 54 passed, 0 failed |

Disposition: routed findings none. Acceptance met (change located, test passes).
