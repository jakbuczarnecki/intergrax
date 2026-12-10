# ECS-S5-04 - EQO-W2-03 / T-IGX-043-H product-change verification

Contract C-RUN. Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-02 .. ECS-S5-14). Reuse: nothing REUSED; all re-executed.

## Change location

T-IGX-043-H (PT-WB: one host LLM resolver, profile projections, closed provider roots, serving defaults, importlib prefix allowlist).

| Commit | Content |
|---|---|
| `6b94d202f` (PR #654) | PT-WB merge into the train (includes `923c80add` Part D serving/bind defaults, `83896a79c` Part C guards, `bfc61b936` review fixes) |
| `bcc9fad8b`, `4e0fc256c` (PR #902) | amendment A5: admissible strict host settings in serving tests |
| `d7c87f8c8`, `94f57c23e` (PR #936) | strict memory evidence seeding in test wiring |

All ancestors of `origin/development` `1054041b5`; `intergrax/applications/_shared/import_allowlist.py` is present. The ticket lifecycle state still reads `plan_approved` and the node ledger lists PT-WB `PARTIAL`: a documentation lag, recorded as an observation (code and tests are on development), not corrected here.

## Test run

Revision `6fb11eca95792df302a5bea468a824ee09cda503`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `uv run pytest tests/unit/applications/test_wb_llm_resolver_canonical.py tests/unit/applications/test_wb_llm_resolver_delegation.py tests/unit/contracts/test_wb_profile_projection.py tests/unit/applications/test_wb_profile_projection_registry.py tests/unit/applications/test_wb_serving_bind_defaults.py tests/unit/applications/test_wb_import_allowlist.py tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py -q` | 0 | 45 passed, 0 failed |

These are the V1 new tests of the ticket test contract plus the BND-05 provider-switch gate. Regression groups V2-V5 were not re-run.

## Routed findings

None routed to this instance.

## Verdict

Met (change located, test passes); the stale lifecycle state is an observation for the owner, not a blocker.
