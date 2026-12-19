# T-IGX-053-I — ARCH-FREEZE W5 PT-S06 enforcement stage + ENT prefreeze link

## Owner

AF-CLOSE (D-2, 2026-11-26)

## Scope

WP-12 **PT-S06** (AR-52): boundary gates in CI (Part A, before G2: new `boundary-gates` workflow and contract test) and as required checks (Part B, after PT-S04, human settings). Predecessor edge to `T-IGX-052-A`. Needs `T-IGX-046-H`. Exact write set in plan section 4.

## Authorization

Mandate: governance/mandates/M-002.yaml

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-053-I.md`](plans/PLAN_T-IGX-053-I.md) (amendment A1, section 9). The legacy delegate approval block (plan digest `b79965d8...`, delegate session `local_a13b6670-...`, 2026-12-04) is historical under M-002 and was dropped per `governance/mandates/README.md` (Migration).

## Write set

- `.github/workflows/boundary-gates.yml`
- `tests/unit/governance/test_pt_s06_boundary_gates_workflow.py`
- `intergrax/integrations/providers/key_value_cache/redis/bundle.py`
- `intergrax/integrations/providers/key_value_cache/redis/client.py`
- `governance/tickets/plans/PLAN_T-IGX-053-I.md`
- `governance/tickets/T-IGX-053-I.md`
- `docs/project/maintainers/qualification/arch_freeze_program/continuation/w5/PT-S06_EVIDENCE.md` (Part B only)

## Test contract

Plan section 6 as amended by A1: `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` plus the redis provider tests; the five boundary scripts (all exit 0); `igx_gov ticket`.

## Out of scope

Baseline promotion (**052-A**) before empty product diff assertion; gate script changes (no allowlist entry); product fixes other than the redis bundle annotation fix of amendment A1; M3 pin.

## Implementer session

Implementer session: local_21f2a451-5313-4f54-a70c-824ffc640c42
Previous implementer sessions: local_8ae1b3d2-43ce-4f37-af1d-ba38f09a409d

## Lifecycle state

quality_gate

State note: Part A was merged with four gates; amendment A1 (branch `igx/t-igx-053-i-redis`) fixes the `redis` vendor import and wires `check_integration_vendor_imports.py` as the fifth gate. Independent review of A1 is open. Part B (required check, human settings) is not started.

## Implementation record (amendment A1)

- Violation: `bundle.py` imported `redis` (under `TYPE_CHECKING`) only to annotate `redis.Redis`; `bundle.py` is not a named provider vendor boundary module.
- Fix (no allowlist): `client.py`, an existing boundary module, exports `type RedisClient = redis.Redis`; `bundle.py` annotates with `RedisClient` imported from `client.py` under `TYPE_CHECKING`. No runtime behaviour change.
- Workflow: fifth step `uv run --frozen python scripts/maintenance/check_integration_vendor_imports.py`.
- Contract test: five gate commands pinned; the vendor gate is green on the clean tree and red (exit 1, one `bundle.py` violation) on a seeded `import redis` in a provider `bundle.py`.

## Evidence

Run output is kept untracked in the implementer worktree under `.tmp/proof/053-I/`.

| File | Command | Result | SHA-256 |
|---|---|---|---|
| `.tmp/proof/053-I/red.txt` | `uv run pytest tests/unit/governance/test_pt_s06_boundary_gates_workflow.py` (content of `526b41122`) | exit 1: 6 failed on assertions | `fbfd95090740a829d2dcc2c232924fc28cc78c2a2667c3963ce84921c4274bd4` |
| `.tmp/proof/053-I/green.txt` | same command (content of `316815d89`) | exit 0: 6 passed | `944c1cbd59d8924464922e7ad2a93d0980957635104879e98cf06b5b287f1648` |
| `.tmp/proof/053-I/gates.txt` | plan section 6 gate scripts, plus `check_integration_vendor_imports.py` | four exit 0; integration vendor gate exit 1 | `a983a7edfc8240c3f76bf1c1886dbdd6cf5bc6b055b67fe9e7ac5a522cd61269` |
| `.tmp/proof/053-I/igx_gov.txt` | `uv run python -m scripts.governance.igx_gov ticket` (at `316815d89`) | exit 0 | `2335adaeb7fd61cd3ff748c4ea584bdd58f16dbbe634f49a49a841baf9022dce` |
| `.tmp/proof/053-I-redis/red.txt` | contract test with A1 test changes, before the product fix | exit 1: 1 failed (`test_integration_vendor_gate_green_on_clean_tree`), 6 passed | n/a |
| `.tmp/proof/053-I-redis/green.txt` | contract test plus redis provider, KV durability and LKW worker queue tests, after the fix | 23 passed, 3 failed (LKW `local_workspace_host_tenant_authority_missing`, also failing on the base) | n/a |
| `.tmp/proof/053-I-redis/gates.txt` | the five boundary scripts | all five exit 0 | n/a |

## Review

Independent reviewer: open (amendment A1). The implementer does not review this work.

Review: PASS @ bfd4a868e088bfcd6b728ed4e0a28e1a539597f7
Reviewer session: local_f4dada8b-6dca-4165-bdfa-b31df27709ad
