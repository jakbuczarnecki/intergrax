# T-IGX-275-A | AHE W1 and W2-B01 decision package and register status

Mandate: governance/mandates/M-004.yaml
Implementer session: local_2d444bf3-5ad6-47ba-a147-d4f175d43f80

Renumbered from T-IGX-236-A, which PR 1091 also uses. Merge commit `ca9452863` (PR 1096) keeps the old `Ref:` trailer;
that reference means this ticket.

## Scope

Test the adaptive and ADAS suites on `development` after PRs 1063, 1064, 1065 and 1069; write one decision package for
the W1 and W2-B01 certification authority; set the execution register to the post-merge status. No product code, no
review, no merge, no acceptance, certification or disposition.

## Test contract

- `uv run pytest tests/acceptance/adaptive tests/unit/runtime/adaptive tests/integration/runtime/adaptive tests/unit/applications/test_adaptive_feature_flag_gate.py tests/unit/applications/test_adaptive_orchestration_merge_strategy.py`

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-275-A.md`
- `docs/project/maintainers/plans/satellites/AHE_EXECUTION_REGISTER.md`
- `docs/project/maintainers/qualification/ahe_w1/W1_W2B01_DECISION_PACKAGE.md`

## Review

pending

Review: PASS @ ed1fb43c0364a72ef0f2c49873fb0ead9aa0709b
Reviewer session: local_7b63f63b-4cba-4b14-bf4b-1daa43dc128b
