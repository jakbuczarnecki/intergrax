# AHS-W8-03 owner acceptance request: Scenario Factory integration

**Status:** `OPEN`. No acceptance is recorded. Both test files under Reproduction ran at `8fb79b51f5` with no failure (runs u4 and u6 in [`AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md`](../AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md)).

**Specification:** `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, AHS-W8-03.

## What the Scenario Factory owner is asked to accept

The Scenario Factory has no product code and no generator; its form is the `sfx.*.v1` drafts. The request covers:

1. Two scenario templates in that form, under [`scenario_templates/`](scenario_templates/):
   `adaptive_design_search` and `adaptive_experience_use` (business scenario specification, test plan, test plan notes).
2. The mapping of one `test_cases` entry to one canonical `EvalScenario`, currently held by the integration test only.
3. Consumption of ADAS through `agent_design_search/public_contract.py` only.
4. No second scenario harness, runner, dataset format or evaluator.

The templates keep `DRAFT` state, zero digests and placeholder discovery and blueprint references.

## Contracts and versions

| Contract | Version |
| --- | --- |
| Business scenario specification | `sfx.business_scenario_specification.v1` |
| Scenario test plan | `sfx.scenario_test_plan.v1` |
| Search request and result, experience request and result | `adas.consumer.v1` |
| Dataset and run | `EvalDataset`, `EvalRun` (`intergrax/contracts/evaluation_contracts.py`) |

## Reproduction

At the accepted commit, after `uv sync --frozen`:

```text
uv run pytest tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_03_scenario_factory.py
uv run pytest tests/unit/architecture/test_ahs_w8_adas_consumer_boundary.py
```

The search execution port and the experience publication authority are lab stand-ins. The result is not a
measurement of benefit and not production evidence.

## Open before acceptance

No technical item is recorded here. The earlier `sha256:` prefix remark no longer holds: `AdasSearchRequest` accepts
the dataset digest with or without the prefix and keeps the bare hexadecimal.

## Acceptance (to be filled in by the owner)

| Field | Value |
| --- | --- |
| Commit SHA | |
| Owner | |
| Date | |
| Decision | |
