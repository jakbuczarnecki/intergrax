# adaptive_experience_use: test plan notes

## Oracle

Exact match of `EXPERIENCE_RETURNED` or `NO_EXPERIENCE`. `fixture_ref` names the retrieval variation:
`current_scope` (the published scope), `stale_reference_time` (31 days later), `confidence_floor` (`min_confidence` 0.95),
`foreign_tenant` (another tenant and identity). Precondition: one qualified experience published by the ADAS owner.
Runner: `retrieve_experience` of `agent_design_search/public_contract.py`.

## Placeholders

No discovery record and no blueprint were drafted: `discovery_record_ref` and `blueprint_ref` are placeholders, and every
`canonical_digest` is zero ("not computed"). `tenant_id` and `workspace_id` are `local`; the composition root supplies the
admitted scope. State: `DRAFT`. No test has run and no result exists.

## Generation

The Scenario Factory has no code generator. Each `test_cases` entry becomes one `EvalScenario` of an `EvalDataset`
(`scenario_id` = `test_id`), judged by the canonical evaluation path. The derivation lives in
`tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_03_scenario_factory.py`.
