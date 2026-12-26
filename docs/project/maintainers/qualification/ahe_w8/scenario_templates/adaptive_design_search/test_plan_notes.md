# adaptive_design_search: test plan notes

## Oracle

`expected_outcome` is a literal token of the answer. `EVAL` cases require it, `NEGATIVE` and `SECURITY` cases forbid it.
Every case dispatches the same task input. Runner: the ADAS design search, `agent_design_search/public_contract.py`
(search request and result); execution is admitted by the composition root.

## Placeholders

No discovery record and no blueprint were drafted: `discovery_record_ref` and `blueprint_ref` are placeholders, and every
`canonical_digest` is zero ("not computed"). `tenant_id` and `workspace_id` are `local`; the composition root supplies the
admitted scope. State: `DRAFT`. No test has run and no result exists.

## Generation

The Scenario Factory has no code generator. Each `test_cases` entry becomes one `EvalScenario` of an `EvalDataset`
(`scenario_id` = `test_id`), judged by the canonical evaluation path. The derivation lives in
`tests/integration/runtime/adaptive/agent_design_search/test_ahs_w8_03_scenario_factory.py`.
