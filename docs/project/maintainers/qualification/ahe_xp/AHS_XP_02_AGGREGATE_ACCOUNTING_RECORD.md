# AHS-XP-02 aggregate accounting record

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`, task AHS-XP-02.
Base delivery: b2d31edc1 (#1789). This record covers the acceptance fixes after the independent review of that delivery returned FAIL.

## 1. What is delivered

Owner side (`intergrax/runtime/execution/budget/`):

- `aggregate_accounting.py`: `ExecutionAggregateAccounting`, the Execution-owned port. State is the replay of an append-only event log (`AccountingEventLog`); every mutation is appended first and then applied. New: `reconcile_from_execution`, `rederive`, `verify` and `ExecutionUsageRecords` (the canonical per-model usage of an execution).
- `execution_usage_records.py`: `UsageLogExecutionRecords` joins the root execution port's id derivation (`execution_id_for_run`) with the per-run, per-model tally of the LLM adapter usage log (`LLMAdapterUsageLog.get_run_model_usage`).
- `price_table.py`: `load_price_table` and `FilePriceSource`, a versioned, digest-checked, file-backed price source.
- `sqlite_accounting_store.py`: durable append-only event log in SQLite (update and delete refused by triggers).
- `owner_accounting_factory.py`: `build_owner_accounting` and `build_owner_accounting_from_environment` (production default).

ADAS consumer (`intergrax/runtime/adaptive/agent_design_search/`):

- `search_controller.py`: on the production path (`production_execution`) arms settle from the canonical execution records, the proposal and assessment model calls are recorded through the owner, the aggregate is verified before evidence is sealed, and each arm reserves an equal share of the token allowance.
- `owner_accounting_adapter.py`: `settle_from_execution`, `verify`.

Not edited: `canonical_execution_adapter.py`, `root_execution_port.py` (AHS-XP-01 is fixed in parallel there); both are only consumed.

## 2. Re-derivation method

1. An arm is reserved before dispatch and reconciled after it with `reconcile_from_execution(reservation_id, execution_id, reported_tokens)`.
2. The owner reads the usage the execution produced from the execution usage log (per model, input and output tokens) and prices it with the price source. The tokens and cost stored in the arm record come from that usage, never from the totals the execution reported.
3. The reported token total is only a cross-check. If it differs from the canonical usage, if the usage has no attributed model, or if a model has no price, the arm stays unknown and blocks further admission (an unknown total refuses every reservation).
4. `rederive(scope)` re-reads every arm from the execution usage log by its `execution_id` and re-prices it with the current price source; a model call (proposal, diagnosis, assessment) is its own canonical record and re-derives to itself. A record that is only a reported total, or whose usage is unattributable, makes the total unknown.
5. `verify(scope)` compares the aggregate with the re-derivation (executions, tokens, cost). Any difference, or an unknown on either side, is a failure. The controller turns a failed verification into a failed search (`accounting_incomplete`) before any evidence is sealed. This is not a warning.

The explicit `experiment_bridge` is a test seam. Its arms have no execution usage records, settle from reported totals and are not verified; such records are marked `execution-reported` and never verify.

## 3. Tests

- `tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py`: a LAB search arm through `CanonicalRootExecutionPort` and `UnifiedTaskRunner` with a deterministic in-process host double (not a completed LAB run of real providers; see section 9); re-derived totals equal the aggregate; a tampered aggregate and a changed execution record are detected; a reported-versus-recorded token disagreement fails the run; an unpriced model blocks admission; an empty price source blocks every model; the proposal and assessment calls appear in the aggregate; the candidate is not refused after the baseline consumed tokens.
- `tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py`: price table schema, digest and pin checks; environment composition; restart survival of the durable owner and append-only triggers; usage-log lookup by execution id.
- `tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py`, `test_w5_experiment_budget.py`, `tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py`: regression.
- Registries: `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py` (count 51) and `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py` list the new SQLite file.

## 4. What the Execution owner must accept at a SHA

The Execution and cost owner accepts, at the merge SHA of this change:

- the port contract (`AggregateAccountingPort`, `ExecutionUsageRecords`, `AccountingEventLog`) and that the aggregate holds no budget of its own (limits come from the caller's authorized objective);
- the usage-log join: the execution usage log is the canonical per-call usage source and `execution_id_for_run` is the id derivation;
- the durable event log, its append-only guarantee and the operator-owned `db_path`;
- the fail-closed rules: unknown usage, unpriced model, or a reported total that differs from the canonical usage blocks admission;
- the wall-clock and parallel-work dimensions: the ADAS consumer measures them on the production arm path (section 6) and the owner refuses to treat a missing measurement as zero.

Until that acceptance is recorded, AHS-XP-02 is delivered but not owner-accepted.

## 5. Price table pin (W7)

- Format: JSON with `schema_version`, `price_ref` (version id), `models` and `digest` (sha256 over the canonical content). Schema 1 (rates only) is the test-fixture format. Schema 4 is the product format and is routed: one entry per provider and model id, keyed `<provider>:<model_id>`, with `provider`, `model_id`, `source_url`, `retrieved_on`, `input_per_1k`, `output_per_1k` and `note`. A priced entry needs an https source URL, an ISO retrieval date and both rates; an unpriced entry has `null` rates, no source and no date, and its `note` states why. The loader refuses a mismatched digest, an invalid schema, a key that does not equal its own route and, when pinned, a digest other than the pin. Schemas 2 and 3 (a `providers` list per model) are still read and expand to routes.
- Lookup is by (provider, model id). A route cannot inherit the price of another provider, and a usage with no provider cannot be priced against a routed table: it is unpriced. The usage log therefore tallies calls per (provider, model) and the owner receives the provider with every usage.
- Product table: `configs/pricing/model_price_table.json`, `price_ref` `INTERGRAX-MODEL-PRICES-v3-2026-12-13`, digest `e47ef905754082e73da2f07b7d87e75fbd987b8d616a5bc8d2162e312fa915f4` (the code pin `PRODUCT_PRICE_TABLE_DIGEST`). 34 routes: 6 priced, 28 unpriced.
- Update 2026-12-26 (AHS-W7-02): the table is now `price_ref` `INTERGRAX-MODEL-PRICES-v4-2026-12-26`, digest `8d786cbfdd89bdad15662a821d1a9d6ead128e89e38d65a9789bb683bd92d405` (the current code pin), 36 routes: 8 priced, 28 unpriced. Added, retrieved 2026-12-26: `claude:claude-haiku-4-5-20251001` 1.00 / 5.00 and `openai:gpt-5.4-mini-2026-03-17` 0.75 / 4.50 per 1M tokens (sources in the rows' `source_url`); no other row changed. The v3 values above and the dates and counts below describe the table as first delivered.
- Prices were verified on the vendors' official pages on **2026-12-13** (retrieval date of every priced entry). Rates are the standard tier (not batch, not cached), USD per 1M tokens divided by 1000. Priced (per 1M tokens in / out): `openai:gpt-4.1` 2.00 / 8.00, `openai:gpt-4.1-mini` 0.40 / 1.60, `openai:gpt-4o` 2.50 / 10.00, `openai:gpt-4o-mini` 0.15 / 0.60 (source https://developers.openai.com/api/docs/pricing), `openrouter:openai/gpt-4o-mini` 0.15 / 0.60 (https://openrouter.ai/openai/gpt-4o-mini), `cohere:command-r-plus-08-2024` 2.50 / 10.00 (https://cohere.com/pricing; legacy model, existing customers only).
- Azure: `azure_ai_inference:gpt-4o-mini` is its own route and is unpriced. Azure prices differ by deployment type and were not verified from an official Azure source; a reseller listing is not accepted as evidence. It does not inherit the OpenAI price.
- Unpriced (28 routes, each with its reason in its `note`): not on the vendor's current page (`gpt-5`, `gpt-5-mini`, `gpt-4.1-nano`, `gpt-4o-2024-08-06`, `gpt-3.5-turbo`, `gpt-3.5-turbo-0301`, `claude-3-5-sonnet-latest`, `claude-3-5-haiku-latest`, the gemini 2.x ids, `deepseek-chat`, `grok-2-latest`); vendor page without a per-model table (groq, together, fireworks, mistral ids); `command-r-plus` (only the `-08-2024` id was verified); Vertex AI (page not readable); Azure (see above); self-hosted (ollama, vllm, llama_cpp), unpriced and never zero. Unpriced models stay not measurable and block admission.
- Not in the table: Azure OpenAI deployments of other names and AWS Bedrock model ids (configured by the operator at runtime, no id in code) and embedding and reranker models (not on the LLM usage log path).
- Example: `tests/fixtures/ahs_xp_02/example_price_table.json` (fictional ids, `EXAMPLE-NOT-A-VENDOR-PRICE-v1`) stays a test fixture only.
- Wiring: with no override the production default loads the product table with the code pin `PRODUCT_PRICE_TABLE_DIGEST` (`owner_accounting_factory.py`); `INTERGRAX_AGGREGATE_ACCOUNTING_DB` selects the durable store. `INTERGRAX_PRICE_TABLE` or a digest other than the product pin replaces the product pin only when `INTERGRAX_PRICE_TABLE_LAB_OVERRIDE=1` is set (LAB or test mode); otherwise the build is refused with `PriceTableError`. An accepted override is logged as a warning. This was chosen as the least intrusive option: the pin cannot be replaced silently, and no new record store is needed. A changed table without a changed pin is refused.
- Open input: verified prices for the unpriced routes. Adding them changes the table version, digest and pin in one reviewed change.

## 6. Wall-clock and parallel work measurement

- `search_controller.py` (`_ArmMeter`): wall time is the monotonic clock around the arm dispatch; parallel work is the peak number of arms in flight while the arm ran (at least 1, the arm itself).
- `settle_from_execution` and `reconcile_from_execution` take both values as required arguments (no defaults). The adapter `settle` defaults both to `None` (unknown, never 0 and 1) only so it matches the consumer's budget port; a call without a measurement leaves the arm unknown and fails closed. `None` means not measurable: the arm stays unknown, blocks further admission and `verify` fails, so the search fails (`accounting_incomplete`). A negative or non-finite value is an error. The non-canonical settle path (an owner adapter without canonical execution records) carries the same measurement; an injected store that has no wall or parallel dimension is the only path that records neither.
- Model calls (proposal, diagnosis, assessment): `record_model_call` takes a required `wall_seconds`. A component reports its measured duration through the optional `drain_model_wall_seconds()` next to `drain_model_usages()`. A missing, negative, non-finite or non-numeric duration is recorded as `None` (unknown), never `0.0`. Such a record leaves `wall_seconds` of the aggregate unknown.
- `AggregateConsumption.wall_seconds` and `peak_parallel_work` are `None` when the scope was never opened, when any arm is unreconciled or left unknown, or when any record has no measurement; a partial sum is never reported as a total. Consumers read the `None` as not measurable.
- Tests: `test_arm_records_carry_the_measured_wall_time_and_parallel_work`, `test_missing_measurement_is_not_measurable_and_fails_closed`, `test_arm_meter_reports_peak_parallel_work_of_overlapping_arms`, `test_model_call_records_the_measured_wall_time`, `test_model_call_without_a_valid_measurement_is_unknown_not_zero`, `test_seam_path_carries_the_measurement_and_a_missing_one_is_unknown` and the aggregate-dimension tests of the owner (unit).

## 7. Known limits

- Re-derivation equals ADAS-reported totals: shown for a completed search on zero-cost in-process routes (section 9). A completed search on real vendor routes is deferred to W7-02 and needs an approved budget; none is made here.
- Model calls of a component that does not implement `drain_model_usages` are not counted. Today the strategies `RuleBasedVariantStrategy` and `RuleBasedW2VariantStrategy` make no model calls, no production `RubricAssessorPort` implementation exists, and only test doubles implement the drain methods. A production component that makes model calls must implement `drain_model_usages` and `drain_model_wall_seconds` before it is wired; until then its calls are outside the aggregate.

## 8. Owner acceptance

- The Operator, as Execution and Governance owner, gave conditional acceptance on 2026-12-13, subject to independent verification. The acceptance is bound to the merge commit of PR #1886, `54a7372b6e92619a2c87f5b24c3292f8b033434a`; it does not cover any other commit.
- Basis: the Operator's AHS-XP-02 decision (the architectural direction is accepted) and the independent re-review of PR #1886 (PASS_WITH_FINDINGS; the Low findings were closed in `ae000bee0`).
- No qualification PASS is claimed by this record. The run on vendor routes is deferred to W7-02.

## 9. Re-derivation evidence (zero-cost LAB search)

- Evidence: `docs/project/maintainers/qualification/ahe_xp/AHS-XP-02/evidence/run-1/` (`run_proof.py`, `evidence.json`), one run. Re-run from the repo root with `uv run python docs/project/maintainers/qualification/ahe_xp/AHS-XP-02/evidence/run-1/run_proof.py`.
- Location history: the evidence was first committed under `.tmp/proof/AHS-XP-02/run-1/` (force-added, because `.tmp/` is ignored) and later moved here. `evidence.json` is byte-identical to the original; `run_proof.py` changed only its repo-root lookup and the run path in its docstring.
- Scope: the real `AgentDesignSearchController`, `CanonicalRootExecutionPort`, `UnifiedTaskRunner`, `LLMAdapterUsageLog` and the owner. The model route is a deterministic in-process host double that logs usage in the execution usage log; there is no network and no paid call (0 paid calls). Prices come from the fictional example table, not vendor prices.
- Priced route (`lab-model-arm`): the search completed with 2 arms. The aggregate and the owner's re-derivation from the canonical execution records are identical: 2 executions, 3000 tokens, cost 4.0. The 3000 tokens also equal the totals the arms reported (2 x 1500). `verify` is ok, wall time 0.01749 s (`evidence.json:46`) and peak parallel work 1 were measured.
- Unpriced route (`model-without-price`): the baseline arm ran, its cost is `None` (unknown, not 0), tokens are `None`, `verify` fails and no second arm is admitted.
- The zeros in the `rederived` block of the unpriced run in `evidence.json` mean that no record was written (the arm is unknown), not a known zero; the aggregate shows `None`.
- The proposal and assessment model-call criterion is proven by the integration test (`test_proposal_model_call_appears_in_the_aggregate_of_a_completed_search` and `test_assessment_model_call_is_recorded_through_the_owner`), not by this proof run.
- Limit: this proves the mechanism on a deterministic route. It is not a run on vendor routes; that stays with W7-02.
