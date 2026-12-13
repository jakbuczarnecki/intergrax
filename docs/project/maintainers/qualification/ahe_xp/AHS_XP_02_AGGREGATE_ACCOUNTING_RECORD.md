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

- `tests/integration/runtime/adaptive/agent_design_search/test_ahs_xp_02_production_accounting.py`: a real LAB search through `CanonicalRootExecutionPort` and `UnifiedTaskRunner`; re-derived totals equal the aggregate; a tampered aggregate and a changed execution record are detected; a reported-versus-recorded token disagreement fails the run; an unpriced model blocks admission; an empty price source blocks every model; the proposal and assessment calls appear in the aggregate; the candidate is not refused after the baseline consumed tokens.
- `tests/unit/runtime/execution/budget/test_ahs_xp_02_price_table_and_durable_owner.py`: price table schema, digest and pin checks; environment composition; restart survival of the durable owner and append-only triggers; usage-log lookup by execution id.
- `tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py`, `test_w5_experiment_budget.py`, `tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py`: regression.
- Registries: `tests/qualification/ebh_5/_sqlite_touchpoint_registry.py` (count 51) and `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py` list the new SQLite file.

## 4. What the Execution owner must accept at a SHA

The Execution and cost owner accepts, at the merge SHA of this change:

- the port contract (`AggregateAccountingPort`, `ExecutionUsageRecords`, `AccountingEventLog`) and that the aggregate holds no budget of its own (limits come from the caller's authorized objective);
- the usage-log join: the execution usage log is the canonical per-call usage source and `execution_id_for_run` is the id derivation;
- the durable event log, its append-only guarantee and the operator-owned `db_path`;
- the fail-closed rules: unknown usage, unpriced model, or a reported total that differs from the canonical usage blocks admission;
- the wall-clock and parallel-work dimensions are carried by the record but the ADAS consumer does not yet pass measured values (defaults 0 and 1); this is an open item for the owner acceptance.

Until that acceptance is recorded, AHS-XP-02 is delivered but not owner-accepted.

## 5. Price table pin (W7)

The loader and a schema-validated example exist; **no real vendor price is shipped.**

- Format: JSON with `schema_version`, `price_ref` (version id), `models` (`input_per_1k`, `output_per_1k`) and `digest` (sha256 over the canonical content). The loader refuses a mismatched digest, an invalid schema and, when pinned, a digest other than the pin.
- Example: `tests/fixtures/ahs_xp_02/example_price_table.json` (`price_ref` `EXAMPLE-NOT-A-VENDOR-PRICE-v1`, fictional model ids); it is a test fixture only.
- Production configuration: `INTERGRAX_AGGREGATE_ACCOUNTING_DB` (durable store), `INTERGRAX_PRICE_TABLE` (table file) and `INTERGRAX_PRICE_TABLE_DIGEST` (pin). Unset, the owner uses an in-memory log and an empty price source: every model is unpriced, its cost is not measurable and admission blocks.
- **W7 pin:** the production price table (its `price_ref` and digest) is supplied with the protocol approval; it is an input of that approval and is not decided here.
