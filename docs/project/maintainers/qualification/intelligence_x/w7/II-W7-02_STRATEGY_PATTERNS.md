# IIS-W7-02 Successful strategy patterns

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`, block IIS-W7-02.
Base commit: `0b57bdace3` (`ii-w7-01-verified-outcome-feed`). Line numbers of the new file are those of the task commit; others are at the base.
Tests are written and were not run. Nothing here is verified or accepted.

## What the existing owners can do

| Subject | Finding | Code |
| --- | --- | --- |
| Miner input | tool n-grams of persisted run traces through the `TraceSequenceReader` protocol | `runtime/adaptive/process_pattern_miner.py`, `runtime/adaptive/trace_sequence_reader.py:40` |
| Miner support | counts occurrences, so one repeating run can reach `min_support`; evidence is cut to 5 run ids; `min_support` defaults to 2 | `process_pattern_miner.py:25`, `:72`, `:82` |
| Miner record | `ProcessPatternProposal` has no conditions, failure modes, provenance or retention | `runtime/adaptive/contracts.py:145` |
| Trace identity | an event without `agent_id` falls back to the user id | `trace_sequence_reader.py:101` |
| Memory record | `ExperiencePublicationRequest` carries conditions, failure modes, provenance, evaluation refs, confidence, limitations, retention | `memory/contracts/trusted_experience.py` |
| Who may write | only a `publisher_id` granted per tenant and workspace; deny by default; an id is published once and never again after deletion | `memory/trusted_experience_service.py` |
| What a reader gets back | identity, conditions and references; not `change_summary`, `failure_modes` or `limitations` | `ExperienceReference` |

## What was built

`applications/_shared/strategy_pattern_wiring.py`, `StrategyPatternPublisher`. No store, registry, miner or promotion path. New public types: the publisher and the refusal codes `PatternRefusal`; every record is an existing one.

| Rule | How |
| --- | --- |
| Input | signals of the W7-01 feed only (`sig_verified_` ids, `validation_passed`), of the scope tenant and application, joined to traces by run id |
| Support | distinct runs: the public miner is run once per run |
| Thresholds | `min_support`, `max_contradictions`, `ngram_size`, `retention`, `scan_limit` are required arguments |
| Conditions | application, task class, agent, human pause, and the model when all supporting runs share one |
| Contradiction | a failed run of the same strategy; over the limit the strategy is refused and its earlier patterns under those conditions are deleted; unknown task class or agent counts against any |
| Failure modes | error codes only, never messages |
| Unsafe content | identifiers must be short plain ids and pass `sanitize_health_text`; otherwise nothing is stored |
| Revocation | the caller names revoked signal ids; `publish` ignores them, `withdraw_revoked` deletes patterns resting on them |
| Truncated history | a full signal or run window publishes nothing |
| Prediction | `applicable` returns a pattern only when every one of its conditions holds; `strategy_id(tools)` names the strategy |
| Separation | domain `strategy_pattern:<domain>`, so consumers of measured ADAS improvements do not read these |

## Wiring and proof

| Fact | State |
| --- | --- |
| Code exists | yes |
| Wired to a host | no: no host constructs `StrategyPatternPublisher`; none constructs a trusted experience service with grants; the W7-01 feed it reads has no host caller either |
| Behaviour proven | no |

## Owner changes needed

### AHI (`intergrax/runtime/adaptive/**`)

| File | What | Why |
| --- | --- | --- |
| `contracts.py`, `HarnessOutcomeSignal` | a typed verification marker with goal and evidence references | "verified" is read from an id prefix that any writer of the store can produce (poisoning) |
| `contracts.py`, `signal_store.py` | revocation of a signal | revoked ids are a caller argument today |
| `contracts.py`, `signal_store.py` | workspace on the signal and a filter on it | signals are tenant-wide, so patterns of all workspaces of a tenant are published into the one configured |
| `signal_store.py`, run trace reader | paging | a tenant larger than `scan_limit` can publish nothing |
| `process_pattern_miner.py` | count distinct runs; no default `min_support` | occurrence counting overstates support; the threshold is the Operator's (U-07) |
| `trace_sequence_reader.py` | no user id as agent id | a user identity can enter a pattern description |

### Memory (`intergrax/memory/**`)

| File | What | Why |
| --- | --- | --- |
| `contracts/trusted_experience.py`, `ExperienceOutcomeKind` | a kind for an observed success pattern | `verified_improvement` overstates a success frequency without a baseline; `limitations` and the domain are the only qualifiers today |
| `contracts/trusted_experience.py`, `ExperienceReference` | return `change_summary`, `failure_modes`, `limitations` | a consumer cannot see counterexamples or what the label means (needed by IIS-W7-03) |
| `trusted_experience_service.py`, store | listing by id prefix, independent of age and confidence | withdrawal can only find what `retrieve` returns; a legal-hold record cannot be deleted |

## Phase B

- Run `tests/unit/applications/test_iis_w7_02_strategy_patterns.py`.
- Fixtures against the SQLite signal, trace and experience stores.
- Operator values for the thresholds; independent review of the `verified_improvement` label.

Update 2027-01-01: `tests/unit/applications/test_iis_w7_02_no_secret_no_side_store.py` covers secret-like condition values, raw run content and the absence of a side store.
