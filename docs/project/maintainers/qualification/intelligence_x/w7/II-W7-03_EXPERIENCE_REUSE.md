# IIS-W7-03 - experience reuse in planning

Base commit `78aab7a7fe` (IIS-W7-02). Phase A: code and tests written; tests not run; no host composes it.

## What exists

| Concern | Where |
|---|---|
| Opt-in planner wrapper: retrieval, arm, provenance | `intergrax/applications/_shared/experience_reuse_wiring.py`, `ExperienceAwarePlanner` |
| Planner input, off by default, typed references only, at most 5, marked untrusted advisory | `intergrax/runtime/nexus/planning/nexus_llm_plan_builder.py`, `PLAN_EXPERIENCE_METADATA_KEY`, `_advisory_experience`, `_experience_context` |
| Retrieval | `StrategyPatternPublisher.applicable` over `TrustedExperiencePort.retrieve`; no new store, no promotion |

## Recorded per plan (`NexusPlan.plan_metadata`)

| Key | Meaning |
|---|---|
| `experience_experiment_id`, `experience_arm` | arm from `sha256(experiment, tenant, task_id)` against `enabled_percent` |
| `experience_status` | `retrieved`, `none_applicable`, `scope_refused`, `retrieval_failed` |
| `experience_retrieved` | JSON reference id, confidence, observed_at; recorded in both arms |
| `experience_applied` | ids put into the LLM prompt; absent for a deterministic or graph-seeded plan |

The reference id carries the version (conditions and support digests). Age in the prompt is derived from `observed_at`.

## Refusals

| Case | Handled by |
|---|---|
| Stale, expired, deleted, low confidence | Memory `select_references` (`memory/trusted_experience_service.py:39-84`) |
| Other tenant or workspace | task check against the composed scope, and `reference.scope` check after retrieval |
| Revoked or poisoned | caller-supplied `revoked_signal_ids`; only `sig_verified_` evidence; ids and conditions limited to a plain character set |
| Held-out contamination | caller-supplied `excluded_refs`; any overlap drops the reference; nothing is searched for or created |
| Authority transfer | agent list, validator, budget and policy are untouched; only typed references are rendered |
| Retrieval failure | planning continues without experience, `retrieval_failed`, logged |

## Quality and cost

No new metric type. `link_run` attaches runs of both arms to an existing `ExperimentRecord` (`experiments/persistence_contract.py`); quality and cost are read by run id from the existing `HarnessOutcomeSignal` and `RunMetricsExport`.

## Host call needed (not made)

| Step | Detail |
|---|---|
| Compose | wrap the engine planner (`runtime/execution/host_orchestration_planner_classifier_wiring.py:77`) in `ExperienceAwarePlanner`, with a `StrategyPatternPublisher` of the same scope |
| Scope | one wrapper per tenant and workspace; the task must carry `metadata["workspace_id"]` |
| Experiment | register an `ExperimentRecord` whose id is `experiment_id`; call `link_run` after each run |
| Parameters | `enabled_percent`, `max_age`, `min_confidence`, `max_items`, `scan_limit` are Operator or host decisions |

## Owner changes (not made)

| Owner | Change |
|---|---|
| Memory `memory/contracts/trusted_experience.py` | `ExperienceReference` returns no `change_summary`, `failure_modes`, `limitations`: the planner sees agent and conditions, not the tool sequence, so the expected effect is limited |
| Memory `memory/trusted_experience_service.py` | `select_references` checks no caller identity |
| Memory | publisher grants for the host scope; durable revocation and held-out exclusion are not part of the port |
| Orchestration | the host wiring above; no record field needed |

## Limits

- One retrieval per routable agent, because the agent is not chosen before planning.
- `scan_limit` applies in Memory before condition filtering; too small a value hides applicable patterns.
- Conditions with `model=` are never claimed, so model-bound patterns are not reused.
- Fresh tasks are the caller's responsibility; the arm is stable per task id.
- A planner fallback after the LLM call keeps `experience_applied`; exclude such runs using the planner debug fields.

## Phase B runs

| Run | Proves |
|---|---|
| `tests/unit/applications/test_iis_w7_03_experience_reuse.py` | refusals, arms, advisory marking |
| Existing `nexus_llm_plan_builder` and planner tests | unchanged behaviour with the input absent |
| Host composition with a durable experience port | retrieval reaches a live planner |
| Randomized trial on fresh tasks, held-out ids excluded | effect on quality and cost; not measured, unknown |
