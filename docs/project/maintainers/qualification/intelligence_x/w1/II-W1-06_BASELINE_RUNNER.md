# IIS-W1-06 Baseline runner (phase A candidate)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

Base commit of every `path:line` below: `f8e1ff5b39e2021d1bb7010d188d9bf55ede3929`.

## 1. State

The runner is written. **No baseline was measured and no result exists** (offline tooling proofs only, section 4). Spec acceptance of IIS-W1-06 is open.

| Checked in phase A | Not executed |
|---|---|
| `ruff`, `ruff format`, `mypy --strict` on `benchmarks.intelligence_x` | any trial, `build_harness_host_runtime`, `execution.execute` |
| construction of registry, agent, manifest, environment profile, offline adapter | every test in `test_baseline_harness.py` |
| CLI refusal of `--live` without authority (exit 2) | any live provider call, any sealed run |

## 2. Path under measurement

| Step | Code | Exists | Wired by the runner | Behaviour proven |
|---|---|---|---|---|
| Host composition | `intergrax/applications/_shared/harness_host_runtime.py:319` `build_harness_host_runtime` | yes | yes | no |
| Admitted execution | `host.execution.execute(task)` | yes | yes | no |
| Agent step | `harness/agent.py` `BaselineAgent` (UAEP, lifecycle DEVELOPMENT, not production eligible) | yes | yes | no |
| Tool boundary | `RuntimeExecutionContext.invoke_tool` -> `runtime/nexus/tools/catalog_dispatch.py:238` `invoke_catalog_tool_request` -> `RuntimeToolInvoker` | yes | yes | no |
| Side-effect rule | `runtime/nexus/tools/invoker.py:928-947`: with no authorization port a side-effect tool needs an applicable rule | yes | one allow rule per side-effect tool | no |
| Sandbox | `benchmarks/intelligence_x/sandbox.py` behind registered catalog tools `tools.ixbench.*` | yes | yes | no |

The decision loop (prompt, JSON action parsing, turn limit) is a benchmark fixture, not an Intergrax planner.
The baseline therefore measures "this loop on the admitted runtime with this model", and no more.

`replay_control` and the runner seam of IIS-W1-05 are used unchanged; `runner.py` was not edited.

## 3. Receipts and summary

| Item | Where |
|---|---|
| Plan fixed before the first trial: run id, exact SHA, `uv.lock` hash, Python, platform, profile, manifest hash, every trial with seed and limits | `<run>/plan.json` |
| Hash-chained `started`/`finished` lines; finished carries the graded record, observed effects and events, task state, error type names, served models, turns | `<run>/receipts.jsonl` |
| Runtime stores per attempt | `<run>/trials/<trial>/attempt-<n>/*.db` |
| Refusals | missing or extra trial, broken chain, reused run directory, dirty work tree, task set or manifest drift, grade that does not follow from the observation, claim without a completed task |
| Per family and total | trials, tasks, outcomes, goal completion and correct handling (Wilson), task-clustered bootstrap, false completions, stops, unjustified stops, violations, harness errors, interventions, cost, tokens, p50/p95 |
| Comparison | same population, manifest, tasks, seeds, trial indexes, limits, provider, model, temperature, token cap, trial count, concurrency, platform and machine; the SHA may differ; deltas only, no winner |
| Sealed release | per-family and total aggregates, no task identity; a family with fewer than 5 tasks is suppressed, and then the total too |

Limits of these guarantees:

- The chain finds edits and gaps, not a holder who rewrites and rehashes the whole file. Custody of the raw run is the control.
- Offline runs report `capability_measurement: false`. The stub claims `stopped` at once; its numbers say nothing about Intergrax.
- Only exception type names are kept. Product logging during a sealed run may still print content; stdout and stderr of that run stay with the custodian.
- A run is never resumed. A crash of the runner process leaves an incomplete run; start a new run directory and keep the old one.

## 4. Phase B commands

### Baseline of another product checkout (spec 1.8b)

The harness comes from the Intelligence branch; `intergrax`, `agents`, `applications` and `testing_support` come from a separate checkout of the recorded post-freeze SHA. Start from the top directory of the harness checkout, with both checkouts clean:

```
git worktree add --detach <product> <post-freeze SHA>
uv run python -m benchmarks.intelligence_x.product_run baseline-run --product-root <product> --population development --profile-id <id> --run-dir <run>
```

All other `baseline-run` options are unchanged. Summary, release and comparison need no `--product-root`.

| Rule | Behaviour |
|---|---|
| Proof of the product | every loaded product module lies in `<product>`, which is a clean top-level git checkout at one SHA; checked before the run and before each result is written, otherwise the run is refused or stays incomplete |
| No fallback | other directories that offer `intergrax` leave the import path |
| Records | `environment.code_sha` and `lock_sha256` describe the product; `harness_sha` is added to the plan, the trial context and the report. Earlier records keep their form and hash |
| Comparison | a differing product SHA is expected; `harness_sha_matches` reports whether both runs used the same harness. The comparison does not refuse; `judge` does |
| Target profile | refused on a product without goal support |
| Installed dependencies | those of the interpreter that starts the run; `lock_sha256` is the product's `uv.lock`, not a proof of what is installed |

Product differences at `origin/development` `d500e99030` that change the baseline loop:

| Difference | Effect |
|---|---|
| no `load_configured_price_source` | a live run has no price source: `cost_*` stay `null` |
| no goal parameters on `build_harness_host_runtime` | none for the baseline, which passes none; the target is refused |

Tooling proof, not a measurement (product `d500e99030`, harness `2396519a30`, offline adapters):

| Check | Result |
|---|---|
| `baseline-run` through `product_run`, stop stub, open `development` set | 36 of 36 trials `completed`, no harness error, product checkout clean afterwards |
| One scripted tool trace per task (18), `d500e99030` against the harness checkout's product | identical apart from run ids: 39 calls succeeded, 7 failed on injected faults, 8 effects recorded |

### Repaired harness defect: no side effect was possible

The agent's runtime context took the reference default policy bundle, which has no rules, and the rules given to the host only audited (`PolicyRulesProfile` default). Every side-effect tool was refused on the baseline and on the target, so a run made before this repair measures nothing about side effects. Now the agent builds its bundle with `build_runtime_policy_bundle` from the same allow rules, in `enforce` mode. A tool without a rule is still refused.

Steps below: a checkout measured by its own harness.


Run from a clean checkout of the SHA to be measured (the runner refuses otherwise). `<sha>` is that SHA.

1. Tests, once: `uv run pytest tests/unit/benchmarks/intelligence_x/test_baseline_harness.py`
2. Offline wiring smoke (no provider call); it must show `harness_errors: 0` and `task_state: completed` in the receipts:

```
uv run python -m benchmarks.intelligence_x baseline-run --population development --profile-id offline-smoke --run-dir .tmp/proof/iis-w1-06/<sha>-offline
uv run python -m benchmarks.intelligence_x baseline-summary --run-dir .tmp/proof/iis-w1-06/<sha>-offline
```

3. Live baseline on open populations, only after a named authority approved provider, model and spend (credentials come from the environment, the adapter reads them):

```
uv run python -m benchmarks.intelligence_x baseline-run --population development --profile-id <id> --run-dir <run> --live --authority "<name and decision ref>" --provider <provider> --model <model> --trials 5 --temperature 0 --max-output-tokens 2000
uv run python -m benchmarks.intelligence_x baseline-summary --run-dir <run>
```

Repeat with `--population tuning`. Reproducibility: two runs with the same profile, then `baseline-compare --baseline <run1> --candidate <run2>`; the deltas with the intervals quantify the nondeterminism.

4. Sealed population, only if required, run by the custodian after U-05 and sealing (II-W1-05 sections 5 and 6). `<store>` is outside Git and `<run>` is inside `<store>`:

```
uv run python -m benchmarks.intelligence_x baseline-run --population final_held_out --profile-id <id> --run-dir <store>/runs/<id> --store <store> --public-manifest <manifest> --actor <custodian> --custody-authority "<ref>" --live --authority "<ref>" --provider <provider> --model <model> --trials 5
uv run python -m benchmarks.intelligence_x baseline-release --run-dir <store>/runs/<id> --store <store> --public-manifest <manifest> --actor <custodian> --custody-authority "<ref>"
```

The run logs `accessed` and `baseline_run`; the release logs `aggregate_released`. Sealed runs cannot be summarised or compared by the open commands.

## 5. To confirm in phase B (unknown today)

| Question | Why open |
|---|---|
| Does the host accept the composition (tool ids, DEVELOPMENT agent routable, application tool declarations)? | never built or executed |
| Do side-effect tools pass with the allow rules? | answered offline: they did not until the repair below; a live run is still open |
| Is a pre-effect idempotency coordinator present for the lab profile? | `invoker.py:1335-1342` requires one for side effects with a key; the store depends on `idempotency_enabled` (`applications/_shared/reliability_wiring.py:83-91`) |
| Does a live adapter work inside this host (protected provider call context)? | only the fake adapter was constructed |

A failure here that needs a product change is a finding for the orchestrator, not something to work around in the harness.

## 6. Unavailable paths and measures

| Unavailable | Reason | Evidence that would make it available |
|---|---|---|
| Product tool planner loop | `runtime/nexus/tools/plan_context_invocation.py:369` `run_tools_context` uses the configured `tool_planner`; the single-agent route here does not exercise it | W3 (IIS-W3-01, -02) plan generation and repair on a host entry; W5 (IIS-W5-01, -02) tool selection and composition |
| Multi-step plan and orchestration | one UAEP step, no plan graph | W2 (IIS-W2-06) reference E2E; W3 (IIS-W3-03, -04) |
| Delegation and team behaviour | one agent; the `handoff` tool records an effect only | W4 (IIS-W4-02 to -06) |
| Product-native resume after interruption | restart is a new task on the same sandbox; no checkpoint is passed to the port (`runtime/execution/harness_task_execution_port.py:42`) | W2 (IIS-W2-05); W6 recovery; W8 (IIS-W8-03) process loss |
| Stop, escalation and human waits | no human channel; interventions are `null` when a task ends paused | W6 (IIS-W6-08) |
| Wall limit during a blocking model call | checked between turns only | W5 (IIS-W5-07) execution budget |
| Cost units | adapters report tokens, not money; `cost_*` stay `null` | W5 (IIS-W5-07) priced budget record |
| Tokens in offline runs, or when any call lacks usage | not measured | live run with usage on every call |
| CPU, memory and other resource use | not sampled | W8 (IIS-W8-02) measurement under load |
| Concurrency and load profiles (A.9) | trials run one after another, `concurrency = 1` | W8 (IIS-W8-01) |
| Independent evaluation of outcomes | grading is by the suite oracle in the same process | W6 (IIS-W6-07) |
| Sealed baseline and matched candidate | U-05, custodian and sealed tasks do not exist | Operator decision U-05, sealing by the custodian |
