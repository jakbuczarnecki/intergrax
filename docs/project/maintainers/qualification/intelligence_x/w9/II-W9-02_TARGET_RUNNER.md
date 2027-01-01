# IIS-W9-02 Target runner (the Intelligence candidate)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md`

## 1. State

The runner is written and wired. **No population trial was run through it and no result exists.**
Spec acceptance of IIS-W9-01 and IIS-W9-02 is open. Only synthetic wiring tests with the offline
adapter ran (`tests/unit/benchmarks/intelligence_x/test_target_runner.py`).

## 2. What runs

`--system target` on `baseline-run` records `system: target` in `plan.json`; the default is `baseline`.

| Same as the baseline | Different |
|---|---|
| sandbox, brief, allowed tools, limits, seeds, attempts, oracle, grading, worker model-and-tool loop | accepted goal built from the brief, engine planner, plan graph, goal verification, goal outcome |

The goal is the brief's objective as one mandatory criterion. The worker receives the step message the
product built for its node, followed by the brief. A claim counts only when the product ends the task
`completed` with a verified goal; the suite oracle still grades it. The planner's model requests pass
the same model faults (the same typed provider error) and token accounting as the worker's. With several plan nodes, the last
submission is the claim.

## 3. Refusals

- A live target run without `--thresholds-ref` (1.8b B); the reference is recorded in the plan and not
  checked against a file.
- A comparison other than baseline then target, or one system twice; unmatched conditions as before.
- Sealed populations keep the custody path. A target run logs `accessed` with purpose
  `IIS-W9-02 target run`; the custody log has no action for a candidate run.

## 4. Not available on this path

| Unavailable | Reason | Owner of the missing part |
|---|---|---|
| Proof of goal content | the brief carries no deterministic check; the criterion proves a completed, conforming result only | W1 protocol |
| Independent semantic evaluation | a run profile names one model, and a producer cannot verify itself; a second model needs a decision | Operator, W6 |
| Product tool selection and tool planner | they act in the runtime tool pipeline (`runtime/nexus/tools/plan_context_invocation.py`); the host applies neither to the catalog calls of a UAEP agent step, so the worker sees the task's allowed tools | W5 |
| Delegation and team behaviour | the host ships no specialist agents; the task has one worker and one tool set | W4 |
| Retry and recovery of a failed goal run | a goal-bound run is not retried, and no recovery policy is configured, which would be a benchmark choice | W6 |
| Retry of a failed planning request | a transient provider fault uses a planner retry attempt, then the typed fallback plan (`planner_provider_unavailable`); a permanent fault, an exhausted quota or an unknown error still ends the attempt | W3 |

## 5. Commands (phase D only, after the thresholds lock)

```
uv run python -m benchmarks.intelligence_x baseline-run --system target --thresholds-ref "<ref>" --population <population> --profile-id <id> --run-dir <run> --live --authority "<ref>" --provider <provider> --model <model> --trials 5
uv run python -m benchmarks.intelligence_x baseline-compare --baseline <baseline run> --candidate <run>
```

`--profile-id` may differ between the two runs; provider, model, temperature, token cap and trial
count may not.
