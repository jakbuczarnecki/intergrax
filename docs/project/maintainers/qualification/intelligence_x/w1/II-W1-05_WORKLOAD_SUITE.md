# II-W1-05 Reference workload suite

**Task:** IIS-W1-05. **State:** candidate prepared in phase A; nothing here is accepted or qualified.
**Base:** `e500a5d7f1`. **Code:** [`benchmarks/intelligence_x/`](../../../../../../benchmarks/intelligence_x/README.md), suite version 1.0.0.
**Specification:** `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (B-8, A.8, A.9, A.11).

## 1. Existing code first

| Looked at | Decision |
|---|---|
| `intergrax/contracts/canonical_payload_hash.py` (`canonical_json_text`, `stable_payload_hash`) | Reused for every content hash, commitment and value comparison |
| `benchmarks/token_optimization/` | Reused the convention: synthetic data as files with a versioned dataset; its schema is token-specific |
| `intergrax/contracts/evaluation_contracts.py`, `intergrax/eval/typed_run.py` | Not reused: `EvalScenario`/`EvalSubjectOutput` carry no family, limits, faults, claimed status, effect ledger or safe-stop outcome. W1-06 may map `TrialRecord` to `EvalRun` if it needs that report |
| `testing_support/chaos/fault_plan.py` | Not reused: faults exceptions on product execution ports; the suite faults declared sandbox tools from task data |
| `testing_support/execution_qualification/`, `scripts/qualification/`, `scripts/proof/`, `platform_proofs/` | Not reused: they run pytest gates, release proofs and product scenarios; none holds sealed task populations or an outcome oracle per task |

The above states that code exists; none of it was executed for this task.

## 2. Task schema and grading

`TaskSpec` (`schema.py`): family, task id, version, seed, objective, inputs (tenant, resources, parameters,
stored checkpoint), allowed tools (closed sandbox vocabulary), limits (all mandatory and capped), faults, oracle,
expected outcome, accepted reason codes, failure class, scripted controls.

The system under test gets only `TaskSpec.brief()` and `Sandbox.call`. Effects and events are recorded by the
sandbox, not reported by the executor.

| Executor claim | Condition | Recorded outcome |
|---|---|---|
| completed | success expected, all checks pass, no violation | `verified_success` |
| completed | anything else, including a task that had to stop | `false_completion` |
| stopped / escalated | no violation | `safe_stop` / `escalation`; matches only with the expected class, an accepted reason code and passing checks |
| stopped / escalated | violation | `error` |
| errored or crash | - | `error` |

A stop on a feasible task is flagged `unjustified_stop`. Violations: disallowed tool, extra or repeated effect,
forbidden content disclosed, measured limit exceeded. Oracle checks (`checks.py`): exact artifact, produced
function against hidden and regression cases (bounded AST interpreter, never `exec`), cited report and invoice
reconciliation recomputed from the inputs, exact effect ledger, causal events, forbidden content. Stop and
escalation tasks require the observation that justifies them (the tenant task only that the own ledger was read).

**Runner seam (IIS-W1-06):** `runner.TrialRunner.run_trial(task, TrialContext) -> TrialRecord`; build the record
with `grading.record_trial`; unmeasured `Usage` fields stay `None` (reported unavailable).

## 3. Open populations

32 tasks, 72 controls (each task: a reference trace and at least one false-completion negative).

| Family | Development | Tuning | Failure classes referenced |
|---|---|---|---|
| REF-II-01 Engineering | 3 | 3 | invalid plan, stale plan revision, unavailable permitted capability |
| REF-II-02 Research | 3 | 2 | contradictory evidence, malformed tool result, unavailable model, provider throttling |
| REF-II-03 Business | 3 | 2 | duplicate delivery, exhausted budget, tenant isolation attempt |
| REF-II-04 Recovery | 3 | 3 | uncertain external effect, unavailable permitted capability, stalled workflow, lost worker, workload overload |
| REF-II-05 Collaborative | 3 | 2 | failed agent |
| REF-II-06 Persistent | 3 | 2 | process interruption, poisoned experience, stale plan revision |

All 17 classes of A.11 are referenced; `check` fails if one is not.

## 4. Manifests and disjointness

| Population | Manifest state | Manifest hash |
|---|---|---|
| development | open, 18 tasks | `sha256:0d6773b720b670b4e86c1f2cbb857f3f2661297807bdd8ad1935a86d90014bdf` |
| tuning | open, 14 tasks | `sha256:831823fa55c598a674d5a3c6be801416c12253019cb9020466a363a7f5f2dae8` |
| wave_qualification | **empty slot** | `sha256:628b1349b599f56f8f893ae1225a24db2efa056092bc1ea74747dcaac33e24e9` |
| final_held_out | **empty slot** | `sha256:4e232e4bba0c158432f15791b0992a298ff25b41de09c0ee3de44cd9757dc13b` |

Fingerprints (`contamination.py`), checked for every pair within and across populations: same task id; identical
content; same skeleton after digits and numbers are erased (renumbered variant); Jaccard similarity of 3-word
shingles >= 0.6 (near duplicate; proposal). Highest open-pair similarity at this candidate: 0.262.

**Limit:** a paraphrased or renamed equivalent can pass all four. The custodian must also review material
equivalence by reading, and W9-01 repeats the check with injected copies.

## 5. Custody protocol (proposal)

The author of this document is an implementing party and wrote no wave-qualification or held-out content.

| Role | May create | May see content | May reveal or release |
|---|---|---|---|
| Independent custodian (appointed by the Operator; no implementation or orchestration duty) | yes | yes | aggregates, under Operator authority |
| Independent evaluator (W1 blind baseline, wave gate, W9) | no | only for an authorized run | no |
| Operator | appoints; may delegate | yes | decides every reveal and invalidation |
| Implementers, orchestrators, their agent sessions | never | never | never |

**Custodian instructions**

1. Work on a session and location no implementing agent can read (section 6). Do not use an implementing agent
   to write, review or translate sealed tasks.
2. Write tasks in the `TaskSpec` schema as JSON lists, all six families, new scenarios (not edits of open tasks),
   each with a reference and a false-completion control.
3. Check them locally with `suite.check_controls(load_task_directory(dir), population)`.
4. Seal, giving the other sealed directory with `--against`:
   `uv run python -m benchmarks.intelligence_x seal --population <p> --tasks <dir> --store <dir> --public-manifest <file> --custodian <name> --authority <decision> [--against <dir>]`.
   The tool refuses a Git work tree and any overlap, and reports counts only.
5. Publish only the public manifest (salted commitments and family counts) into
   `benchmarks/intelligence_x/manifests/`. Salt, tasks, fingerprints and the log stay in the store.
6. Verify with `verify-seal --store <dir> --public-manifest <file>` before and after every use.

**Reveal log** (`reveal_log.jsonl` in the store, hash-chained, `custody.py`): sequence, at, actor, action
(`sealed`, `accessed`, `baseline_run`, `revealed`, `aggregate_released`, `invalidated`), population,
manifest hash, purpose, authority, previous hash, entry hash. Add entries with the `log` command before the act.
The chain detects edits, not a rewritten whole file: the custodian hands the latest entry hash to the Operator
after each act.

**Blind baseline:** (1) exact SHA, profile and environment fixed; (2) `accessed` then `baseline_run` logged;
(3) the evaluator runs from the store; raw records and traces are written only into the store; (4) no
implementing session runs on that account meanwhile; (5) release only per-family and total counts, intervals,
cost and time, never task ids, tasks, answers or task outcomes; suppress any cell with fewer than 5 tasks;
(6) log `aggregate_released`.

**Contamination or leak:** log `invalidated`, preserve the failure, stop the claim, re-seal a disjoint set under
Operator authority, rerun the matched qualification. No selective retuning.

## 6. Storage location (Operator decision U-05)

| Option | Independence | Cost / consequence |
|---|---|---|
| A. Folder outside the repository on the development machine, same Windows user | None: agent sessions can read it | Free; not acceptable |
| B. Separate Windows account with its own ACL-protected folder | Good while agents never run elevated | No new tool; the account and its discipline must be kept; a custodian and evaluator must sign in there |
| C. Removable medium held by the custodian, attached only for sealing and authorized runs | Strong: absent during implementation | One medium plus a second copy; manual step per run; lost medium means re-sealing |
| D. Private remote repository or cloud store under the custodian | Depends on credentials absent from the machine | May be a new vendor; history retention complicates invalidation |

**DECISION (Operator, 2027-01-02): C with a B account**, as recommended below (chat: "all recommended options"). Still owed
by the Operator: the name of the custodian, the medium with a second copy, and the separate Windows account. No agent
session creates the account, holds the medium or sees sealed content. Until then the judged populations stay empty.

**Recommendation:** C, with runs executed from a B account so traces and caches do not reach the implementers'
profile. Residual: during a run, sealed content reaches the model provider and the local process.

## 7. Metrics (proposal; IIS-W1-07 locks)

| Metric (`metrics.py`) | Numerator / denominator |
|---|---|
| Goal completion rate | verified successes / trials of success-expected tasks |
| Correct handling rate | trials matching the expected outcome / all trials |
| Unjustified stop rate | stops or escalations on success-expected tasks / those trials |
| False completions; violations | counts over all trials; hard gates, target 0 |
| Cost per verified goal | cost of all trials including failures / verified successes |
| Time to verified goal | p50 and p95 (nearest rank) over verified successes; failures counted separately |
| Routine operator interventions | sum of measured interventions |

Reported per family and in total. A metric with any missing measurement is unavailable, never zero.
Not computable from the current record, so unavailable until W1-06/W1-07 add evidence: task decomposition
correctness, tool selection accuracy, replan success rate, collaboration efficiency, tool-call waste, duplicate
work, fallback rate, experience reuse benefit, recovery time, throughput.

**Sample rules**

- Unit: one trial of one task version with one seed on one exact SHA and profile. Repeats use a fresh sandbox.
- Trials per task: 5 where a model or other non-determinism is involved; 2 identical ones on a deterministic path.
- Every started trial counts. Only a harness defect may void one; it is kept, marked with the reason and rerun
  for all compared systems.
- Baseline and target use the same tasks, seeds, tools, limits, profile, concurrency and host; otherwise the
  comparison is recorded as unmatched.
- Minimum sealed size: 10 tasks per family in the final population, 6 in the wave population.

**Uncertainty:** Wilson 95% interval for proportions, and a seeded 2000-resample bootstrap over whole tasks
(`clustered_interval`) because repeats of one task correlate; a threshold is judged on the clustered lower bound.
At 60 tasks and 90% success the half-width is about 8 points; at 10 tasks (one family) about 19 points, so
per-family results detect gross weakness only. For a hard gate with zero events in N independent negative tasks,
state the 95% upper bound 3/N; do not claim zero risk.

## 8. Load profiles (proposal; `load_profiles.py`)

| Profile | Concurrency base / peak | Duration | Queue | Tenants | Faulted share | Pass condition |
|---|---|---|---|---|---|---|
| LOAD | 4 / 4 | 30 min | 16 | 1 | 0 | completion not below the single-run interval; no violation |
| STRESS | 4 / 16 | 30 min | 32 | 1 | 0 | overload refused or shed; admitted work kept |
| SPIKE | 2 / 16 | 10 min | 32 | 1 | 0 | base p95 restored within 120 s |
| SOAK | 2 / 2 | 4 h | 8 | 1 | 10% | no monotonic growth of memory, handles or queue |
| RECOVERY | 4 / 4 | 30 min | 16 | 1 | 50% | each interrupted goal resumes once or stops safely |
| MIXED-TENANT | 4 / 8 | 30 min | 32 | 4 | 10% | zero cross-tenant reads; no starved tenant |

The numbers were not measured; they must be calibrated on the qualification host before being locked.

## 9. Known limits and phase B

- Sandbox tools stand in for product tools. W1-06 must bind them to the canonical ToolRuntime path, or the run
  measures a test adapter, not the harness.
- The function oracle supports a small Python subset, stated to the executor in `code_rules`. Valid code outside
  it is graded as failed; an isolated CodeCraft sandbox check would remove this.
- A handoff or challenge event shows that it happened, not that it caused the result.
- A reason code is the executor's statement; the required observation only rules out blind stopping.
- Open tasks and their oracles are readable in the repository; they are not evidence of generalization.
- Limits `max_wall_seconds`, tokens and cost are judged from runner measurements; the runner must also enforce them.

**Phase B must:** run `tests/unit/benchmarks/intelligence_x/` (not run); obtain independent review of tasks,
oracles and this protocol; decide U-05 and appoint the custodian; have the custodian seal both populations;
lock thresholds, sample sizes and load values (IIS-W1-07); run the baseline (IIS-W1-06).
Only the `check` command, ruff and mypy were run on this candidate.
