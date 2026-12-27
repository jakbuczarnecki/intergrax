# ECS-S5-42: independent delta check D01 + TSG (item ECS-S5-42-DV)

AI session, not an external audit.

## Subject

| Part | Range | Content |
|---|---|---|
| Joined head | `0cc58f6d1cd9f25749fb06ffa8f018befa5bc72a` | merge of A and B |
| A (TSG) | `79b8eb2976..dde2caca0c` | `runtime/nexus/tools/invoker.py`, tests, COMPAT-X repin |
| B (D01) | `2dba63827d..3afc7c5b16` | `runtime/nexus/uaep/uaep_executor.py`, tests, COMPAT-X repin |

## Verdicts

| Row | Verdict | Evidence |
|---|---|---|
| TSD-4 | NOT VERIFIED (partly closed) | Closed for a failed wiring or external-operation build and for an escaping error (claim released, same key runs once). Not closed for a dependency concurrency refusal before admission: probe P1, both stores, stores `COMPLETED` and replays `DEPENDENCY_ERROR` after the boundary is healthy again (finding D1) |
| TSD-5 | VERIFIED | Unclaimed not-retry-safe write, `TimeoutError` before submit, returns `TIMEOUT` / `NOT_STARTED` (`test_timeout_before_admission_and_submit_is_not_abandoned`) |
| TSD-6 | VERIFIED | One `timeout_certainty`; admission write raising `TimeoutError` returns the `ABANDONED` form, ledger `UNCERTAIN` (`test_timeout_of_the_admission_write_is_abandoned`) |
| TSD-7 | VERIFIED | Raise paths settle from `effect_possible()` (invoker.py:505-516); killed by mutation MA2. The redrive uses `admitted_or_submitted` |
| V4-R3 (build-time refusal, F5) | VERIFIED | `_require_context_assembly` runs first in `UAEPExecutor.__init__`; the run-time call stays; negative tests pass; mutations MB1, MB2 |
| A4-031 (AF-PKG2-D01, OPD-134) | VERIFIED | Same evidence; laboratory posture still builds and runs |

## Questions on A

1. See the verdicts above.
2. No case found in which the same key runs twice, or a claim is released after an admission, a submit or an earlier attempt. Probe P6 (6 racing callers, 40 rounds per store, flaky first build): never more than one handler run. P7 (admission persisted and raised): `UNCERTAIN`, same key refused. The redrive never releases, but it can replace `UNCERTAIN` with `COMPLETED` / `NOT_STARTED` (finding D2).
3. All deliberate refusals reachable from `_require_current_attempt_authorization` are listed; `CapabilityNotGrantedError` and the approval-consumption error are converted to `ToolGovernanceDeniedError` before they leave. `SandboxIsolationRequiredError` with reason `UNHEALTHY` is an infrastructure condition inside the list (finding D4). Other infrastructure errors (`RuntimeError`, `ExecutionContinuationError`, wiring errors) are not listed (by reading).
4. Consistent. OD-TLX-C covers a new call after `close()`: it is still `ABANDONED` / `UNCERTAIN` (P4, both stores). A boundary that is closing but not closed refuses before admission: `NOT_STARTED`, claim released (P4). The ADR requires no stored row for that refusal. The ADR's "saturation rejection propagates to caller / higher retry owner" is what finding D1 defeats for the same key.
5. No ADR, contract or other test found that requires `COMPLETED` for these cases (grep of architecture, technical docs, `intergrax/contracts`). `idempotency_ledger_bridge.py` reads only successful completed rows, so a missing row and a failed row give it the same answer. Three tests changed expectation, not two: the TSF file as well.
6. Yes and yes. The release error reaches the caller, the row stays `STARTED`, the next caller gets `ActiveInvocationClaimError` (P5, both stores). After lease expiry the stores turn `STARTED` into `UNCERTAIN` (by reading).

## Questions on B

1. Yes. Constructors found: `NexusLoop` (passes both parts and refuses earlier with `ProductionContextCompositionError`), the `AgentEngine` default (passes neither, so a strict engine without an executor is refused), `AgentEngine._resolve_static_executor` and `_DEFAULT_UAEP` (laboratory only). `GraphExecutor` builds a laboratory engine. The run-time call is still in `execute` and stands alone (lost-part tests; MB2).
2. Yes. The default is laboratory on `UAEPExecutor` and `AgentEngine`, as before this change; a host that omits the flag on these gets the laboratory posture. `NexusLoop` requires the flag, and the harness host derives it from `execution_mode == "strict"`. The static `AgentEngine.run_agent` without an executor is always laboratory (unchanged).
3. No legitimate in-repository production composition is rejected. `AgentEngine(production_mode=True)` without an executor is now refused also for ACP-only agents, which do not use the executor (finding D5).

## Join

Neither change alters the other: `invoker.py` at head equals A, `uaep/` at head equals B. Moved COMPAT-X ids compared line by line against each base: invoker 1382 to 1446 and 2607 to 2675; executor 1036 to 1047, 1174 to 1185, 543 to 554 (both ids), 730 to 741. All calls textually unchanged.

## Findings

| Id | Severity | Where | Finding and reproducing input |
|---|---|---|---|
| D1 | LOW | invoker.py, `except (DependencyConcurrencyExceededError, DependencyConcurrencyAdmissionTimeoutError)` in `_execute_with_policy` | A keyed side-effect call refused on concurrency before admission completes its claim. Input: boundary admits 0, call with key K; then boundary admits, call with K: same `DEPENDENCY_ERROR`, handler never runs. The admission timeout shares the handler (by reading). Fails safe. Same on base. The authors pin it as a deliberate refusal (`test_deliberate_refusal_before_an_attempt_stays_completed`); the ADR describes overload that a higher retry owner handles. Residual of TSD-4 |
| D2 | MEDIUM | invoker.py, `invoke_sanctioned_physical_redrive`; coordinator `before_external_effect_sanctioned_physical_redrive` | Pre-existing, identical on base. Input: not-retry-safe write whose handler raises after being entered (row `UNCERTAIN`), then a sanctioned redrive whose external-operation build raises. The `UNCERTAIN` row is gone, the key is `COMPLETED`, replay says `TOOL_ERROR` / `NOT_STARTED` although the handler ran once. A caller can then reissue under a new key and duplicate the effect. `test_escaping_early_error_in_the_redrive_releases_no_key` pins `COMPLETED` |
| D3 | INFO | invoker.py, `_execute_with_policy` generic handler | With a dependency boundary, a refusal from the in-attempt authorization of attempt 1 is retried like a tool error; a later allow runs the handler (P3). Same on base |
| D4 | INFO | `runtime/sandbox/isolation_gate.py`, `UNHEALTHY` | Treated as a deliberate refusal: a claim that reaches it is kept (by reading) |
| D5 | INFO | `runtime/nexus/agents/agent_engine.py` | A strict `AgentEngine` without an executor cannot be built at all, and takes no context-engine or adapter arguments; ACP-only use must now pass a built executor (by reading) |

## Mutations (own; bytes restored after each, `git status --short` clean)

A mutations ran the TSG, TSF, dependency-admission, swap-drain-failure and side-effect-safety files (174 tests); B mutations ran the four B test files (26 tests).

| Id | Mutation | Result |
|---|---|---|
| MA1 | `releases_claim` ignores `refused` | killed, 8 failed |
| MA2 | `effect_possible` ignores the admission in doubt | killed, 11 failed |
| MA3 | `SandboxIsolationRequiredError` dropped from the refusal list | killed, 1 failed |
| MA4 | admission marked after the write instead of before | killed, 12 failed |
| MA5 | worker submit not marked | killed, 24 failed |
| MA6 | return path releases without `failed_on_error` | killed, 6 failed |
| MA7 | release error swallowed on the return path | killed, 1 failed |
| MA8 | timeout does not set `failed_on_error` | killed, 8 failed |
| MB1 | refusal only when both parts are missing | killed, 4 failed |
| MB2 | run-time refusal removed | killed, 3 failed |
| MB3 | `AgentEngine` default executor drops the posture | killed, 2 failed |
| MB4 | a falsy but present adapter is refused | survived, 26 passed; no test uses a falsy adapter, no finding |

## Runs

| Run | Result |
|---|---|
| A: `test_ecs_s5_42_*`, `test_runtime_tool_invoker_*`, `test_tool_life_x_*` (nexus/tools), side-effect safety, idempotent invoker, PCM coordination, fresh authorization, P0-SAFETY-8, cancel-during-failure, F8 remediation, protected-work admission | 403 passed |
| B: routing policy, two UAEP posture files, N2 posture rows, FC1 persistence posture | 42 passed |
| COMPAT-X repin delta and RP4 pin negatives | 34 passed |
| Own probes (not committed) at head | 17 passed |
| Probes P1 to P3 with the base `invoker.py` swapped in, then restored | 8 passed, same observations |

## Not run

Redis idempotency store (no server); full suites, tiers, gate profiles, `prepush`; live crash or process-loss tests; concurrency across processes; `SimulatedHostProcessLostError` paths beyond the files above.
