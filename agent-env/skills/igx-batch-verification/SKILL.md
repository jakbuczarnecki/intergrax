---
name: igx-batch-verification
description: Batch Verification - when to run tests and static checks; one run per functional package, no repeated PASS, executor evidence reuse. Extends Product First and Batch First.
---

# igx-batch-verification

Binding for every orchestrator, executor, reviewer and new session, whatever the roadmap, campaign, model or tool. Short form: core `Test budget`.

## Policy

1. Unit of implementation and verification is a complete, coherent functional package. Run tests and static checks at the end of a package, a logical stage, or before a mandatory publication gate. No routine run after each file, function or class change.
2. Group tests and checks into as few invocations as possible: many paths in one `pytest` call, one ruff call over all changed files.
3. Defect fix: the minimal adequate set (the failing test and its direct neighbours). Full regressions only at integration and qualification stages that require them.
4. Do not repeat a current PASS. A re-run needs a named cause: changed code, dependencies, configuration, environment or contract.
5. Orchestrators and reviewers rely on credible executor evidence (command, exit code, counts, tested SHA, log path) and do not repeat it automatically. Independent verification stays mandatory where a contract, ticket or qualification requires it.
6. Concurrency counts the whole machine (all campaigns and sessions), per core `Test budget`; not one campaign's share.
7. Sub-agent briefs state the one verification command for the package and forbid per-edit runs.

## Allowed earlier runs (say which, in one line)

- A required RED/GREEN contract.
- Reproducing a specific defect.
- A targeted test that resolves a material implementation uncertainty.
- A mandatory gate requires it.
- Deferring the run risks costly rework.

## Unchanged

Coverage, mandatory gates, qualification, security and independent certification criteria. No test-count limits.

## Measure

Count `pytest` invocations per package, repeated identical commands and wall time from the session transcript or `.tmp/session/<task>/pytest.log`; report them with the package result.
