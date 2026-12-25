# AFS-W7-05-P100: Linux diagnostic for the intermittent L3-R8 cross-process red (FRZ-REG-06)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (section 1.8a rule 6).

Diagnostic and record only. No fix, no row rating, no red classification, no register change.
Date: 2026-12-24. Candidate: `9d91c8120c83b6de36e1d7f164f78e351ee97002` (not pinned).

## Result

**Not established.** No arm failed: 3422 repetitions, 0 failures. The experiment did not exercise the
suspected mechanism: in every observed fork (arms A, S, B) the parent held **no** live SQLite
connection, so arm S had nothing inherited to force closed. The intermittent red was not reproduced.

## Question

Is the recorded red of
`tests/unit/runtime/external_operations/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py::test_l3r8_cross_process_terminal_wins_before_revocation`
caused by forking from a process that holds open SQLite connections to the database the children use
(P94 record, grade "probable", branch `afs-w7-05-p94-reg06-cause`, commit `407112d046`)?

## Diagnostic branch and run

- Branch `af-diag-reg06-l3r8`, commit `fd3d2ee34ffc6d12a81fe0f5439a99cf6fff8029`, parent = the candidate.
  It adds only `.github/workflows/diag-reg06-l3r8.yml`. No pull request; never to be merged.
- Run `51634083770` (event `push`, attempt 1, conclusion success), 2026-12-24T17:25:23Z. Jobs:
  A0 `159600316938`, A `159600316774`, S `159600316755`, B `159600316409`, C `159600316859`.
- One push of the diagnostic branch. No other workflow run was listed for that commit.
- Workflow and instrumentation as run: `AFS_W7_05_P100_REG06_evidence/diag-reg06-l3r8.yml.txt`,
  `diag_reg06_plugin.py.txt`, `summarize.py.txt`.

Each arm is one job. It repeats the single node for 1200 s, one pytest process per repetition, no
xdist: `uv run --frozen --no-sync pytest <node> [-p diag_reg06_plugin] -vv --tb=short`, with
`build/pytest` removed before each repetition. Install step: the `uv sync ... --frozen` line of
`gate-tests-shard`; no PostgreSQL service.

| Arm | Instrumentation |
| --- | --- |
| A0 | none (plugin not loaded) |
| A | observation: before each fork, live and open `sqlite3.Connection` objects (`gc.get_objects`), database file descriptors (`/proc/self/fd`), `-wal`/`-shm`, thread count; child exception capture through `sys.monitoring` `EXCEPTION_HANDLED`, set in the parent and inherited by fork |
| S | A, and `gc.collect()` in each child right after fork (`os.register_at_fork`), then the same counts |
| B | S, and `gc.collect()` in the parent right before each fork |
| C | `multiprocessing.set_start_method("spawn", force=True)`; no fork hooks, no child capture |

## Interpretation rule (fixed before any run; copied unchanged)

- "Mechanism shown": S fails in at least 5 repetitions, and B and C each have 0 failures over at
  least as many repetitions as S.
- "Mechanism refuted": B or C fails with an `error: OperationalError` outcome or a `revoked`
  outcome.
- Otherwise "not established" (this includes S with 0 failures).
- The counts of A0 and A are the natural rate in isolation. Zero failures there prove nothing.
- An arm that cannot run as designed (for example `spawn` cannot import the helper) is reported
  as "arm not run: <reason>", never as a result.

## Results

All five arms ran as designed.

| Arm | Repetitions | Failures | Signatures | Captured exception data | Start method |
| --- | --- | --- | --- | --- | --- |
| A0 | 690 | 0 | none | none | not observed (platform default: fork) |
| A | 760 | 0 | none | none | fork |
| S | 861 | 0 | none | none | fork |
| B | 575 | 0 | none | none | fork |
| C | 536 | 0 | none | none | spawn |

### Observations at the fork points (`summary_<arm>.json`)

| Arm | Fork | Live / open connections in parent | Database descriptors | `-wal`, `-shm` | Threads |
| --- | --- | --- | --- | --- | --- |
| A | 1 (760) | 0 / 0 | none | no, no | 1 |
| A | 2 (760) | 0 / 0 | none | yes, yes (child 1 already started) | 1 |
| S | 1 (861) | 0 / 0 | none | no, no | 1 |
| S | 2 (861) | 0 / 0 | none | no, no | 1 |
| B | 1 (575) | 0 / 0, after the collect | none | no, no | 1 |
| B | 2 (575) | 0 / 0, after the collect | none | no, no (430); yes, yes (142); wal only (3) | 1 |

In S and B each child also counted 0 live connections after its collect. `-wal` and `-shm` existed
after every test call in A, S, B and C, so the path check does report presence when files exist.

## Environment (identical in the five jobs)

`ubuntu-24.04` image `20261129.29.1`, kernel `Linux 7.0.0-1020-azure`, 4 CPUs, ext4 workspace,
CPython 3.12.3, `sqlite3.sqlite_version` 3.45.1, default start method `fork`, pytest 8.4.2.

## Conclusion (in the words of the rule)

**"Not established"**: S had 0 failures. B and C had no `error: OperationalError` and no `revoked`
outcome, so the mechanism is not refuted either. A0 and A (0 of 690, 0 of 760) are the natural rate
in isolation and prove nothing.

## Differences from the P94 record

- P94 measured 8 connections open after the test setup (Windows, CPython 3.12.11, a standalone probe,
  no fork) and took this to be the state at `process.start()`. On Linux, CPython 3.12.3, at the actual
  fork point inside the test, the instrumented arms counted none: no live object, no descriptor, and
  no `-wal`/`-shm` before the first fork. The precondition P94 graded as shown was **not present** in
  these isolated repetitions. P94's observation is not disputed for its own setting.
- Why they were absent was not observed. A cyclic collection between setup and fork would explain it;
  one candidate trigger is the first-time import work of `multiprocessing` primitives in a fresh
  process. This is a hypothesis, not a result.
- P94 did not establish the runner's SQLite version; it is 3.45.1.
- P94 reports the "multi-threaded, use of fork()" warning in all five CI job logs. No repetition log
  here has it, and the parent had 1 thread at each observed fork. The CI process state at the fork
  (a long-lived xdist worker) is therefore not the state reproduced here.

## What this does not show

- It does not show that the mechanism is absent in CI, where the node runs inside an xdist worker after
  other tests; connection lifetime and thread count at the fork may differ there.
- It does not show that the product store is free of a cross-process fault outside these arms.
- It does not decide whether the intermittent red is a test defect to repair, a product defect, or a
  known-red class. Those judgements belong to the row auditor and the Operator.

## Limits

- One run, one runner image, about 20 minutes per arm. The CI rate of the red is low and unquantified.
- The connection counter and the descriptor scan never reported a non-zero value, so neither has a
  positive control in this run; the `-wal`/`-shm` check (independent of both) agrees at the first fork.
- The observation code allocates in the parent and could itself affect when the collector runs. A0 has
  no instrumentation, so the connection state at its forks is unknown.
- Child exception capture never fired (no failure), so it has no positive control either.
- `-vv --tb=short`, single process and the removal of `build/pytest` differ from the shard command.
- No local test run. No failure logs exist; the evidence holds one passing log per arm.

## Evidence

`AFS_W7_05_P100_REG06_evidence/`: workflow and instrumentation as run, `summary_<arm>.json`,
`environment_<arm>.txt`, `first_pass_<arm>.log.txt` and `.jsonl.txt`, `SHA256SUMS.txt`. The job
artifacts `diag-reg06-<arm>` are retained for 30 days.
