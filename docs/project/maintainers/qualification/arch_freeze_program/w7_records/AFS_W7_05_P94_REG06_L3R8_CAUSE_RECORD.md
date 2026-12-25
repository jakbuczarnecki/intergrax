# AFS-W7-05-P94: source of the repeated L3-R8 cross-process red (FRZ-REG-06)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (section 1.8a rule 6).

Investigation and record only. No fix, no row rating, no acceptance, no register change.
Date: 2026-12-24. Candidate: `9d91c8120c83b6de36e1d7f164f78e351ee97002`. All `path:line` below are at the candidate.

## Result

- Cause class: **(b) test defect** - the test's setup creates the condition: it forks from a process
  that holds open SQLite connections to the database the children use.
- Grade: **probable**. The precondition is shown; the step from it to the recorded errors is inferred
  and was never observed (no Linux reproduction).
- The product has a share: the store leaves every connection open after the call returns and offers no
  way to close it (shown). The test cannot fork cleanly by using the store's interface alone.
- Not claimed: that the product store is free of a cross-process fault. That is neither shown nor refuted.

## 1. What the test does

Node `tests/unit/runtime/external_operations/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py::test_l3r8_cross_process_terminal_wins_before_revocation`
(lines 521-545). Helper: `sqlite_tool_life_l3_r8_cross_process_proof.py` in the same directory ("helper").

- Database: `tmp_path / "tool_life_durable.db"` (test lines 96-98).
- Setup in the parent (test lines 525, 101-151): builds the bundle, creates the operation, marks it
  RUNNING, binds worker ownership, all through the SQLite store.
- Processes: two `mp.Process` (helper lines 275-299), started at lines 300-301, with the platform
  default start method (no `get_context`). On Linux with CPython 3.12 that is `fork`.
- Synchronisation: `Barrier(2)` and `Event` (helper lines 272-273), timeout 15 s (line 18).
  Child A: own bundle (176), barrier (177), `compare_and_set` to SUCCEEDED (178-185), set event (187).
  Child B: own bundle and composition (90-91), barrier (92), wait for the event (93), revoke (98-106).
  The first revocation call is at line 98: the "issue decision" alias records a revocation
  (`tool_life_x_test_commit_authority_loss.py:34-47`, `16-31`).
- Child errors become an `error` outcome; the child still exits 0 (helper lines 110-111, 195-196).
  Type and text are kept in the assertion since commit `401048f1b7` (lines 219-221).
- Journal mode and pragmas: `journal_mode=WAL`, `synchronous=FULL`
  (`intergrax/runtime/external_operations/sqlite_tool_life_durable_stores.py:69-74`). No
  `busy_timeout` pragma; `sqlite3.connect` default timeout (5 s, Python documentation).
- "Terminal wins before revocation" asserts: outcomes contain `terminal` and `unauthorized`
  (test lines 534-535), stored state SUCCEEDED (536-538), no revocation proof (539-545).
  Revocation is allowed only on a RUNNING record
  (`worker_execution_ownership_revocation.py:163-166`).

## 2. Connection and error handling in the product code

- `_connect` (`sqlite_tool_life_durable_stores.py:69-74`) opens a new connection per call.
- Every use is `with _connect(...) as conn` (lines 264, 286, 315, 368, 484, 510, 532, 556, 584, 620).
  A `sqlite3.Connection` context manager ends the transaction and does not close the connection
  (Python documentation). The module has no `close` call.
- No `OperationalError` handling in `intergrax/runtime/external_operations/` or in
  `intergrax/applications/_shared/tool_life_execution_recovery_wiring.py`: no retry, no mapping.
  The error reaches the caller. The timeout covers lock waits, not I/O errors.
- The store is reachable from production composition
  (`tool_life_durable_single_host_composition.py:62`). Its stated contract is single-host
  cross-process visibility over WAL (module lines 4-7); it says nothing about `fork`.

### Probe: connections open at the fork point

`AFS_W7_05_P94_REG06_evidence/probe_open_connections.py.txt` runs the test's own setup at the
candidate and counts live connections. No child process is started. Result
(`probe_open_connections.log.txt`, CPython 3.12.11, SQLite 3.50.4, Windows):

| Point | Open connections | `-wal`, `-shm` present |
| --- | --- | --- |
| after the test setup, automatic GC enabled | 8 | yes, yes |
| after `gc.collect()` | 0 | no, no |

The same numbers with GC disabled during setup. So the connections are released only by the cyclic
collector, and at `process.start()` the parent holds them unless a collection happens to run first.

### Mechanism (inference, not observed)

1. A forked child inherits the parent's open connections and SQLite's in-process bookkeeping for the
   database and `-shm` files, but not the parent's POSIX file locks. SQLite documents carrying an open
   connection across `fork()` as unsafe ("How To Corrupt An SQLite Database File", fork section;
   external reference, not re-read in this session).
2. The child's new connections may then rely on locks the process does not hold. A collection in the
   parent or a child closes the inherited connections at an arbitrary moment, which can remove or
   invalidate `-wal`/`-shm` under the other process.
3. That fits both observed forms: `disk I/O error` in child B, and child B reading a state older than
   child A's commit (run `50602739178`). Collection timing would make it intermittent.

The parent being the test runner also explains why the red needs no change in code under test.

## 3. The occurrences

Source: job logs of `gate-tests-shard (runtime)`; extracts in `ci_runtime_shard_extracts.log.txt`.

| Run | Job | SHA | Outcomes of the node | Shard result |
| --- | --- | --- | --- | --- |
| 50602739178 attempt 1 | 156141141236 | `0f115ea7` | `('terminal', 'revoked')` | 1 failed, 8041 passed |
| 51137794498 | 157925159496 | `9d834e4e` | `('terminal', 'error')`, text not kept | 2 failed (the other: NPSC-5F head match), 8075 passed |
| 51454614336 | 159004405298 | `afa2dc63` | `('terminal', 'error: OperationalError: disk I/O error')` | 1 failed, 8106 passed |
| 51549521490 | 159317852780 | `9d91c812` | `('error: OperationalError: disk I/O error', 'terminal')` | 1 failed, 8106 passed |
| 51553389970 (green) | 159330644104 | `9d91c812` | passed | 8107 passed |

Common to all five jobs: `ubuntu-24.04` image `20261129.29.1`, provisioner `20261111.635`, CPython
3.12.3, `pytest ... -m "gate and not no_ci" -n auto -q` (`.github/workflows/unit-tests.yml`, shard
matrix), and the `popen_fork.py` warning "process is multi-threaded, use of fork()" in the log (the
warning does not name the test).

- The store module, the revocation module, the state store module and the test file are the same blobs
  at all four failing SHAs. The helper differs only in formatting, an unused import and the error text.
- The failing child is child B (revocation) in all four: its pid is the second one started.
- In runs 51454614336 and 51549521490 child A reported `terminal`, so child B had passed the barrier:
  the error arose after bundle construction, in the revocation path. The failing statement is not known
  (the helper keeps no traceback).
- What ran before the node in the same xdist worker is **not established**: `-q` output does not map
  tests to workers and the runtime shard uploads no JUnit. Position in the progress output (40 to 54 %,
  one run not attributable) carries no information under xdist.
- The green run used the same image, interpreter and SHA.

### Differences from the existing records

- Run `50602739178` (DF-058) did not show an I/O error. Child B's outcome was `revoked`: a revocation
  was accepted after child A had committed the terminal state and set the event. DF-110 states that no
  occurrence shows a revocation accepted against the rule under test; this log contradicts that.
  Whether the terminal commit survived is unknown (the assertion at line 535 stopped the test before
  the state check).
- The `disk I/O error` text is shown for two runs (51454614336, 51549521490), not four. Run
  51137794498 kept no text.

No register is changed here; the orchestrator decides.

## 4. Cause class

| Class | Assessment |
| --- | --- |
| (a) product defect | Not shown. The store passes `OperationalError` to the caller and leaks connections, but no failure is shown with independently started processes (DF-110: 15 races and 91,473 concurrent opens on Windows, no failure). If the contract is meant to allow `fork` after the store has been used, the same mechanism is a product defect; the contract is silent. |
| **(b) test defect** | **Probable.** Forking with open connections to the same database is shown by setup and interpreter behaviour; other cross-process proofs in the repository use `get_context("spawn")` (for example `tests/unit/runtime/execution/test_decision_durable_recovery.py:477`). |
| (c) environment | Not shown. No file system, space or runner message was found in the lines searched; same image for red and green. Not excluded. |
| (d) not established | Applies to the causal step only; reflected in the grade. |

### What would settle it

On Linux (`ubuntu-24.04`, CPython 3.12.3), the unchanged node setup, many repetitions, two arms:

1. as it is (fork with the 8 connections open);
2. the same with `gc.collect()` immediately before `process.start()`, or with a `spawn` context.

On each failure record `exc.sqlite_errorname`, the child traceback, and an `strace -f` of the
`unlink` and `fcntl` calls on the database, `-wal` and `-shm`. Failures in arm 1 with none in arm 2
over enough runs for arm 1 to fail repeatedly show (b). A failure in arm 2 refutes (b) and points to
(a) or (c); the extended error code then separates them further. The observed rate is low, so a small
number of green runs settles nothing.

## Commands

| Command | Exit |
| --- | --- |
| `gh run view <run> --json ...` for the five runs (read-only) | 0 |
| `gh api --method GET repos/jakbuczarnecki/intergrax/actions/jobs/<job>/logs` for the five jobs (read-only) | 0 |
| `git worktree add --detach D:/Projekty/_wt/intergrax/p94-m3 9d91c8120c83b6de36e1d7f164f78e351ee97002` | 0 |
| `uv sync --frozen` with the extras of the shard job, `--directory` the candidate worktree | 0 |
| `uv run --directory <candidate worktree> --frozen --no-sync python <probe> <scratch dir>` | 0 |

## Limits of the method

- **The node was not run.** The optional 30 repetitions were skipped: on Windows the children are
  spawned, so a local run does not take the path under question. There is no local pass or fail count.
- The probe shows interpreter behaviour with the test setup on Windows and CPython 3.12.11. It does not
  show a fork, POSIX locks or the error. The runner's SQLite version was not established.
- Job logs were read through `gh api` GET requests, beyond the `gh run view --json jobs` the brief
  names; only the job logs of the runtime shard were read, by pattern search, not in full.
- No artifact of run `51549521490` is in `.tmp/proof/w7-ci-9d91c812/`.
- The inherited-connection explanation rests on SQLite's documented rule and on its consistency with
  the outcomes, not on a trace.
