# AFS-W3-11 recovery record (RW-RECOVERY, T-IGX-051-E)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-11).
Branch `afs-w3-11-recovery`, based on `origin/development` `cb8551a9ff36f2c1a5eec1f2f089c0b00e5435a3`.
Findings source: `PDC_TO_ARCH_FREEZE_RESIDUAL_QUALIFICATION.md` (rows EX-L-03, EX-L-06, EX-D1-07, EX-D4-01, EX-D7-01, PDC-D7-R015, EX-L-10 G-20 component).

## Result of step 1

Every finding was already fixed on `development` by the T-IGX-051-E commits; the open rows in the residual register predate them.
No product defect was found at head, so no product code is changed in this item. The item is RED-at-prefix / GREEN-at-head evidence plus residuals.

Method: scratch worktree under `.tmp/w311/prefix` (removed afterwards), detached at the parent of each fix commit, the test file taken from the
fix commit itself (`git show <fix>:<file>`; the head version of the queue test needs newer symbols and cannot be collected at the prefix),
run with `PYTHONPATH` set to that tree, interpreter `.venv/Scripts/python.exe -m pytest`, import path confirmed to be the prefix tree.
Raw outputs: `.tmp/w311/red_*.txt` (not committed).

## RED/GREEN per finding

| Finding | Fix commit (prefix) | Test file | RED at prefix: exit, counts | GREEN at head: exit, counts |
|---|---|---|---|---|
| EX-L-03 CAS (`recover_interrupted_running` compare-and-set; losing writer: recovery, must not overwrite the terminal row) | `3225fdb64` (prefix `238618534`) | `tests/unit/queueing/test_rw_recovery_no_double_execution.py::test_rw_rec_02_recovery_is_compare_and_set` | exit 1, 2 failed (rec_01 and rec_02; rec_02: recovery overwrote the terminal row) | exit 0, 3 passed |
| EX-L-06 / PDC-D7-R014 (second consumer after `stop()`) | `3225fdb64` | same file, `test_rw_rec_01_stop_then_start_never_two_consumers`, `test_rw_rec_01b_...` | same run as above (rec_01 failed) | exit 0, 3 passed |
| EX-D7-01 (drain: product controller and `wait_for_idle`) and EX-D4-01 (runner seam) | `44bccb21c` (`3225fdb64`) | `tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py` | exit 1, 2 failed (`ModuleNotFoundError: intergrax.background_tasks.active_work`) | exit 0, 2 passed |
| EX-D7-01 / EX-D4-01 drain negatives over the real controller (AFS-W3-04, merged #1494) | `cb8551a9f` | `tests/unit/hosting/shutdown/test_drain_negative_real_controller.py` | red by mutation recorded in `AFS_W3_04_STRICT_WIRING_RECORD.md` (4 mutations, each failing) | exit 0, 4 passed |
| PDC-D7-R015 (UNCERTAIN reconciler, double-execution check) | `7c72873bb` (`6d6160657`) | `tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py` (rec_06, 06b, 06c) | exit 1, 5 failed, 1 passed (`ModuleNotFoundError: ...uncertain_reconciler`, `TypeError: max_claim_release_attempts`) | exit 0, 11 passed |
| G-20 (permanently failing claim release capped) | `7c72873bb` | same file, `test_rw_rec_07_permanent_failure_release_is_capped[materialization|eligibility]` | included in the 5 failed above | included in the 11 passed |
| EX-D1-07 / G-08 (durable projection CAS compares lifecycle fields and full bindings) | `7ff094a24` (`b5724c3c2`; same change replayed as `171e7110d`) | `tests/unit/applications/test_rw_recovery_durable_cas_projection.py` | exit 1, 1 failed, 1 passed (`DID NOT RAISE RegistryProjectionError`; the control leg `rec_05c` passes) | exit 0, 2 passed |

Combined GREEN command at head, run once (exit 0, 22 passed in 6.76 s):

`uv run pytest tests/unit/queueing/test_rw_recovery_no_double_execution.py tests/unit/hosting/test_rw_recovery_drain_wait_for_idle.py tests/unit/hosting/shutdown/test_drain_negative_real_controller.py tests/unit/runtime/long_running/test_rw_recovery_uncertain_reconciler.py tests/unit/applications/test_rw_recovery_durable_cas_projection.py -q --no-header -rf`

Per-file counts (3 + 2 + 4 + 11 + 2 = 22) were confirmed with one run per file, all exit 0.

## CAS conflict test (EX-L-03)

`test_rw_rec_02_recovery_is_compare_and_set` arms a store that, between the recovery read and the recovery write, lets a concurrent writer
`mark_succeeded` the same task. It asserts: the armed race fired, the task stays `SUCCEEDED` (recovery did not silently overwrite), `recover_interrupted_running()`
returns `[]`, the RUNNING index is empty, and a second recovery is a no-op. Green at head, red at the prefix.

## Residuals (not decided here)

| Residual | Owner | Reason |
|---|---|---|
| EX-L-03 worker leases or heartbeats on queue rows: orphan-reservation repair still cannot tell a crash from a write in flight | D7 owner | The register row says leases or heartbeats are commissioned; that is a design and requirement change, not a minimal fix. Only the per-row CAS is closed. |
| EX-D7-01 `PASS_SCOPED` status and the register status moves of all rows above (OPEN to closed) | Operator | Qualification statuses are reserved; this record supplies evidence only, the residual register is not edited. |
| EX-L-10 remainder (release failure of the scheduler store, occurrence overlap, G-27 one-shot on authority outage) | T-AF2-RW-GATES owner | Only the G-20 component belongs to this item. |
| Behavioural red for drain negatives of AFS-W3-04 | none | Tests were green from the start there; non-vacuity by mutation is recorded in the AFS-W3-04 record. |
