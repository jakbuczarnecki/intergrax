# T-IGX-381-A | PERF-OPT 4: pytest admission control for the machine-wide run limit

Mandate: governance/mandates/M-009.yaml
Implementer session: local_37068987-f554-470f-bc0f-2423dc741e04

## Scope

Operator order: "GO item 4: minimal technical admission control for new pytest runs enforcing the existing limit of
10 and the 3 GB free-memory minimum (2026-12-07); HOLD lifted 2026-12-08: finish all four steps to the end."

## Goal

Enforce the existing test budget of `agent-env/rules/intergrax-core.md` before a new pytest run starts: at most 10
concurrent pytest runs machine-wide, and a start only with at least 3 GiB of free RAM. The root `conftest.py`
`pytest_configure` makes one call into the new `testing_support/pytest_admission.py`. Stdlib only (ctypes on
Windows, `/proc` and `os.kill(pid, 0)` on POSIX); no new dependency, no scheduler, queue or service.

- Slots `slot-0`..`slot-9` in a machine-wide directory shared by all worktrees, claimed with `O_CREAT | O_EXCL`.
- Stale slots (dead pid, or pid reused with a different creation time) are re-verified and deleted under an OS file
  lock (`msvcrt.locking` / `fcntl.flock`) that the OS releases when its holder exits, so a fresh claim is never removed.
- The slot directory is per user (single-user machine); slots failing with `PermissionError` are skipped and a fully
  unwritable directory is reported as "slot dir not writable".
- Release at unconfigure (`config.add_cleanup`) and `atexit`; a crash leaves a stale slot for the next starter.
- Not admitted: bounded wait with backoff (default 300 s, `IGX_PYTEST_ADMISSION_WAIT_S`, `0` fails at once), then a
  usage error (exit 4). Other processes are never signalled.
- Nested runs inherit admission via `IGX_PYTEST_ADMISSION_SLOT`; opt-out with `CI` or `IGX_PYTEST_ADMISSION=off`;
  xdist workers skip.

Operator merge required (conftest.py protected).

## Write set

- `governance/tickets/T-IGX-381-A.md`
- `conftest.py`
- `testing_support/pytest_admission.py`
- `tests/unit/testing_support/test_pytest_admission.py`

## Test contract

- `uv run pytest tests/unit/testing_support -q`
- `uv run python -m scripts.governance.igx_gov ticket`

## Acceptance

- The 11th start with 10 live slots is refused after the bounded wait; a real `pytest` subprocess exits 4.
- A slot of a dead pid and a slot with a mismatched creation time are reclaimed; a live slot is not.
- 24 concurrent thread claimers and 13 concurrent process reclaimers never share a slot or exceed 10; a stale slot is
  not reclaimed while another process holds the reclaim lock; release frees only the caller's own slot.
- Low free RAM refuses; the nested variable, `CI`, `IGX_PYTEST_ADMISSION=off` and xdist workers skip the check.
- Release runs at unconfigure (`config.add_cleanup`) and at `atexit`; a crashed run's slot is reclaimed.
- The mechanism is task-neutral: no roadmap, mandate or ticket ids or paths in code; roadmap neutrality gate green.
- RED/GREEN proof (local, `.tmp/proof/pytest-admission/`): `run2/red.log` (module absent), `run2/red_unwired.log`
  (module present, conftest not wired: the real-pytest refusal test fails); review fixes: `run3/red.log` (2 failed,
  24 passed: reclaim-lock and not-writable tests), `run3/green.log` (33 passed: 26 in `test_pytest_admission.py`
  plus 7 in `test_pytest_temp_root.py`).
- After the ticket id move (T-IGX-374-A collided with #1163): `run4/green.log` (33 passed) and
  `run4/igx_gov_ticket.log` (OK); mandate switch to M-009: `run5/igx_gov_ticket.log`,
  `run5/verify_ticket_approvals.log`.

## Pre-existing failures (not caused by this change)

`uv run pytest tests/unit/testing_support -q` on this branch: 20 failed, 632 passed, 8 skipped. None touch the write
set: `decision_e2e` provider binding and controlled alignment (`LLMProfile` has no `create_adapter`; `ollama` module
not installed), canonical Docker execution (`pre_model governance identity unavailable`), model matrix source
freeze, and the NPSC5F protected drift checks (drift in `intergrax/runtime/events/` and `observability/`).

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.
