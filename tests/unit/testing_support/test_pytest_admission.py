# © Artur Czarnecki. All rights reserved.

"""Tests for the machine-wide pytest admission control.

Every test uses a private slot directory under ``tmp_path``; the real machine directory is never touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from testing_support import pytest_admission as adm

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GIB = 1024**3


def _plenty_of_memory() -> int:
    return 64 * _GIB


def _acquire(slot_dir: Path, **kwargs: object) -> adm.Admission:
    params: dict[str, object] = {
        "slot_dir": slot_dir,
        "max_slots": 10,
        "min_free_bytes": 3 * _GIB,
        "max_wait_s": 0.0,
        "free_memory_reader": _plenty_of_memory,
    }
    params.update(kwargs)
    return adm.acquire_admission(**params)  # type: ignore[arg-type]


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _write_slot(slot_dir: Path, index: int, *, pid: int, create_time: int | None) -> Path:
    slot_dir.mkdir(parents=True, exist_ok=True)
    path = slot_dir / f"slot-{index}"
    payload = {"pid": pid, "create_time": create_time, "started_at": 0.0, "cwd": "x", "token": f"t{index}"}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_eleventh_start_is_refused_after_bounded_wait(tmp_path: Path) -> None:
    held = [_acquire(tmp_path) for _ in range(10)]
    assert sorted(a.slot for a in held) == list(range(10))
    with pytest.raises(adm.PytestAdmissionRefused, match="10/10"):
        _acquire(tmp_path, max_wait_s=0.3)
    for admission in held:
        adm.release_admission(admission)


def test_zero_wait_fails_immediately(tmp_path: Path) -> None:
    held = [_acquire(tmp_path, max_slots=1)]
    sleeps: list[float] = []
    with pytest.raises(adm.PytestAdmissionRefused):
        _acquire(tmp_path, max_slots=1, max_wait_s=0.0, sleep=sleeps.append)
    assert sleeps == []
    adm.release_admission(held[0])


def test_stale_slot_of_dead_pid_is_reclaimed(tmp_path: Path) -> None:
    for index in range(10):
        _write_slot(
            tmp_path,
            index,
            pid=_dead_pid() if index == 4 else os.getpid(),
            create_time=adm.process_create_time(os.getpid()),
        )
    admission = _acquire(tmp_path)
    assert admission.slot == 4
    adm.release_admission(admission)


def test_pid_reuse_mismatch_is_treated_as_stale(tmp_path: Path) -> None:
    own_ctime = adm.process_create_time(os.getpid())
    for index in range(10):
        _write_slot(tmp_path, index, pid=os.getpid(), create_time=own_ctime)
    if own_ctime is None:
        pytest.skip("process creation time unavailable on this platform")
    _write_slot(tmp_path, 7, pid=os.getpid(), create_time=own_ctime + 12345)
    admission = _acquire(tmp_path)
    assert admission.slot == 7


def test_live_slot_is_not_reclaimed(tmp_path: Path) -> None:
    for index in range(10):
        _write_slot(tmp_path, index, pid=os.getpid(), create_time=adm.process_create_time(os.getpid()))
    with pytest.raises(adm.PytestAdmissionRefused):
        _acquire(tmp_path)
    assert len(list(tmp_path.glob("slot-*"))) == 10


def test_concurrent_claimers_never_share_a_slot(tmp_path: Path) -> None:
    for index in range(3):
        _write_slot(tmp_path, index, pid=_dead_pid(), create_time=None)
    results: list[adm.Admission | None] = []
    lock = threading.Lock()
    barrier = threading.Barrier(24)

    def claim() -> None:
        barrier.wait()
        try:
            got: adm.Admission | None = _acquire(tmp_path)
        except adm.PytestAdmissionRefused:
            got = None
        with lock:
            results.append(got)

    threads = [threading.Thread(target=claim) for _ in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    won = [a for a in results if a is not None]
    assert len(won) == 10
    assert len({a.slot for a in won}) == 10
    assert len({a.token for a in won}) == 10
    for admission in won:
        adm.release_admission(admission)


def test_release_frees_the_slot(tmp_path: Path) -> None:
    admission = _acquire(tmp_path, max_slots=1)
    assert (tmp_path / "slot-0").exists()
    adm.release_admission(admission)
    assert not (tmp_path / "slot-0").exists()
    again = _acquire(tmp_path, max_slots=1)
    assert again.slot == 0
    adm.release_admission(again)
    adm.release_admission(again)  # idempotent


def test_release_never_deletes_another_holders_slot(tmp_path: Path) -> None:
    admission = _acquire(tmp_path, max_slots=1)
    _write_slot(tmp_path, 0, pid=os.getpid(), create_time=None)
    adm.release_admission(admission)
    assert (tmp_path / "slot-0").exists()


def test_low_memory_refuses(tmp_path: Path) -> None:
    with pytest.raises(adm.PytestAdmissionRefused, match="free RAM"):
        _acquire(tmp_path, free_memory_reader=lambda: 1 * _GIB)
    assert list(tmp_path.glob("slot-*")) == []


def test_unknown_memory_does_not_block(tmp_path: Path) -> None:
    admission = _acquire(tmp_path, free_memory_reader=lambda: None)
    adm.release_admission(admission)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"IGX_PYTEST_ADMISSION_SLOT": "slot-3"}, "nested"),
        ({"CI": "true"}, "ci"),
        ({"IGX_PYTEST_ADMISSION": "off"}, "off"),
        ({"IGX_PYTEST_ADMISSION": "OFF"}, "off"),
        ({}, None),
        ({"CI": ""}, None),
    ],
)
def test_skip_reason(env: dict[str, str], expected: str | None) -> None:
    assert adm.admission_skip_reason(env) == expected


def _heavy(args: list[str], mark: str = "", env: dict[str, str] | None = None, tmp: Path | None = None) -> str | None:
    root = tmp if tmp is not None else Path(__file__).resolve().parents[3]
    return adm.heavy_run_reason(args, mark, root, root, env or {})


def test_heavy_runs_are_refused_without_operator_mode(tmp_path: Path) -> None:
    (tmp_path / "tests/unit/governance").mkdir(parents=True)
    for args, mark in (
        (["tests/unit"], "gate and not no_ci"),
        (["tests/unit/"], ""),
        (["tests"], "gate"),
        ([str(tmp_path)], "gate"),
    ):
        reason = _heavy(args, mark, tmp=tmp_path)
        assert reason and "whole-layer" in reason, (args, mark)


def test_heavy_check_allows_targeted_runs_operator_mode_and_ci(tmp_path: Path) -> None:
    (tmp_path / "tests/unit/governance").mkdir(parents=True)
    (tmp_path / "tests/unit/governance/test_a.py").write_text("", encoding="utf-8")
    (tmp_path / "tests/unit/governance/test_b.py").write_text("", encoding="utf-8")
    (tmp_path / "tests/unit/runtime").mkdir(parents=True)
    assert _heavy(["tests/unit/governance/test_a.py"], tmp=tmp_path) is None
    assert _heavy(["tests/unit/governance/test_a.py::test_x", "tests/unit/governance/test_b.py"], tmp=tmp_path) is None
    (tmp_path / "tests/unit/runtime/sub").mkdir(parents=True)
    assert _heavy(["tests/unit/runtime/sub"], "gate", tmp=tmp_path) is None  # a leaf directory of one component
    assert _heavy(["-q", "tests/unit/governance", "-x"], "not slow", tmp=tmp_path) is None  # one area per run
    two = ["tests/unit/governance", "tests/unit/runtime"]
    assert "multi-area" in (_heavy(two, tmp=tmp_path) or "")
    assert _heavy(two, tmp=tmp_path, env={adm.HEAVY_ENV: "1"}) is None
    assert _heavy(two, tmp=tmp_path, env={"CI": "true"}) is None
    assert _heavy(two, tmp=tmp_path, env={adm.HEAVY_ENV: "0"})  # only 1 is Operator mode


def test_hook_refuses_a_heavy_run_with_the_alternative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tests/unit/governance").mkdir(parents=True)
    for name in ("CI", adm.HEAVY_ENV, adm.SLOT_ENV, adm.CHECKPOINT_ENV):  # the test run itself is admitted
        monkeypatch.delenv(name, raising=False)

    class Heavy:
        args = ["tests/unit"]
        rootpath = tmp_path
        option = type("O", (), {"markexpr": ""})()
        invocation_params = type("P", (), {"dir": tmp_path})()

    with pytest.raises(pytest.UsageError, match="targeted test files") as caught:
        adm.apply_pytest_admission(Heavy())  # type: ignore[arg-type]
    assert adm.HEAVY_ENV in str(caught.value)
    monkeypatch.setenv(adm.HEAVY_ENV, "1")
    monkeypatch.setenv("IGX_PYTEST_ADMISSION", "off")
    adm.apply_pytest_admission(Heavy())  # type: ignore[arg-type]  # Operator mode: not refused


class _Config:
    def __init__(self, *, worker: bool = False) -> None:
        self.cleanups: list[object] = []
        if worker:
            self.workerinput = {}

    def add_cleanup(self, func: object) -> None:
        self.cleanups.append(func)


def test_hook_skips_nested_and_opt_outs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IGX_PYTEST_ADMISSION_DIR", str(tmp_path))
    for name, value in (("IGX_PYTEST_ADMISSION_SLOT", "slot-0"), ("CI", "1"), ("IGX_PYTEST_ADMISSION", "off")):
        for other in ("IGX_PYTEST_ADMISSION_SLOT", "CI", "IGX_PYTEST_ADMISSION"):
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(name, value)
        config = _Config()
        adm.apply_pytest_admission(config)  # type: ignore[arg-type]
        assert config.cleanups == []
    assert list(tmp_path.glob("slot-*")) == []


def test_hook_skips_xdist_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for other in ("IGX_PYTEST_ADMISSION_SLOT", "CI", "IGX_PYTEST_ADMISSION"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv("IGX_PYTEST_ADMISSION_DIR", str(tmp_path))
    adm.apply_pytest_admission(_Config(worker=True))  # type: ignore[arg-type]
    assert list(tmp_path.glob("slot-*")) == []


def test_hook_admits_sets_nested_env_and_releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for other in ("IGX_PYTEST_ADMISSION_SLOT", "CI", "IGX_PYTEST_ADMISSION"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv("IGX_PYTEST_ADMISSION_DIR", str(tmp_path))
    monkeypatch.setattr(adm, "free_memory_bytes", _plenty_of_memory)
    config = _Config()
    adm.apply_pytest_admission(config)  # type: ignore[arg-type]
    assert os.environ["IGX_PYTEST_ADMISSION_SLOT"] == "slot-0"
    assert (tmp_path / "slot-0").exists()
    assert len(config.cleanups) == 1
    config.cleanups[0]()  # type: ignore[operator]
    assert not (tmp_path / "slot-0").exists()
    assert "IGX_PYTEST_ADMISSION_SLOT" not in os.environ


def test_hook_registers_atexit_release_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for other in ("IGX_PYTEST_ADMISSION_SLOT", "CI", "IGX_PYTEST_ADMISSION"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv("IGX_PYTEST_ADMISSION_DIR", str(tmp_path))
    monkeypatch.setattr(adm, "free_memory_bytes", _plenty_of_memory)
    registered: list[object] = []
    monkeypatch.setattr(adm.atexit, "register", registered.append)
    config = _Config()
    adm.apply_pytest_admission(config)  # type: ignore[arg-type]
    assert len(registered) == 1
    registered[0]()  # type: ignore[operator]
    assert not (tmp_path / "slot-0").exists()
    blocker = _acquire(tmp_path, max_slots=1)
    config.cleanups[0]()  # type: ignore[operator]  # second release is a no-op and spares the new holder
    assert (tmp_path / "slot-0").exists()
    adm.release_admission(blocker)


def _child_env(slot_dir: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"CI", "IGX_PYTEST_ADMISSION", "IGX_PYTEST_ADMISSION_SLOT"}}
    env["IGX_PYTEST_ADMISSION_DIR"] = str(slot_dir)
    env["IGX_PYTEST_ADMISSION_WAIT_S"] = "0"
    return env


_CHILD_PRELUDE = (
    "from testing_support import pytest_admission as adm\n"
    "adm.free_memory_bytes = lambda: 64 * 1024**3\n"
    "class C:\n"
    "    def add_cleanup(self, f): pass\n"
)


def test_atexit_releases_slot_of_a_process_that_exits_normally(tmp_path: Path) -> None:
    code = _CHILD_PRELUDE + "adm.apply_pytest_admission(C())\nassert (adm.default_slot_dir() / 'slot-0').exists()\n"
    subprocess.run([sys.executable, "-c", code], cwd=_REPO_ROOT, env=_child_env(tmp_path), check=True, timeout=60)
    assert list(tmp_path.glob("slot-*")) == []


def test_crashed_process_slot_is_reclaimed(tmp_path: Path) -> None:
    code = _CHILD_PRELUDE + "import os\nadm.apply_pytest_admission(C())\nos._exit(3)\n"
    proc = subprocess.run([sys.executable, "-c", code], cwd=_REPO_ROOT, env=_child_env(tmp_path), timeout=60)
    assert proc.returncode == 3
    assert (tmp_path / "slot-0").exists()
    admission = _acquire(tmp_path, max_slots=1)
    assert admission.slot == 0
    adm.release_admission(admission)


def test_full_machine_refuses_real_pytest_with_usage_error(tmp_path: Path) -> None:
    for index in range(10):
        _write_slot(tmp_path, index, pid=os.getpid(), create_time=adm.process_create_time(os.getpid()))
    env = {k: v for k, v in os.environ.items() if k not in {"CI", "IGX_PYTEST_ADMISSION", "IGX_PYTEST_ADMISSION_SLOT"}}
    env["IGX_PYTEST_ADMISSION_DIR"] = str(tmp_path)
    env["IGX_PYTEST_ADMISSION_WAIT_S"] = "0"
    target = "tests/unit/testing_support/test_pytest_admission.py::test_skip_reason"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--co", "-q", target],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert "pytest admission refused" in proc.stderr
    assert len(list(tmp_path.glob("slot-*"))) == 10


_LOCK_HOLDER = """
import sys
from pathlib import Path
path = Path(sys.argv[1]) / "reclaim.lock"
path.parent.mkdir(parents=True, exist_ok=True)
handle = open(path, "a+b")
handle.seek(0)
if sys.platform == "win32":
    import msvcrt
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
print("locked", flush=True)
sys.stdin.read()
"""


def test_stale_slot_is_not_reclaimed_while_another_process_holds_the_reclaim_lock(tmp_path: Path) -> None:
    stale = _write_slot(tmp_path, 0, pid=_dead_pid(), create_time=None)
    before = stale.read_bytes()
    holder = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(adm.PytestAdmissionRefused):
            _acquire(tmp_path, max_slots=1)
        assert stale.read_bytes() == before
    finally:
        holder.communicate(input="", timeout=60)
    # The holder exited and the OS released its lock, so the stale slot is reclaimed now.
    admission = _acquire(tmp_path, max_slots=1)
    assert admission.slot == 0
    adm.release_admission(admission)


_CLAIMER = """
import sys
from pathlib import Path
from testing_support import pytest_admission as adm
try:
    got = adm.acquire_admission(slot_dir=Path(sys.argv[1]), max_wait_s=0.0, free_memory_reader=lambda: None)
except adm.PytestAdmissionRefused:
    print("refused", flush=True)
    sys.exit(0)
print(f"slot {got.slot} {got.token}", flush=True)
sys.stdin.read()
adm.release_admission(got)
"""


def test_concurrent_processes_reclaiming_stale_slots_never_exceed_the_limit(tmp_path: Path) -> None:
    for index in range(10):
        _write_slot(tmp_path, index, pid=_dead_pid(), create_time=None)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _CLAIMER, str(tmp_path)],
            cwd=_REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(13)
    ]
    try:
        lines = [p.stdout.readline().strip() for p in procs if p.stdout is not None]
        won = [line.split() for line in lines if line.startswith("slot ")]
        assert len(won) == 10, lines
        assert len({slot for _, slot, _ in won}) == 10
        on_disk = {json.loads(p.read_text(encoding="utf-8"))["token"] for p in tmp_path.glob("slot-*")}
        assert on_disk == {token for _, _, token in won}
    finally:
        for proc in procs:
            proc.communicate(input="", timeout=60)
    assert list(tmp_path.glob("slot-*")) == []


def test_unwritable_slot_dir_is_reported_as_such(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(path: Path) -> int:
        raise PermissionError(13, "denied", str(path))

    monkeypatch.setattr(adm, "_create_exclusive", deny)
    with pytest.raises(adm.PytestAdmissionRefused, match="not writable"):
        _acquire(tmp_path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", 300.0),
        ("0", 0.0),
        ("12.5", 12.5),
        ("3600", 3600.0),
        ("3601", 3600.0),
        ("1e18", 3600.0),
        ("inf", 300.0),
        ("-inf", 300.0),
        ("nan", 300.0),
        ("1e999", 300.0),
        ("-1", 300.0),
        ("soon", 300.0),
    ],
)
def test_wait_from_env_is_always_finite(raw: str, expected: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(adm.WAIT_ENV, raw)
    assert adm._max_wait_from_env() == expected
