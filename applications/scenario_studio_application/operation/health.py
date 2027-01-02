# © Artur Czarnecki. All rights reserved.

"""Readiness of the host: live says the process answers, ready says what it cannot do.

``/health`` and ``/live`` stay the platform's. ``/ready`` of this host answers 503 while any of
storage, model, sandbox, scanner or worker is missing, and names each with a fixed sentence: no
value of a setting, no path and no message of a fault leaves the process.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from scenario_studio_application.operation.worker import SupervisedLoop, WorkerState

_PATH = "/ready"


def fault_of(probe: Callable[[], object]) -> str | None:
    """Class name of what ``probe`` raised, or ``None``; its message is never read."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        fault = pool.submit(probe).exception()
    return None if fault is None else type(fault).__name__


@dataclass(frozen=True)
class Readiness:
    """What the composition bound, and the probes repeated at every request."""

    data_dir: str | None
    records_bound: bool
    #: Reads the job document store; ``None`` when the host has none.
    jobs_probe: Callable[[], object] | None
    model_bound: bool
    #: Resolves the sandbox host; ``None`` when no sandbox runs are composed.
    sandbox_probe: Callable[[], object] | None
    scanner_bound: bool
    worker: WorkerState
    loop: SupervisedLoop | None
    #: What the composed hosting says about its admission decisions; ``None`` without one.
    admission_note: str | None = None

    def missing(self) -> list[dict[str, str]]:
        checks = (
            ("storage", self._storage()),
            ("model", None if self.model_bound else "no language model is configured"),
            ("sandbox", self._sandbox()),
            ("scanner", None if self.scanner_bound else "no malware scanner; uploads stay quarantined"),
            ("worker", self._worker()),
        )
        return [{"component": name, "reason": reason} for name, reason in checks if reason is not None]

    def statements(self) -> dict[str, object]:
        """Said beside the status, ready or not: the kind of decisions and the codes of refused starts."""
        said: dict[str, object] = {}
        if self.admission_note is not None and self.loop is not None:
            said["admission"] = self.admission_note
        if self.worker.refused:
            said["refused_starts"] = sorted(set(self.worker.refused))
        return said

    def _storage(self) -> str | None:
        if not self.records_bound or self.data_dir is None:
            return "no record storage is composed"
        data = Path(self.data_dir)
        if not data.is_dir() or not os.access(data, os.W_OK):
            return "the data directory is not a writable directory"
        if self.jobs_probe is None:
            return "no durable document store for jobs"
        fault = fault_of(self.jobs_probe)
        return None if fault is None else f"the job document store does not answer ({fault})"

    def _sandbox(self) -> str | None:
        if self.sandbox_probe is None:
            return "no sandbox runs are composed"
        fault = fault_of(self.sandbox_probe)
        return None if fault is None else f"no sandbox host; only scaffold packages can run ({fault})"

    def _worker(self) -> str | None:
        if self.loop is None:
            return "not started: " + "; ".join(self.worker.missing or ("not composed",))
        if not self.loop.alive:
            return "the loop is not running"
        if self.worker.fault is not None:
            return f"the last cycle failed ({self.worker.fault})"
        return None


def register_readiness(app: FastAPI, readiness: Readiness) -> None:
    """Answers ``/ready`` ahead of the platform's unconditional route, which stays behind it."""

    def ready() -> JSONResponse:
        missing = readiness.missing()
        if not missing:
            return JSONResponse({"status": "ready", "missing": [], **readiness.statements()})
        return JSONResponse({"status": "not_ready", "missing": missing, **readiness.statements()}, status_code=503)

    app.add_api_route(_PATH, ready, methods=["GET"], tags=["health"], operation_id="scenario_studio_ready")
    # The first matching route answers.
    app.router.routes.insert(0, app.router.routes.pop())
