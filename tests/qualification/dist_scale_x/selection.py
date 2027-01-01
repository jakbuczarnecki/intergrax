# © Artur Czarnecki. All rights reserved.

"""DIST-SCALE-X P1 qualification selection metadata (deterministic L1/L2 batch only)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from xml.etree import ElementTree

import pytest
from tests.qualification.dist_scale_x.catalog import DIST_SCALE_X_P1_SELECTION_BATCH

_REPO_ROOT = Path(__file__).resolve().parents[3]


class DistScaleXQualificationLayer(StrEnum):
    L1_CATALOG = "L1"
    L2_EVIDENCE_CONTRACT = "L2"
    L3_PHYSICAL = "L3"
    L4_STRESS = "L4"


@dataclass(frozen=True, slots=True)
class DistScaleXSelectionEntry:
    layer: DistScaleXQualificationLayer
    label: str
    pytest_targets: tuple[str, ...]
    requires_threshold_lock: bool = False
    requires_qual_infra: bool = False


DIST_SCALE_X_P2_L3_L4_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/qualification/dist_scale_x/test_dist_scale_x_p2_e01_lkw_trace.py",
    "tests/qualification/dist_scale_x/test_dist_scale_x_p2_l3_l4_qualification.py",
)

DIST_SCALE_X_P2_SELECTION_BATCH: tuple[str, ...] = (
    *DIST_SCALE_X_P1_SELECTION_BATCH,
    *DIST_SCALE_X_P2_L3_L4_PYTEST_TARGETS,
)

DIST_SCALE_X_P3_L3_L4_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/qualification/dist_scale_x/wl_02_hot_tenant_p3.py",
    "tests/qualification/dist_scale_x/wl_03_hot_key_contention.py",
    "tests/qualification/dist_scale_x/wl_04_http_physical_qualification.py",
    "tests/qualification/dist_scale_x/wl_06_retry_storm.py",
    "tests/qualification/dist_scale_x/wl_06_rabbit_broker_storm.py",
    "tests/qualification/dist_scale_x/wl_06_rabbitmq_worker_load.py",
)

DIST_SCALE_X_P3_SELECTION_BATCH: tuple[str, ...] = DIST_SCALE_X_P3_L3_L4_PYTEST_TARGETS

DIST_SCALE_X_P4_L3_L4_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/qualification/dist_scale_x/p4_physical_faults.py",
    "tests/qualification/dist_scale_x/p4_physical_crash.py",
    "tests/qualification/dist_scale_x/p4_physical_restart.py",
    "tests/qualification/dist_scale_x/wl_05_persistence_heavy.py",
)

DIST_SCALE_X_P4_SELECTION_BATCH: tuple[str, ...] = DIST_SCALE_X_P4_L3_L4_PYTEST_TARGETS

DIST_SCALE_X_P5_L3_L4_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/qualification/dist_scale_x/p5_network_unavailable.py",
    "tests/qualification/dist_scale_x/p5_j_evidence_contract.py",
    "tests/qualification/dist_scale_x/p5_resource_exhaustion.py",
)

DIST_SCALE_X_P5_SELECTION_BATCH: tuple[str, ...] = DIST_SCALE_X_P5_L3_L4_PYTEST_TARGETS

DIST_SCALE_X_P6_L3_L4_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/qualification/dist_scale_x/p6_chaos_matrix.py",
    "tests/qualification/dist_scale_x/wl_07_soak_mixed_load.py",
)

DIST_SCALE_X_P6_SELECTION_BATCH: tuple[str, ...] = DIST_SCALE_X_P6_L3_L4_PYTEST_TARGETS

DIST_SCALE_X_P1_SELECTION_CATALOG: tuple[DistScaleXSelectionEntry, ...] = (
    DistScaleXSelectionEntry(
        DistScaleXQualificationLayer.L1_CATALOG,
        "P1 catalog integrity and mapping gates",
        ("tests/qualification/dist_scale_x/test_dist_scale_x_l1_catalog_integrity.py",),
    ),
    DistScaleXSelectionEntry(
        DistScaleXQualificationLayer.L2_EVIDENCE_CONTRACT,
        "P1 evidence schema, manifest, and negative contract gates",
        ("tests/qualification/dist_scale_x/test_dist_scale_x_l2_evidence_contract_gates.py",),
    ),
)

DIST_SCALE_X_P2_SELECTION_CATALOG: tuple[DistScaleXSelectionEntry, ...] = (
    DistScaleXSelectionEntry(
        DistScaleXQualificationLayer.L3_PHYSICAL,
        "P2 WL-1/WL-2 physical L3/L4 qualification",
        DIST_SCALE_X_P2_L3_L4_PYTEST_TARGETS,
        requires_qual_infra=True,
    ),
)


def dist_scale_x_p1_pytest_argv() -> list[str]:
    return ["-m", "pytest", "-q", "--tb=short", *DIST_SCALE_X_P1_SELECTION_BATCH]


class _OutcomeTally:
    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped += 1
        elif report.passed and report.when == "call":
            self.passed += 1


def _run_isolated(target: str, argv: Sequence[str]) -> tuple[int, _OutcomeTally, str]:
    """One target in its own pytest process; the outcomes are read from its JUnit report."""
    tally = _OutcomeTally()
    with tempfile.TemporaryDirectory() as directory:
        report = Path(directory) / "outcome.xml"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", *argv, target, "-q", "--tb=short", f"--junitxml={report}"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if report.is_file():
            for suite in ElementTree.parse(report).getroot().iter("testsuite"):
                counts = {key: int(suite.get(key, "0")) for key in ("tests", "skipped", "failures", "errors")}
                tally.skipped += counts["skipped"]
                tally.passed += counts["tests"] - counts["skipped"] - counts["failures"] - counts["errors"]
    return proc.returncode, tally, proc.stdout + proc.stderr


def run_selection_batch(targets: Sequence[str], *, argv: Sequence[str], isolated: bool = False) -> None:
    """Fail on a failed target; report the batch NOT RUN when any target skipped tests.

    ``isolated`` runs every target in its own process, with the repository fixtures.
    """
    not_run: list[str] = []
    for target in targets:
        output = ""
        if isolated:
            exit_code, tally, output = _run_isolated(target, argv)
        else:
            tally = _OutcomeTally()
            exit_code = pytest.main([*argv, target, "-q", "--tb=short"], plugins=[tally])
        # exit 5 ("no tests collected") is a target that ran nothing, which the skip below reports
        assert exit_code == 0, f"selection target failed: {target} (exit={exit_code})\n{output}"
        if tally.skipped or not tally.passed:
            not_run.append(f"{target} (passed={tally.passed}, skipped={tally.skipped})")
    if not_run:
        pytest.skip(f"NOT RUN, not a pass: {'; '.join(not_run)}")
