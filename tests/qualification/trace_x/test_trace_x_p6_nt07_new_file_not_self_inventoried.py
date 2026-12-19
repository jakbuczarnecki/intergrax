# © Artur Czarnecki. All rights reserved.

"""NT-07 (A2-049): a new restart/resume file under a canonical prefix does not inventory itself.

The scenario runs in a fresh interpreter whose discovery root is a temporary tree that holds only
the seeded file. The classification module computes its inventory when it is imported, so a fresh
process is the faithful model of "the file already exists when the gate starts".
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.qualification, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SEED_PATH = "intergrax/runtime/execution/nt07_seeded_resume_probe.py"
_SEED_FILE_TEXT = "# NT-07 seed\nfrom somewhere import ExecutionContinuation\n"

_PROBE = textwrap.dedent(
    """
    import json
    import sys
    from pathlib import Path

    from tests.qualification.trace_x import _trace_x_p6_discovery as discovery

    root = Path(sys.argv[1])
    discovery._REPO_ROOT = root
    discovery._DISCOVERY_ROOTS = (root / "intergrax", root / "applications", root / "agents")

    from tests.qualification.trace_x import _trace_x_p6_restart_resume_classification as classification

    seed = sys.argv[2]
    result = classification.compare_restart_resume_registry(
        discovery.discover_restart_resume_path_keys(),
        classification.RESTART_RESUME_REGISTRY,
    )
    print(
        json.dumps(
            {
                "seed_class": classification.classify_restart_resume_path(seed).name,
                "unclassified": sorted(path for path, _ in result.unclassified),
                "orphan": sorted(path for path, _ in result.orphan),
                "ok": result.ok,
            }
        )
    )
    """,
)


def test_nt07_seeded_file_under_canonical_prefix_is_unclassified_and_fails_gate() -> None:
    # Not pytest's tmp_path: its directory name starts with "test_" and discovery would exclude it.
    with tempfile.TemporaryDirectory(prefix="nt07seed_") as tmp:
        root = Path(tmp)
        seed = root / _SEED_PATH
        seed.parent.mkdir(parents=True)
        seed.write_text(_SEED_FILE_TEXT, encoding="utf-8")

        completed = subprocess.run(
            [sys.executable, "-c", _PROBE, str(root), _SEED_PATH],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    outcome = json.loads(completed.stdout.strip().splitlines()[-1])

    assert outcome["seed_class"] == "G_UNCLEAR"
    assert _SEED_PATH in outcome["unclassified"]
    assert outcome["ok"] is False


def test_nt07_stale_snapshot_entry_fails_gate_as_orphan() -> None:
    """A snapshot path that discovery no longer finds is an orphan, so the gate fails closed."""
    with tempfile.TemporaryDirectory(prefix="nt07seed_") as tmp:
        completed = subprocess.run(
            [sys.executable, "-c", _PROBE, tmp, _SEED_PATH],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    outcome = json.loads(completed.stdout.strip().splitlines()[-1])

    assert "intergrax/runtime/execution/boundary.py" in outcome["orphan"]
    assert outcome["ok"] is False
