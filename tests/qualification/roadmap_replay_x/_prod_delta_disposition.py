# © Artur Czarnecki. All rights reserved.

"""ROADMAP-REPLAY-X L2 + PRE-ENT L3 — scoped production delta dispositions."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.qualification.roadmap_replay_x._ec03_prod_delta import (
    EC03_REPLAY_QUALIFICATION_HEAD,
    ec03_accepted_prod_delta_batches,
    ec03_residual_scoped_paths,
)
from tests.qualification.roadmap_replay_x._pre_ent_l3_prod_delta import (
    PRE_ENT_L3_PROD_DELTA_BATCHES,
    PRE_ENT_REPLAY_L3_QUALIFICATION_HEAD,
)
from tests.qualification.roadmap_replay_x._scoped_regression_evidence import (
    REPLAY_X_SCOPED_REGRESSION_EVIDENCE,
    scoped_regression_evidence_violations,
)
from tests.qualification.roadmap_replay_x._w06_eqo_prod_delta import (
    W06_EQO_PROD_DELTA_BATCHES,
    W06_EQO_REPLAY_QUALIFICATION_HEAD,
)

REPLAY_X_L2_QUALIFICATION_HEAD: Final[str] = PRE_ENT_REPLAY_L3_QUALIFICATION_HEAD
_REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD: Final[str] = "91649e5d883664a855c02dea1baf14d467052fca"
_ALLOWED_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        REPLAY_X_L2_QUALIFICATION_HEAD,
        _REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD,
        W06_EQO_REPLAY_QUALIFICATION_HEAD,
        EC03_REPLAY_QUALIFICATION_HEAD,
    }
)
_DUP_X_PIN = "a7d83925b375b5f08eb0f175ced2c17fa026bba9"


@dataclass(frozen=True, slots=True)
class ProdDeltaDisposition:
    path: str
    disposition: str
    regression_evidence: str
    qualification_head_sha: str = REPLAY_X_L2_QUALIFICATION_HEAD


_scoped = REPLAY_X_SCOPED_REGRESSION_EVIDENCE[0]

_CTRL_X_L2: Final[ProdDeltaDisposition] = ProdDeltaDisposition(
    path=_scoped.prod_path,
    disposition="CTRL-X pyright callback typing + ruff format; admission/shutdown semantics unchanged",
    regression_evidence=_scoped.regression_test_module,
    qualification_head_sha=_REPLAY_X_L2_CTRL_X_QUALIFICATION_HEAD,
)

_PRE_ENT_ROWS: list[ProdDeltaDisposition] = []
for batch in PRE_ENT_L3_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        if path == _scoped.prod_path:
            continue
        _PRE_ENT_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
            )
        )

_W06_ROWS: list[ProdDeltaDisposition] = []
for batch in W06_EQO_PROD_DELTA_BATCHES:
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _W06_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=W06_EQO_REPLAY_QUALIFICATION_HEAD,
            )
        )

_EC03_ROWS: list[ProdDeltaDisposition] = []
for batch in ec03_accepted_prod_delta_batches():
    *batch_paths, disposition, regression_evidence = batch
    for path in batch_paths:
        _EC03_ROWS.append(
            ProdDeltaDisposition(
                path=path,
                disposition=disposition,
                regression_evidence=regression_evidence,
                qualification_head_sha=EC03_REPLAY_QUALIFICATION_HEAD,
            )
        )

_EC04_SUPPLEMENTAL_SCOPED: Final[tuple[ProdDeltaDisposition, ...]] = (
    ProdDeltaDisposition(
        path="agents/external_contractor_adapter/strict_host_dependency_injection.py",
        disposition="EC04-DELTA-02 OD-EC-03-05 A; owners=T-IGX-098-C.md; witness=PASS",
        regression_evidence=("tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py"),
        qualification_head_sha=EC03_REPLAY_QUALIFICATION_HEAD,
    ),
    ProdDeltaDisposition(
        path="intergrax/runtime/nexus/tracing/tools/tools_summary.py",
        disposition="EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-043-B.md; witness=PASS",
        regression_evidence="tests/unit/runtime/nexus/tools/test_tools_pattern_telemetry.py",
        qualification_head_sha=EC03_REPLAY_QUALIFICATION_HEAD,
    ),
    ProdDeltaDisposition(
        path="intergrax/runtime/observability/exporters/otlp/otlp_transport.py",
        disposition="EC04-DELTA-02 OD-EC-03-05 A; owners=T-IGX-098-C.md; witness=PASS",
        regression_evidence="tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py",
        qualification_head_sha=EC03_REPLAY_QUALIFICATION_HEAD,
    ),
)

REPLAY_X_L2_SCOPED_PROD_DELTA: Final[tuple[ProdDeltaDisposition, ...]] = (
    _CTRL_X_L2,
    *_PRE_ENT_ROWS,
    *_W06_ROWS,
    *_EC03_ROWS,
    *_EC04_SUPPLEMENTAL_SCOPED,
)

REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS: Final[frozenset[str]] = frozenset(
    row.path for row in REPLAY_X_L2_SCOPED_PROD_DELTA
)


def _prod_diff_paths(repo: Path, *roots: str) -> frozenset[str]:
    names = subprocess.check_output(
        ["git", "diff", "--name-only", f"{_DUP_X_PIN}..HEAD", "--", *roots],
        cwd=repo,
        text=True,
    ).splitlines()
    return frozenset(n.strip().replace("\\", "/") for n in names if n.strip())


def _path_in_tree(repo: Path, rev: str, path: str) -> bool:
    listed = subprocess.check_output(
        ["git", "ls-tree", "--name-only", rev, "--", path],
        cwd=repo,
        text=True,
    )
    return bool(listed.strip())


def _is_net_zero_absent(repo: Path, path: str) -> bool:
    """True only for a path that exists neither at HEAD nor at the DUP-X pin (add + delete, net zero)."""
    return not _path_in_tree(repo, "HEAD", path) and not _path_in_tree(repo, _DUP_X_PIN, path)


def scoped_prod_delta_disposition_violations(repo: Path) -> tuple[str, ...]:
    violations: list[str] = list(scoped_regression_evidence_violations(repo))
    prod_diff = _prod_diff_paths(repo, "intergrax", "agents", "applications")
    for row in REPLAY_X_L2_SCOPED_PROD_DELTA:
        if row.path in prod_diff:
            if row.qualification_head_sha not in _ALLOWED_QUALIFICATION_HEADS:
                violations.append(f"wrong_qualification_head:{row.path}")
            if not row.disposition.strip():
                violations.append(f"missing_disposition:{row.path}")
        elif row.path in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS and not _is_net_zero_absent(repo, row.path):
            violations.append(f"scoped_path_not_in_prod_diff:{row.path}")
    return tuple(violations)


def historical_evidence_invalidation_violations(repo: Path) -> tuple[str, ...]:
    violations = list(scoped_prod_delta_disposition_violations(repo))
    for root in ("intergrax", "agents", "applications"):
        tier_diff = _prod_diff_paths(repo, root)
        ec03_residual = ec03_residual_scoped_paths()
        unscoped = [p for p in tier_diff if p not in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS and p not in ec03_residual]
        if unscoped:
            violations.append(f"unscoped_prod_delta:{root}:{unscoped[0]}")
    return tuple(violations)
