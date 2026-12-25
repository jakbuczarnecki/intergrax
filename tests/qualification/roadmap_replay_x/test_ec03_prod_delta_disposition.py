# © Artur Czarnecki. All rights reserved.

"""EC04-DELTA-02: id-exact EC03 replay disposition registration (OD-EC-02-02 A)."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Final

import pytest
import tests.qualification.roadmap_replay_x._prod_delta_disposition as disp
from tests.qualification.roadmap_replay_x._afs_w3_22_p27_prod_delta import AFS_W3_22_P27_QUALIFICATION_HEADS
from tests.qualification.roadmap_replay_x._afs_w7_05_closure_prod_delta import (
    AFS_W7_CLOSURE_QUALIFICATION_HEADS,
    AFS_W7_SETTLED_LAB_ROUTER_HEAD,
    AFS_W7_SETTLED_LAB_ROUTER_PATH,
)
from tests.qualification.roadmap_replay_x._afs_w7_05_final_pkg_prod_delta import AFS_W7_FINAL_PKG_QUALIFICATION_HEADS
from tests.qualification.roadmap_replay_x._afs_w7_05_p233_prod_delta import (
    AFS_W7_P233_QUALIFICATION_HEADS,
    AFS_W7_SETTLED_DEBT03_HEAD,
    AFS_W7_SETTLED_DEBT03_PATHS,
)
from tests.qualification.roadmap_replay_x._ec03_prod_delta import (
    EC03_LKW_POLICY_WIRING_PATH,
    EC03_LKW_REPLAY_QUALIFICATION_HEAD,
    EC03_PROD_DELTA_BATCHES,
    EC03_REPLAY_QUALIFICATION_HEAD,
    EC03_RESIDUAL_SETTLEMENT_HEAD,
    EC03_SETTLED_RESIDUAL_PATHS,
    ec03_accepted_scoped_paths,
    ec03_accounting_paths,
    ec03_batch_witness,
    ec03_residual_scoped_paths,
)
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp5_prod_delta import ECS_S2_01_RP5_QUALIFICATION_HEAD
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp6_prod_delta import ECS_S2_01_RP6_QUALIFICATION_HEAD
from tests.qualification.roadmap_replay_x._ecs_s2_01_rp7_prod_delta import ECS_S2_01_RP7_QUALIFICATION_HEAD
from tests.qualification.roadmap_replay_x._prod_delta_disposition import (
    REPLAY_X_L2_SCOPED_PROD_DELTA,
    REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS,
    ProdDeltaDisposition,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_EC03_RUN = (
    "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e"
)
_JSONL = _REPO_ROOT / _EC03_RUN / "REPLAY_UNSCOPED_PATHS.jsonl"

_UNAUTHORIZED_EXTRA_PATH = "intergrax/runtime/otlp_transport.py"

_EC04_REJECTED_SUPPLEMENTAL_PATHS: Final[frozenset[str]] = frozenset(
    {
        "agents/external_contractor_adapter/strict_host_dependency_injection.py",
        "intergrax/runtime/nexus/tracing/tools/tools_summary.py",
        "intergrax/runtime/observability/exporters/otlp/otlp_transport.py",
    }
)


def _ec03_authoritative_paths() -> frozenset[str]:
    records = [json.loads(line) for line in _JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    return frozenset(record["path"] for record in records)


_ADDITIVE_HEADS: Final[frozenset[str]] = frozenset(
    {
        ECS_S2_01_RP5_QUALIFICATION_HEAD,
        ECS_S2_01_RP6_QUALIFICATION_HEAD,
        ECS_S2_01_RP7_QUALIFICATION_HEAD,
        *AFS_W3_22_P27_QUALIFICATION_HEADS,
        *AFS_W7_CLOSURE_QUALIFICATION_HEADS,
        *AFS_W7_FINAL_PKG_QUALIFICATION_HEADS,
    }
)


# ECS-S2-01-RP5: a later change of an EC03 path gets its own path-exact row at a later head (freshness gate). Those rows
# are additive: the EC03-era row of the path stays and is checked below exactly as before.
_EC03_ERA_ROWS = tuple(
    row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.qualification_head_sha not in _ADDITIVE_HEADS
)


_EC03_PATHS_WITH_A_LATER_ROW: Final[tuple[str, str]] = (
    "intergrax/applications/contracts/environment_profile/presets.py",
    "intergrax/runtime/execution/lab_reference_agent_runtime.py",
)


def _ec03_paths_with_a_later_row(rows: tuple[ProdDeltaDisposition, ...], accounting: frozenset[str]) -> list[str]:
    later = [row.path for row in rows if row.qualification_head_sha == ECS_S2_01_RP5_QUALIFICATION_HEAD]
    return sorted(path for path in later if path in accounting)


def _ec03_era_row_violations(rows: tuple[ProdDeltaDisposition, ...], accepted: frozenset[str]) -> list[str]:
    """Every row of an EC03 accepted path outside the RP5 head must carry EC04-DELTA-02 and witness=PASS."""
    era = {row.path: row for row in rows if row.qualification_head_sha not in _ADDITIVE_HEADS}
    found: list[str] = []
    if era.keys() & accepted != accepted:
        found.append("missing_era_rows")
    for path, row in era.items():
        if path not in accepted:
            continue
        if ec03_batch_witness(row.disposition) != "PASS":
            found.append(f"witness_not_pass:{path}")
        if "EC04-DELTA-02" not in row.disposition:
            found.append(f"marker_missing:{path}")
        if not row.regression_evidence or "witness=RED" in row.disposition or "witness=MISSING" in row.disposition:
            found.append(f"bad_row:{path}")
    return found


def _ec03_l2_wired_paths() -> frozenset[str]:
    accounting = ec03_accounting_paths()
    return frozenset(row.path for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path in accounting)


def test_ec03_accounting_exact_set_matches_authoritative_jsonl() -> None:
    authoritative = _ec03_authoritative_paths()
    accounting = ec03_accounting_paths()
    assert accounting == authoritative
    assert len(accounting) == 26


def test_ec03_accepted_and_residual_subsets_partition_accounting() -> None:
    accounting = ec03_accounting_paths()
    accepted = ec03_accepted_scoped_paths()
    residual = ec03_residual_scoped_paths()
    assert accepted | residual == accounting
    assert accepted & residual == frozenset()
    assert len(accepted) == 26
    assert residual == frozenset()
    assert EC03_SETTLED_RESIDUAL_PATHS <= accepted
    assert len(EC03_SETTLED_RESIDUAL_PATHS) == 5


def test_ec03_l2_scoped_prod_delta_wires_only_accepted_subset() -> None:
    accepted = ec03_accepted_scoped_paths()
    wired = _ec03_l2_wired_paths()
    assert wired == accepted
    assert accepted <= REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS
    assert _ec03_era_row_violations(REPLAY_X_L2_SCOPED_PROD_DELTA, accepted) == []


def test_ec03_paths_with_a_later_row_keep_exactly_one_ec03_era_row() -> None:
    """The RP5 rows on EC03 paths are additive: each such path has one EC03-era row and one row at the RP5 head.

    The additive rows claim the later change only; they carry no EC03 ``witness=PASS`` and no EC04-DELTA-02 marker.
    """
    accounting = ec03_accounting_paths()
    assert _ec03_paths_with_a_later_row(REPLAY_X_L2_SCOPED_PROD_DELTA, accounting) == list(_EC03_PATHS_WITH_A_LATER_ROW)
    for row in REPLAY_X_L2_SCOPED_PROD_DELTA:
        if row.qualification_head_sha == ECS_S2_01_RP5_QUALIFICATION_HEAD and row.path in accounting:
            assert ec03_batch_witness(row.disposition) != "PASS"
            assert "EC04-DELTA-02" not in row.disposition
            assert "no EC03 witness=PASS" in row.disposition
    assert [row.path for row in _EC03_ERA_ROWS].count(_EC03_PATHS_WITH_A_LATER_ROW[0]) == 1
    assert [row.path for row in _EC03_ERA_ROWS].count(_EC03_PATHS_WITH_A_LATER_ROW[1]) == 1


def test_ec03_seeded_negative_a_third_ec03_path_with_a_later_row_is_red() -> None:
    accounting = ec03_accounting_paths()
    third = sorted(accounting - set(_EC03_PATHS_WITH_A_LATER_ROW))[0]
    era = next(row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path == third)
    extra = dataclasses.replace(era, qualification_head_sha=ECS_S2_01_RP5_QUALIFICATION_HEAD)
    mutated = (*REPLAY_X_L2_SCOPED_PROD_DELTA, extra)
    paths = _ec03_paths_with_a_later_row(mutated, accounting)
    assert paths != list(_EC03_PATHS_WITH_A_LATER_ROW)
    assert third in paths


def test_ec03_seeded_negative_an_era_row_without_its_marker_is_red() -> None:
    accepted = ec03_accepted_scoped_paths()
    victim = next(
        row
        for row in REPLAY_X_L2_SCOPED_PROD_DELTA
        if row.path in accepted and row.path not in EC03_SETTLED_RESIDUAL_PATHS
    )
    for stripped in (
        victim.disposition.replace("witness=PASS", "witness=NONE"),
        victim.disposition.replace("EC04-DELTA-02", "EC04-DELTA-00"),
    ):
        assert stripped != victim.disposition
        mutated = tuple(
            dataclasses.replace(row, disposition=stripped) if row is victim else row
            for row in REPLAY_X_L2_SCOPED_PROD_DELTA
        )
        assert _ec03_era_row_violations(mutated, accepted) != []


def test_ec03_residual_paths_are_not_in_l2_scoped_prod_delta() -> None:
    residual = ec03_residual_scoped_paths()
    assert residual.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)
    # Settled residuals carry the path-exact settlement head, not the stale EC03 replay head.
    settled_rows = [row for row in _EC03_ERA_ROWS if row.path in EC03_SETTLED_RESIDUAL_PATHS]
    assert len(settled_rows) == 5
    assert {row.qualification_head_sha for row in settled_rows} == {EC03_RESIDUAL_SETTLEMENT_HEAD}
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, disposition, _ = batch
        witness = ec03_batch_witness(disposition)
        if witness in {"RED", "MISSING"}:
            for path in batch_paths:
                assert path in residual
                assert witness in {"RED", "MISSING"}


def test_ec03_rejects_unauthorized_additional_path_in_accepted_set() -> None:
    accepted = ec03_accepted_scoped_paths()
    assert _UNAUTHORIZED_EXTRA_PATH not in accepted
    assert _UNAUTHORIZED_EXTRA_PATH not in ec03_accounting_paths()
    assert _UNAUTHORIZED_EXTRA_PATH not in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS


def test_ec04_rejects_unauthorized_supplemental_paths_from_ec03_membership() -> None:
    accepted = ec03_accepted_scoped_paths()
    accounting = ec03_accounting_paths()
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(accepted)
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(accounting)
    assert _EC04_REJECTED_SUPPLEMENTAL_PATHS.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)


def test_ec03_any_red_or_missing_witness_would_stay_unqualified() -> None:
    """Invariant: a batch with a non-PASS witness is residual and never accepted or scoped."""
    residual = ec03_residual_scoped_paths()
    red_paths = {
        path
        for batch in EC03_PROD_DELTA_BATCHES
        for path in batch[:-2]
        if ec03_batch_witness(batch[-2]) in {"RED", "MISSING", "UNKNOWN", "INVALIDATED"}
    }
    assert red_paths == residual
    assert red_paths.isdisjoint(ec03_accepted_scoped_paths())
    assert red_paths.isdisjoint(REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS)


def test_ec03_witness_parser_marks_red_as_residual() -> None:
    assert ec03_batch_witness("x; witness=RED") == "RED"
    assert ec03_batch_witness("x; witness=PASS") == "PASS"
    assert ec03_batch_witness("x") == "UNKNOWN"


def _synthetic_delta_repo(tmp_path: Path, path: str) -> tuple[Path, str]:
    """Throwaway repo with one post-pin change of ``path``; returns the repo and its pin."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    git += ["-c", "commit.gpgsign=false"]
    subprocess.check_call([*git, "init", "-q"])
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    pin = ""
    for content, message in (("x = 1\n", "pin"), ("x = 2\n", "delta")):
        target.write_text(content, encoding="utf-8", newline="\n")
        subprocess.check_call([*git, "add", "-A"])
        subprocess.check_call([*git, "commit", "-q", "-m", message])
        pin = pin or subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return repo, pin


@pytest.mark.parametrize("residual_path", sorted(EC03_SETTLED_RESIDUAL_PATHS))
def test_ec03_residual_accounting_not_exempt_from_historical_invalidation_gate(
    residual_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "_REPIN_BASE", pin)
    # No accepted rows to re-check in the synthetic repo; the scoped path set stays the real one, except that the
    # path under test is residual again (witness not PASS), so it is not scoped.
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset({residual_path}))
    monkeypatch.setattr(
        disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS - {residual_path}
    )
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", ())
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    root = residual_path.split("/", 1)[0]
    assert disp.historical_evidence_invalidation_violations(repo) == (f"unscoped_prod_delta:{root}:{residual_path}",)


def test_ec04_r11_lkw_exact_red_to_pass_transition() -> None:
    accepted = ec03_accepted_scoped_paths()
    residual = ec03_residual_scoped_paths()
    assert EC03_LKW_POLICY_WIRING_PATH in accepted
    assert EC03_LKW_POLICY_WIRING_PATH not in residual
    lkw_batch = next(batch for batch in EC03_PROD_DELTA_BATCHES if EC03_LKW_POLICY_WIRING_PATH in batch[:-2])
    assert ec03_batch_witness(lkw_batch[-2]) == "PASS"
    assert "T-IGX-075-D.md" in lkw_batch[-2]
    assert EC03_LKW_POLICY_WIRING_PATH in _ec03_authoritative_paths()


def test_ec04_r11_lkw_path_specific_qualification_head() -> None:
    all_rows = [row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.path == EC03_LKW_POLICY_WIRING_PATH]
    # exactly one EC03-era row plus exactly one additive RP6 row, nothing else
    assert sorted(row.qualification_head_sha for row in all_rows) == sorted(
        [EC03_LKW_REPLAY_QUALIFICATION_HEAD, ECS_S2_01_RP6_QUALIFICATION_HEAD]
    )
    rows = {row.path: row for row in all_rows if row.qualification_head_sha != ECS_S2_01_RP6_QUALIFICATION_HEAD}
    assert rows.keys() == {EC03_LKW_POLICY_WIRING_PATH}
    lkw_row = rows[EC03_LKW_POLICY_WIRING_PATH]
    assert lkw_row.qualification_head_sha == EC03_LKW_REPLAY_QUALIFICATION_HEAD
    assert lkw_row.qualification_head_sha != EC03_REPLAY_QUALIFICATION_HEAD
    other_ec03 = [
        row for row in REPLAY_X_L2_SCOPED_PROD_DELTA if row.qualification_head_sha == EC03_REPLAY_QUALIFICATION_HEAD
    ]
    assert all(row.path != EC03_LKW_POLICY_WIRING_PATH for row in other_ec03)


def test_ec04_r11_lkw_rejects_stale_ec03_head_for_path_in_prod_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, pin = _synthetic_delta_repo(tmp_path, EC03_LKW_POLICY_WIRING_PATH)
    stale_row = disp.ProdDeltaDisposition(
        path=EC03_LKW_POLICY_WIRING_PATH,
        disposition="EC04-DELTA-02 OD-EC-02-02 A; witness=PASS",
        regression_evidence=EC03_LKW_POLICY_WIRING_PATH,
        qualification_head_sha=EC03_REPLAY_QUALIFICATION_HEAD,
    )
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (stale_row,))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({EC03_LKW_POLICY_WIRING_PATH}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    assert disp.scoped_prod_delta_disposition_violations(repo) == (
        f"wrong_qualification_head:{EC03_LKW_POLICY_WIRING_PATH}",
    )


@pytest.mark.parametrize("residual_path", sorted(EC03_SETTLED_RESIDUAL_PATHS))
@pytest.mark.parametrize(
    "borrowed_head",
    [
        pytest.param(EC03_REPLAY_QUALIFICATION_HEAD, id="stale"),
        pytest.param(EC03_LKW_REPLAY_QUALIFICATION_HEAD, id="cross-path"),
        pytest.param(disp.REPLAY_X_L2_QUALIFICATION_HEAD, id="unauthorized"),
    ],
)
def test_ec08_residual_path_cannot_be_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residual_path: str, borrowed_head: str
) -> None:
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    row = disp.ProdDeltaDisposition(
        path=residual_path,
        disposition="witness=PASS",
        regression_evidence=residual_path,
        qualification_head_sha=borrowed_head,
    )
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    # Control: the path is residual again (witness not PASS); scoping it must be rejected.
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset({residual_path}))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({residual_path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    assert f"unauthorized_residual_scoped:{residual_path}" in disp.scoped_prod_delta_disposition_violations(repo)


def test_ec03_settled_residual_head_is_path_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = sorted(EC03_SETTLED_RESIDUAL_PATHS)[0]
    repo, pin = _synthetic_delta_repo(tmp_path, path)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    for head, expected in (
        (EC03_RESIDUAL_SETTLEMENT_HEAD, ()),
        (EC03_REPLAY_QUALIFICATION_HEAD, (f"wrong_qualification_head:{path}",)),
    ):
        row = disp.ProdDeltaDisposition(path, "witness=PASS", path, head)
        monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
        assert disp.scoped_prod_delta_disposition_violations(repo) == expected
    other = "intergrax/skills/resolver.py"
    (tmp_path / "o").mkdir()
    repo2, pin2 = _synthetic_delta_repo(tmp_path / "o", other)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin2)
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({other}))
    row = disp.ProdDeltaDisposition(other, "witness=PASS", other, EC03_RESIDUAL_SETTLEMENT_HEAD)
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
    assert disp.scoped_prod_delta_disposition_violations(repo2) == (f"wrong_qualification_head:{other}",)


@pytest.mark.parametrize("residual_path", sorted(EC03_SETTLED_RESIDUAL_PATHS))
@pytest.mark.parametrize(
    ("head", "wrong"),
    [
        pytest.param(EC03_RESIDUAL_SETTLEMENT_HEAD, False, id="settlement-head"),
        pytest.param(ECS_S2_01_RP5_QUALIFICATION_HEAD, False, id="rp5-head"),
        pytest.param(ECS_S2_01_RP7_QUALIFICATION_HEAD, True, id="rp7-head-is-not-authorized-for-a-settled-path"),
        pytest.param(EC03_REPLAY_QUALIFICATION_HEAD, True, id="stale-ec03-head"),
        pytest.param(EC03_LKW_REPLAY_QUALIFICATION_HEAD, True, id="cross-path-lkw-head"),
        pytest.param(disp.REPLAY_X_L2_QUALIFICATION_HEAD, True, id="unauthorized-head"),
    ],
)
def test_ecs_s2_01_f5_gate_function_judges_the_settled_residual_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residual_path: str, head: str, wrong: bool
) -> None:
    """ECS-S2-01 F5: the gate function itself (not a helper) turns red for a wrong head on a settled residual path."""
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    row = disp.ProdDeltaDisposition(residual_path, "witness=PASS", residual_path, head)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({residual_path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    expected = (f"wrong_qualification_head:{residual_path}",) if wrong else ()
    assert disp.scoped_prod_delta_disposition_violations(repo) == expected


@pytest.mark.parametrize("residual_path", sorted(EC03_SETTLED_RESIDUAL_PATHS))
@pytest.mark.parametrize(
    ("additional_head", "wrong"),
    [
        pytest.param(ECS_S2_01_RP5_QUALIFICATION_HEAD, False, id="rp5-head"),
        pytest.param(ECS_S2_01_RP6_QUALIFICATION_HEAD, True, id="rp6-head-is-not-authorized-for-a-settled-path"),
        pytest.param(EC03_REPLAY_QUALIFICATION_HEAD, True, id="stale-ec03-head"),
        pytest.param(EC03_LKW_REPLAY_QUALIFICATION_HEAD, True, id="cross-path-lkw-head"),
        pytest.param(disp.REPLAY_X_L2_QUALIFICATION_HEAD, True, id="unauthorized-head"),
    ],
)
def test_ecs_s2_01_rp6_relaxed_branch_judges_the_additional_row_of_a_settled_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residual_path: str, additional_head: str, wrong: bool
) -> None:
    """GATE_VERDICT check 4: a settled EC03 residual path that carries its settlement row plus one additional row.

    The relaxed branch of the gate admits one more head (the RP5 head) next to the settlement head. The additional
    row is judged on its own: any other head, including the RP6 head, turns the gate red for exactly that path,
    while the settlement row alone stays green.
    """
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    settlement = disp.ProdDeltaDisposition(residual_path, "witness=PASS", residual_path, EC03_RESIDUAL_SETTLEMENT_HEAD)
    additional = disp.ProdDeltaDisposition(residual_path, "later change", residual_path, additional_head)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({residual_path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (settlement,))
    assert disp.scoped_prod_delta_disposition_violations(repo) == ()
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (settlement, additional))
    expected = (f"wrong_qualification_head:{residual_path}",) if wrong else ()
    assert disp.scoped_prod_delta_disposition_violations(repo) == expected


@pytest.mark.parametrize(
    ("residual_path", "additional_head", "wrong"),
    [
        pytest.param(AFS_W7_SETTLED_LAB_ROUTER_PATH, AFS_W7_SETTLED_LAB_ROUTER_HEAD, False, id="exact-path-and-head"),
        *(
            pytest.param(path, AFS_W7_SETTLED_LAB_ROUTER_HEAD, True, id=f"other-settled-path:{path}")
            for path in sorted(EC03_SETTLED_RESIDUAL_PATHS - {AFS_W7_SETTLED_LAB_ROUTER_PATH})
        ),
        *(
            pytest.param(AFS_W7_SETTLED_LAB_ROUTER_PATH, head, True, id=f"other-head:{head[:10]}")
            for head in sorted(
                (AFS_W7_CLOSURE_QUALIFICATION_HEADS - {AFS_W7_SETTLED_LAB_ROUTER_HEAD})
                | {ECS_S2_01_RP6_QUALIFICATION_HEAD, ECS_S2_01_RP7_QUALIFICATION_HEAD, "0" * 40}
            )
        ),
    ],
)
def test_afs_w7_05_settled_lab_router_head_is_path_and_head_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residual_path: str, additional_head: str, wrong: bool
) -> None:
    """AFS-W7-05: the one later head of a settled path admits exactly that path at exactly that commit."""
    assert AFS_W7_SETTLED_LAB_ROUTER_PATH in EC03_SETTLED_RESIDUAL_PATHS
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    row = disp.ProdDeltaDisposition(residual_path, "later change", residual_path, additional_head)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({residual_path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    expected = (f"wrong_qualification_head:{residual_path}",) if wrong else ()
    assert disp.scoped_prod_delta_disposition_violations(repo) == expected


@pytest.mark.parametrize(
    ("residual_path", "additional_head", "wrong"),
    [
        *(
            pytest.param(path, AFS_W7_SETTLED_DEBT03_HEAD, False, id=f"exact-path-and-head:{path}")
            for path in sorted(AFS_W7_SETTLED_DEBT03_PATHS)
        ),
        *(
            pytest.param(path, AFS_W7_SETTLED_DEBT03_HEAD, True, id=f"other-settled-path:{path}")
            for path in sorted(EC03_SETTLED_RESIDUAL_PATHS - AFS_W7_SETTLED_DEBT03_PATHS)
        ),
        *(
            pytest.param(path, head, True, id=f"other-head:{head[:10]}:{path}")
            for path in sorted(AFS_W7_SETTLED_DEBT03_PATHS)
            for head in sorted(
                (
                    AFS_W7_CLOSURE_QUALIFICATION_HEADS
                    | AFS_W7_P233_QUALIFICATION_HEADS
                    | AFS_W7_FINAL_PKG_QUALIFICATION_HEADS
                    | {ECS_S2_01_RP6_QUALIFICATION_HEAD, ECS_S2_01_RP7_QUALIFICATION_HEAD, "0" * 40}
                )
                - {AFS_W7_SETTLED_DEBT03_HEAD, ECS_S2_01_RP5_QUALIFICATION_HEAD}
            )
        ),
    ],
)
def test_afs_w7_05_settled_debt03_head_is_path_and_head_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residual_path: str, additional_head: str, wrong: bool
) -> None:
    """AFS-W7-05: the DEBT03 head admits exactly the two settled paths it changed, at exactly that commit."""
    assert AFS_W7_SETTLED_DEBT03_PATHS <= EC03_SETTLED_RESIDUAL_PATHS
    assert len(AFS_W7_SETTLED_DEBT03_PATHS) == 2
    repo, pin = _synthetic_delta_repo(tmp_path, residual_path)
    row = disp.ProdDeltaDisposition(residual_path, "later change", residual_path, additional_head)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", (row,))
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({residual_path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    expected = (f"wrong_qualification_head:{residual_path}",) if wrong else ()
    assert disp.scoped_prod_delta_disposition_violations(repo) == expected


@pytest.mark.parametrize(
    ("era_present", "additional_head", "expected"),
    [
        pytest.param(True, ECS_S2_01_RP6_QUALIFICATION_HEAD, (), id="era-row-plus-rp6-row"),
        pytest.param(True, EC03_RESIDUAL_SETTLEMENT_HEAD, ("wrong_qualification_head",), id="wrong-head-on-lkw-path"),
        pytest.param(True, ECS_S2_01_RP5_QUALIFICATION_HEAD, ("wrong_qualification_head",), id="rp5-head-on-lkw-path"),
        pytest.param(False, ECS_S2_01_RP6_QUALIFICATION_HEAD, ("missing_era_row",), id="era-row-missing"),
    ],
)
def test_ecs_s2_01_rp6_lkw_path_keeps_its_era_row_and_allows_one_additive_rp6_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, era_present: bool, additional_head: str, expected: tuple[str, ...]
) -> None:
    """RP6 negative: the LKW path needs its LKW-head row; the RP6 head is the only additional head it may carry."""
    path = EC03_LKW_POLICY_WIRING_PATH
    repo, pin = _synthetic_delta_repo(tmp_path, path)
    era = disp.ProdDeltaDisposition(path, "witness=PASS", path, EC03_LKW_REPLAY_QUALIFICATION_HEAD)
    extra = disp.ProdDeltaDisposition(path, "later change", path, additional_head)
    rows = (era, extra) if era_present else (extra,)
    monkeypatch.setattr(disp, "_DUP_X_PIN", pin)
    monkeypatch.setattr(disp, "ec03_residual_scoped_paths", lambda: frozenset())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS", frozenset({path}))
    monkeypatch.setattr(disp, "scoped_regression_evidence_violations", lambda *_args: ())
    monkeypatch.setattr(disp, "REPLAY_X_L2_SCOPED_PROD_DELTA", rows)
    violations = disp.scoped_prod_delta_disposition_violations(repo)
    if expected == ("missing_era_row",):
        # the gate function cannot see a missing era row; the era-row check of this file does
        assert violations == ()
        assert "missing_era_rows" in _ec03_era_row_violations(rows, frozenset({path}))
    else:
        assert violations == tuple(f"{e}:{path}" for e in expected)


def test_ecs_s2_01_rp7_additive_row_does_not_hide_a_broken_or_missing_ec03_era_row() -> None:
    """RP7 negative: the RP7 head is additive for an EC03 path (task_row_lease.py); the era row is still checked."""
    path = "intergrax/queueing/providers/document_store/task_row_lease.py"
    rp7_rows = tuple(
        r for r in REPLAY_X_L2_SCOPED_PROD_DELTA if r.qualification_head_sha == ECS_S2_01_RP7_QUALIFICATION_HEAD
    )
    assert any(r.path == path for r in rp7_rows)
    real_era = tuple(r for r in _EC03_ERA_ROWS if r.path == path)
    assert real_era
    assert not any(r.qualification_head_sha == ECS_S2_01_RP7_QUALIFICATION_HEAD for r in _EC03_ERA_ROWS)
    # with the era row dropped the RP7 row alone must not satisfy the check
    assert "missing_era_rows" in _ec03_era_row_violations(rp7_rows, frozenset({path}))
    # a broken era row (not witness=PASS) is reported although the RP7 row exists
    broken = tuple(
        ProdDeltaDisposition(r.path, "later change", r.regression_evidence, r.qualification_head_sha) for r in real_era
    )
    assert _ec03_era_row_violations(broken, frozenset({path}))
