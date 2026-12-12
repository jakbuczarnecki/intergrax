# © Artur Czarnecki. All rights reserved.

"""OP-B red-first overlay of a test file that exists at the prefix with an older version."""

from __future__ import annotations

import pytest
from scripts.governance import verify_rw_plan_phase_check3 as check3

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PREFIX = "27f6eff4c87078df1b3cf720e8fbf944d5f8f595"
_PIN = "00c9832a67da464095238d7998ba831fea68f680"
# Descendant of the pin that still holds the executed test blob.
_AFTER_PIN = "93d1efd89d47b684571c366ba8c37e3e9dc16a83"
_PATH = "tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py"
_NODE = f"{_PATH}::test_nt_typ05_3_new_string_keyed_dispatch_table_fails"


def _errors(*, overlay: dict[str, str] | None) -> list[str]:
    blob = check3._git_blob_for_path_at_commit(_PIN, _PATH)
    run: dict[str, object] = {"prefix_sha": _PREFIX}
    if overlay is not None:
        run["overlay"] = {_PATH: {"test_blob_sha": blob, **overlay}}
    errors: list[str] = []
    check3._validate_op_b_test_version_integrity(
        "FRZ-TYP-05",
        {"node": _NODE, "test_blob_sha": blob, "pin_blob_sha": blob, "pin_sha": _PIN, "prefix_sha": _PREFIX},
        _NODE,
        {"prefix_runs": [run]},
        errors,
        git_validate=True,
    )
    return errors


def test_declared_overlay_of_a_modified_test_file_is_accepted() -> None:
    assert _errors(overlay={"fix_commit": _PIN}) == []


def test_modified_test_file_without_overlay_is_refused() -> None:
    assert any("does not match test file at prefix_sha" in item for item in _errors(overlay=None))


def test_overlay_blob_other_than_the_executed_test_is_refused() -> None:
    errors = _errors(overlay={"fix_commit": _PIN, "test_blob_sha": "0" * 40})

    assert any("overlay test_blob_sha mismatch" in item for item in errors)


def test_overlay_fix_commit_without_that_blob_is_refused() -> None:
    errors = _errors(overlay={"fix_commit": _PREFIX})

    assert any("overlay blob does not match test_blob_sha" in item for item in errors)


def test_overlay_fix_commit_after_the_pin_is_refused() -> None:
    errors = _errors(overlay={"fix_commit": _AFTER_PIN})

    assert any("must lie between" in item for item in errors)


def test_prefix_outside_the_history_of_the_overlay_fix_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    executed = check3._git_blob_for_path_at_commit(_PIN, _PATH)
    blobs = {_PIN: executed, _PREFIX: "a" * 40}
    monkeypatch.setattr(check3, "_git_blob_for_path_at_commit", lambda commit, _path: blobs[commit])
    monkeypatch.setattr(check3, "_git_blob_exists", lambda _sha: True)
    monkeypatch.setattr(check3, "_git_is_ancestor", lambda ancestor, descendant: ancestor == descendant)

    errors = _errors(overlay={"fix_commit": _PIN})

    assert any("must lie between" in item for item in errors)
