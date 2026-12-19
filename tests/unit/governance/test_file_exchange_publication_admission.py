"""Contract tests: runtime-neutral publication admission SSOT (no adapter semantics)."""

from __future__ import annotations

import ast
from pathlib import Path

from intergrax.utils.attribute_access import optional as optional_attr

ROOT = Path(__file__).resolve().parents[3]
ADMISSION = ROOT / "scripts/governance/file_exchange_publication_admission.py"
CHECKER = ROOT / "scripts/governance/check_file_exchange.py"


def test_admission_module_has_no_runtime_vendor_imports():
    tree = ast.parse(ADMISSION.read_text(encoding="utf-8"))
    roots = {
        (node.module or "").split(".")[0] if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0]
        for node in ast.walk(tree)
        for alias in (optional_attr(node, "names", None) or [None])
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    forbidden = {"cursor", "claude", "anthropic", "openai", "codex"}
    assert not roots & forbidden


def test_checker_delegates_trusted_admission_to_ssot():
    text = CHECKER.read_text(encoding="utf-8")
    assert "file_exchange_publication_admission" in text
    assert "trusted_product_publication_admission_error" in text
    assert "def load_trusted_checker_module" not in text


def test_admission_fails_closed_without_t13_at_range_base(tmp_path):
    import subprocess

    from scripts.governance import file_exchange_publication_admission as fpa

    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.check_call(["git", "-C", str(repo), "init", "-q", "-b", "development"])
    subprocess.check_call(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "--allow-empty",
            "-q",
            "-m",
            "base",
        ],
    )
    base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.check_call(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "--allow-empty",
            "-q",
            "-m",
            "tip",
        ],
    )
    tip_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    err = fpa.trusted_product_publication_admission_error(repo, base_sha, tip_sha)
    assert err == fpa.LACKS_ENFORCEMENT
