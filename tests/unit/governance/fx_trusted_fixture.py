"""Test-only: commit a fixture-bound trusted File Exchange checker into an isolated repository.

Production selects the 1.5 contract only from the source constant of the checker frozen at the
range base. Isolated fixture repositories cannot contain the real activation commit, so they
commit their own copy of the checker whose constant names a fixture commit. The production
trust boundary is unchanged: no environment variable or runtime switch is involved.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHECKER = "scripts/governance/check_file_exchange.py"
CONTRACT = "scripts/governance/file_exchange_contract.py"
_CONSTANT = re.compile(r"^CONTRACT_1_5_ACTIVATION: str \| None = .*$", re.M)


def contract_source(activation: str | None) -> str:
    text = (ROOT / CONTRACT).read_text(encoding="utf-8")
    value = "None" if activation is None else f'"{activation}"'
    rewritten, count = _CONSTANT.subn(f"CONTRACT_1_5_ACTIVATION: str | None = {value}", text)
    assert count == 1, "activation constant not found"
    return rewritten


def install_trusted_checker(repo: Path, activation: str | None, message: str = "trusted checker") -> str:
    """Commit checker + contract (activation rewritten) and return the new commit."""
    files = {CHECKER: (ROOT / CHECKER).read_text(encoding="utf-8"), CONTRACT: contract_source(activation)}
    for rel, body in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8", newline="\n")
        subprocess.run(["git", "-C", str(repo), "add", rel], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
