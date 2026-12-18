# AFS-W6-08 ENT-AUDIT run record (light run)

Executor record, not an independent verdict. Engine: `scripts/enterprise_audit/run_enterprise_audit.py` (AFS-W3G-08).

- Command: `uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode CHANGED-SINCE --since-sha 38db01540ecb797108ae6d9a054f23205f96f675 --output-dir .tmp/proof/afs-w6-08/run2`
- Current SHA: `18f8c0f3993c1473d2ff387123200807d3988619`; baseline: `38db01540ecb797108ae6d9a054f23205f96f675` (diff is docs, IIAC evidence and the baseline JSON only).
- Result: status BLOCKED, exit 1, coverage PARTIAL, certifying run yes, 31 planned / 31 executed / 0 skipped, 2 failed, 618 s. Output in `run/` (`enterprise_audit_report.json` sha256 `317da7ed9cbfc1471fed5e2e03af792ef7b422bcde5daf1a2d71076b7472a1fa`).
- Failures, both environmental in this fresh worktree venv (optional dependency absent), not product regressions on the diff:
  - `ENT-A-PRD-01` (`check_application_production_gates.py`): `dispute_sim` wire fails with "Qdrant integration requires qdrant-client".
  - `VBN-REACHABILITY` (`tests/qualification/ebh_5/test_ebh_5_behavioral_package_c_v2.py`): `RuntimeError: mandatory dependency 'duckdb' missing`.
- Not repaired here (ACCEPTANCE FIRST, no new vendors or dependencies). Proposed DF row (next id DF-034): ENT-AUDIT CHANGED-SINCE run is red in a default `uv run` environment without the qdrant-client and duckdb extras; the W5-11 baseline ran where they were present. A clean verdict needs a rerun in the CI `enterprise` profile or an environment with those extras.
- A first attempt hit the 540 s timeout (exit 124) during venv build and produced no report.
- Consequence: this run does not by itself support a green ENT-AUDIT claim at HEAD. The accepted baseline remains the W5-11 independent audit at 38db01540.
