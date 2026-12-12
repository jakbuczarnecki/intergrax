# PLAN T-IGX-124-A — Install qdrant-client for the enterprise audit CI

## 0. Basis

- Operator request in chat, 2026-12-04: "CI is failing on the PR. Find out why, fix it, and push."
- Job `ent-audit-fast` fails on `ENT-A-PRD-01` (`scripts/gates/check_application_production_gates.py`) on `development` and open pull requests. For dispute_sim, legal, local_workspace and research, `wire_application_environment` fails with "Qdrant integration requires qdrant-client", so health is 0.89 and the applications are not production ready.
- Cause: the workflow sync step installs only the `dev-ci` extra; `qdrant-client` is in `dev-ci-rag` (and `vector-qdrant`).

## 1. Change

- `.github/workflows/enterprise-audit.yml`, job running the FAST audit CLI: `uv sync --frozen --extra dev-ci --extra dev-ci-rag`.
- `.github/workflows/enterprise-audit-nightly.yml` sync step: same, for parity.
- The path-independent PR gate job (two unit tests only) keeps `--extra dev-ci`.
- `package_gate_integration_profile()` guarded-posture branch binds `embedding_provider` to the lab default slug `ollama` (binds without network), so gate wiring no longer falls back to `INTERGRAX_EMBEDDING_PROVIDER`. Unit test asserts the binding.
- Known residual: PRD-01 then fails on memory provider admission (`sqlite.user_profile`, `qualification_evidence_missing`) in STRICT/PRODUCT; deferred to a separate memory-qualification ticket. Admission is not relaxed.
- No change to `pyproject.toml` or `uv.lock`; `--frozen` sync with both extras works against the existing lock.

## 2. Write set

- `.github/workflows/enterprise-audit.yml`
- `.github/workflows/enterprise-audit-nightly.yml`
- `intergrax/applications/_shared/package_wiring.py`
- `tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py`
- `governance/tickets/T-IGX-124-A.md`
- `governance/tickets/plans/PLAN_T-IGX-124-A.md`

## 3. Test contract

- `uv sync --frozen --extra dev-ci --extra dev-ci-rag` succeeds locally.
- `uv run pytest tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py tests/unit/governance/test_claude_surface_unchanged.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.
- CI job `ent-audit-fast`: qdrant and embedding errors gone; PRD-01 stays red on the memory residual until the memory-qualification ticket lands.

## 4. Out of scope

Memory provider qualification evidence; other product code, `pyproject.toml`, `uv.lock`, the gate script, other jobs and triggers.
