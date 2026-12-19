# T-IGX-124-A — CI: install qdrant-client for the enterprise audit jobs

## Scope

CI workflow plus the package-gate integration profile. Job `ent-audit-fast` fails `ENT-A-PRD-01` because the sync step installs only the `dev-ci` extra and `qdrant-client` is missing; add `--extra dev-ci-rag` to the audit sync steps, and bind the gate-only profile's embedding provider explicitly so wiring does not need `INTERGRAX_EMBEDDING_PROVIDER`. Canonical plan: [`plans/PLAN_T-IGX-124-A.md`](plans/PLAN_T-IGX-124-A.md).

Write set:

- `.github/workflows/enterprise-audit.yml`
- `.github/workflows/enterprise-audit-nightly.yml`
- `intergrax/applications/_shared/package_wiring.py`
- `tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py`
- `governance/tickets/T-IGX-124-A.md`
- `governance/tickets/plans/PLAN_T-IGX-124-A.md`

## Plan digest

Plan digest: b1d868e49b606e9bea1a2f64223783d0109d19aad8c0051f20688185df85deff

Plan: governance/tickets/plans/PLAN_T-IGX-124-A.md

## Test contract

- `uv sync --frozen --extra dev-ci --extra dev-ci-rag` succeeds.
- `uv run pytest tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py tests/unit/governance/test_claude_surface_unchanged.py`.
- `uv run python -m scripts.governance.igx_gov ticket`.
- CI job `ent-audit-fast`: qdrant and embedding errors gone.

## Residual

- ENT-A-PRD-01 stays red: memory provider admission fails for `sqlite.user_profile` (`qualification_evidence_missing`, STRICT/PRODUCT) for dispute_sim, legal, local_workspace and research. Deferred to a separate memory-qualification ticket (not created here); admission is not relaxed.

## Out of scope

Memory provider qualification evidence; other product code, `pyproject.toml`, `uv.lock`, the gate script, other jobs and triggers.

## Approved

Approved: Operator in chat, 2026-12-04 (request: "CI is failing on the PR. Find out why, fix it, and push.").

## Lifecycle state

plan_approved
