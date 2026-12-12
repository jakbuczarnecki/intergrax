# CI tier map

Summary. Full description: [AGENT-OPERATING-LAYER.md, section 11](./AGENT-OPERATING-LAYER.md#11-ci-and-github).

| Tier | Mechanism |
|------|-----------|
| gate-fast | pre-push and `igx_gov prepush` with profile `fast` (environment conformance, `uv lock --check`, ruff on changed paths, import-boundary scripts) |
| smoke | CI job `ci-smoke` (workflow "Regression gate"); local `igx_gov prepush --profile smoke` |
| governance-fast | CI job `governance-fast`: runs on PRs into `main` and after a merge into `development`; not on PRs into `development`; informational for the merge guard |
| enterprise | Operator mode only: `igx_gov prepush --profile enterprise`; `workflow_dispatch` enterprise profile |
| full | Operator mode only: `igx_gov prepush --profile full`; `workflow_dispatch` full profile |

Workflow: [`.github/workflows/unit-tests.yml`](../../../../.github/workflows/unit-tests.yml).

## Required checks

| Branch | Required (ruleset) |
|--------|--------------------|
| `development` ("Protect development") | none |
| `main` ("Protect main") | its own list, including `governance-fast` |

The merge policy `required_checks` (`ci-smoke`, `boundary-gates`) is the guard's own package gate.
Other jobs that run on a PR into `development` and are red or pending still block the guarded merge (C3), except the
policy's `informational_checks`.

Default `[tool.intergrax.push_gate] profile = "fast"` in `pyproject.toml` - do not change without an Operator decision.

## Agent push flow

`igx_gov prepush` -> `git push -u origin <own-branch>` -> `gh pr create` -> required checks -> independent review ->
`igx_gov merge`.
