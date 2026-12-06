# Operator mandates (T-IGX-177-A)

A mandate is an authorization record for routine product packages: approved requirements, scope, permitted paths
and operations, a budget reference and a validity window. It never carries orchestration (sessions, roles, steps).
The single interpretation is `scripts/governance/mandate.py`.

This directory is Operator-merge-only (`governance/merge_policy/protected_paths.yaml`). A mandate counts only as read
at `origin/development` (CI: the trusted ref of `verify_ticket_approvals --since`), never from a working tree or a PR
head. Honest limit: agents and the Operator share one GitHub token, so this is a repository-process control, not
proof of identity.

## Fields (`governance/mandates/M-<NNN>.yaml`, schema `intergrax.mandate.v1`; unknown or missing key = error)

| Field | Meaning |
|-------|---------|
| `schema` | `intergrax.mandate.v1` |
| `id` | `M-NNN`, equal to the file stem |
| `requirements` | non-empty list of `{path, version}`: approved product requirement documents |
| `product_scope` | non-empty text |
| `allowed_paths` | non-empty list of repo prefixes ending `/` or fnmatch globs |
| `excluded_paths` | list (may be empty); an excluded match always wins |
| `operations` | non-empty subset of `implement`, `test`, `push`, `open_pr`, `guarded_merge` |
| `budget` | `{policy: <path to the shared resource policy>, limits: <text or null>}` |
| `valid_from`, `valid_until` | `YYYY-MM-DD`, from <= until (inclusive) |
| `authorization` | `{by: Operator, decided_at: <ISO 8601 with offset>, statement: <text>}` |

A ticket under a mandate carries exactly one `Mandate: governance/mandates/M-NNN.yaml` line, an `Implementer
session:` line, a post-plan `## Lifecycle state`, a `## Write set` and a `## Review`; never an `Approved:` line.

## Example (illustration only, not a mandate)

```yaml
schema: intergrax.mandate.v1
id: M-001
requirements:
  - path: docs/product/requirements.md
    version: "1.0"
product_scope: Routine packages of the sample application.
allowed_paths:
  - applications/sample/
  - tests/unit/sample/
excluded_paths: []
operations: [implement, test, push, open_pr, guarded_merge]
budget:
  policy: docs/path/to/shared_resource_policy.md
  limits: null
valid_from: "2027-01-01"
valid_until: "2027-03-31"
authorization:
  by: Operator
  decided_at: "2026-12-20T10:00:00+01:00"
  statement: Routine sample-application packages may be implemented and merged through igx_gov merge.
```
