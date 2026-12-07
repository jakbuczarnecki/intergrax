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
| `requirements` | non-empty list of `{path, version}`: approved product requirement documents. `path` must exist at `origin/development`; `version` is the full 40-hex commit sha of the approved text, an ancestor of `origin/development` that holds `path` (free text is invalid; T-IGX-178-A) |
| `product_scope` | non-empty text |
| `allowed_paths` | non-empty list of repo prefixes ending `/` or fnmatch globs |
| `excluded_paths` | list (may be empty); an excluded match always wins |
| `operations` | non-empty subset of `implement`, `test`, `push`, `open_pr`, `guarded_merge` |
| `budget` | `{policy: <path>, limits: <text or null>}`: `policy` must exist at `origin/development`. `limits` is a process limit the agent applies and reports; no gate reads cost or token data, so it is not mechanically enforced |
| `valid_from`, `valid_until` | `YYYY-MM-DD`, from <= until (inclusive) |
| `authorization` | `{by: Operator, decided_at: <ISO 8601 with offset>, statement: <text>}` |

A ticket under a mandate carries exactly one `Mandate: governance/mandates/M-NNN.yaml` line, an `Implementer
session:` line, a post-plan `## Lifecycle state`, a `## Write set` (every item inside the mandate) and a `## Review`;
never an `Approved:`, `Delegation:` or `Delegate session:` line.

T-IGX-178-A:

- Migration: a ticket already on `origin/development` without `Mandate:` may add one and drop its legacy approval
  block when the mandate is valid at `origin/development` and covers the ticket `## Write set`. A ticket that had
  `Mandate:` there keeps exactly that line.
- Handover: a new implementer replaces `Implementer session:` and appends the previous one to a single
  `Previous implementer sessions: <id>, <id>` line (base list + base implementer, in order); no earlier implementer
  may return. Reviewer and merging session differ from every implementer session of the base and head ticket.
- History: the guarded merge squashes by default; the line `History: preserve` (exactly that) makes it a merge
  commit that keeps the PR commits. Any other `History:` value is a C1 error.

## Standing mandate M-000: standard product work (T-IGX-012-A)

`M-000.yaml` authorizes standard product work that the Operator orders in a session (a feature, defect fix, refactor,
test or documentation change of the product tiers), independent of any roadmap, domain or feature. The Operator's
order defines the goal and scope of the package; M-000 defines only paths, operations and limits. The package ticket
carries `Mandate: governance/mandates/M-000.yaml` and quotes the order (English rendering) in its `## Scope`; nothing
is published beforehand. M-000 excludes elevated (`mandate_mergeable`) and protected paths, roadmap and qualification
documents and the requirement documents of other mandates, so work that needs those stays under an individual mandate
or the Operator. A ticket that already names a mandate keeps it (the base `Mandate:` line is fixed), so M-000 never
replaces the limits of an existing mandate. Like any mandate it starts no work: only an assignment does.

## Example (illustration only, not a mandate)

```yaml
schema: intergrax.mandate.v1
id: M-001
requirements:
  - path: docs/product/requirements.md
    version: 0123456789abcdef0123456789abcdef01234567  # full sha of the approved commit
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
