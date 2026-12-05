# Held-path exception record format

Ticket: `T-IGX-052-J` (K3-E, step 1 of amendment A1.1 in [`PLAN_T-IGX-052-I.md`](../../../../../governance/tickets/plans/PLAN_T-IGX-052-I.md)). Supports FRZ-FRZ-10; claims no row. "A1.4" below is that amendment's guard behaviour.

## Place and phases

An exception record is one object in the `exceptions` array of `docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json` (created by `T-IGX-052-I`). The held set in both phases is the one of [`scripts/governance/held_paths.py`](../../../../../scripts/governance/held_paths.py); this format adds no phase-specific subset.

- `FREEZE_HOLD`: no exception is honoured. A needed held change is an escalation and, if accepted, a new `G2`.
- `POST_FREEZE`: a held change is allowed only if every changed held path is covered (see Meaning).

## Fields

All fields are required. No other field is allowed, at record level or in a `paths` entry.

| Field | Value |
|---|---|
| `id` | string `HPX-` plus four digits; unique in the array |
| `paths` | non-empty array of `{"path", "result"}`; each `path` appears once in the record |
| `change_class` | `A`, `B` or `C`, as defined in [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](../INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md); a change that cannot be classified unambiguously as A or B is written as `C` |
| `adr` | repository path of the ADR file |
| `review` | repository path of the review file |
| `approval` | repository path of the approval file |
| `recertification` | repository path of the recertification file |
| `base_sha` | full 40-character lowercase hex SHA of the commit the change was prepared from |

- `paths[].path`: exact repository-relative POSIX path of one file. No glob character (`*`, `?`, `[`, `]`), no leading `/`, no trailing `/`, no backslash, no empty, `.` or `..` segment.
- `paths[].result`: the expected resulting git object id of that path (full 40-character lowercase hex), or the string `deleted`.
- `adr`, `review`, `approval`, `recertification` use the same path form.

## Meaning

- A record is **well formed** when it satisfies the field rules above and its `id` is unique. Shape is checked for every entry of the array in every `status` and `phase`; an entry that is not well formed makes the whole freeze record malformed (A1.4 exit 2).
- `base_sha` is checked only when `status` is `ACTIVE` and `phase` is `POST_FREEZE`, for every record, governing or not: a `base_sha` that is unknown, is not an ancestor of the checked head, or cannot be checked is exit 2 (A1.4, unknown or non-ancestor SHA, git error).
- In `POST_FREEZE` a well-formed exception is **honoured** only when all four referenced paths are regular files (mode `100644` or `100755`) in the tree of the checked head. Otherwise it covers nothing.
- For a held path the **governing exception** is the last record in array order that lists it. An earlier record never covers that path again.
- A changed held path is **covered** when its governing exception is honoured and its `result` equals the head state: the object id at head, or `deleted` when the path is absent at head. A changed held path that is not covered is denied (A1.4 exit 1).
- An exception never covers a mode change: a path present at `G2` and at head must keep its `G2` mode, and an added path must have mode `100644`. So no exception can add an executable file, a symlink or a submodule under a held path, or change a mode; such a change is an escalation.
- A rename or move is a deletion plus an addition; both paths are listed.
- An entry for a path that is not held has no effect.
- A path restored to its `G2` state is unchanged and needs no exception. Any other further change to a covered path is denied until a new record is appended for it. Existing records are not edited or removed; this is a review rule.
- The guard checks form and existence only. Whether the referenced ADR, review, approval and recertification are authoritative and cover the change is a review check.

## Example

This is a template with placeholder values. It authorizes nothing.

```json
{
  "id": "HPX-0000",
  "paths": [
    {"path": "intergrax/placeholder_changed.py", "result": "0000000000000000000000000000000000000000"},
    {"path": "scripts/placeholder_removed.py", "result": "deleted"}
  ],
  "change_class": "C",
  "adr": "docs/placeholder/adr.md",
  "review": "docs/placeholder/review.md",
  "approval": "docs/placeholder/approval.md",
  "recertification": "docs/placeholder/recertification.md",
  "base_sha": "0000000000000000000000000000000000000000"
}
```
