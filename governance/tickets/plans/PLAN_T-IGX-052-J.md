# PLAN T-IGX-052-J — K3-E: held-path exception record format and pre-G2 policy note

Status: **FINAL FOR APPROVAL**. Not approved. Phase: **pre-G2**. Docs and one test.

## 1. Purpose

Step 1 (K3-E) of amendment A1.1 in `PLAN_T-IGX-052-I.md`: fix the prose format of the exception record of A1.5 before the `T-IGX-052-I` guard is implemented. Supports FRZ-FRZ-10; claims no row.

A1.1 step 1 is "policy rebaseline and the exception-record format of A1.5". This ticket delivers both in their smallest pre-G2 form: the format document (section 4) and one identical-purpose section in each of the two post-freeze policy documents (section 4.5). The full rebaseline of those documents (baseline SHA, contract versioning, deprecation, migration, requalification triggers, activation procedure) stays with `T-B7-PFP-ACTIVATE` (W5, MEP-AF2) and is not part of step 1 as delivered here (question Q1).

## 2. Dependencies

`T-IGX-115-A` (`scripts/governance/held_paths.py`) on `development`; it is read only. This ticket must be on `development` before the `T-IGX-052-I` guard commit. It edits no `T-IGX-052-I` file and does not change the A1.5 field list or the A1.4 exit codes, so the `T-IGX-052-I` digest is unchanged.

## 3. Write set

The first two files are **new**; the other four are edited or are the ticket pair.

```text
docs/project/maintainers/qualification/arch_freeze_program/HELD_PATH_EXCEPTION_RECORD_FORMAT.md
tests/unit/governance/test_held_path_exception_record_format.py
docs/project/maintainers/qualification/INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md
docs/project/maintainers/qualification/INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md
governance/tickets/T-IGX-052-J.md
governance/tickets/plans/PLAN_T-IGX-052-J.md
```

Out: the guard, its JSON schema, the freeze record and NT-FRZ-10-1 (`T-IGX-052-I`); the CI workflow (`T-IGX-115-B`); `scripts/**`, `.github/**`, every IIAC path, any other change in the two post-freeze policy documents, program ledgers.

## 4. Content contract (4.1-4.4: the new document; 4.5: the policy documents)

### 4.1 Place and phases

An exception record is one object in the `exceptions` array of `docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json` (created by `T-IGX-052-I`). The held set in both phases is the one of `scripts/governance/held_paths.py`; this format adds no phase-specific subset.

- `FREEZE_HOLD`: no exception is honoured. A needed held change is an escalation and, if accepted, a new `G2`.
- `POST_FREEZE`: a held change is allowed only if every changed held path is covered (4.3).

### 4.2 Fields

All fields are required. No other field is allowed, at record level or in a `paths` entry.

| Field | Value |
|---|---|
| `id` | string `HPX-` plus four digits; unique in the array |
| `paths` | non-empty array of `{"path", "result"}`; each `path` appears once in the record |
| `change_class` | `A`, `B` or `C`, as defined in `INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`; a change that cannot be classified unambiguously as A or B is written as `C` |
| `adr` | repository path of the ADR file |
| `review` | repository path of the review file |
| `approval` | repository path of the approval file |
| `recertification` | repository path of the recertification file |
| `base_sha` | full 40-character lowercase hex SHA of the commit the change was prepared from |

- `paths[].path`: exact repository-relative POSIX path of one file. No glob character (`*`, `?`, `[`, `]`), no leading `/`, no trailing `/`, no backslash, no empty, `.` or `..` segment.
- `paths[].result`: the expected resulting git object id of that path (full 40-character lowercase hex), or the string `deleted`.
- `adr`, `review`, `approval`, `recertification` use the same path form.

### 4.3 Meaning

- A record is **well formed** when it satisfies 4.2 and its `id` is unique. Shape is checked for every entry of the array in every `status` and `phase`; an entry that is not well formed makes the whole freeze record malformed (A1.4 exit 2).
- `base_sha` is checked only when `status` is `ACTIVE` and `phase` is `POST_FREEZE`, for every record, governing or not: a `base_sha` that is unknown, is not an ancestor of the checked head, or cannot be checked is exit 2 (A1.4, unknown or non-ancestor SHA, git error).
- In `POST_FREEZE` a well-formed exception is **honoured** only when all four referenced paths are regular files (mode `100644` or `100755`) in the tree of the checked head. Otherwise it covers nothing.
- For a held path the **governing exception** is the last record in array order that lists it. An earlier record never covers that path again.
- A changed held path is **covered** when its governing exception is honoured and its `result` equals the head state: the object id at head, or `deleted` when the path is absent at head. A changed held path that is not covered is denied (A1.4 exit 1).
- An exception never covers a mode change: a path present at `G2` and at head must keep its `G2` mode, and an added path must have mode `100644`. So no exception can add an executable file, a symlink or a submodule under a held path, or change a mode; such a change is an escalation.
- A rename or move is a deletion plus an addition; both paths are listed.
- An entry for a path that is not held has no effect.
- A path restored to its `G2` state is unchanged and needs no exception. Any other further change to a covered path is denied until a new record is appended for it. Existing records are not edited or removed; this is a review rule.
- The guard checks form and existence only. Whether the referenced ADR, review, approval and recertification are authoritative and cover the change is a review check.

### 4.4 Example

The document carries exactly one fenced `json` block: one well-formed record with the eight fields, class `C`, two `paths` entries (one object id, one `deleted`), both held paths, placeholder values only. It is a template and authorizes nothing.

### 4.5 Policy documents

Each of the two post-freeze policy documents gets one new section headed `## ARCH-FREEZE held-path phases and exceptions`, placed immediately before its `## Final Verdict` or `## Final verdict` heading (matched without case; the first such heading). No other line of either document changes. The section states, and nothing more:

- from `G2` the held paths of `scripts/governance/held_paths.py` are frozen in two phases, `FREEZE_HOLD` (no exception exists; escalation and a new `G2`) and `POST_FREEZE` (a held change needs an exception record), with a link to the format document;
- the `ACTIVE` status and the baseline SHA in that document's metadata belong to the Core Platform Freeze; they do not mean the held-path guard is active, and FRZ-FRZ-10 stays OPEN;
- the section activates nothing, sets no SHA and changes no existing change class or gate.

## 5. Test contract

One process at a time; pytest only behind the machine-wide pytest lock.

The test reads the new document, the two policy documents and `held_paths.is_held`. Each case that reads the new document loads it through a helper that asserts the file exists, so a missing document is an assertion failure, not a collection or fixture error. Cases:

1. the document exists and has exactly one fenced `json` block that parses to an object;
2. the example has exactly the eight field names of 4.2, and the document's field table lists the same names in the same order;
3. `id`, `change_class` and `base_sha` have the forms of 4.2;
4. each `paths` entry has exactly `path` and `result`; paths are unique, have the path form of 4.2 and satisfy `is_held`; `result` is an object id or `deleted`, and both kinds appear;
5. `adr`, `review`, `approval` and `recertification` have the path form of 4.2;
6. each policy document has exactly one section headed as in 4.5, and that section names `FREEZE_HOLD`, `POST_FREEZE`, `FRZ-FRZ-10` and the file name of the format document.

Prose rules of 4.1, 4.3 and 4.5 are checked by the reviewer, beyond what case 6 reads.

1. Red-first: commit the test alone, then run `uv run pytest tests/unit/governance/test_held_path_exception_record_format.py` (expected exit 1: assertion failures that the document and the sections are missing).
2. Green: add the document and the two sections in a later commit; same command (expected exit 0).
3. `uv run ruff check tests/unit/governance/test_held_path_exception_record_format.py` (expected exit 0)
4. `uv run python -m scripts.governance.igx_gov ticket` (expected exit 0; the known `governance-fast` red of `K3.md` is not part of this command and is reported separately if seen)

Record every exit code in the ticket.

## 6. Acceptance

The format document states 4.1 to 4.4 and each policy section states 4.5, without addition or weakening; the tests pass; the red run shows assertion failures; no diff outside section 3; FRZ-FRZ-10 stays OPEN; nothing is activated.

## 7. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | Does the section of 4.5 satisfy the pre-G2 "policy rebaseline" of A1.1 step 1, with the full rebaseline left to `T-B7-PFP-ACTIVATE` (W5)? | yes |
| Q2 | Rules added to A1.5 without changing its field list: all fields required (no schema default for class `C`); shape checked in every status and phase (exit 2); `base_sha` checked in `POST_FREEZE` (exit 2); referenced paths must be regular files; last record governs; no mode change and no new executable, symlink or submodule can ever be excepted? | yes |

## 8. Review and out of scope

Independent reviewer who did not implement. Out of scope: guard, schema, record, workflow, activation, further policy-document edits, FRZ promotion, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Commits carry `Ref: governance/tickets/T-IGX-052-J.md` and no AI-tool attribution.
