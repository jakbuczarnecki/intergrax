# PLAN T-IGX-052-I — Post-freeze held-path guard (FRZ-FRZ-10)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-052-I. **Lifecycle schedule (canonical):** technical implementation of guard scripts and required CI integration **completed before G2**; **W5** activates the existing mechanism; **W8** verifies operation. Do not activate before W5. Do not defer creation of held-path scripts to the post-G2 period.

## Purpose

FRZ-FRZ-10 (`RED_FIRST_LATER_WAVE`). Held-path guard compares protected paths against an approved G2 freeze pin using exact Git tree identity, not working-tree-only state.

## Architectural contract

After activation:

| Situation | Result |
|---|---|
| Protected path unchanged vs pin | allowed |
| Protected path changed without valid exception | denied |
| Protected path added without valid exception | denied |
| Protected path deleted without valid exception | denied |
| Malformed pin or missing required authority | denied |
| Valid exact-scope exception | allowed per canonical exception policy only |

Guard must not auto-refresh freeze baseline or use its own output as exception authority.

## Write set — current authorized scope (preparation only)

| Path | Intent |
|---|---|
| `governance/tickets/plans/PLAN_T-IGX-052-I.md` | This plan (pre-G2) |

Held-path protected scope is defined by RW-PLAN and applicable IIAC material governance paths — not invented in this plan.

## Planned write set (requires separate approval before implementation; must land before G2)

| Path | Marker |
|---|---|
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | NT-FRZ-10-1 |
| Held-path guard script, JSON schema, CI wiring | Implementation + CI integration before G2; **activation** W5; **verification** W8 |

Unauthorized until explicit write-set amendment: new gate script paths, JSON schema, `.github/` workflow edits, `governance/qualification/**` freeze pin mutations.

## Negative test NT-FRZ-10-1 (planned)

Canonical negative test file listed above; not authored until implementation authority.

## Verification (post-approval, W5+)

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`
- Policy gate integration per T-B7-PFP-ACTIVATE / T-B7-PFP-VERIFY tickets

Implementation, activation, and verification remain separated: this wave does not activate the guard or generate an unauthorized G2 pin.

## Amendment A1 - held-path guard write set (DRAFT - NOT APPROVED)

This section adds write authority only after its own digest is approved. It replaces, for the items listed here, the "Current authorized scope" and "Unauthorized until explicit write-set amendment" text above. The architectural contract table above is unchanged. This section itself activates nothing and sets no ladder rung or FRZ status. It is written with the recommended defaults of A1.9; approving its digest accepts those defaults, and any other answer changes this section and gives a new digest.

### A1.1 Allocation with the K3 work (option F2-A)

One guard implementation, owned by this ticket. The K3 work adds only the held-path set and the CI wiring. This moves the "CI wiring" item of the planned write set above to `T-IGX-115-B` (K3-F, question Q3). Order (serialized):

| Step | Owner | Content |
|---|---|---|
| 1 | K3 docs ticket (K3-E draft) | policy rebaseline and the exception-record format of A1.5 |
| 2 | `T-IGX-115-A` (K3-A) | `scripts/governance/held_paths.py`: the one V6.3 held-path definition |
| 3 | this ticket | guard, record schema, inactive record, NT-FRZ-10-1 |
| 4 | `T-IGX-115-B` (K3-F, reduced) | `.github/workflows/held-path-freeze.yml` only |
| 5 | `G2` recording | docs commit that sets the record `ACTIVE`, phase `FREEZE_HOLD` (Q1) |
| 6 | W5 `T-B7-PFP-ACTIVATE` | docs commit that moves the record to phase `POST_FREEZE` |
| 7 | W8 `T-B7-PFP-VERIFY` | independent re-check |

Steps 1-4 land before `G2`. The CI integration required by this plan is delivered by step 4; this ticket is not complete before step 4 is on `development`. Step 4 changes no guard logic.

### A1.2 Write set

| Path | State | Intent |
|---|---|---|
| `scripts/governance/verify_held_path_freeze.py` | new | the guard (library function and CLI) |
| `scripts/governance/held_path_freeze.v1.schema.json` | new | JSON Schema of the freeze record; under `scripts/`, so held from `G2` |
| `docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json` | new | freeze record, created with `status: INACTIVE`, no SHA, empty history and exceptions |
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | new | NT-FRZ-10-1 and the cases of A1.6 |
| `governance/tickets/T-IGX-052-I.md` | edit | digest, approval line, lifecycle, evidence |
| `governance/tickets/plans/PLAN_T-IGX-052-I.md` | edit | this amendment |

Out of the write set: `.github/**`, `held_paths.py`, `iiac_common.py`, `iiac_activation_gate.py` and every other IIAC material path (imports only), the ENT-AUDIT manifest (the guard is not a registered ENT check, PD2-03), `pyproject.toml`, `uv.lock`, the SHA ladder, shared ledger files (request R1 below).

Request R1 to the shared-ledger writer L-03 (branch `af-l03-ledger`): in `docs/project/maintainers/qualification/arch_freeze_program/rw_plan.v1.json`, entry `T-IGX-052-I`, replace the candidate write set (the test only) with the paths of this table, record the A1.1 dependencies, and regenerate the files derived from it. This ticket edits none of those files.

### A1.3 Data outside held paths

The guard code and schema are frozen from `G2`. Everything that changes after `G2` is data in the record under `docs/`.

- Record fields: `schema_version`, `status` (`INACTIVE` | `ACTIVE`), `phase` (`FREEZE_HOLD` | `POST_FREEZE`, only when `ACTIVE`), `g2_sha` (null when `INACTIVE`), `history` (append-only activation entries, each naming an existing file under an `operator_decisions/` directory), `exceptions`.
- When `ACTIVE`, `g2_sha` must be a full 40-hex SHA, equal to the `G2` row of `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md`, and an ancestor of the checked head.
- Tamper rule from the record's git history: after one commit with `ACTIVE`, a return to `INACTIVE`, a removed history entry, or a changed `g2_sha` without a new appended entry is denied. This checks form only; authority is a review check.

### A1.4 Behaviour

- CLI: `python -m scripts.governance.verify_held_path_freeze --repo-root <dir> --head <rev>`. The record is read from the committed tree of `<rev>` at its canonical path. Held paths come from `held_paths.py` (step 2); a missing or empty set is a configuration error, never a pass. The library function takes the set as an argument.
- `--rehearsal-record <file>` reads the record from a local file and skips only the ladder and history checks. A rehearsal never exits 0: held changes give 1, no held change gives 3. The CI workflow does not pass this option, and a test asserts that it cannot produce exit 0.
- Comparison: committed trees only. For both `g2_sha` and head, list `(path, mode, object id)` of the held paths with `git ls-tree -r -z --full-tree`, then compare the maps. This detects add, change, delete, mode change and a move out of a held path. The working tree and the index are not read.
- Exit codes: 0 allowed (or inactive, with a printed notice); 1 held change without a valid exception, each changed path printed; 2 missing or malformed record or schema, missing held set, unknown or non-ancestor SHA, ladder mismatch, shallow history, any git error; 3 rehearsal without a held change.
- The guard writes no file, never refreshes the pin, and never accepts its own output as authority.

### A1.5 Exception policy

- `FREEZE_HOLD`: no exception is honoured. A needed held change is an escalation and, if accepted, a new `G2`.
- `POST_FREEZE`: an exception record has `id`, `paths` (exact file paths, no globs or directories), per path the expected resulting object id (or `deleted`), change class A, B or C (default C), ADR, review, approval, recertification and base SHA. Referenced files must exist at head. Every changed held path must be covered with a matching result; any further change to the same path is denied.
- The prose format is owned by the policy rebaseline (step 1). A difference between that format and this list is resolved before step 3 starts; if it changes this section, the new digest goes to the Operator.

### A1.6 Tests (synthetic repositories under the pytest temporary directory)

Red-first (NT-FRZ-10-1), assertion-level. Node `test_nt_frz_10_1_held_change_without_exception_is_denied` runs the CLI as a subprocess on a synthetic repository (active record, changed held path, no exception) and asserts `returncode == 1` and the changed path in stdout. First commit on the ticket branch: the test plus a stub `verify_held_path_freeze.py` that only prints a notice and exits 0; the node must fail on `assert 0 == 1`. An import or collection error is not accepted as red. A later commit implements the guard and the same node passes.

Further cases: added, deleted, mode change, move out of a held path; edit of the IIAC protocol document only; each held prefix; docs, `tests/` and `governance/tickets/` changes pass; uncommitted change ignored; inactive; malformed record; ladder mismatch; non-ancestor; git failure; empty held set; deactivation; silent re-pin; valid exception; exception with wrong result id, wrong path, missing referenced file; exception ignored in `FREEZE_HOLD`; rehearsal never exits 0; record and repository byte-identical after a run.

Verification (one command per step, from the worktree root; create `.tmp/proof/T-IGX-052-I/a1/` first; record every exit code in the ticket).

Red, at the stub commit (expected exit 1):

```powershell
uv run pytest "tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_nt_frz_10_1_held_change_without_exception_is_denied" -q > .tmp/proof/T-IGX-052-I/a1/red.txt
```

All tests, at the implementation commit (expected exit 0):

```powershell
uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q > .tmp/proof/T-IGX-052-I/a1/green.txt
```

Static check:

```powershell
uv run ruff check scripts/governance/verify_held_path_freeze.py tests/unit/governance/test_pfp_post_freeze_policy_gate.py > .tmp/proof/T-IGX-052-I/a1/ruff.txt
```

Real tree with the committed inactive record (expected exit 0):

```powershell
uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD > .tmp/proof/T-IGX-052-I/a1/inactive.txt
```

Rehearsal (expected exit 1 with the changed paths listed). First write `.tmp/proof/T-IGX-052-I/a1/rehearsal_record.json` with `status` `ACTIVE`, `phase` `FREEZE_HOLD`, `g2_sha` `7960ae7f6c82da60ca9acdc0ceebf63810002a42` (the `AUDIT_BASELINE_2` rung, used only as an older commit, not as `G2`), empty `history` and `exceptions`, and the `schema_version` of the schema; then:

```powershell
uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD --rehearsal-record .tmp/proof/T-IGX-052-I/a1/rehearsal_record.json > .tmp/proof/T-IGX-052-I/a1/rehearsal.txt
```

An independent reviewer who did not implement the guard checks the result before closure.

### A1.7 Acceptance

All tests pass; `red.txt` shows the assertion failure at the stub commit; the inactive run exits 0; the rehearsal exits 1; no diff outside A1.2; the committed record stays `INACTIVE`.

### A1.8 Dependencies and limits

- Steps 1 and 2 on `development`; the existing predecessor of this ticket (T-IGX-043-H) unchanged.
- On a direct push, CI detects only after the fact. Making the workflow a required check is an Operator GitHub setting and is not part of this ticket.

### A1.9 Open questions (Operator)

| ID | Question | Recommended default (assumed by this section) | Other answer and its effect |
|---|---|---|---|
| Q1 | Activate the guard at `G2` or at W5? MEP-AF2 Appendix V6.3 holds the paths from `G2`; the text above says "Do not activate before W5". | `G2`: phase `FREEZE_HOLD` in the `G2` recording step; W5 `T-B7-PFP-ACTIVATE` switches to `POST_FREEZE`. For `FREEZE_HOLD` only, this replaces the sentence "Do not activate before W5". | W5 only: step 5 is removed, and held changes between `G2` and W5 are not blocked by this guard. |
| Q2 | Ticket split of the K3 work (steps 1, 2 and 4). | Separate tickets, each with its own plan and digest: the K3-E docs ticket (step 1, no id yet), `T-IGX-115-A` (K3-A: `held_paths.py`, step 2) and `T-IGX-115-B` (K3-F: workflow, step 4, after this ticket); step 3 does not start before steps 1 and 2 are on `development`. Per the revised orchestrator ruling the guard (step 3) stays in this ticket; `T-IGX-115-A` holds only `held_paths.py`. | Fold `held_paths.py` and the exception format into this ticket: wider write set. |
| Q3 | The planned write set above gives "CI wiring" to this ticket. Move it to K3-F (option F2-A)? | Yes: `T-IGX-115-B` adds only the workflow; this ticket is not complete before that workflow is on `development`. | No: add `.github/workflows/held-path-freeze.yml` to A1.2 and drop step 4. |
