# PLAN T-IGX-960-A - File Exchange acceptance: first-parent P and protected-path evidence

Base: `development` @ 2f37d6b72. Branch: `sdd/t-igx-960` (worktree `_wt/intergrax/t960`). Companion: T-IGX-960-B.

## Goal

EC-0010 returned OPEN (`CI_MISSING:File Exchange`) because P resolved to the PR-branch commit of a merge-merged
REPORT; and every foreign non-coordination merge between candidate and REPORT yields
`PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`, so acceptance cannot complete while development moves. This batch fixes
the first and relaxes the second only where a protected path is provably untouched.

## Operator decision

- OD-140-1: "Commission implementation of all recommendations so that the last autonomy blockers are removed" (Operator,
  2026-12-04, relayed by the orchestrator session `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`); scope as commissioned:
  P first-parent; E by write set; negative controls kept and extended.

## Design (decisions to approve)

1. P: `git log -1 --first-parent --format=%H <target> -- <report>`. Squash commits are unchanged; a merge commit is the
   commit that landed on the target and carries the File Exchange push run.
2. Protected path set PS (fail-closed, evaluated on the SPEC read from the target):
   a. If the SPEC has a single-valued field `- Verified product paths: <comma list>` (repo-relative; a trailing `/`
      means a directory prefix; no `.`, `..`, absolute path, empty or `*` entry; at most one field), PS = that list
      plus `Product write paths`.
   b. Otherwise PS = `Product write paths` plus the candidate's own diff against the SPEC `Product baseline` commit
      (`git diff --name-only --no-renames baseline candidate`).
   c. If PS is empty (typical REPORT_ONLY SPEC without the new field), no relaxation: the existing coordination-only
      rule applies. The relaxed rule never widens an empty set to "everything qualifies".
2d. Always protected, whenever the set from 2a/2b is non-empty: the CI-defining paths `tests/`, `.github/`,
   `pyproject.toml`, `uv.lock`, any `conftest.py` and the script trees the Regression gate runs (`scripts/ci/`,
   `scripts/docs/`, `scripts/gates/`, `scripts/governance/`, `scripts/maintenance/`, `scripts/qualification/`,
   `scripts/release/`). Path entries are rejected when they contain `./` or `//`, start with `./` or end with `/.`
   (in addition to the earlier rules). An entry without a trailing slash also covers everything below it. `Product
   write paths` is split with `fxc.split_fields`. A missing `Product baseline` commit is invalid input (exit 1), never
   skipped. The `Verified product paths` field matches `^-[ 	]+...` (no newline spanning). All diffs run with
   `--name-only -z` (NUL-separated, so no name is ever quoted) and `--no-renames`.
3. E: a commit in `rev-list --ancestry-path candidate..P` qualifies when `git diff --name-only --no-renames candidate
   commit` contains no path in PS (a path matches an entry equal to it or under a directory-prefix entry). With PS
   empty, qualification stays "every changed path is under `coordination/`". The candidate is always in E. P not in E
   keeps `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`.
4. Unchanged: candidate must be an ancestor of P; only `push` runs count unless `--allow-dispatch`; "File Exchange"
   push run must exist on P; Regression gate runs count on E; verdict and exit codes.
4a. Failure precedence (audit fix): the equivalence set Q is the candidate plus commits whose diff against the candidate
   is `coordination/`-only (same product tree). A commit in the wider E may supply a success for Regression gate only
   when Q has no runs or the latest run of every Q commit is SUCCESS; if the latest run of any Q commit is FAILED,
   PENDING, cancelled or otherwise not green, only runs on Q count (so a green run on a foreign commit cannot hide a
   failed, re-run or cancelled run on the candidate: RECOVERY, CI_PENDING or CI_RERUN_REQUIRED as with the old checker).
5. Known consequence, not changed here: a cancelled latest run on a Q commit gives `CI_RERUN_REQUIRED` and a pending one
   `CI_PENDING`, also when a foreign commit is green; T-IGX-960-B removes the cancellation cause.
6. The new SPEC field is read only by the reconciler; `file_exchange_contract.py` is not changed, so no template or
   checker change. Existing SPECs lack the field and fall under 2b/2c.

## Write set

- `scripts/governance/file_exchange_accept.py`
- `tests/unit/governance/test_file_exchange_accept.py`
- `governance/tickets/T-IGX-960-A.md`
- `governance/tickets/plans/PLAN_T-IGX-960-A.md`

Out of scope: contract module, checker, templates, workflows, GitHub settings, product trees, published artifacts.

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Delegate (fresh) | Record the approved plan digest (strict delegate grammar). | `verify_ticket_approvals` |
| 2 | Implementer | `--first-parent` P; PS derivation; E qualification; fail-closed validation of the new field. | accept test file |
| 3 | Implementer | Tests (below). | accept test file, ruff, pyright |
| 4 | Independent auditor | Mandatory security-control audit before merge. | audit record |

## Tests (new, in the accept test file; existing ones stay)

- merge-commit REPORT: P is the merge commit, File Exchange push run on it, ACCEPTED (the EC-0010 case).
- foreign change outside PS between candidate and P: still ACCEPTED (needs PS non-empty via field).
- foreign change to a PS path (field and baseline-diff derivation): `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`.
- PS empty: foreign non-coordination change still gives PRODUCT_CHANGED (no widening).
- malformed field (`..`, absolute, `*`, empty entry, duplicate field): exit 1.
- rename touching a PS path is detected (`--no-renames`).
- the candidate FAILED, a foreign commit in E is green and newer: not ACCEPTED (RECOVERY, `CI_FAILURE`); a foreign green
  run still counts when the candidate has no FAILED run; a same-tree rerun success still supersedes a candidate failure.
- CI-defining paths (`tests/`, `.github/`, `pyproject.toml`, `uv.lock`, `sub/conftest.py`) changed by a foreign commit:
  `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`.
- candidate run pending or cancelled and a newer foreign success: not ACCEPTED; `scripts/ci/`, `scripts/governance/`,
  `scripts/gates/` changed by a foreign commit: blocked; directory entry without `/` covers children; non-ASCII names
  matched literally; `Product write paths` split by `;`;
- malformed entries `./x`, `a//b`, `a/./b`, `lib/.`, malformed `Product write paths`: exit 1; missing baseline commit: error;
  regex does not span lines.
- end-to-end with a real REPORT_ONLY SPEC (write paths NONE, candidate tree equal to baseline, no field): a foreign
  product change is OPEN (fail-closed), a foreign coordination change is ACCEPTED.
- kept controls: P not a descendant of the candidate (`CANDIDATE_NOT_ON_TARGET`), dispatch-only runs without
  `--allow-dispatch` (`CI_MISSING`), missing File Exchange push run on P (`CI_MISSING:File Exchange`),
  `pull_request` runs never count.

## Rollback

Revert the commit; behaviour returns to the T-IGX-107 reconciler.
