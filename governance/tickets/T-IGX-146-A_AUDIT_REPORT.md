# T-IGX-146-A - Independent audit of PR 924

- Auditor session: a new session started by orchestrator `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7` for this audit
  only. It did not plan, implement or sign T-IGX-146-A.
- Audited head: `be8d68d485b9002d45d27400cb7fcd42736ef886` (branch `igx/t-igx-146-a-accept-foreign-ci`, base
  `9b061ff77`), read in a detached worktree. The PR branch was not edited.
- Date: 2026-12-05.

## Verdict

**Re-audit at `f3e63f8a4`: PASS** (see the re-audit section at the end). The first audit at `be8d68d48` found the
following:

**FAIL (one blocking finding, small fix).** The tolerance rule (a)-(c) holds against every path trick tried, and the
old assertions are intact. But condition (d) can be satisfied by a decoy: a tolerated foreign change can add a second
workflow that is also named `Regression gate`. Its later success hides a real red Regression gate run on the same
commit, and the cycle becomes ACCEPTED (F-1). This defeats the D-2 decision (stricter variant) without touching either
anchored file.

## Checks

| # | Check | Result |
|---|-------|--------|
| 0 | Plan digest unchanged | PASS: `plan_digest.py` gives `3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083`; only `35561905e` touches the plan; `verify_plan_approval.py`: OK |
| 0 | Write set matches plan | PASS: the 5 changed files equal the plan write set |
| 0 | D-1 / D-2 implemented as approved | PASS: rule (a)-(d) and gate witnesses as planned; `REGRESSION_GATE_ANCHORS` holds `.github/workflows/unit-tests.yml` and `scripts/ci/run_regression_gate_ci.py` |
| 1 | No smuggled product or write-path change | PASS: `--no-renames` lists both sides of a rename; a product file moved into `tests/` voids (probe); `conftest.py` under a product path voids; `libx/` does not match `lib/`; deletions of anchors void. Case variants: N-2 |
| 2 | Witness with a different protected tree | PASS: a witness must have an empty protected diff to P (`_covered` incl. any `conftest.py`); a side-branch commit is not a witness (existing test). Coverage of the CI set itself: N-1 |
| 3 | Stale or foreign success | **FAIL** (F-1). Otherwise PASS: latest-wins over witnesses, a newer failure than success voids, push only (dispatch only with `--allow-dispatch`), a candidate failure is not hidden by a witness success (RECOVERY) |
| 4 | New path into ACCEPTED or RECOVERY for non-CI changes | PASS: any product or write-path name returns `None` (`foreign_ci_only`); unprotected names were already ignored before this PR; a non-green gate gives OPEN, never RECOVERY |
| 5 | Previous assertions intact | PASS: only the two named tests changed; both still assert exit 2 (OPEN) and that P is not evidence; the runner-script case still asserts `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT` |
| 6 | Trust-anchor set complete | PARTIAL: `check_file_exchange.py`, `file_exchange_contract.py`, the accept module, tests, fixtures and workflow match by name (case-insensitive). Contract docs and `coordination/README.md` were never protected (plan says so). Gate dependencies: F-2 |
| 7 | English, no AI attribution, `Ref:` trailers | PASS: all three commits carry `Ref: governance/tickets/T-IGX-146-A.md`, no tool attribution |
| T | Tests | `uv run pytest tests/unit/governance/test_file_exchange_accept.py tests/unit/governance/test_file_exchange_accept_foreign_ci.py`: 129 passed. `ruff check` and `ruff format --check`: clean. 18 auditor probes under `.tmp/` (not committed) |

## Findings

### F-1 (blocking, High) - a decoy workflow named "Regression gate" hides a red gate

`scripts/governance/file_exchange_accept.py:101` selects runs by `workflowName` only, and `:121` keeps only the latest
run per commit. Before this PR any `.github/` change after the candidate voided acceptance. Now a foreign commit
that adds, for example, `.github/workflows/decoy.yml` with `name: Regression gate` is tolerated: it is under
`.github/`, and it is not an anchor because only `unit-tests.yml` is matched exactly (`:222`).

Probe (`merged_env`, Verified `lib/`, foreign = the decoy file): candidate gate success at 08:00, the real gate on the
foreign commit **failure** at 09:00, the decoy on the same commit success at 09:30. Result:
`ACCEPTED: CI_SUCCESS,FOREIGN_CI_ONLY_TOLERATED,...`, `FOREIGN_CI_ONLY: ... paths=.github/workflows/decoy.yml
gate=SUCCESS run=3`. The real failure is older than the decoy success on the same commit, so it is treated as
superseded. The decoy does not change either anchored file, so D-2 does not stop it.

Recommendation (either one):
1. Treat every new or changed `.github/workflows/*` file whose workflow `name:` is `Regression gate` or
   `File Exchange` as a trust anchor. An offline check is possible with `git grep` at P and at the candidate.
2. Simpler: treat the whole `.github/workflows/` directory as trust anchors. Fewer cycles are tolerated, but
   workflow changes are rare compared with `tests/` changes.

Add a test with a decoy workflow file and a red real run.

### F-2 (Medium, non-blocking) - the gate's own dependencies are not anchored

The anchored runner `scripts/ci/run_regression_gate_ci.py` runs the smoke step through `scripts/ci/run_ci_smoke_pytest.py`.
It imports `scripts/ci/script_paths.py`, and it runs scripts under `scripts/maintenance/`. All of these are tolerated
(probe: `foreign_ci_only(["scripts/ci/run_ci_smoke_pytest.py"], ...)` returns the path). A foreign change that makes
`run_ci_smoke_pytest.py` exit 0 redefines the gate without touching an anchor. Commit `be8d68d48` says the gate
"cannot be redefined by the tolerated change", which is stronger than what the code does.

The plan's Risks section offered exactly the two-file anchor option, so this residual was knowingly accepted with
D-2. `tests/conftest.py` and the `pyproject.toml` pytest settings can never be anchored while `tests/` is tolerated.
Recommendation: anchor all of `scripts/ci/`, or at least `run_ci_smoke_pytest.py` and `script_paths.py`. Otherwise,
record the residual in the ticket and correct the claim in the commit text when squashing.

### N-1 (Low, existing before this PR) - CI-defining set misses gate inputs

`CI_DEFINING_PATHS` (`:171`) does not include gate inputs such as `testing_support/`, `fixtures/`,
`scripts/codemods/`, `scripts/public_adoption/` (both referenced by `scripts/ci/script_paths.py`) or
`.python-version`. A witness can differ from P in those, and foreign changes there are ignored. This rule did not
change here; it only matters more now that witnesses stand in for P. Recommendation: follow-up ticket.

### N-2 (Info, existing before this PR) - case variants

`Tests/x.py` and `LIB/a.py` are neither CI-defining nor product for `lib/` (probe), so they are ignored. This is the
same as before this PR. Linux CI treats them as different paths. A Windows checkout would conflate them, but that is
a repository hygiene issue, not a new acceptance path. File Exchange anchors match case-insensitively; the two
Regression gate anchors match exactly.

### N-3 (Info) - robustness

`:355` passes every tolerated path to `git log` on the command line. A foreign change that touches thousands of test
files can exceed the Windows command-line limit. The result is an unhandled `CalledProcessError` (fails closed, no
ACCEPTED). Optional: compute the introducing commits per commit with `git diff-tree` instead.

## Recommendation

Fix F-1 on the PR branch (implementer) with a test, then request a re-audit of the delta. Decide on F-2 at the same
time: anchor `scripts/ci/` or record the residual. N-1 to N-3 do not block.

## Re-audit at f3e63f8a4 (2026-12-05)

Same auditor session and procedure. The delta `be8d68d48..f3e63f8a4` is one commit, read in a new detached worktree.
The PR branch was not edited.

**Verdict: PASS.** F-1 and F-2 are fixed, and N-3 is fixed. N-1 is recorded in the ticket for a follow-up.

| Check | Result |
|-------|--------|
| Plan digest | PASS: `3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083`, plan file not in the delta; `verify_plan_approval.py`: OK |
| Delta scope | PASS: `file_exchange_accept.py`, the two accept test files and the ticket (`## Audit hardening`), all inside the write set |
| NUL / patch-script residue | PASS: every changed file at the new head is valid UTF-8 with 0 NUL or other control bytes and LF only; `git diff --check 9b061ff77..f3e63f8a4` is clean; the worktree is clean after checkout; no stray files in the commit |
| F-1 decoy | FIXED: `TRUST_ANCHOR_PREFIXES` (`scripts/governance/file_exchange_accept.py:239`) makes every `.github/workflows/` file an anchor. The decoy probe now gives OPEN with `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`. A renamed workflow (delete and add, `--no-renames`) and a workflow in a subfolder also void. `.github/actions/` stays tolerated; `unit-tests.yml` uses no local actions |
| F-1 path filter | PASS: `_workflow_file_ok` (`:94`): a record whose `path`/`workflowPath` is another file is ignored. `unit-tests.yml@<ref>` counts. A non-string value is rejected (probes) |
| F-2 | FIXED: all of `scripts/ci/` is an anchor (probes for `run_ci_smoke_pytest.py` and `script_paths.py`); the commit text corrects the earlier claim; the `tests/conftest.py` and `pyproject.toml` residual is recorded in the ticket |
| N-3 | FIXED: `introducing_commits` (`:264`) runs `git diff-tree` per commit, without a path list in argv; the 1200-path test passes |
| Existing assertions | PASS: the two edited tests still assert exit 2 (OPEN) and that P is not evidence; anchors now expect `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT` |
| Tests | One run of `test_file_exchange_accept.py` and `test_file_exchange_accept_foreign_ci.py` together with 21 auditor probes: 134 repository tests passed. 2 probes failed, and both were wrong expectations in the probes: `.GitHub/Workflows/x.yml` and `scripts/CI/x.py` are not CI-defining (case-sensitive), so they are ignored as unprotected. GitHub runs only `.github/workflows/`, and the Linux gate does not load `scripts/CI/`, so this is not a bypass (same as N-2). `ruff check` and `ruff format --check`: clean |

### Remaining notes (non-blocking)

- **N-4 (Low, existing before this ticket):** the default loader's `RUN_FIELDS` (`:48`) carries no workflow path. So
  `_workflow_file_ok` only takes effect with a `--runs-json` that has path data. A decoy workflow named "Regression
  gate" that was already on `development` before the candidate is part of the candidate's own CI content, and it can
  still hide a red run in the main evaluation. This ticket does not make that worse. Follow-up: add
  `workflowDatabaseId` to `RUN_FIELDS` and pin the Regression gate to the workflow id of `unit-tests.yml`, or reject
  any second workflow with that name at P.
- **N-5 (Info):** `introducing_commits` uses `rev-list candidate..P`, not `--ancestry-path`, and skips merge commits.
  It affects only the reported `commits` list, not the verdict.
