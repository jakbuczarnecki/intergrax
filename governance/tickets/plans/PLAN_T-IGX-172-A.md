# PLAN T-IGX-172-A - Historical Ref-trailer evidence for exactly six commits

Base: `development` @ 4c497f5c5daeb9f384ed720b4f8e814ed7a9d762. Source: EXEC-ENV decision wave 1, D-2 option A
(`governance/tickets/plans/PLAN_T-IGX-170-A.md`). The Operator approved the recommendations on 2026-12-06; for D-2
that records his judgement that an exact-SHA evidence list (every other commit stays strict) is not CI weakening.
No history rewrite, no `.github/` change, no ruleset or GitHub setting change, no skip environment variable.

## Step-0 facts (at 4c497f5c5)

- PR #866 (`development` -> `main`) job `ticket-governance` fails in step "Commit Ref gate (CI mode)":
  `verify_commit_ticket_refs.py --ci --mode range --rev-range "origin/main..HEAD"`
  (`.github/workflows/ticket-governance.yml`). Failing run: Actions run 47638092374, job 146045854538, head
  `4c497f5c5daeb9f384ed720b4f8e814ed7a9d762` (created 2026-12-06T10:22:25Z).
- The gate reports exactly six commits. Four have no valid `Ref:` line; two carry
  `Ref: governance/tickets/T-IGX-046-I.md`, which is not a tracked ticket at HEAD (CI-mode check):

| # | Full SHA | Author date | Subject | Gate error |
|---|---|---|---|---|
| 1 | ab45c6d15ff15a1c197ee6668ca58ffd66b722a1 | 2026-12-01T17:36:43+01:00 | Integrate File Exchange v1.4.1 runtime and report publication correction | missing or invalid Ref line |
| 2 | 5ef37c42f60050fa8ee83435ec52bc9b58afbac1 | 2026-11-24T18:24:16+01:00 | Enable canonical missing-seam reporting on the seam ledger. | Ref to untracked T-IGX-046-I |
| 3 | 8d8276c998d2fbe00f4c438997f016acff7f560e | 2026-11-24T18:15:10+01:00 | Correct closed-world tier classification and seam ledger gates on train. | Ref to untracked T-IGX-046-I |
| 4 | 5a4ad47cc07f5f8284970ad8ebf9ab2be511c604 | 2026-11-24T11:51:25+01:00 | fix(cursor): retain legacy guard invariants and harden candidate validation | missing or invalid Ref line |
| 5 | 3bf51b1b1b99763273b9f0d29cd991add6ade878 | 2026-11-24T11:50:25+01:00 | fix(cursor): allow scoped draft publication for direct execution | missing or invalid Ref line |
| 6 | 3f225b62699ac3897dec6e019cd5daad072c00eb | 2026-11-24T08:17:05Z | Bump pytest from 8.4.2 to 9.0.3 | missing or invalid Ref line |

- The gate has no exemption mechanism; the skip variable is ignored in `--ci` mode
  (`verify_commit_ticket_refs.py` `main`).
- Trusted-ref pattern to follow: `scripts/governance/verify_ticket_approvals.py` `--since` reads
  `governance/tickets/legacy_approval_exceptions.json` from `origin/development` when it is an ancestor of (or
  equal to) HEAD, else from the merge-base; never from the PR head.
- Implementation step 0: re-run the gate in CI mode over `origin/main..origin/development` and confirm the same six
  SHAs; any difference -> ESCALATION before writing the list. Also confirm `origin/development` resolves in the
  `ticket-governance` checkout (`fetch-depth: 0`); if it does not, ESCALATION (a `.github/` change is out of scope).

## Design

1. Evidence file `governance/tickets/historical_ref_evidence.json`: schema
   `intergrax.historical_ref_evidence.v1`, kind `historical_ref_evidence`, a purpose text stating it is evidence
   only and grants no authority (agent merge never reads it), the decision reference (EXEC-ENV wave 1 D-2), and
   exactly six entries, one per row above: `sha` (40 lowercase hex), `subject`, `author_date`, `gate_error`.
2. `scripts/governance/verify_commit_ticket_refs.py`: load the list from a trusted ref only: `origin/development`
   when it is an ancestor of or equal to HEAD, else `merge-base(<range base>, HEAD)`; read with `git show
   <trusted>:<path>`, never from the working tree or the PR head. A missing file at the trusted ref means an empty
   list. An entry is valid only when `sha` matches `^[0-9a-f]{40}$` exactly; a prefix, a range (`..`), a wildcard or
   any other form makes the whole file invalid, which is an error in `--ci` mode (fail-closed). During
   `verify_range`, a commit whose full SHA equals a listed SHA is skipped for both checks (Ref presence and tracked
   ticket) and printed as `[INFO] historical Ref evidence: <sha>`; every other commit stays strict. Default (non
   `--ci`) behaviour is unchanged apart from the same exact-SHA skip.
3. Tests `tests/unit/governance/test_ticket_ref_historical_evidence.py` (temporary git repositories, no network):
   - a listed SHA without `Ref:` passes;
   - an unlisted SHA without `Ref:` fails;
   - a list present only at the PR head (absent from the trusted ref) is ignored, so the commit fails;
   - a list entry with a short prefix or a range (`a..b`) is rejected (error in `--ci` mode).

## Write set

- `scripts/governance/verify_commit_ticket_refs.py`
- `governance/tickets/historical_ref_evidence.json`
- `tests/unit/governance/test_ticket_ref_historical_evidence.py`
- `governance/tickets/T-IGX-172-A.md` (lifecycle, checkpoint)

## Tests (light only)

- `uv run pytest tests/unit/governance/test_ticket_ref_historical_evidence.py tests/unit/governance/test_ticket_ref_ci_mode.py tests/unit/governance/test_dcp_commit_ticket_refs.py -q`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`
- After the Operator merge: re-run `ticket-governance` on PR #866 and record the run id in the ticket (DoD-4).

## Acceptance

- An independent audit by a separate session (neither implementer nor reviewer) reports PASS on the PR head before
  the Operator merge.
- The PR is Operator-merged (protected and default-deny paths: `scripts/`, `tests/unit/governance/`,
  `governance/tickets/historical_ref_evidence.json`).
- PR #866 `ticket-governance` green on rerun with no history rewrite.

## Out of scope

Product paths, `.github/`, `governance/dcp-commit-ref-config.yaml`, rulesets and GitHub settings, any SHA other than
the six above, rewriting or amending history.
