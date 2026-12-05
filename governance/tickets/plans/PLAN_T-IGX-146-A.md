# PLAN T-IGX-146-A - File Exchange acceptance tolerates foreign CI-only changes with a green gate

Base: `development` @ 9b061ff77. Branch: `igx/t-igx-146-a-accept-foreign-ci`.
Security-control change (File Exchange acceptance verdict): needs Operator approval, a delegate signature from a
separate session and an independent audit before merge. The implementing session never certifies its own work.

## Evidence: why acceptance almost never reaches ACCEPTED today (2026-12-05)

| Control | Current behaviour | Effect |
|---------|-------------------|--------|
| `scripts/governance/file_exchange_accept.py` `reconcile` | evidence set E = candidate + every commit on `candidate..P` whose cumulative diff vs the candidate touches no protected path; protected = Product write paths + Verified (or derived) product paths + CI-defining paths (`tests/`, `.github/`, `pyproject.toml`, `uv.lock`, any `conftest.py`, `scripts/{ci,docs,gates,governance,maintenance,qualification,release}/`); P not in E -> `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT` (OPEN) | Any foreign merge on `development` after the candidate that touches e.g. `tests/` makes the verdict OPEN for good. |
| Parallel delivery | Four roadmaps merge into `development` in parallel; merge freezes are rejected by the Operator | Almost every File Exchange cycle sees a foreign CI change before the REPORT lands. EC-0012 was voided by PR #916 (touched `tests/`). |

## Change

A foreign change after the candidate that touches only CI-defining paths no longer voids acceptance when all hold:

- **(a)** it touches none of the SPEC `Product write paths`;
- **(b)** it touches none of the Verified product paths (or, without that field, the product paths derived from the
  candidate's diff against the Product baseline);
- **(c)** it touches no File Exchange trust anchor: any CI-defining path with a path component containing
  `file_exchange` or `file-exchange` (`scripts/governance/file_exchange_accept.py`, `check_file_exchange.py`,
  `file_exchange_contract.py`, `file_exchange_publication_admission.py`, their tests and fixtures,
  `.github/workflows/file-exchange.yml`). `coordination/README.md` and the File Exchange spec docs are not protected
  today (coordination-only changes never void; docs are outside the protected set), so this ticket leaves them as is;
- **(d)** the push Regression gate is green on the evaluated commit.

Rules (a)-(c) are evaluated on the cumulative diff `candidate..P` (the same diff the current rule uses). Every name
must be either unprotected or CI-defining; a single product, write-path or trust-anchor name keeps today's verdict
(`PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`). With an empty protected set (REPORT_ONLY SPEC whose candidate changed
no product path and has no Verified field) the coordination-only rule stays unchanged: nothing is tolerated.

### How (d) is proven offline

The checker already proves CI with GitHub Actions run records: `gh run list --commit <sha>` per evidence commit (or
`--runs-json` with the same records), only `push` runs (`workflow_dispatch` with `--allow-dispatch`), latest run per
workflow by `(updatedAt, databaseId)`, a newer failure than the latest success counts as failed. This ticket reuses
exactly that (`load_runs` + `workflow_state`), no new input:

- Gate witnesses W = P plus every commit on `candidate..P` (ancestry path) whose diff to P touches no protected path,
  i.e. a commit with exactly P's product and CI-defining content (only coordination or other unprotected files
  differ). This is needed because the Regression gate push trigger skips Markdown-only pushes, so the gate usually
  ran on the foreign merge just before the REPORT, not on P.
- The runs for W are loaded with the evidence runs. `workflow_state(runs, W, "Regression gate")` must be `SUCCESS`
  (latest push run on W green, no newer failure). The evaluated commit is the run's `headSha`.
- If it is green, W joins E. The existing Regression gate evaluation on E is unchanged, including the same-tree rule:
  a failed, pending or cancelled latest run on the candidate's coordination-equivalent set cannot be hidden by a
  success on W (RECOVERY as today).
- If it is not green (missing, pending, cancelled, failed or failure newer than success), the verdict is OPEN with
  `FOREIGN_CI_CHANGE_GATE_NOT_GREEN:Regression gate`. It is never RECOVERY: a red gate after a foreign change does not
  contradict the REPORT.

### Auditor visibility

Output field `foreign_ci` (JSON) with `paths` (tolerated CI-defining paths), `commits`
(`git log candidate..P -- <paths>`, the commits that introduced them), `gate_witnesses` and `gate` (run id, sha,
state, url). CLI line `FOREIGN_CI_ONLY: commits=... paths=... gate=... run=... sha=...`. ACCEPTED adds the reason
`FOREIGN_CI_ONLY_TOLERATED`.

### Unchanged

`spec_commit` and `tree` receipt checks, executor/verifier distinctness and witnesses (contract validation), the
first-parent P rule (T-IGX-960-A), the File Exchange workflow on P, `pull_request` runs never counting, post-gate
settlement, every existing assertion. `protected_paths` keeps its result; it is split into `product_paths` +
CI-defining set without behaviour change.

## Security rationale

- Product code that the verifier accepted is still pinned: any change to write paths or Verified/derived product paths
  voids exactly as today.
- The verifier cannot be weakened through the tolerance: File Exchange trust anchors (checker, reconciler, contract,
  their tests and fixtures, the File Exchange workflow) are excluded from it.
- A foreign CI change can make tests stricter or looser. Requiring a green push Regression gate on a commit with P's
  exact product + CI content proves the accepted product passes the CI that is now on `development`, which is at
  least as strong as the candidate-only evidence for the same product tree.
- Foreign CI changes land on `development` through their own reviewed PRs and gates; this ticket does not change who
  may merge them.

## Steps

1. `scripts/governance/file_exchange_accept.py`: `product_paths`, `is_trust_anchor`, `foreign_ci_only`; in
   `reconcile` compute the tolerance, gate witnesses, gate state, `foreign_ci` output and CLI line; module docstring.
2. `tests/unit/governance/test_file_exchange_accept.py`: adjust only `test_ci_defining_paths_are_always_protected` and
   `test_ci_script_paths_are_protected` (they asserted that a CI-only foreign change voids with
   `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`; now the same fixture, without a gate run on P's CI content, stays
   OPEN with `FOREIGN_CI_CHANGE_GATE_NOT_GREEN` and P is still not evidence).
3. New `tests/unit/governance/test_file_exchange_accept_foreign_ci.py`.

## Write set

`scripts/governance/file_exchange_accept.py`, `tests/unit/governance/test_file_exchange_accept.py`,
`tests/unit/governance/test_file_exchange_accept_foreign_ci.py`, this ticket and plan.

## Test contract

- One CI-defining path class per case tolerated with a green gate on a witness: `tests/`, `.github/`, `pyproject.toml`,
  `uv.lock`, `conftest.py`, `scripts/{ci,docs,gates,governance,maintenance,qualification,release}/` -> ACCEPTED,
  `foreign_ci` lists the path, the introducing commit and the gate run.
- Green gate on P itself counts.
- Trust anchors (reconciler, checker, contract, their tests/fixtures, File Exchange workflow) -> still
  `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT` with a green gate.
- Verified product path inside the CI set, Verified directory covering it, mixed CI + product change, derived product
  path, write path inside the CI set -> still void.
- Empty protected set -> coordination-only rule unchanged.
- Gate failed, cancelled, pending, missing, newer failure than success on witnesses -> OPEN, never ACCEPTED.
- Gate on a commit with other CI content (candidate PR branch head) does not count.
- Candidate failure not hidden by a witness success -> RECOVERY.
- Receipt `spec_commit` mismatch still RECOVERY while tolerated.
- Default loader fetches runs for the gate witnesses.
- Command: `uv run pytest tests/unit/governance/test_file_exchange_accept.py
  tests/unit/governance/test_file_exchange_accept_foreign_ci.py -q`; `uv run ruff check` on touched files;
  `uv run python -m scripts.governance.igx_gov ticket`.

## Risks

- **Gate definition changed by the foreign change.** A foreign PR could weaken `.github/workflows/unit-tests.yml` or
  `scripts/ci/` and make the gate trivially green. Mitigation: those PRs are reviewed and gated on their own; the
  `foreign_ci` output names them for the auditor. Option for the Operator: also treat the Regression gate workflow
  and `scripts/ci/run_regression_gate_ci.py` as trust anchors (fewer tolerated cycles).
- **`scripts/governance/` is broad.** Non-File-Exchange governance scripts become tolerable. Trust anchors are matched
  by name; a File Exchange helper without `file_exchange`/`file-exchange` in its path would not be an anchor.
- **Gate witnesses on a side branch.** Only commits on the ancestry path `candidate..P` are witnesses; when the foreign
  change is not a descendant of the candidate, only P can witness and the result stays OPEN until a gate runs there.
- **Cost.** One extra `git diff` per commit on `candidate..P` when the tolerance applies, plus `gh run list` for the
  witnesses.
