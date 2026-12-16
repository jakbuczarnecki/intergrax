# AFS-W4E-01 stability record (required checks before enforcement)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4E-01, requirement "stability before enforcement"; section 1.8; decision AF-SPEC-C3).

FCS = `65f08e048a41fc78ae0e9bc3f969b2e45c50318d`, tree `8d3bd3a568aea8cd579918cd96302e0aad62db04` (`git rev-parse 65f08e048^{tree}`). The FCS candidate commit `ad40e36bd` has the same tree. G2 = `bcb445293091656b47c22d6589b23398c0c23666`. Range `bcb445293..65f08e048`: 13 commits, 4 on the first-parent line (`b22aec1d8`, `1a7f39ca9`, `034ec5a03`, `65f08e048`). Data collected 2026-12-16 with `gh run list` / `gh run view`.

## 1. Required checks

Required checks of the merge policy (`governance/merge_policy/protected_paths.yaml`, `required_checks`): `Regression gate / ci-smoke` and `boundary-gates / boundary-gates`. `governance-fast` is informational by the same policy and is checkpoint verification (section 1.8), not a per-publication required check.

## 2. Run whose tested tree equals the FCS tree

| Required check | Event | Run / job | Head SHA | Result |
| --- | --- | --- | --- | --- |
| `Regression gate / ci-smoke` | push (development) | 49859254992 / 153639272956 | `65f08e048` | success |
| `Regression gate / ci-smoke` | pull_request (PR #2128 sync run) | 49859272057 / 153639331649 | `65f08e048` | success |
| `boundary-gates / boundary-gates` | push (development) | 49859254888 / 153639272011 | `65f08e048` | success |
| `boundary-gates / boundary-gates` | pull_request | 49859272199 / 153639331725 | `65f08e048` | success |

Run 49859389148 (`ci full @ 65f08e048`, workflow_dispatch) is green and is the full quality gate for FCS; its `ci-smoke` job is `skipped` by design (the full profile runs the shards), so it is not cited as the `ci-smoke` run. Other runs on the FCS SHA, all success: held-path-freeze (push, pull_request), enterprise-debt-register (push, pull_request), arch-freeze-manifest-drift (push, pull_request), Enterprise audit (pull_request). No run at this SHA is red or cancelled. Decision B5 (a development to `main` pull_request run at the FCS tree) was not needed: the development runs above already test the FCS tree.

## 3. Red results between G2 and FCS

Listing: `gh run list --branch development --workflow "Regression gate"` and `--workflow "boundary-gates"` (100 most recent each), plus `gh run list --branch development --limit 200` filtered to runs created at or after the G2 push run (2026-12-16T13:08Z) with a conclusion other than success.

- `Regression gate / ci-smoke`: runs after G2 (49804157496 dispatch at G2, 49827804316 at `b22aec1d8`, 49847114362 at `1a7f39ca9`, 49855521317 at `034ec5a03`, plus the two FCS runs): every `ci-smoke` job is success (the G2 dispatch run is the full profile, ci-smoke skipped). Red count: 0.
- `boundary-gates / boundary-gates`: every push and pull_request run from G2 to FCS (49804002053, 49804019703, 49827778305, 49827803980, 49847094986, 49847114398, 49855495753, 49855521392, plus FCS) is success. Red count: 0.
- Reds before G2 that are outside the range and are not classified here: Regression gate push 49792489120 (`33649cfa8`) and pull_request 49794796311 (`6379f3016`), both on the G2 candidates of the earlier re-pin (R1/R2), superseded by G2 `bcb445293`.
- The only non-success run on `development` at or after G2: `Enterprise audit nightly (ENT-AUDIT-X)` (schedule) 49812229973 at `bcb445293`, job `ent-audit-nightly` failure: `Status: BLOCKED exit_code=1`, `Checks executed/skipped/planned: 91/0/91`, `Checks failed (executed): 0`. It is not a required check of either layer and is not a result of `ci-smoke` or `boundary-gates`. It also failed on every nightly since 2026-12-09 (runs 48340382682 to 49662789813, listed by `gh run list --workflow`), so it is deterministic, not flaky. This record does not assign it an I-8 class and does not claim it green; it is an observation for the audit register owner (the class decision belongs to the known-red register, `KNOWN_RED_REGISTER.md`, which has no row for the nightly BLOCKED status).

Result: required-check reds between G2 and FCS = 0, unclassified = 0, non-deterministic = 0. Stability criterion of AFS-W4E-01 met for `ci-smoke` and `boundary-gates`.

## 4. Limits

- Stability here is shown by the tested-tree runs of section 2 and the absence of reds in section 3; it is not a count of runs.
- `governance-fast` is out of scope (informational, checkpoint verification).
- Nothing here is called LIVE (section 1.8).
