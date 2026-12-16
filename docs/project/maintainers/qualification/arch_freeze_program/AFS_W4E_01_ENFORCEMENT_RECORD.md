# AFS-W4E-01 enforcement record (S04)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4E-01; section 1.8; decision AF-SPEC-C3). Stability: `AFS_W4E_01_STABILITY_RECORD.md`. Prior evidence reused: `docs/project/maintainers/qualification/AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md` (ENF1, ENF12) and `AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md`.

Status: the negative and positive trials are evaluated offline on recorded pull-request rollups (section 3) and are not yet run through the full publication guard. The task is therefore **not complete**: section 4 lists what the orchestrator must still do. Nothing is called LIVE.

## 1. Required checks and enforcing layer per branch

| Branch | Enforcing layer | Required checks | Source |
| --- | --- | --- | --- |
| `development` | programmatic enforcement: the publication guard (`igx_gov merge`, condition C3, `required_checks`); no GitHub-required check (AF-SPEC-C3) | `Regression gate / ci-smoke`, `boundary-gates / boundary-gates` | `governance/merge_policy/protected_paths.yaml` at `65f08e048`; informational (never gating): `governance-fast`, `evol-x-b4-preflight`, `ent-audit-fast`, `arch-freeze-manifest-drift`, `enterprise-debt-register`, `ent-audit-pr-gate`; any other non-green check on the head still blocks (fail-closed) |
| `main` | GitHub enforcement: ruleset 'Protect main' | `ci-smoke`, `governance-fast`, `governance-policy-pin` (`boundary-gates` is added by AFS-W4E-03, not here) | read-only `gh api repos/jakbuczarnecki/intergrax/rulesets/20844442` on 2026-12-16: enforcement `active`, bypass actors `[]`, rules deletion, non_fast_forward, pull_request, required_status_checks |

Ruleset 'Protect development' (26771061), read the same way: active, no bypass actor, `refs/heads/development`, rules deletion and non_fast_forward only, no required status check, as AF-SPEC-C3 requires. Ruleset 'Protect release tags' (26765454) is unrelated. The programmatic layer binds only publications made through the guard, not a push or merge made outside it (section 1.8); it is never claimed equivalent to GitHub enforcement.

## 2. No settings change

AFS-W4E-01 needs no repository or GitHub settings change (AF-SPEC-C3: none added on `development`). Nothing was drafted or applied. The ruleset change for `main` (add `boundary-gates`) belongs to AFS-W4E-03 and is Operator-reserved.

## 3. Trials (offline C3 evaluation)

Method: `check_rollup`, the function by which the guard evaluates condition C3, applied by `.tmp/proof/afs-w4e-01/trial.py` (not committed) to `gh pr view <n> --json number,headRefOid,baseRefName,statusCheckRollup`, with the policy file at `65f08e048`. This proves the C3 rule only; the other guard conditions are not evaluated.

| Trial | Input | Exit | C3 result | Log SHA-256 |
| --- | --- | ---: | --- | --- |
| Negative, real | PR #1550 head `e38cdecc0` (W2-11 probe; `ci-smoke` and `boundary-gates` FAILURE) | 1 | 2 errors: both required checks FAILURE; refused | `e7ca31b47b809f35c6a6e798881f9ca03169692b7bb540c5a4b2f945a3c0ff42` (`neg_1550.log`) |
| Negative, synthetic | PR #2128 rollup with `Regression gate / ci-smoke` edited to FAILURE | 1 | 1 error; refused | `b574eb9dad97c1b548fe6682cbe76e0e032a9b3858a2038acd14a1390d7efdf3` (`neg_syn.log`) |
| Positive | PR #2128 head `ad40e36bd` (green; record and ticket changes, no product code), both required checks SUCCESS | 0 | 0 errors; accepted | `a9b2bc0780315d1ad6365480773ae3769e853eaf20d49074442b42d24c11b2a0` (`pos.log`) |

Input digests: `pr1550.json` `27a199b83cd2c1b2cf1d75bc914550b987f790eb75c8151d139a9ce4495ca473`, `pr2128.json` `a377a07967097cb859e75c5e6614f825cb766556eaa9829a36c30f55f629fd96`, `trial.py` `a65001ca56d4df34a02c8d76d9be8874e69d1d7f07b2ac4f0721a74dc302fe26`. Real publication evidence: PR #2128 was published into `development` through the guard on the same rollup. The synthetic negative is a mutation of a real input and is not a PR.

## 4. Open: what the orchestrator must run

A sub-agent may not run the guard, so these are not done:

1. Guard dry-run, positive: `igx_gov merge --dry-run` on a real green docs-only PR (for example the PR that carries this record, once its required checks are green): expect exit 0 with all gates passing.
2. Guard dry-run, negative: the orchestrator needs a PR with a red required check. Reuse PR #1550 only if it is still open and its head is unchanged (`e38cdecc0`; the guard compares against the current policy and base, which has moved), otherwise push a throwaway branch `afs-w4e-01/neg-probe` from `development` adding `tests/unit/contracts/test_afs_w4e_01_probe.py` with one test that raises `AssertionError`, open a draft PR, wait for `ci-smoke` to turn FAILURE, run `igx_gov merge --dry-run` (expect exit 2, C3 error naming `Regression gate / ci-smoke`), then close the PR and delete the branch without merging.
3. Record both outputs and exit codes in an addendum to this record (command, exit code, log digest), then mark AFS-W4E-01 complete. If the guard dry-run is judged to repeat the ENF1 proof (W2-11 section 2, which already records the orchestrator's guard refusal of #1550), the orchestrator may decide the offline C3 trials plus ENF1 suffice; that is the orchestrator's call, not this record's.

## 5. Trial results (guarded publication)

The orchestrator ran the publication guard in dry-run mode (`publish-run --pr <n> --sha <sha> --dry-run`). Logs are under `.tmp/proof/w4e01/` in the main checkout (not committed), cited by SHA-256. These results are the trial evidence; the offline C3 evaluation of section 3 stays as supporting material, and the open items of section 4 are closed by this section.

| Trial | Pull request | Head SHA | Result | Log SHA-256 |
| --- | --- | --- | --- | --- |
| Positive | #2130 (this record, docs only) | `1a55bc8eb433902300b5815c87469ad66be2e449` | accepted | `b0d506a67ef8a3eb104ec8b554c663c907094809c8bc1ff3f43728ef9c24cea7` (`trial-pos-2130b.log`) |
| Negative | #2133 (draft; branch `afs-w4e-01/neg-probe`, one failing `ci_smoke` test) | `f14aefe7d` | refused, exit 2 | `6165e2cb048315fed2a73d6f7c5881f61278c69f63fa25405463099c26827240` |

**Positive.** `publish-run --pr 2130 --sha 1a55bc8eb433902300b5815c87469ad66be2e449 --dry-run` printed `[OK] PR 2130 (ordinary, tier ordinary) passes C1-C8 at 1a55bc8eb...` and `[DRY-RUN] would run: gh pr merge 2130 ...`. The green docs-only pull request is accepted.

**Negative.** `publish-run --dry-run` on draft PR #2133 exited 2 with `[FAIL] C3: check 'Regression gate / ci-smoke' is FAILURE on the head and not expected-red`, plus C6 (draft, mergeStateStatus UNSTABLE) and C3 `boundary-gates` PENDING, then `[BLOCKED] PR 2133: not merged`. The pull request with a red required check is refused at publication. #2133 was closed unmerged and its branch deleted; the probe was never merged.

**Observation (no effect on the result).** The guard's merge method is squash, while the Operator merges with `--merge`. This does not change the enforcement result; it is noted only.

**Acceptance (AFS-W4E-01).** Negative trial: refused, met. Positive trial: accepted, met. Stability record (`AFS_W4E_01_STABILITY_RECORD.md`): complete. Scope remains programmatic enforcement on `development`; nothing here is called LIVE (section 1.8), and no settings change was made.
