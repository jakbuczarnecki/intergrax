# AFS-W4E-01 stability record, g6 round (required checks before enforcement)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4E-01, requirement "stability before enforcement"; sections 1.8 and 1.8a rule 2; decision AF-SPEC-C3). Previous round: `AFS_W4E_01_STABILITY_RECORD.md`.

FCS = `913a48767b831106ba84594455a070e24cbcb7ce`, tree `55ff9de11849401c798f527cef47b72244f52226` (record: `AFS_W4_04_FCS_G6_RECORD.md`). G2 = `ac333eac83a428f0db1f986fe63234cfb826320f`. Range G2..FCS: 14 commits, 3 on the first-parent line (`1a692da773`, `4e90347ce6`, `913a48767b`). Data collected with `gh run list` / `gh run view`. This record states no PASS for AFS-W4E-01, AFS-W4E-03 or AFS-W4E-04.

## 1. Required checks

Required checks of the merge policy (`governance/merge_policy/protected_paths.yaml`, `required_checks`): `Regression gate / ci-smoke` and `boundary-gates / boundary-gates`. `governance-fast` is informational by the same policy and is checkpoint verification (section 1.8).

## 2. Runs whose tested tree equals the FCS tree

| Required check | Event | Run / job | Head SHA | Result |
| --- | --- | --- | --- | --- |
| `Regression gate / ci-smoke` | push (development) | 51538242622 / 159280622317 | `913a48767b` | success |
| `Regression gate / ci-smoke` | pull_request (#2304) | 51536051968 / 159273477715 | `fcadec3314` | success |
| `boundary-gates / boundary-gates` | push (development) | 51538242515 / 159280621062 | `913a48767b` | success |
| `boundary-gates / boundary-gates` | pull_request (#2304) | 51536051890 / 159273475915 | `fcadec3314` | success |

`git rev-parse fcadec3314^{tree}` = `55ff9de11849401c798f527cef47b72244f52226`, the FCS tree. The full quality gate run 51538715516 is recorded in the FCS record and is not cited as a `ci-smoke` run.

## 3. Red results between the G2 pin and FCS

Listing: `gh run list --branch development --workflow "Regression gate" --limit 40` and the same for `boundary-gates`, plus `gh run list --branch development --limit 200` filtered to runs created from 2026-12-24T06:44Z (the merge of #2299, the first `development` commit that holds G2). Neither workflow list shows a `development` run created between the G2 commit and that merge.

| `development` commit | `Regression gate` | `boundary-gates` |
| --- | --- | --- |
| `1a692da773` (merge of #2299) | push 51529389294: success (`ci-smoke` job 159251832324 success) | push 51529389273: success |
| `4e90347ce6` (merge of #2303, documentation only) | no run (workflow path filter); not counted as green | push 51533426148: success |
| `913a48767b` (FCS) | push 51538242622 and dispatch runs 51538715516, 51538726656, 51538737614, 51540408942: success | push 51538242515: success |

Every other run listed for `development` from that merge to FCS (held-path-freeze, arch-freeze-manifest-drift, enterprise-debt-register, Enterprise audit push and dispatch) is also success.

The pull_request runs of the merged heads are success for both workflows: #2299 `b0fca63afd` (51466227448, 51466227310), #2303 `2ae3f382e8` (51531962438, 51531961939), #2304 `fcadec3314` (section 2). Red and cancelled runs on the #2299 package branch at heads before G2 (for example `afa2dc63fd`, run 51454614336) are not `development` results and lie outside the range.

Red results of a required check on `development` from the G2 pin to FCS: 0. Unclassified: 0. Non-deterministic: 0.

## 4. Carry-over of the earlier trial evidence (section 1.8a rule 2)

Evidence in question: the trials of `AFS_W4E_01_ENFORCEMENT_RECORD.md` and `AFS_W4E_03_BOUNDARY_ENFORCEMENT_RECORD.md`. The delegate who writes this section did not produce it.

Inputs between the last freeze round and FCS:

```text
$ git diff --stat 026479a835588a281517cf302e390e6770b725bc 913a48767b831106ba84594455a070e24cbcb7ce -- governance/merge_policy/ .github/workflows/boundary-gates.yml .github/workflows/unit-tests.yml scripts/governance/agent_merge.py
 scripts/governance/agent_merge.py | 35 ++++++++++++++++++++++++++++++-----
 1 file changed, 30 insertions(+), 5 deletions(-)
```

That diff adds `_debt_citation` and `_debt_strings`, changes `_debt_ruled`, its comment and one import. It is the rule for when a debt register row newly cites an Operator ruling. It does not touch the required-check condition (C3), `required_checks` or the boundary gate.

The trials ran at `65f08e048`, so the same inputs were also compared from there to FCS:

- Merge policy and guard: the changes are in tier and register classification (operator decision records moved from the Operator tier to elevated; decision and debt register rules). No hunk touches `required_checks` or the C3 evaluation.
- `boundary-gates.yml`, `unit-tests.yml`, the five tier-boundary scripts and the ten PT-G01 gate test files: `git diff --stat` is empty.
- Repository rulesets, read with `gh api` (read only): `Protect main` active, no bypass actor, `updated_at` 2026-12-16T21:53:29+01:00 (the change recorded in the W4E-03 record), requires `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates`; `Protect development` has deletion and non_fast_forward only.

Other inputs that changed since `026479a835` and that the workflows load: `pyproject.toml` (one pytest marker) and `tests/conftest.py` (integration catalog isolation fixtures). Neither is read by the C3 evaluation or by the tier-boundary script that detected the seeded violation, and both required checks are green on the FCS tree (section 2). `scripts/maintenance/check_rag_catalog_poisoning_defense.py` and `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` also changed; `boundary-gates.yml` runs neither.

Result: the trials of both enforcement records carry over to FCS, because the refusal they demonstrated depends on the C3 condition, the list of required checks, the two workflows, the boundary scripts and the `main` ruleset, and none of these changed in a way that affects it.

## 5. Limits

- Stability is shown by the tested-tree runs of section 2 and the absence of reds in section 3; it is not a count of runs.
- `governance-fast` is out of scope here (informational, checkpoint verification).
- The `main` branch was not probed again; section 4 rests on the unchanged ruleset.
