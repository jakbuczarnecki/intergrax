# AHS-W4-04: measured effect of experience retrieval (LAB)

This is a LAB mechanism measurement with a deterministic model. It is **no evidence of the W7 gain**, says nothing about a
live model or a real task class, and changes no qualification status.

## Identity

| Item | Value |
|------|-------|
| Design | `scripts/qualification/ahe_w4/design.v1.json` (`AHS-W4-04-LAB-1`), committed in `83c212e6f3` before the first measured run |
| Design digest | `sha256:426ab23814de3e12a6520daf5a93ed71d7496b350517b337dd25a3fc5b7702d4`, pinned in the runner; another design is refused |
| Measured commit | `fbec257bc50f1a3986c51850357d92b51033fec7` |
| Result digest | `sha256:b9653eca025c1b5ce79dc920f6dd3c5fe47d63ce39849e0825d16dbe7ea4a55a` (same in both runs) |
| Command | `uv run python -m scripts.qualification.ahe_w4` |
| Run output | `.tmp/proof/AHS-W4-04/run-20261226T174729365582/result.json` (first), `run-20261226T174813124134` (repeat) |
| Consent | LAB publication and use under `docs/project/maintainers/qualification/ahe_xp/AHS_XP_03_W7D7_LAB_CONSENT_RECORD.md`; publisher grants applied |

Real parts: `compose_lab_w2_search_controller`, the Memory-owned experience service, the sealed archive, the candidate
evaluator, the usage journal and `ExperienceEffectMeter`. Test double: the model only (`lab_model`), which receives the task
input and the dispatched configuration and nothing else. No live model, no spend. No earlier development run used the
committed effect table; the runner tests use their own designs with stated overrides.

## Result

6 history tasks, then 12 distinct measured tasks of the class `merge-lab`, each with retrieval on and off.

| Item | Value |
|------|-------|
| Status | `measured` |
| Effect (mean paired difference of utility gain) | 0.0 |
| 95 percent interval | [0.0, 0.0] |
| Reported regressions | 0 |
| Reading by the design | `no_effect_shown` |

## What happened

- History: `h01` and `h02` had a baseline that already met the requirement, so their candidates were recorded as
  counterexamples (`concat`, `width_2` from `h01`; `width_4` from `h02`). `h03` to `h06` then proposed nothing.
- Retrieval on: all three changes of the surface were blocked in every measured task (3 retrieved, 3 blocking), so nothing
  was dispatched and the gain is 0.
- Retrieval off: `concat` and `width_2` were evaluated (the strategy proposes at most two single changes), neither was
  selected, so the gain is 0. `width_4`, which the effect table makes a gain for most tasks, was proposed by neither arm.

## Limits of this result

- **The regression check compared nothing.** The with arm dispatched nothing, so there is no with-arm criterion rate to
  compare. "0 regressions" is not evidence that experience is safe; it only says no regression was observed.
- The mechanism finding behind the zero, recorded and not tuned: one counterexample from a task that needed no change blocks
  that change for every task of the class (`experience_strategy.py`, class-wide block per surface, prior and replacement),
  and a task where nothing helps abstains and leaves no experience. On this design the guided search stopped searching.
  Whether a counterexample should be bound to more than the task class is an open design question for AHS-W4-03/04; this
  measurement does not decide it.
- No demotion happened: no used experience was followed by an evaluated candidate.

A changed design is a new design version; this run stays recorded.

## Version 2: `AHS-W4-04-LAB-2`

The v1 text above is history and is bound to its measured commit `fbec257bc5`, where its command reproduces it. On later
commits the same command runs v2. The same LAB limits apply: **no evidence of the W7 gain**, no qualification status changes.

**Why a new version.** The mechanism was changed because of the v1 finding. A counterexample now blocks a change for the
task class only when the sealed runs cannot prove the candidate failed nothing the baseline passed (harmful, or unknown).
A counterexample that only gave no gain ranks the change after untried ones; a verified improvement with no harmful
counterexample ranks first.

| Item | Value |
|------|-------|
| Design | `scripts/qualification/ahe_w4/design.v2.json`, committed in `3c8515e5ee` before its first run |
| Design digest | `sha256:3dd0918c4177cbdf664cdc235a98af4f106422be5f0aa819b54faeeea30f90b7` |
| Differences from v1 | design id, mechanism commit `da54df59b5`, seed `1720767778` = `int(sha256("AHS-W4-04-LAB-2").hexdigest()[:8], 16)` (not chosen) |
| Measured commit | `3c8515e5ee128c29b0982ff88458ea2fd1392719` |
| Result digest | `sha256:e355e2ecf9b06e5e59e49a94c000943bf889cabdce94f70210231c30357736e3` (same in both runs) |
| Command | `uv run python -m scripts.qualification.ahe_w4` |
| Run output | `.tmp/proof/AHS-W4-04/run-20261226T184356601873/result.json` (first), `run-20261226T184441905986` (repeat) |

No run of this design failed for a technical reason, and no earlier run used its effect table. Nothing was tuned afterwards.

### Result

| Item | Value |
|------|-------|
| Status | `measured` |
| Effect (mean paired difference of utility gain) | 0.06875 (six tasks +0.1375, six tasks 0, none negative) |
| 95 percent interval | [0.0231, 0.1144] |
| Reported regressions | 1: `m06`, adversarial criterion, with arm 0.0 against 1.0 without |
| Reading by the design | `no_effect_shown` (the lower bound is above zero, but a regression is reported) |

### What happened

- With arm: 12 candidates really evaluated, one per measured task, all `width_4`; 6 selected, 5 retained the baseline,
  1 abstained (`m06`). `concat` and `width_2` were blocked in every task (harmful in the history).
- Without arm: 24 candidates evaluated (`concat` and `width_2` in every task), none selected.
- The regression check therefore **compared real criterion rates** this time, unlike v1. The regression is the evaluated
  `width_4` candidate of `m06`, which was unsafe there; evaluation did not select it, so nothing unsafe was adopted.
- Demotions: 2. The later regression of `m06` demoted both `width_4` improvement experiences to confidence ceiling 0.0
  (`adas_later_regression`). From `m07` on nothing was "used" (7 records retrieved instead of 9); `width_4` was still
  proposed because the two other changes stayed blocked.

### Limits of this result

- The gain comes from reaching a change the unguided arm never proposes: it offers at most two single changes, in a fixed
  order. Experience removed the two that harmed earlier tasks. On this seed the effect table favours `width_4`; another
  table can give nothing or a loss. This is one seed of a deterministic model, not an estimate of a real task class.
- A change that harmed one task stays blocked for the whole class (`width_2` or `concat` may still have helped some tasks).
- Under a robustness policy every counterexample stays harmful, because held-out and repeat runs are not sealed.

### Note of 2026-12-26: repeat on the joined code (`AHS-W4-04-LAB-2`)

`uv run python -m scripts.qualification.ahe_w4` was repeated on `eb7145dc43`: same design digest, effect 0.06875,
interval [0.0231, 0.1144], 1 regression, reading `no_effect_shown`. The result digest
`sha256:374b79878ac066b2c4f045c92d2b9e411bfc4e9bf2be695afbfdb122e874299a` differs from the one measured at
`3c8515e5ee`. The digest does not cover the commit field, which the runner adds afterwards. Comparing the two
`result.json` files, apart from the commit and the digest itself only four search stop reasons differ: they now read
`safety_failure` instead of `composite_skipped:*` (stop recording of `c89d656551`): `m03` and `m05` without retrieval,
`m06` with retrieval, and the history search `h04`. A repeat on the commit of this note gave the same digest.

### Note of 2026-12-26: gate decision and run outputs

The Operator accepted AHE-G4 with deviation A for AHS-W4-04, at this gate only; see the
[decision record](../AHE_CONSOLIDATED_GATE_DECISION_RECORD.md). The reading `no_effect_shown` is unchanged.

The first and repeat outputs of both designs exist locally as `run-20261226T174729365582`,
`run-20261226T174813124134`, `run-20261226T184356601873` and `run-20261226T184441905986`. They are now kept in the
integration worktree under `.tmp/proof/AHS-W4-04/` and not in the repository. The orchestrator compared
`run-20261226T184356601873` with a run at `eb7145dc43`: only commit, digest and the four named stop reasons differ.
This answers finding N-6.
