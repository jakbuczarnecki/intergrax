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
