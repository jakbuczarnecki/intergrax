# AFS-W4-04 FCS product-freeze confirmation record (g6 round)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4-04; checkpoint contract section 1.8; pin conditions section 1.8a rule 3, OD-AF-51).

FCS = `913a48767b831106ba84594455a070e24cbcb7ce` (merge commit of pull request #2304 on `development`), tree `55ff9de11849401c798f527cef47b72244f52226`. G2 = `ac333eac83a428f0db1f986fe63234cfb826320f`; RB-2 phase 1 (P1) = `ecae3ff92e969a63870ce9e362105e6d0fa900a4`; R = `f91e0e77f16e701f24d9f50bfd02b0ed4fe8bfda`. `git merge-base --is-ancestor <sha> 913a48767b831106ba84594455a070e24cbcb7ce` exited 0 for G2, P1 and R. `git diff --name-only <G2> <R>` lists 24 files, all under `docs/project/`. The outputs below were taken with HEAD at FCS.

## IIAC activation (requirement: IN_FORCE, exit 0)

```text
$ uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force
IIAC policy activation: IN_FORCE @ IIAC-2026-11-05.1 from ecae3ff92e969a63870ce9e362105e6d0fa900a4
IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_CERTIFIED
exit 0
```

## Held paths equal G2

```text
$ uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head 913a48767b831106ba84594455a070e24cbcb7ce
FREEZE_HOLD: 0 held path(s) changed since ac333eac83a428f0db1f986fe63234cfb826320f, 0 without a valid exception
exit 0
```

## Known-red register

`known_red_register.v1.json` (57 rows): `red_class` counts FIXED 38, PROVEN-ENV 8, OUT 6, PENDING-ENV 5. Rows of class EXPECTED-RED-UNTIL: none, so no row of that class has a status other than FIXED. The 5 PENDING-ENV rows are not the class of the AFS-W4-04 requirement; the register states that they are not allowed to stay red at M3 until proven.

## Checkpoint 1.8 verification run record

Checkpoint SHA `S` = FCS = `913a48767b831106ba84594455a070e24cbcb7ce`, tree `55ff9de11849401c798f527cef47b72244f52226`. Both runs report `headSha` = `S`, so the tested tree is `git rev-parse S^{tree}`.

| Item | Run | Event | Conclusion |
| --- | --- | --- | --- |
| Governance test set | `Regression gate` run [51538242622](https://github.com/jakbuczarnecki/intergrax/actions/runs/51538242622), job `governance-fast` 159280622677 | push (development) | run success; job success |
| Full quality gate | `ci full @ 913a48767b831106ba84594455a070e24cbcb7ce`, run [51538715516](https://github.com/jakbuczarnecki/intergrax/actions/runs/51538715516) | workflow_dispatch | success; every job that was not skipped concluded success |

JUnit artifact: `governance-fast-913a48767b831106ba84594455a070e24cbcb7ce-51538242622-1`, digest `sha256:89702e8373cfd0bcba754d3bb734ebad5392231a1ce76720def0dc70e6443abe` (read from the run's artifact list). The artifact was not downloaded and its test counts are not recorded here.

Required checks at FCS: `Regression gate / ci-smoke` job 159280622317 success; `boundary-gates / boundary-gates` push run 51538242515 success.

## Checks at the pin change (section 1.8a rule 3)

Run with HEAD at `ddedb5004b`, the commit that holds the ladder row change; later commits of the pull request change documentation only.

| Command | Result |
| --- | --- |
| `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` | 0 held paths changed since `ac333eac83`, 0 without a valid exception; exit 0 |
| `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | final manifests of G2 `ac333eac83` match the HEAD tree; exit 0 |
| `uv run python -m scripts.governance.arch_freeze_ladder_check --head HEAD --require G2,R,FCS` | no violations; exit 0 |

## Identities

- Delegate: the FCS pin delegate, a sub-agent commissioned by the campaign orchestrator session for this pin (item AFS-W7-05-P15).
- Implementer of the pinned work (pull requests #2299 and #2304): session `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`, as their descriptions state. The delegate did not implement it.
- Auditor and certifier: the delegate is neither. This record names no audit or certification verdict for this pin.

## Pin

FCS = `913a48767b831106ba84594455a070e24cbcb7ce`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator.

Conditions: the pin is void if a held path changes after FCS. It takes effect with the merge of the pull request that carries it, whose required checks must be green.

Not covered by this pin: M3, ENTRY, CLOSED, any PASS (audit or task), any certification and any qualification status. The M3, IMPLEMENTATION_SHA, FREEZE_CERTIFICATION_SHA and TEST_EXECUTION_SHA ladder rows are not changed; an M3 pin needs the independent B6 verdict first.
