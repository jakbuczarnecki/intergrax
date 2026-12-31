# ECS-S2-01: acceptance check after pull request 2365

- Date: 2026-12-31
- Revision judged: `d5f5bf2734e145ad5cbb72daa39de246a3fa83c0` on `ec-integration` (unpublished candidate)
- Specification blob: `73800f52970432d62270c98d91bcb647593bc6e6` (the text merged by pull request 2365, `b54522df57`)
- Clause 1 was judged by a separate read-only review session (an AI session, not an external audit) that wrote none of the
  work. It had no shell and ran nothing. The comparisons and test runs for clauses 2 to 4 were made by the campaign
  orchestrator session, which directs the implementation sessions but did not write the classifier, the gates or the re-pins.

## Result per clause

| Clause | Result | Basis |
|---|---|---|
| 1. Recorded delta equals the reviewed member list | MET | Independent review: 34 distinct added and 2 distinct removed members in `COMPAT_EXACT_DELTA.json`, equal to the specification text and to `counts`. No recorded member lies outside a group of the text and no named path or group is missing. For 24 added and both removed members the text gives only attribution and number, so equality there is by group. |
| 2. Classifier unchanged except the named change | MET | Blob comparison: `_compat_x_ast_signals.py`, `_compat_x_classifiers.py`, `_compat_x_discovery.py` and `_compat_x_shim_authority.py` equal the baseline `c44eadcab`; `_compat_x_closed_world.py` (`2165a102de`) equals the blob at `b7b6dce70` (AFS-W3G-09). All five equal the revision of the last independent verdict, `6a7888927e`. |
| 3. Each negative control fails the gate | MET | `test_ec04_compat_exact_delta_negative_controls.py` passed as part of run 3 below. |
| 4. COMPAT-X gates exit 0 | MET | All 27 files `tests/qualification/compat_x/test_*.py`, 436 passed, no failure and no skip, exit code 0 in each run. |

## Test runs at the judged revision

Clean tree, local Windows environment, bounded runner; the files are taken in `ls` order. The logs are local and not in git.

| Run | Files | Result | Log SHA-256 |
|---|---|---|---|
| `s201-compat1` | 1 to 9 | 166 passed | `a985cd8fef2da54c424706319d36ec16baead33e67faedaec07eac1363c1ac0c` |
| `s201-compat2` | 10 to 18 | 131 passed | `cad610b8ad08102ebd386c2ca26cd207babd298c5ca7492a7318a3bcb19d9f79` |
| `s201-compat3` | 19 to 27 | 139 passed | `c2472339064e6e185779a0e46371df2fd8df3e8b2fee4dbeb98f30be292be3ee` |

## Findings of the review

- MEDIUM, clauses 2 to 4 had no support at the current revision apart from the implementing side's records: answered by the
  comparison and the runs above.
- MEDIUM, `document_parser.py` is still called pending in OD-AF-90 (line 35), OD-AF-93 (line 30) and
  `ARCH_FREEZE_DEFERRED_FINDINGS.md` (line 270), although OD-AF-64 point 10 and OD-AF-67 accept it. Those files belong to
  ARCH-FREEZE and are not changed here.
- LOW, `EVIDENCE.md`, `COMPAT_EXACT_DELTA.json` and the accepted-delta fixture still said that the specification is not amended.
- LOW, no separate classification review exists for the two COMPAT-REPIN members, `document_parser.py` and the four handler
  modules; they rest on decisions that name them.
- INFO, the fixture's P19 block says twelve paths and lists thirteen; it includes `call_bound.py`, which has its own block.
  Totals are unaffected.

## Limits

This result is bound to the unpublished candidate. It has to hold again on the published revision (ECS-S6-01). It does not
replace the joint qualification run.
