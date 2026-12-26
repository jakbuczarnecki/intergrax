# FCS and M3 pin at T4 `277d417a70` (AFS-W4-04, AFS-W6-11, AFS-W6-12, AFS-W7-05-P308)

Transcribed by AFS-W7-05-P310 from the delegate's ruling. Section numbers are the ruling's; its sections 3 to 6 (publication conditions, record content, ladder row texts, register row) are applied in the change that adds this record.

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

T4 = `277d417a70050850833c078bab1818be92d36145` (tree `9bff9a20d0eee83dd0bb2e7c04e0962cb6eed93b`), G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`, R = `e1e44ad2f24916e84a1274033b0e51b6302b3744`. Judged at `development` `0a0aa8b09d8c4965ca68ea81f14b020a56b4ea0c`.

Ruling: **PIN**. FCS and M3 both move from T3 `ef79ae447d` to T4. Nothing is missing for the pin. Conditions on the publishing change are in section 3.

Authority: delegate under OD-AF-51 (section 1.8a rule 3), commissioned by the campaign orchestrator. Not ratified by the Operator.
Delegate: `igx-implementer` sub-agent, worktree `agent-a32373924f1d8d788`. Producers: the implementers of G2, of #2350 and of #2353. Auditor: independent B6 (AFS-W7-05-P272, AI auditor; independence OD-AF-80). Certifier of IIAC: the RB-2 roles, unchanged.
Disclosed: I did not implement the pinned product work or the #2350 repair; I drafted the wording of the red-set record form that the T4 addendum uses (checked against it by the B6 auditor, ruling 2.6); my P278 ruling missed the `compat_x` reds at T3; I wrote the abandoned M3 pin record for `9d91c8120c` (PR 2312, not to be integrated).

## 1. The four conditions

| # | Condition | State |
| --- | --- | --- |
| 1 | Decision on `development` | holds: OD-AF-79 to OD-AF-83 records and register rows |
| 2 | Completeness of the red-set record | holds: addendum A 4, B 16, C 12, D 10, unclassified 0, for the runs it names |
| 3 | B6 auditor accepts the record form | holds: B6 addendum section 2.6 PASS; final line PASS, conditional on the merge |
| 3a | B6 merge condition | holds, checked by me: 25 files T4..`c6e9db83f2`, 0 blob differences at `0a0aa8b09d`; 0 paths T4..`development` outside `docs/project/maintainers/qualification/`; `executable_identity_violations(T4, origin/development)` = `()` |
| 4 | No pin record cites KR-31 as current green | holds: no pin record at T4 exists yet; KR-31 citations under `qualification/` are the addendum, OD-AF-79/81, DF rows, the register and older campaign records; the texts below do not cite it as evidence |

OD-AF-82 point 1 (test files are not part of the "product tree") is recorded RATIFIED; it replaces the "delegate reading, not ratified" wording of the T3 rows. The B6 auditor notes nine seconds between the question and the answer. I saw the answer in the session log marked as typed by a human. The pin does not depend on point 1 alone: the same reading was the basis at T3.

## 2. Facts verified

| Check | Result |
| --- | --- |
| T4 ancestor of `origin/development` | exit 0 |
| Held paths G2..`development` | 0 lines |
| `verify_held_path_freeze --repo-root . --head origin/development` and `--head T4` | FREEZE_HOLD, 0 changed, 0 without exception, exit 0 |
| `verify_iiac_policy_activation` | `--repo . --require-in-force`: IN_FORCE @ IIAC-2026-11-05.1 from `70e2f27fbcbf79b807cb9bf04ec0fcdb15e8d745`, product qualification IN_FORCE_PRODUCT_CERTIFIED, exit 0 |
| `check_arch_freeze_manifest_drift.py check --root .` | OK, exit 0 |
| `arch_freeze_ladder_check --head origin/development --require G2,R,FCS,M3` | `violations: []`, exit 0 (rows still hold T3) |
| `tests/unit/docs` + `tests/unit/qualification/test_ahe_w8_tooling.py` at `0a0aa8b09d` | 476 passed, exit 0 |
| EBH-7 L3 run 51984358924 (`workflow_dispatch`, attempt 1) | success; replay head `2dc968f62ba2708636a8a9f410887c887e8ec07b`; 760 passed, 9 skipped, 0 failed (B6 parse) |
| Regression gate push 51983167953 at T4 | `governance-fast` job 160724107511, `adas-tests`, `ci-smoke` success; `governance-fast` artifact `sha256:4a1d5aff5e7e4c6e18db2a930e0ba12863d58e54528a228569deb5fc4c443b67` |
| push boundary-gates, held-path-freeze, manifest-drift, debt register at T4 | 51983167884, 51983167943, 51983167658, 51983167850: success |
| Run 51979871987, SHA under test `db4ad6f205bc28e8dc56070b462b9dc04f4316e3` | `compat_x` 435 passed; `test_prod_q_p0_integrity.py` 37 passed in each of 5 runs; `tests/unit/docs` 469 passed |
| Known-red register | no open FIX, UNKNOWN, PENDING-ENV or EXPECTED-RED-UNTIL; reds at T4 per OD-AF-79/81/83 and the addendum |
| EDER | register unchanged T3..T4; counters: 1 of 1073 `partial`, 1 `TRIAGE_PENDING` (EDER-D-0569, the row AFS-W2-03 acceptance allows until the B6 re-execution at the pin) |
| Sentinel nodes and R15 | the four NPSC-5F nodes and `test_replay_x_closure_counters_computed` at `0a0aa8b09d` (= `origin/development`): 5 passed, exit 0 |

## 7. Fresh evidence at or for T4

- EBH-7 L3 run 51984358924 (TEST_EXECUTION_SHA = T4).
- Regression gate and the four other push workflows at T4 (ids in section 2).
- Independent B6 addendum at T4, with its own F09, F10, identity and red-set rulings.
- Validators and the 476-node targeted run of section 2 (at `0a0aa8b09d`, whose difference from T4 is qualification documents only).

## 8. Carried evidence and the recorded equivalence (section 1.8a rule 2)

Recorded by me as a reviewer who produced none of these runs. Each source run keeps its own SHA and conclusion.

| Evidence | Source SHA | Difference to T4 outside `docs/` | Why it holds for T4 |
| --- | --- | --- | --- |
| `ci full` 51918289595 (16/16 non-skipped jobs success) | `b7606d2721b5095e81065c438832e1b0c5aab532` | `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`, two files of `tests/qualification/compat_x`, `tests/qualification/ebh_7/_constants.py`, `tests/qualification/prod_q/test_prod_q_p0_integrity.py` | no product, dependency, workflow or script change; no file under `tests/unit`, `tests/integration` or `testing_support` references the changed modules or fixture (search; `tests/unit/campaign_b` only holds EBH-7 node id strings); the changed files are covered by run 51979871987 (`compat_x`, `prod_q` d7) and the L3 run (`ebh_7`); document-reading unit tests are covered by `governance-fast` at T4 and the 476-node run |
| run 51979871987 (`compat_x`, d7) | `db4ad6f205bc28e8dc56070b462b9dc04f4316e3` | none | identical outside `docs/`; its `unit/docs` result is not relied on for documents (rerun in section 2) |
| KR-52 to KR-56 env proof, run 51933730788 (22/22) | `305ee0cd37` (T3 plus the proof workflow only) | T3..T4: the three `compat_x` files and `test_prod_q_p0_integrity.py` | the proof nodes are under `tests/integration`, where no file references the four changed files; held paths, `pyproject.toml`, `uv.lock` equal |
| Class ENV of KR-01, 02, 05, 21, 22, 25, 29, 30 | earlier SHAs | not applicable | OD-AF-82 point 10: class ENV holds for M3 (a decision, not a run) |
| PT-Q02, RB-2 g8, IIAC IN_FORCE, R | bound to G2 | held paths equal G2 | G2 and R unchanged |
| OD-AF-76 accepted points | G2 | not extended | unchanged scope |

Not carried: run 51969581397 (head `7c5f48951a`) is a pre-repair inventory, not T4 evidence; every T3 verdict is history.

## 9. Not verified

- The B6 audit itself: I did not parse the L3 artifact, recompute the EBH-7 digests or repeat F09/F10.
- I ran no qualification suite; the local Windows logs behind addendum groups B and C name no commit (B6 section 4).
- The red set of the whole repository at T4; "unclassified 0" covers the named runs only.
- The Operator's chat answers beyond the log entries (times and `origin.kind = human`); the substance of the 14 points of OD-AF-82.
- The independent review of PR 2353.
- The 46-module figure of OD-AF-79 and DF-234.
- The replay head `2dc968f62b` is not an ancestor of `development`; I found it only on `origin/afs-w7-t4-rebind`. That branch must be kept (or the head otherwise preserved) while TEST_EXECUTION_SHA evidence cites it; at T3 the run record carried the same kind of reference.
- The sentinel and document test runs are local Windows runs of mine; PR 2312 is still open and must not be integrated.
- EDER counters do not name the open row; EDER-D-0569 is taken from the G2 candidate record and the unchanged register.

## Statement

Pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator. No pin record cites KR-31 as current green evidence. This record declares no ENTRY, admission, CLOSED, RESIDUAL, PASS of any FRZ row or qualification status. It supersedes `AFS_W4_04_FCS_T3_RECORD.md` and `AFS_W6_11_M3_PIN_T3_RECORD.md`, which are kept as history. T3 is not proof of an absence of unregistered reds (B6 T4 correction 1).
