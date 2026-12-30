# FCS ruling: PIN-OK for T3 (AFS-W7-05-P273, AFS-W4-04)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

FCS = T3 = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (tree `ef370af6264c060ca44ace55221360f3df0a9ad0`), G2 = `75879377930b61c29c420ae3ab7aad2db47abc4e`.

Authority: delegate under OD-AF-51 (section 1.8a rule 3), OD-AF-61. Not ratified by the Operator.
Independence: I did not implement the pinned product work or the T3 repair (#2341) and I am neither auditor nor certifier.
Disclosed: I wrote the superseded g6 FCS record and pin (PR 2305).
This ruling declares no M3, ENTRY, CLOSED, RESIDUAL, PASS or qualification status.

## (a) IIAC
`verify_iiac_policy_activation --repo . --require-in-force` at HEAD = T3: exit 0, IN_FORCE @ IIAC-2026-11-05.1 from
`70e2f27fbcbf79b807cb9bf04ec0fcdb15e8d745`; product qualification IN_FORCE_PRODUCT_CERTIFIED.

## (b) Held paths, manifests, ancestry
- `verify_held_path_freeze --repo-root . --head T3`: exit 0, FREEZE_HOLD, 0 held paths changed since G2, 0 without exception.
- `check_arch_freeze_manifest_drift.py check --root .`: exit 0, G2 manifests match the HEAD tree.
- `arch_freeze_ladder_check --head HEAD --require G2,R`: exit 0. FCS is not yet set in the ladder, so it was not required.
- T3 is an ancestor of `origin/development` (observed at `cdadac49d8`); G2 is an ancestor of T3.

## (c) Checkpoint portfolio: sufficient for FCS, no additional run required

| Evidence | Tested SHA | Result |
| --- | --- | --- |
| `ci full` 51918289595, attempt 1 (no JUnit artifacts listed) | `b7606d2721` (tree `2c4a05db52`) | success, 16/16 non-skipped jobs |
| Regression gate push 51926827203, `governance-fast` job 160546617807 | T3 | success; JUnit 5000 tests, 0 failures, 0 errors, 2 skipped; artifact `sha256:106e893d3d0587f11f50aba78a19c403d668b47132bfec9b84864e9870d57415` |
| same run, `adas-tests` | T3 | success; 1833 tests, 0 failures |
| `ci ebh7_p3_l3` 51930252239 | replay head `cdadac49d8`, TEST_EXECUTION_SHA = T3 | success; 769 tests: 760 passed, 9 skipped, 0 failed |
| push boundary-gates, held-path-freeze, manifest-drift, debt-register | T3 | success |

Correction to the brief: the L3 run's replay head is `cdadac49d8`, not T3. It tests T3 as TEST_EXECUTION_SHA, and
`T3..cdadac49d8` changes only documents under `docs/project/maintainers/qualification/`.

Equivalence confirmation (section 1.8a rule 2), bound to target T3, for carrying 51918289595:
- `b7606d2721..T3` is 16 files: 15 documents and `tests/qualification/ebh_7/_constants.py` (240 to 241 and a comment).
  No product, dependency, workflow or script file changed.
- `ci full` test shards collect `tests/unit`; no `tests/unit` file imports the changed constant (search). The constant's
  consumers are the EBH-7 qualification tests, covered by the L3 run.
- Unit tests that read a changed specification are in `tests/unit/governance` (covered by `governance-fast` at T3) and
  `tests/unit/qualification/test_ahe_w8_tooling.py` (reads the changed plan satellite; run at T3: 7 passed).
- `tests/unit/docs` run at T3: 469 passed.
- The run at `b7606d2721` keeps its own SHA and conclusion; it is not relabelled as a run of T3.

## (d) Known-red register
Rows: FIXED 38, PROVEN-ENV 8, OUT 6, PENDING-ENV 5. EXPECTED-RED-UNTIL: 0 rows. The AFS-W4-04 requirement holds.
PENDING-ENV: KR-52 (Qdrant), KR-53 (Kafka/RabbitMQ), KR-54 (Redis), KR-55 (PostgreSQL), KR-56 (Ollama); `env_proof` PENDING.
- At FCS: not a blocker. They are not of the barred class, and I-8 binds at M3.
- At M3: they do NOT count as ENV. The register says PENDING-ENV is not allowed to stay red at M3 until proven. Before
  the M3 pin each needs a proving run (route: OD-AF-45 workflow, at the M3 SHA), a fix, or an Operator OUT decision.
  FCS and M3 sharing one candidate does not remove this condition.

## (e) Sentinel nodes and R15 at T3
Local Windows runs at HEAD = T3 (JUnit under `.tmp/proof/pins/t3/`):
- passed: `test_npsc5f_final_mandatory_regression_matrix_passes`, `test_npsc5f_final_predecessor_drift_sentinels_empty`,
  `test_npsc5f_final_qualification_gate`, `test_npsc5f_r3_h1_integrated_head_pin_recorded`;
- passed: PT-B01 R15 node `test_replay_x_closure_counters_computed` (1 passed);
- `test_npsc5f_final_protected_drift.py`: 14 passed.
All four sentinels and R15 are green at T3. OD-AF-76 points 3 and 4 need no extension for FCS.

One other red in the same local run (29 passed, 1 failed): `test_npsc5f_final_head_matches_origin_development`,
`HEAD ef79ae44 != origin/development cdadac49`. It asserts that HEAD is the development head, which my checkout of T3
is not. It is a context result, not a product defect and not one of the four sentinels. It was not rerun at a context
where it applies.

## (f) For the Operator or a later rung (none blocks FCS, none decided here)
1. M3, PENDING-ENV: if a row cannot be proven or fixed, classing it OUT (or a RESIDUAL) is the Operator's act.
2. M3, "product tree = G2": `git diff G2 T3` outside `docs/` is 13 files, all under `tests/` and `testing_support/`.
   The specification states no definition of "product tree" in the lines searched. If it includes tests, M3 = T3 is a
   requirement deviation that OD-AF-76 (G2 only) does not cover, and only the Operator can accept it. This should be
   settled before the M3 pin. Held paths, which I-3 requires for FCS, are equal to G2.
3. OD-AF-76 accepted points (I-3 path deviation, PT-V04 and R04/R24/R25 not run, expected-red probe waived) are for G2
   only. This ruling does not extend them.

## Signed ladder row text

Replaces the FCS row of `ARCH_FREEZE_SHA_LADDER.md`. The record file it names must be added in the same change, from
this ruling.

| FCS | ef79ae447d20f71099aea0a045c25c93f777cbe8 | **LOCKED** (AFS-W4-04, T3 round, AFS-W7-05-P273: FCS = `ef79ae447d20f71099aea0a045c25c93f777cbe8` (squash of #2341 on `development`, tree `ef370af6264c060ca44ace55221360f3df0a9ad0`) for G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator; checkpoint portfolio: `ci full` 51918289595 at `b7606d2721b5095e81065c438832e1b0c5aab532` carried by recorded input equivalence, `governance-fast` in run 51926827203 at FCS, EBH-7 L3 run 51930252239 (TEST_EXECUTION_SHA = FCS); void if a held path changes after FCS; does not cover M3, ENTRY, CLOSED, any PASS or any qualification status; record [`AFS_W4_04_FCS_T3_RECORD.md`](./arch_freeze_program/AFS_W4_04_FCS_T3_RECORD.md); superseded history, previous value `913a48767b831106ba84594455a070e24cbcb7ce` (g6 round, earlier G2)) |

Not recorded in the goal: `igx_goal test-record` was refused (stale lease, owned by the orchestrator session).
