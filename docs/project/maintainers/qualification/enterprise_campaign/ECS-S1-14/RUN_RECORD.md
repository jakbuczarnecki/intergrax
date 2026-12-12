# ECS-S1-14 run record (V-RUN)

- Product-final revision: `38e9470039f09c5166c9295fc9fa484c6537fe5a` (includes ECS-S1-13).
- Final run revision: `15184cf7f8eecba8eb159790f73c3deccabaead8`, tree `a9624f5b0afcad19ed6079b0e75944936e60d4b4`
  (product-final plus test-only repairs; no tracked modification at run time, only this evidence directory untracked).
- Platform: Windows 11, Python 3.12, `uv run`, no xdist.
- File list: the 43 rows of ASSERTION_REVIEW.md. `G1` is the 15 `D4` rows, `G3` the 10 `Tier` rows, `G2` the other 18
  (AC3, revision mismatch and the two tier-repair files).

## Final run (all green: 419 passed, 0 failed, 0 skipped)

| Group | Command | Exit | Result |
|---|---|---|---|
| G1 | `uv run pytest <G1> -q --tb=short -rfsE --basetemp=D:/Projekty/_wt/intergrax/_scratch/s114 --junitxml=.tmp/session/ecs-s1-14/g1.xml` | 0 | 95 passed |
| G2 | `uv run pytest <G2> -q --tb=short -rfsE --basetemp=D:/Projekty/_wt/intergrax/_scratch/s114 --junitxml=.tmp/session/ecs-s1-14/g2.xml` | 0 | 250 passed |
| G3 | `uv run pytest <G3> -q --tb=short -rfsE --junitxml=.tmp/session/ecs-s1-14/g3.xml` | 0 | 74 passed |

G3 runs with the default base temp: `test_negative_control_static_upward_import_detected` needs `tmp_path` inside the
repository and failed once (1 failed, 73 passed, exit 1) with the external `--basetemp`.

SHA-256 (logs and JUnit XML stay under `.tmp/session/`, not in Git):

| File | SHA-256 |
|---|---|
| g1.xml | `829b41fbc5cd3bfdd5443bac8c1dd23a1499cc63e0b78191489ff802d58d3a1c` |
| g1.log | `ec7714d8b169f1a31af7537616b1c23c54ffc1b341131e58409eb519e0f8c534` |
| g2.xml | `735cb36588d839a0a09baabd259778e644d744430e98b93337ebcfc8fc71c186` |
| g2.log | `10ab987c59d1b272fc55c8afd51c91fbde0e413094d7d288bec5f57c2daaed75` |
| g3.xml | `4022a2ba2c9067046f031822d145e26ab8434e78c9305e9aedce0f231d937425` |
| g3.log | `16586f94f80bcaa3d35453a166bb4fdfe77d1b284bf5cc94f2c7c09623c61292` |

## First run on the product-final revision (red)

`uv run pytest <41 files> -q --tb=short -rfsE --junitxml=.tmp/session/ecs-s1-14/junit.xml`: exit 1,
15 failed, 391 passed. `junit.xml` SHA-256 `a5499b9c76eb0251fb2caf57e9b4cc641c0f20596fdafaaf86e890c6ba20a6c8`.

| Failures | Classification | Resolution |
|---|---|---|
| 10 in `test_harness_registry_authority_ac3.py` | stale test setup; red at the baseline `a3ca4842` too | test setup repaired, assertions unchanged |
| 1 `test_agents_do_not_statically_import_applications` | real I-2 violation in an agent test; red at the baseline too | app-host tests moved under `tests/unit/applications/` |
| 4 in `test_agent_distribution_materialization.py` | known red KR-25 (Windows MAX_PATH in a deep worktree), ENV | pass with a short `--basetemp` |

Baseline check: `a3ca4842` in a separate detached worktree, the AC3 harness file and the tier-dependency file with a short
`--basetemp`: 11 failed, 7 passed. None of the failures is a regression introduced by the S1 stage.

## Open finding (not repaired here)

A STRICT host with a revision-bound registry cannot be composed when the manifest has an enabled agent that is not on the
roster and any catalog tool is wired (integration or sandbox bundles):
`capability_grants_from_application_manifest` raises `AgentRuntimeGovernanceMaterializationError`
(`agent 'indexer' is not registered`). It fails closed (no authority is widened). Changing which manifest agents receive
grants is a governance semantics change outside this verification task.
