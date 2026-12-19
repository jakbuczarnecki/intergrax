# ECS-S5-23 (WB09): AUD independent verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-15 .. ECS-S5-26, row ECS-S5-23).
Stage: AUD (independent verifier; did not produce the DES, EXE, EVD or DIS records). Inputs checked: `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py`, `EVIDENCE.md`, `DISPOSITION_RECORD.md`, `evidence/`.

## Overall verdict (bound to run revision `1759368be150cd02867eb84b93bdef625a204b19`)

`CONFIRMED_SCOPED`. The producer observations reproduce exactly, and the preregistration is intact. Two scope limits apply:

1. A2-027: the "no regression" statement holds only for the three preregistered skills and strict-serving files. None of them calls `disable_skill`, `remove_skill` or `upgrade_skill` (0 occurrences), so the changed surface is not exercised by the preregistered probe.
2. A4-040: the existence of direct `uvicorn.run` in 4 entrypoints is confirmed. Classifying them as a product defect is not proven, because an Operator ruling (DP-19) and a ceiling gate (PT-G01) already treat them as declared non-production sites. The D-3 result is still missing, so the external blocker stands.

One new candidate finding is recorded (AUD-S5-23-C1, the failing MCP P5 test). It is an environment or extras defect, not a code regression. It is not fixed here.

## 1. Preregistration integrity

| Check | Result | Evidence |
|---|---|---|
| Hash file matches files | OK. `PREREGISTRATION.md` `6b08edf7...f88128`, `probes.py` `c368afd8...754153`, `_s5_probe_lib.py` `b4f844b1...997b92c`, each equal to `PREREGISTRATION.sha256` (recomputed with `sha256sum`; the lib hash also recomputed from the blob at the run revision). | `PREREGISTRATION.sha256:1-3` |
| DES commit predates or equals the run | OK. DES commit `1759368be` (2026-12-10T19:03:44+01:00) is the run revision itself; the run started 2026-12-10T18:04:13Z (= 19:04:13+01:00), 29 s later. `1759368be` adds exactly `PREREGISTRATION.md`, `.sha256` and `probes.py`. The lib was committed earlier in `a45aa6ecf` (18:46:43+01:00). | `evidence/manifest.json` runs[0]; `git show --stat 1759368be` |
| Probes and oracle fixed before EXE | OK. The probes, oracle table and hash exist in `1759368be`, before any EXE artifact. EXE artifacts first appear in merge `9279d2474` (19:38:53+01:00). | `PREREGISTRATION.md` "Probes" and "Per finding" |
| Run tree equals origin/development in product code | OK. `git diff --stat 6867e9718 1759368be -- intergrax agents applications tests pyproject.toml uv.lock` is empty (6867e9718 is the origin/development revision recorded in the manifest). | `evidence/manifest.json` `origin_development` |
| Limit | Not verifiable from the repository: that the DES commit was pushed to a remote before the run. The commit timestamp 29 s before the run start and the manifest `prereg_check` (exit 0) are consistent with it. `1759368be` is not an ancestor of `origin/development` by `merge-base --is-ancestor` (exit 1), because the producer branch was squashed into `9279d2474`. The SHA is still resolvable in the object store. | n/a |

## 2. Independent re-run at `1759368be`

Detached tree `D:/Projekty/_wt/intergrax/aud-s5-23-run`, default uv groups, one invocation per command, no xdist.

| Probe | Producer record | AUD re-run | Match |
|---|---|---|---|
| `PT23` (4 files, one invocation) | 76 passed, 1 failed | 76 passed, 1 failed (`1 failed, 76 passed` in 111.32 s); the failure is `test_mcp_server_x_p5_consolidated_batch_passes` | yes |
| `ST23` | `static_results.json` sha256 `850b4cb5...ecbc` | sha256 `850b4cb5c792c2ac15c2d63e4437c1fc0c5492fd801976ba77941deebadcecbc`, byte identical | yes |
| Repo-wide `uvicorn.run` grep (all `*.py`, run revision) | 4 `applications/` entrypoints | 4 in `applications/` (below); others outside Tier-3 (below) | yes (producer scope was `applications/`) |

`uvicorn.run` call sites at the run revision (non-doc, non-test):

| Path:line | Scope |
|---|---|
| `applications/attestation_demo/host/main.py:19` | Tier-3 (A4-040) |
| `applications/intergrax_assistant_application/host/main.py:19` | Tier-3 (A4-040) |
| `applications/lab_application/host/main.py:22` | Tier-3 (A4-040) |
| `applications/poc_template_application/host/main.py:19` | Tier-3 (A4-040) |
| `intergrax/cli/run.py:43`, `intergrax/harness/app.py:217`, `intergrax/scaffold/external_project/app.py:32`, `intergrax/scaffold/new_application.py:693` | Tier-0, outside the A4-040 Tier-3 definition (the first three are on the PT-G01 list) |
| `proof_infrastructure/controlled_{change_approval,governance_approval,project_status,security_status}_service/__main__.py:26/26/26/23` | proof infrastructure, outside the A4-040 definition and outside the PT-G01 scan roots |

Other matches are tests (`test_wb_serving_bind_defaults.py`, `test_wb_gca_hosted_strict_serving.py`, `test_g01_direct_serving_count.py`, `test_nt_prd_red_first_probes.py`) or documents.

## 3. Per-finding verdicts

| Finding | Producer disposition | AUD verdict | Proven | Not proven |
|---|---|---|---|---|
| EQOA-A2-027 | `CONFIRMED_DOC_DRIFT` (`SCOPE_NOTE_STALE`), no regression | `CONFIRMED_SCOPED` | The three functions exist: `intergrax/skills/host_lifecycle.py:112` (`disable_skill`), `:149` (`remove_skill`), `:184` (`upgrade_skill`), added in `bc7739c07` (2026-11-12), after the 2026-10-23 acceptance. `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:537` and `:2204` still carry the F-04 note "disable/remove/upgrade unsupported and untested". `docs/project/architecture/SKILLS.md` has no stale note. The three preregistered skills and strict-serving files pass (44 + 9 + 23). Supplementary (not preregistered): `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py` is the file that exercises the three functions, 17 passed. | A regression-free changed surface under `PT23`: the skills files have 0 references to the three functions. Acceptance bound to the old SHA is open until requalification. Other dated records still repeat the note (`CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, `HIST01_QUALX_SKILLX_PREDECESSOR_RECONCILIATION.md`); they are outside the preregistered scan and may be legitimately historical. |
| EQOA-A4-040 (existence of direct serving) | 4 entrypoints call `uvicorn.run` directly | `CONFIRMED` | The 4 sites in section 2; each calls `uvicorn.run("<app>:app", host=..., port=..., reload=...)` from a `run()` function or `__main__` guard. | n/a |
| EQOA-A4-040 (classification) | `CONFIRMED_DEFECT` candidate | `CONFIRMED_SCOPED` (downgraded) | The 4 sites are exactly the Tier-3 entries of `tests/unit/architecture/test_g01_direct_serving_count.py:23-31` (PT-G01, ceiling gate); that gate passes at the run revision (6 passed). `docs/project/architecture/APPLICATION_HOSTING.md:585-598` records Operator ruling DP-19: a direct `uvicorn.run` entrypoint is declared non-production. Production serving commands (local workspace, governed contractor, legal, research) route through `run_hosted_application` or `run_hosted_asgi_application` (`test_g01_direct_serving_count.py:34-50`). | That the 4 sites are a defect needing a fix. Whether they are a fix item or an accepted exception is D-3 (X-5) and is undecided in the repository. The DIS and `ST23` count only `run_hosted_application` callers (2 modules) and omit `run_hosted_asgi_application` (legal, research); this does not change the verdict but the DIS count is incomplete. |
| A4-040 exact blocker | `EXACT_BLOCKER`: D-3 result, owner Operator decision D-3 with delivery by the ARCH-FREEZE owner, settled in ECS-S7-07 | `CONFIRMED` | Missing input named (the A4-040 result, D-3 / X-5); owner named; settlement stage named (ECS-S7-07). Specification lines 120, 776 and 1378 agree, and line 776 states that it does not gate S5 or S6. The 10 matched documents are plans and registers, not a result record (spot checked: `OPERATOR_DECISIONS_EQOA_REMEDIATION.md`, `APPLICATION_HOSTING.md`). | A named person for the owner role. |
| Out-of-scope claim: the MCP test fails and is not analysed | Reported, not analysed | `CONFIRMED`, then analysed below | Reproduced; see section 4. | n/a |

## 4. Candidate finding AUD-S5-23-C1

| Item | Value |
|---|---|
| Test | `tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py::test_mcp_server_x_p5_consolidated_batch_passes` (aggregation at line 28) |
| Error | `AssertionError: P5 target failed: tests/unit/applications/test_mcp_trust_a_principal_binding.py (exit=2)`; the sub-run is interrupted at collection: `ModuleNotFoundError: No module named 'fastmcp'` at `tests/unit/applications/test_mcp_trust_a_principal_binding.py:19` (`from fastmcp import Client`) |
| Run singly at `1759368be` | fails (same error), 17 s |
| Run singly at origin/development `9279d2474` | fails (same error), 61 s |
| In the 4-file `PT23` run | fails (same error) |
| Order dependent | no: it fails singly and in the batch, at both revisions |
| Cause | Environment, not code. `fastmcp` is declared only in the optional extras `mcp` (`pyproject.toml:231-233`) and `dev-unit-cert` (`pyproject.toml:337`); `default-groups = ["test", "quality"]` (`pyproject.toml:112`) does not install it. The test has no `importorskip` or extra guard. Supplementary check: `uv run --extra mcp pytest tests/unit/applications/test_mcp_trust_a_principal_binding.py` gives 11 passed. The full consolidated batch with the extra was not run. |
| Introducing commits (from `git log`) | the batch test and selection: `8b153422e` (2026-11-11, MCP-SERVER-X P5); the target: `a45d0df1b` (2026-11-13, fail-closed MCP identity); extras: `0e7c24256` (2026-09-13) added `fastmcp` to `dev-unit-cert`. No recent commit regressed code; the test depends on an extra that default `uv run` does not install. The commit that first added the `fastmcp` import to the target was not isolated (history of the target begins at `5ed32490b`, 2026-10-24). |
| Location | `tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py:28`; `tests/qualification/mcp_server_x/selection.py:8`; `tests/unit/applications/test_mcp_trust_a_principal_binding.py:19`; `pyproject.toml:112,231-233,337` |
| Owner | MCP-SERVER-X qualification gate owner (selection file and batch test); test-environment owner for the extras choice (CI install profile) |
| Not verified | Whether the CI install profile includes the `mcp` extra (not read; CI may pass). Whether other P5 batch targets also need the extra. |
| Action | Record for COR. Not fixed here (options for COR: add `mcp` to the test install profile, or guard the import with an explicit skip and a recorded reason). |

## 5. Drift check

`git diff --stat 1759368be origin/development` (`9279d2474`) over the probed and read paths (`intergrax/`, `agents/`, `applications/`, `tests/unit/skills`, `tests/qualification/{mcp_server_x,prod_q}`, the MCP target, PT-G01 test, `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`, `SKILLS.md`, `APPLICATION_HOSTING.md`, `pyproject.toml`, `uv.lock`): 7 files, 300 insertions, 16 deletions, all in `intergrax/`:

- `intergrax/integrations/providers/llm_guardrail/_factory.py`
- `intergrax/runtime/long_running/{postgresql_task_checkpoint_store,scheduler,store,uncertain_reconciler,uncertain_store_support,wiring}.py`

No change to `intergrax/skills/`, `applications/`, the four probed test files, the roadmap, the architecture documents or the dependency files. A textual search of the skills tests and the strict-serving gate finds no reference to `long_running` or `llm_guardrail`, so no probe-affecting drift is evident. This is a path-level result, not a rerun.

## 6. DRV list (to re-run at the revision DRV starts from)

1. `PT23` (the 4-file pytest command in `PREREGISTRATION.md`), once, no xdist. Expected after COR: the MCP file passes only if C1 is corrected.
2. `ST23` (`probes.py`): confirm the roadmap lines 537 and 2204 after COR, and the `uvicorn.run` module list after any D-3 outcome.
3. `tests/unit/architecture/test_g01_direct_serving_count.py` (PT-G01) and `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py`: supplementary, because they bind the two A2-027 and A4-040 conclusions.
4. `tests/unit/applications/test_mcp_trust_a_principal_binding.py` with the C1 fix, then the P5 consolidated test, singly.
5. Drift re-check of the section 5 path list; the 7 changed `intergrax/` files above are the only known drift.
6. A2-027 requalification (acceptance bound to the old SHA) by an independent verifier; negative tests for each corrected defect (spec: COR).
