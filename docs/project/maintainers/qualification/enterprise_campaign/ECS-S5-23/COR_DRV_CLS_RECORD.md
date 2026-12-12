# ECS-S5-23 (WB09): COR, DRV and CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-15 .. ECS-S5-26, row ECS-S5-23).
Inputs: `DISPOSITION_RECORD.md` (DIS), `V_AUD_INDEPENDENT_VERIFICATION.md` (AUD, `CONFIRMED_SCOPED`, bound to run revision `1759368be150cd02867eb84b93bdef625a204b19`). `PREREGISTRATION.md` and `PREREGISTRATION.sha256` are not edited here.

## 1. COR (correction)

### 1.1 EQOA-A2-027 (doc drift): corrected

Path check: `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` falls under `agent_mergeable: docs/` in `governance/merge_policy/protected_paths.yaml` and matches no protected, elevated or Operator-tier entry. The correction is therefore permitted.

Change: the F-04 scope note at roadmap lines 537 and 2204 said "disable/remove/upgrade are unsupported and untested". It now says they were outside the 2026-10-23 acceptance, were added later (`bc7739c07`, `intergrax/skills/host_lifecycle.py`), and are covered by `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py` rather than by the original acceptance. The wording avoids the preregistered `STALE` pattern on purpose, so `ST23` can confirm the correction.

Negative test: not required (documentation drift, no behaviour change). Check instead: `ST23.a2_027` returns `NO_STALE_NOTE` with `stale_doc_line_count: 0` (it was `SCOPE_NOTE_STALE`, 2 lines).

Scope limit kept from AUD: "no regression" covers the preregistered files only. The lifecycle functions are exercised by the supplementary `test_d1_skill_lifecycle.py` (17 passed, section 3). The AUD item "requalification of the acceptance bound to the old SHA by an independent verifier" is not a COR action and stays open for the owner of the SKILL-X acceptance line; this correction does not re-grant the 2026-10-23 acceptance.

### 1.2 EQOA-A4-040 (Tier-3 direct `uvicorn.run`): disposition recorded, not decided

Disposition: governed by DP-19 (`docs/project/architecture/APPLICATION_HOSTING.md:585`) plus the G-01 ceiling gate (`tests/unit/architecture/test_g01_direct_serving_count.py`); final classification blocked on Operator decision D-3 (ECS-S7-07). The existence of direct `uvicorn.run` in exactly 4 Tier-3 entrypoints is confirmed (AUD section 2). No code is changed and D-3 is not decided here. Per specification line 776 the blocker does not gate S5 or S6.

Exact blocker: missing input = the A4-040 result (D-3 / X-5); owner = Operator decision D-3, delivered by the ARCH-FREEZE owner; settled in ECS-S7-07.

### 1.3 AUD-S5-23-C1 (MCP P5 consolidated batch fails locally): local-environment extras gap, not a product defect

Confirmation run (isolated, targeted, no xdist):
`uv run --extra mcp --extra dev-unit-cert pytest tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py -q` -> `1 passed` (153.60 s). Without the extras the same test fails with `ModuleNotFoundError: No module named 'fastmcp'` (AUD section 4, reproduced at two revisions). `fastmcp` is declared only in the extras `mcp` and `dev-unit-cert`; CI installs `dev-unit-cert` (`.github/workflows/unit-tests.yml:391,451,768`).

Disposition: local-environment extras gap; no product code is affected.

Decision on a test change: none made. Adding `pytest.importorskip("fastmcp")` to `tests/unit/applications/test_mcp_trust_a_principal_binding.py` or to the batch test would turn a missing dependency into a silent skip inside a qualification gate. That weakens the gate (a skipped run without the MCP security target executed). The failure is the intended fail-closed signal; what is missing is documentation of the required install profile. Recorded as an observation:

- Observation: running the MCP-SERVER-X P5 batch needs `uv run --extra mcp` (or `--extra dev-unit-cert`, the CI profile); default `uv run` fails by design.
- Owner: MCP-SERVER-X qualification gate owner (selection file `tests/qualification/mcp_server_x/selection.py`) with the test-environment owner for the install profile.
- The batch passed with both extras, so no further extras are needed for the other P5 targets.
- No before/after test diff exists because no test is changed; the before (fails without extras) and after (passes with extras) runs are the evidence.

## 2. Finding to disposition table (final)

| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A2-027 | `CORRECTED_DOC_DRIFT`: roadmap lines 537 and 2204 corrected; "no regression" scoped to the preregistered files; independent requalification of the old-SHA acceptance remains with the SKILL-X acceptance owner | section 1.1; `V_AUD_INDEPENDENT_VERIFICATION.md` section 3 |
| EQOA-A4-040 | `EXACT_BLOCKER`: governed by DP-19 plus the G-01 ceiling gate; final classification blocked on Operator decision D-3 (ECS-S7-07); AUD `CONFIRMED_SCOPED` | section 1.2; `APPLICATION_HOSTING.md:585`; spec lines 120, 776, 1378 |
| AUD-S5-23-C1 (candidate) | `OBSERVATION_WITH_OWNER`: local-environment extras gap, not a product defect; passes with `--extra mcp --extra dev-unit-cert` | section 1.3 |

## 3. DRV (re-run at current origin/development)

Revision: `ad1e0d8722fc0c0c035181b1a036f4de0a97f272` (branch rebased onto it; the only working-tree change is the roadmap correction). Targeted, once, no xdist, one pytest invocation.

| Item (AUD section 6) | Command or check | Result |
|---|---|---|
| 1. `PT23` | the four preregistered files, with `--extra mcp --extra dev-unit-cert` (default groups fail only the MCP file, by C1) | 77 passed, 0 failed (was 76 passed, 1 failed at the run revision without extras) |
| 2. `ST23` | `probes.py` -> `.tmp/proof/ECS-S5-23/run2/static_results.json` | A2-027: `NO_STALE_NOTE`, 0 stale lines, 3 lifecycle defs present. A4-040: `CONFIRMED_DIRECT_UVICORN`, same 4 modules as before, 2 modules use `run_hosted_application`; no D-3 result record |
| 3. PT-G01 and D1 lifecycle | `test_g01_direct_serving_count.py`, `test_d1_skill_lifecycle.py` | 6 passed, 17 passed |
| 4. C1 target | `test_mcp_trust_a_principal_binding.py`, then the P5 consolidated test singly | 11 passed; consolidated test 1 passed (153.60 s, section 1.3) |
| 5. Drift | `git diff --stat f97f17644 HEAD` over `intergrax/ agents/ applications/ tests/unit/skills tests/qualification/{mcp_server_x,prod_q,pdc_x/d1}`, the G-01 and MCP target tests, `SKILLS.md`, `APPLICATION_HOSTING.md`, `pyproject.toml`, `uv.lock` | empty (the 7 `intergrax/` files named in AUD section 5 were already in the AUD baseline `f97f17644`) |
| 6. Requalification of the A2-027 acceptance | independent verifier | not part of this task; open, see section 1.1 |

Items 1, 3 and 4 (except the singly run) ran in one invocation: `111 passed` (83.95 s) for the PT23 files, PT-G01, D1 lifecycle and the principal-binding file (77 + 6 + 17 + 11). The consolidated test also passed in its own run.

## 4. Eight-stage table

| Stage | Record | State |
|---|---|---|
| DES | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py` at `1759368be` | done; hash committed 29 s before the run (AUD section 1) |
| EXE | `evidence/` (manifest, junit, static results), integrated in `9279d2474` | done |
| EVD | `EVIDENCE.md` | done |
| DIS | `DISPOSITION_RECORD.md` | done |
| AUD | `V_AUD_INDEPENDENT_VERIFICATION.md`, integrated in `f97f17644` (#1519) | done; `CONFIRMED_SCOPED`, bound to `1759368be150cd02867eb84b93bdef625a204b19` |
| COR | section 1 | done |
| DRV | section 3 | done |
| CLS | this record | done |

## 5. Acceptance statement

| Acceptance criterion | Result |
|---|---|
| All eight stages recorded | met (section 4) |
| Preregistration hash predates the run | met (AUD section 1: hash file matches, DES commit 29 s before the run start; unchanged here) |
| Every routed finding has a disposition or an exact blocker | met (A2-027 corrected; A4-040 exact blocker D-3 / ECS-S7-07; C1 observation with owner) |
| Independent verdict bound to the run revision | met (`CONFIRMED_SCOPED` at `1759368be`) |
| Negative tests for each corrected defect | met by exemption: the only corrected defect is documentation drift (no behaviour change); `ST23.a2_027` `NO_STALE_NOTE` is the post-correction check |

Acceptance of ECS-S5-23 is met in the scoped sense of the AUD verdict. Standing limits: (a) the A4-040 classification stays open until D-3 (ECS-S7-07), which does not gate S5 or S6; (b) the independent requalification of the SKILL-X acceptance bound to the old SHA is not granted by this record; (c) the P5 batch needs the `mcp` or `dev-unit-cert` extras and fails closed without them.

## 6. Files changed by COR, DRV and CLS

`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` (2 lines), `DISPOSITION_RECORD.md` (pending table), this file. No product code, no test change.
