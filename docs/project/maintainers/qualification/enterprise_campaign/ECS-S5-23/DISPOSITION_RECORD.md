# ECS-S5-23 (WB09): DIS disposition record

Stage: DIS (producer). Evidence: `EVIDENCE.md` and `evidence/` (run revision `1759368be150cd02867eb84b93bdef625a204b19`). Oracles: `PREREGISTRATION.md`.

## Dispositions

| Finding | Observation (manifest entry) | Disposition |
|---|---|---|
| EQOA-A2-027 SKILL-X surface changed after acceptance; F-04 scope note obsolete; Batch C regression | cmd 1: the three skills and strict-serving files passed (44 + 9 + 23 = 76 passed, 0 failed). cmd 2: lifecycle functions `disable_skill`, `remove_skill`, `upgrade_skill` exist; 2 roadmap lines (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:537`, `:2204`) still call them unsupported or untested. | `CONFIRMED_DOC_DRIFT` (preregistered label `SCOPE_NOTE_STALE`): the F-04 scope note is obsolete; no regression in the preregistered skills and strict-serving files. COR: update the 2 roadmap lines and requalify the changed surface. The part "acceptance bound to an old SHA" closes only through the independent requalification (AUD). |
| EQOA-A4-040 Tier-3 entrypoints serve with direct `uvicorn.run` | cmd 2: 4 application entrypoints call `uvicorn.run` directly; 2 modules use `run_hosted_application`. No A4-040 result record found (the 10 matched documents are plans and registers that name A4-040, not a result). | `CONFIRMED_DEFECT` candidate (direct serving in 4 entrypoints), recorded for COR, not fixed here. `EXACT_BLOCKER` (G-DEC): the A4-040 result, decision D-3 (X-5: fix or accepted exception). Missing input: the D-3 result. Owner: Operator decision D-3, delivery by the ARCH-FREEZE owner. Settled in ECS-S7-07; per the specification this blocker does not gate S5 or S6. |

Counts: 2 findings; 1 `CONFIRMED_DOC_DRIFT`, 1 `CONFIRMED_DEFECT` candidate with an exact external blocker (D-3 / X-5, ECS-S7-07).

## Incidental observation outside the routed findings

`tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py::test_mcp_server_x_p5_consolidated_batch_passes` failed at the run revision (`P5 target failed: tests/unit/applications/test_mcp_trust_a_principal_binding.py (exit=2)`). The file belongs to `PT23` as a general MCP-server gate, but the preregistered oracle for EQOA-A2-027 names the skills and strict-serving files only, so this failure does not change the A2-027 disposition. The tree at the run revision equals origin/development in product code, so the failure is not caused by this branch. It is reported to the orchestrator as a separate, unanalysed defect report (owner: MCP-SERVER-X / applications tests); no repair is attempted here. Cause analysis needs a new, separately registered probe.

## Pending stages (not produced here)

| Stage | State |
|---|---|
| AUD | done: independent verification in `V_AUD_INDEPENDENT_VERIFICATION.md` (run revision `1759368be`) |
| COR | done: see `COR_DRV_CLS_RECORD.md` section 1 (A2-027 roadmap note corrected; A4-040 blocker recorded; AUD-S5-23-C1 disposed) |
| DRV | done: see `COR_DRV_CLS_RECORD.md` section 3 |
| CLS | done: see `COR_DRV_CLS_RECORD.md` sections 4 and 5 |
