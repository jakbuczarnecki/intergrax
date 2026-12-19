# ECS-S5-23 (WB09, MCP, tools, skills): DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-23 (gap class G-DEC: A4-040, X-5; a missing result is an exact external blocker, settled in ECS-S7-07, and does not gate S5 or S6; soft prerequisite: A4-040 result, D-3).
Stage: DES (producer). Findings: EQOA-A2-027, EQOA-A4-040 (definitions: `enterprise_quality_oversight/campaign_a/deliverables/ENTERPRISE_CAMPAIGN_B_C_HANDOFF.md`).
This file, `probes.py` and `../_s5_probe_lib.py` are fixed by `PREREGISTRATION.sha256`, committed and pushed before any probe of this instance runs. A change after that needs a dated amendment with a new hash; the first hash stays in history.

## Probes

Revision rule: probes run once at `origin/development` (fetched immediately before EXE), tree identical to it except documents under `docs/`.

- Pytest probe `PT23` (one invocation, no xdist):
  `uv run pytest tests/unit/skills/test_skill_x_batch_c_versioning_provenance_recovery.py tests/unit/skills/test_skill_host_lifecycle_batch_a.py tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py tests/qualification/prod_q/test_prod_q_r1_r7_q_package_b_strict_serving_wiring_gate.py -q --tb=line --junitxml=.tmp/proof/ECS-S5-23/run1/junit.xml`
- Static probe `ST23`: `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-23/probes.py .tmp/proof/ECS-S5-23/run1/static_results.json` (read-only; one JSON record per finding).

## Per finding: probe and oracle

| Finding | Probe | Oracle |
|---|---|---|
| EQOA-A2-027 SKILL-X surface changed after acceptance; F-04 scope note obsolete; Batch C regression | `PT23` (skills lifecycle, versioning/provenance/recovery and strict serving wiring gates) plus `ST23.a2_027` (AST: `disable_skill`, `remove_skill`, `upgrade_skill` defined in `intergrax/skills/host_lifecycle.py`; lines in the roadmap and `docs/project/architecture/SKILLS.md` that still call disable/remove/upgrade unsupported or untested) | `PT23` exit != 0 for the skills or strict-serving files: `REGRESSED_AT_REV` (confirmed defect, for COR). Exit 0 and `SCOPE_NOTE_STALE`: `CONFIRMED_DOC_DRIFT` (the F-04 note is obsolete; COR = document and requalification update, independent). Exit 0 and `NO_STALE_NOTE`: `REFUTED_AT_REV`. In every case the acceptance-bound-to-old-SHA part is closed only by an independent requalification (AUD). |
| EQOA-A4-040 Tier-3 entrypoints serve with direct `uvicorn.run` instead of the hosting lifecycle engine | `ST23.a4_040` (AST over `applications/`: modules containing a `uvicorn.run(...)` call; modules calling `run_hosted_application`; qualification documents outside campaign dossiers that name A4-040 together with an Operator/D-3 accept/exception/fix statement) | Direct `uvicorn.run` modules empty: `REFUTED_NO_DIRECT_UVICORN`. Non-empty: `CONFIRMED_DIRECT_UVICORN` (product defect candidate recorded for COR; not fixed here). Whether direct serving is a fix-or-exception item is decision D-3 (X-5, ARCH-FREEZE owns delivery); when no result record is found the DIS records the exact external blocker "A4-040 result (D-3 / X-5)", which is settled in ECS-S7-07 and does not gate S5 or S6. |

Disposition vocabulary for DIS: `CONFIRMED_DEFECT`, `CONFIRMED_EVIDENCE_GAP`, `REFUTED_AT_REV`, `EXACT_BLOCKER` (names missing input and owner). Every disposition cites a manifest entry. AUD, COR, DRV and CLS are pending stubs.
