# ECS-S5-24 (WB10, replay gates): DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-24 (gap class G-DEF, replay gates; prerequisite ECS-S2-03, merged in `fbc6a0bb1`).
Stage: DES (producer). Findings: EQOA-A2-019, EQOA-A2-030, EQOA-A5-012 (definitions: `enterprise_quality_oversight/campaign_a/deliverables/ENTERPRISE_CAMPAIGN_B_C_HANDOFF.md`; register rows EDER-F-0049, EDER-F-0059, EDER-F-0168).
This file, `probes.py` and `../_s5_probe_lib.py` are fixed by `PREREGISTRATION.sha256`, committed and pushed before any probe of this instance runs. A change after that needs a dated amendment with a new hash; the first hash stays in history.

## Prior evidence considered (not reused as a result)

The earlier WB10 run (`enterprise_quality_oversight/eqo_closure/runs/wb10/`, pin `28c27cb89`: 6 failed, 66 passed, 1 skipped; the P6 gates q02, q08, q11 failed on the unclassified path `intergrax/platform/enterprise_audit/impact_map.py`) and later records (ECS-S5-21, ECS-S5-38 runs of the P6 closed-world file) bind to other revisions. They count only where revision and subject bytes match the run below; none is reused as this run's result.

## Probes

Revision rule: probes run once on a clean worktree whose HEAD is `origin/development` (fetched immediately before EXE) plus this documentation-only branch (changes under `docs/` only). The run revision and `git diff origin/development --stat -- intergrax agents applications tests` (must be empty) are recorded.

- Pytest probe `PT24` (one invocation, no xdist):
  `uv run pytest tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py tests/qualification/trace_x/test_trace_x_p6_adversarial_bundle.py tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py tests/qualification/trace_x/test_trace_x_p4_r5_closed_world.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py -q --tb=line -rs --junitxml=.tmp/proof/ECS-S5-24/run1/junit.xml`
  Nodes the findings name: `test_txp6_q02`, `q08`, `q10`, `q11` (P6 file), `test_txp5cw_q03`, `q04`, `q13` (P5 closed-world file), `test_txp4r5_q04` (P4 R5), `test_sxf_r1_q50` (STATE-X final R1).
- Static probe `ST24`: `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-24/probes.py .tmp/proof/ECS-S5-24/run1/static_results.json` (read-only; one JSON record per finding).

## Per finding: probe and oracle

| Finding | Probe | Oracle |
|---|---|---|
| EQOA-A2-019 P6 restart/resume surface changed after accepted evidence; P6 gates failed on an unclassified path | `PT24` P6 closed-world file (q02, q08, q10, q11) and P5 closed-world nodes (q03, q04, q13), plus `ST24.a2_019` (context: changed surface files) | All named nodes pass in junit (P6 and P5 files exit 0): `REFUTED_AT_REV` for the red-gate part (the gates hold at this revision; the 159/50 counts and owner-matrix equality are those the passing gates assert). Any named node red: `CONFIRMED_DEFECT`; root cause is found before any fix (a fix only for a real product defect, with a negative test; a gate is never relaxed). The `TRACE_X_P6_PASS1` adversarial bundle skip is recorded as not run, never as pass. The condition "pass at FCS" cannot be met here: the certifying run is ECS-S6-01 / ECS-S7-*. |
| EQOA-A2-030 DUP-X / ROADMAP-REPLAY-X / EBH-7 acceptance rests on artefacts absent from the repository | `ST24.a2_030` (named artefact and tracked logs; record wording; DUP-X test function count) | Named artefact absent and no tracked log or zip for the three subjects: `ARTEFACTS_ABSENT`, disposition `CONFIRMED_EVIDENCE_GAP` with a defined bounded re-execution whose artefact is kept (not reconstructed, no count claimed). Present: digests must match before use. The re-execution itself is outside this item's allowed test scope (DUP-X and ROADMAP-REPLAY-X gates are owned by ECS-S5-36 and the S2-03 replay window); it is recorded as `NOT RUN`. |
| EQOA-A5-012 STATE-X and TRACE-X closed-world gates not run after the 2026-10-30 replay | `PT24` STATE-X closed-world file and TRACE-X P4 R5, P5 closed-world and P6 closed-world files, plus `ST24.a5_012` (drift size) | All five gate files exit 0 with the named nodes passing: `REFUTED_AT_REV` for "gates not executed / unknown whether pass" at this revision (the run is the retained log). Any red: `CONFIRMED_DEFECT` and root cause; widening to whole directories only by ending with BLOCKED. The closure condition "certifying run at FCS by an independent auditor" is met later by ECS-S6-01 / ECS-S7-*; the independent acceptance of the classification of new durable families is AUD. |

Disposition vocabulary for DIS: `CONFIRMED_DEFECT`, `CONFIRMED_EVIDENCE_GAP`, `REFUTED_AT_REV`, `EXACT_BLOCKER` (names missing input and owner). Every disposition cites a manifest entry. AUD stays `PENDING` (a different agent writes the verdict); COR, DRV and CLS are recorded after AUD input only as far as the evidence allows.
