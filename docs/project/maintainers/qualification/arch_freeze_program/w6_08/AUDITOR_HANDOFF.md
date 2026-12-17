# AFS-W6-08 independent auditor handoff (HIST-85 re-judging)

Status: NOT YET JUDGED. This package is prepared by the executor; the verdict needs an independent session.

Inputs (all in this directory unless noted):
- `PREREGISTRATION.md`: population, sampling rule, seed, pass bar.
- `HIST85_SAMPLE.jsonl`: the 34 sampled rows with the worker classification (the executor did not judge them).
- `draw_hist85_sample.py`: reproduces the sample (`python draw_hist85_sample.py <repo_root> <out>`).
- Source matrix: `docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_FRZ_85_FINAL_DISPOSITION_MATRIX.json`; checklist `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`; acceptance matrix `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`.
- Prior art for comparison only: `enterprise_quality_oversight/campaign_a/A3/hist85_sample.md` (30 of 33 agree; BND-05, PRD-07, BND-01 disputed).
- ENT-AUDIT run record: `RUN_RECORD.md`.

Auditor output (write under `docs/project/maintainers/qualification/iiac_evidence/ENT-AUDIT-X/audit/w6_08_<sha>/`): per-row agree/disagree, evidence level, reasoning, defect rows, verdict `PASS_SCOPED` or `FAIL` against the bar in `PREREGISTRATION.md`, plus the IIAC session manifest as in `audit/w5_11_38db015/`.
After a PASS_SCOPED verdict, ENT-AUDIT-X can be recorded CLOSED per N3 (ENT baseline accepted at 38db01540 with PASS_SCOPED audit and certification, and HIST-85 sample verdict). Open items carried: F-W511-005 (FRZ-AUD-10 COMPENSATING), DF-033.
