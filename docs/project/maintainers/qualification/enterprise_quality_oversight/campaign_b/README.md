# Campaign B omega evidence directory - charter template

> **NOT STARTED.** Template only (prepared 2026-12-14 under AFS-PREP-G2). It records no run, no verdict, no certificate and no PASS. Every value below is blank until the task named in it runs. It does not change any status in the ARCH-FREEZE registers.

Path basis: the directory `enterprise_quality_oversight/campaign_b/` is named by the Campaign B record row PT-D13 in `arch_freeze_program/WP12_TICKETS_DRAFT.md` and by item W6C-E3 of `arch_freeze_program/continuation/W6_CAMPAIGN_PREP_CHECKLIST.md`. The delivery specification (`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W6-01, AFS-W6-02) names no evidence directory and does not forbid this one. Planned files named by PT-D13: `CAMPAIGN_B_CHARTER.md`, `RUN_MANIFEST.json`, `RESULTS_B1.md` (not created here).

## 1. Scope

| Field | Value |
| --- | --- |
| Tasks | AFS-W6-01 (certifying evidence, B1W/B2W), AFS-W6-02 (independent audit, BA) |
| B-1 scope | W00..W19 - NOT STARTED |
| B-2 scope | W20..W35 incl. A6-006 semantic run and family sweeps - NOT STARTED |
| Tracked negative tests | NT-01..16 - NOT STARTED |
| Pinned SHA (frozen tree) | |
| FCS / G2 SHA | |
| Status | NOT STARTED |

## 2. Required inputs

| Input (from the specification) | Reference | Value | State |
| --- | --- | --- | --- |
| AFS-W4-04 (frozen tree) | | | NOT STARTED |
| AFS-W2-08 (diagnostic SHA, diagnostic runs) | | | NOT STARTED |
| AFS-W2-09 (tenant Campaign B record) | | | NOT STARTED |
| AFS-W5-01 (required for B2W) | | | NOT STARTED |
| Preregistration of runs | | | NOT STARTED |

## 3. Required runs

| Run set | Required | Executed | Reproducible at pinned SHA | State |
| --- | --- | --- | --- | --- |
| B-1 W00..W19 | | | | NOT STARTED |
| B-2 W20..W35 | | | | NOT STARTED |
| A6-006 semantic run | | | | NOT STARTED |
| Family sweeps | | | | NOT STARTED |
| 11 cheap B-1 runs (full audit replay) | | | | NOT STARTED |
| Heavy runs (sampled audit replay) | | | | NOT STARTED |
| NT-01..16 red-first check | | | | NOT STARTED |

## 4. Record fields (one row per run)

| Field | Value |
| --- | --- |
| Run id | |
| Wave / item | |
| Pinned SHA | |
| Command | |
| Start / end (UTC) | |
| Exit code | |
| Result digest (digest only, no gitignored logs) | |
| Executor | |
| Signer | |
| Reproduced by auditor (yes/no) | |
| State | NOT STARTED |

## 5. Independence rule for the auditor (AFS-W6-02)

The auditor must be distinct from the planner, the implementer, the executor and the signer of Campaign B. The audit covers: preregistration check, full replay of the 11 cheap B-1 runs, sampled replay of the heavy runs, red-first check of NT-01..16.

| Field | Value |
| --- | --- |
| Planner | |
| Implementer | |
| Executor | |
| Signer | |
| Auditor | |
| Distinctness confirmed by | |
| Audit verdict | NOT STARTED |
| Audit report path | |
