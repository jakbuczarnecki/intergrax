# AFS-W7-05 sixth row rulings at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Transcribed by the AFS-W7-05-P445 recorder on 2026-12-30. The ruling is that of an independent reviewer sub-session, item P444,
given on 2026-12-30 as an **advisory review by reading only**. The recorder rules on nothing, changes no status cell, promotes
no row and changes no register row. M3 is `af686cd497310f2133eae49caac86428a2a77546`.

## Rulings

### JUnit check

All 19 headers in `AFS_W7_05_FIFTH_evidence/` match the [fifth record](AFS_W7_05_FIFTH_ROW_RULINGS_M3.md).

### HRN-02: REFUSED (narrowest)

- The 4xx evidence condition is met: cause key at [DF-128](../ARCH_FREEZE_DEFERRED_FINDINGS.md), 5 green runs. The reviewer
  confirmed it by reading the `reject` handler (`:310-313`) not reading the body,
  `intergrax/tools/providers/http/service.py:41-43` and `intergrax/runtime/nexus/tools/invoker.py:1735-1751`.
- The red stays in the row B JUnit and invariant I-8 requires a class; that is reserved.
- Row S is settled (18 passed). INV-27 is carried by OD-AF-47 ruling 7.
- The remainder is for the Operator only (Q1). On yes: CLOSED-WITH-DECLARED-RESIDUAL.

### SEC-05: REFUSED (narrow)

- The reviewer's recorded confirmation is limited to the import-time limb: the whole 734-line patch was read; the table
  matches; no added line registers or mutates a catalog, sandbox or egress object; `database/handlers.py` newly imports
  `intergrax/integrations/relational_store_execution_adapter.py`, which has no registration or module-level call by grep.
- The executed-path limb is not equivalence: Windows, stubbed, not replayed, 148 files not searched, and Linux root behaviour
  cannot be shown by reading. Run 52013211953 does not carry today.
- The remainder is an Operator choice only (Q2).

### DOC-01: FAIL (LOW), stands

The remainder is for the Operator only (Q3) and depends on Q4.

### DEBT-04: REFUSED (narrowest), not Operator-only

T3 recorded `test_rw_runtime_timeout_enforced.py` as 65 passed; M3 has 59 passed, 6 skipped. Settlers: (T) a run with the extra
(evidence below); (R) a reviewer distinct from the closer for EDER-D-0569. Then CLOSED-WITH-DECLARED-RESIDUAL under OD-AF-109
point 8.3.

### AFS-W7-10 acceptance: not met apart from the reserved promotion

It needs the `mcp` run (evidence below), the DEBT-04 items and Q5.

## Findings

| Severity | Finding |
| --- | --- |
| MEDIUM | The two skip gaps (6 `llm-anthropic` nodes, 3 `with_mcp` nodes). |
| MEDIUM | The seven-path I-2 result is at `4b9e578ac5`, not the ENTRY head, and the gate test was not run. |
| MEDIUM | [DF-297](../ARCH_FREEZE_DEFERRED_FINDINGS.md). |
| LOW | The true cause of the 19 PostgreSQL nodes is not shown. |
| LOW | The 4xx probe script is not committed and the failure was never reproduced through pytest. |
| LOW | No `test-claim` / `test-record` trail. |

## Operator questions before ENTRY

The questions are recorded here only; none is answered.

| # | Question | Recommendation |
| --- | --- | --- |
| Q1 | "At af686cd4, are the 19 nodes of test_tool_life_x_l3_physical_postgresql_qualification.py class ENV (psycopg extra not installed and no PostgreSQL service on the frozen Windows machine without Docker; reopen: both available), is the intermittent red of test_l3_http_4xx_response_differs_from_lost_ack_uncertainty (DF-128, DF-299; 5/5 green on the M3 tree) class ENV (Windows test-side race), and is HRN-02 RESIDUAL on that basis?" | yes |
| Q2 | "For FRZ-SEC-05 at af686cd4: (A) do you authorise one Linux root run of test_reference_physical_egress_qualification.py (12 nodes) on a ref whose head is af686cd4, or (B) do you accept the unreplayed Linux-root equivalence of run 52013211953 as RESIDUAL?" | A if an existing workflow can target it with no tree change; otherwise B |
| Q3 | "At af686cd4, is the interaction_surface documentation defect in five documents (DF-240, DF-293), repaired docs-only after the pin, accepted as RESIDUAL for FRZ-DOC-01?" | yes |
| Q4 | "Do you approve adding the exact docs paths that executable_identity_violations(af686cd4, ENTRY head) returns to the EBH-7 allowlist as a held-path exception? At 4b9e578ac5 these are the five DOC-01 repair paths and the two Scenario Factory documents." | yes; compute once at the ENTRY head |
| Q5 | "At M3 af686cd4, do OD-AF-82 points 8 and 9 hold: EDER-D-0170 and D-0172 recorded closed on the AFS-W6-11-P402 non-implementer confirmation; EDER-D-0173 closing with the admission line?" (wording of the [carry review](AFS_W7_10_CARRY_REVIEW_M3.md)) | yes |
| Q6 | "At af686cd4, is the ec04 red (tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py::test_ec04_fixture_matches_ec03_exact_accepted_membership, run 52758776104, DF-292), already tolerated by OD-AF-111 point 2, classified known-red class OUT under invariant I-8?" | yes |
| Q7 | "May X1_IDS in scripts/governance/arch_freeze_counters.py gain FRZ-DEBT-02 and FRZ-DOC-06 as a held-path exception, so the AFS-W7-21 counter output matches OD-AF-82 point 2 / OD-AF-109 point 8.1?" | yes if ENTRY consumes the script output; otherwise defer with a recorded manual reconciliation |

## Counters as stated by the reviewer

Order: closed / declared residual / refused / FAIL / Operator-answered / W8; total 225.

| Case | Counters |
| --- | --- |
| Now | 180 / 31 / 3 / 1 / 5 / 5 |
| All yes with Q2 = B and the DEBT-04 work green | 180 / 35 / 0 / 0 / 5 / 5 |
| Q2 = A green | 181 / 34 / 0 / 0 / 5 / 5 |

## Not verified by the reviewer

Git identity; sha256 values; most JUnit bodies; the SEC-05 trace scripts; register rows; several OD texts; the Operator chat.

## Evidence added after the ruling (awaiting independent confirmation)

Recorder facts of item P445, no ruling.

### Run conditions

- HEAD of every run: `3006e9416e45d3d17938a05cf190763811d6b7d9` (origin/development at branch creation). At that HEAD
  `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` is empty.
- Windows, one pytest invocation per file, sequential, no xdist. No server was started, no Docker. No fix and no rerun.
- Environment: `uv sync --extra dev-ci --extra dev-ci-rag`, then each `uv run --extra <extra>` added its extra to the same
  environment. The three extras are declared in `pyproject.toml`. After the runs `uv.lock` and `pyproject.toml` are unchanged.
- In the JUnit files the host name, the local worktree path and the fixture's default database password are replaced by
  `REDACTED` and `REDACTED-LOCAL-PATH`; the sha256 values are of the redacted files as committed.
- No `igx_goal test-claim` / `test-record`: no goal item id was handed to this sub-session.

### Results

Files are in `AFS_W7_05_SIXTH_evidence/`. Free physical memory was measured immediately before each invocation (KiB, UTC).

Commands (each with `--junitxml=docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_SIXTH_evidence/<name>.xml`):

- `a_llm_anthropic_runtime_timeout`: `uv run --extra llm-anthropic pytest tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py`
- `b_mcp_lab_run_tenant`: `uv run --extra mcp pytest tests/unit/applications/test_afs_w7_10_lab_run_tenant.py`
- `c_postgresql_physical`: `uv run --extra integrations-postgresql pytest tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py`

| Name | Free RAM before | Collected: passed / failed / errors / skipped | JUnit s | sha256 |
| --- | --- | --- | --- | --- |
| `a_llm_anthropic_runtime_timeout` | 16013148, 21:06:20 | 65: 65 / 0 / 0 / 0 | 57.135 | `cc53dd4b92c77e38ae3731f7743642ebab525811e7101c6a58ee2b755120fbbf` |
| `b_mcp_lab_run_tenant` | 16503256, 21:08:32 | 13: 13 / 0 / 0 / 0 | 77.610 | `53f0b3e7c41c04e4cbe50cff7c17344dbd785d5141f762b056548dc7c42a37fc` |
| `c_postgresql_physical` | 16873460, 21:12:03 | 19: 0 / 0 / 19 / 0 | 124.669 | `14f91474d406f1a49e4e85122b50850cd90001c0574ac738acf127131035ee15` |

The six `llm-anthropic` nodes and the three `with_mcp` cases that were skipped before are part of the passed counts.

### Cause of the 19 PostgreSQL nodes

With `psycopg` importable, all 19 nodes error at setup: `TOOL-LIFE-X L3-PHYSICAL PostgreSQL required but unavailable at
localhost:5434/intergrax: ConnectionTimeout`. The autouse fixture calls `require_tool_life_postgresql`
(`tests/fixtures/tool_life_x_postgresql_qualification.py:50-65`), which fails and does not skip. So the nodes need a live
server; importability of `psycopg` alone is not enough.

Facts that bear on the wording of Q1:

- A process named `postgres` listens on port 5432 of this machine (`netstat`, PID 10104). The fixture default is port 5434, no
  `INTERGRAX_POSTGRESQL_*` variable was set, and no run connected to the 5432 listener. Whether that server would serve these
  nodes is not established. The statement "no PostgreSQL service on the frozen Windows machine" is therefore not confirmed.
- `.github/workflows/unit-tests.yml:445-461` defines a `postgres:16.6` service on 5434 for the full-profile gate shards. The
  [final certification run](AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md) digest holds no result for this file.

### Q2: existing workflow

**No.** At this HEAD no `workflow_dispatch` workflow can run `test_reference_physical_egress_qualification.py` (under
`tests/integration/runtime/sandbox/reference_substrate/`) as root on ubuntu at a chosen ref without a tree change.

- Dispatchable workflows: `unit-tests.yml` (inputs `profile`, `qualification_sha`, `sdd_base_sha`, `ebh7_test_execution_sha`,
  `ebh7_evidence_publication_sha`, `evol_test_execution_sha`; no test-path input), `enterprise-audit.yml` and
  `enterprise-audit-nightly.yml` (input `mode`), `llm-network-smoke.yml`, `sync-repository-metadata.yml` (no inputs).
- No file under `.github/workflows/` or `scripts/` names the test file or its `reference_substrate` directory, and no workflow
  step uses `sudo`. The preflight requires root or `CAP_NET_ADMIN`
  (`tests/integration/runtime/sandbox/reference_substrate/preflight.py:94`).

## EDER-D-0569 independent closure review

Item AFS-W7-10-P446, 2026-12-30: reviewer sub-session distinct from the closer and re-executor; advisory; reads only; re-ran
nothing. Transcribed as handed to the recorder.

**Verdict: CONFIRMED on committed records.**

- Condition (`register.jsonl:808`): independent B6 re-execution at the freeze pin, including the replay dispatch.
- Shown by [`EBH_7_B6_G9_VERDICT_RECORD.md`](../../EBH_7_B6_G9_VERDICT_RECORD.md) `:18-22` (the auditor dispatched run
  52577791260 once and judged it: 769 tests, 760 passed, 9 registered skips, 0 failed),
  `ebh_7_p03_independent_replay/MANIFEST.json:21-35` and `L3_REPLAY_RECORD.md:38`.
- This cures the earlier NOT MET ([closure record](AFS_W7_10_EDER_CLOSURE_AT_M3.md) `:68`, DF-252). Independence: OD-AF-106;
  consent: OD-AF-105. M3 = FCS = `af686cd4` ([M3 pin record](../AFS_W6_11_M3_PIN_G9_RECORD.md) `:5`). Partial 0.
- The closer is the re-executor (not distinct); this review is the first check by a distinct party.

| Severity | Finding |
| --- | --- |
| LOW | The `reviewed_by` / `closure_evidence` text of row `:808` is stale (three statements). |
| LOW | The row names no reviewer of record. |
| INFO | The head and snapshot fields predate the closure. |
| INFO | Several point-in-time records still say the row is open; identity-bound files: supersede by a note, do not edit. |

Limits: the run executed at replay head `5f0d22e1`, with identity by the allowlist check; the re-execution is a hosted
dispatch; the OD records are chat transcriptions; the JUnit is not committed. Not verified: the run on GitHub, git facts, any
test or checker run, the register schema.

The register row text correction is deferred (the register is not edited in this change) and is logged as
[DF-300](../ARCH_FREEZE_DEFERRED_FINDINGS.md).

## AFS-W6-13 / N3 status

Read-only fact check of 2026-12-30, handed to the recorder; the recorder read each cited line.

- [Closure table](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md) `:141-158` (PR 2414) re-rules row 6
  CLOSED-with-residual and records 10/10, as the advisory reviewer's ruling.
- All 7 `roadmap_replay_x` test files (423 nodes) have completed results with 0 failed: four files from run 52758776104
  (357, 8, 16, 16 passed; [digest](AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json) `:2866-2905`) and three from local
  segment C (26 passed; [suite runs](../w6_audits/AFS_W6_13_M3_SUITE_RUNS_G9.md)).
- Remaining record issues found: DF-287 lacked a note of the hosted result, and
  [the freeze certifying run record](AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md) `:204` still says AFS-W6-13 NOT MET. Both get
  a dated, append-only note in this change. The table `:158` words the acceptance as the reviewer's 10/10.
