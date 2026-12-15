# ECS-S6-01: independent qualification statement (V-AUD)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S6-01; sections 1.5, 1.8, 4.1)
- Subject: [JOINT_QUALIFICATION.json](JOINT_QUALIFICATION.json), [EVIDENCE.md](EVIDENCE.md), [JOINT_QUALIFICATION_RECORD.md](JOINT_QUALIFICATION_RECORD.md)
- Joint qualification revision: `8d35a86a6e0638d6c043137ba5c66acac83d42ca` (#2068 integration delta; producer full re-run after #2070 repin per EVIDENCE.md)
- Verification worktree: `D:\Projekty\_wt\intergrax\ecs-s6-01-independent-vaud` @ `8d35a86a6e0638d6c043137ba5c66acac83d42ca`
- Prior scoped wave: `.tmp/proof/ecs-vaud-s6/VAUD_REPORT.md` (integration pin `969253d484cf72a50d5204bafaa01c36909a1234`)
- Producer re-run receipts: `.tmp/proof/ecs-s6-integr-rerun/` (integr-verify @ `969253d…`), `.tmp/proof/ecs-s6-post-2068/producer.log` (`all_gates_green` @ `8d35a86…`)
- Platform: Windows, Python 3.12.11, `uv`, `IGX_OPERATOR_HEAVY_TESTS=1` for pytest spot re-run, no xdist

**Overall verdict (ECS-S6-01 task acceptance): ACCEPTED.** The producer 20/20 joint record at `8d35a86a6e0638d6c043137ba5c66acac83d42ca` is independently confirmed within the limits below. This does **not** establish milestone **EC PRODUCT COMPLETE** (Part IV §4.1).

## Scope

In scope: ECS-S6-01 acceptance clause (20/20 results, authenticated strict run, residuals, independent confirmation on the same revision); structural confirmation of R20; read-only assessment of §4.1 P1–P4 for the joint qualification revision. Out of scope: mutating `JOINT_QUALIFICATION.json` or any `independent_confirmation` field; full Operator-tier re-execution of manifest R01–R07 and R09–R19 (explicitly not repeated per Operator V-AUD authorization); **EC CLOSED**; ARCH-FREEZE execution.

## Independence

The author did not produce `JOINT_QUALIFICATION.json`, did not run `run_joint_qualification.py` for this receipt, and did not set `independent_confirmation` in producer JSON. The author is a separate V-AUD sub-agent, **not** implementer session `local_843634fd-b0ab-49fa-bf16-9d8204d5d8eb`. Producer claims were available in the brief and in `.tmp/proof/` logs; structural gates and one manifest row were re-executed here.

## Pin and ancestry

| Check | Result |
|---|---|
| `qualification_revision` in record | `8d35a86a6e0638d6c043137ba5c66acac83d42ca` |
| Worktree `HEAD` | `8d35a86a6e0638d6c043137ba5c66acac83d42ca` |
| `qualification_revision` is ancestor of `origin/development` (`e5b20b8d33e65e45011bf3fd3210b7b71d24a593` when checked) | yes (`merge-base --is-ancestor` exit 0) |
| ECS-S5-43 `comparison_revision` | `8d35a86a6e0638d6c043137ba5c66acac83d42ca` |
| ECS-S5-44 `comparison_revision` | `8d35a86a6e0638d6c043137ba5c66acac83d42ca` |
| Producer post-#2068 log | `{"all_gates_green": true, "revision": "8d35a86…"}` |

## Verification performed (this session)

Full manifest R01–R19 pytest was **not** re-run. Checks below suffice for scoped C-AUD confirmation of the producer record shape and one binding run.

| # | Command | Exit | Matches producer |
|---|---|---:|---|
| 1 | `uv run python …/ECS-S6-01/check_joint_qualification.py` | 0 | yes (`all_gates_green`, R01–R20, `operator_heavy_tests`) |
| 2 | `uv run pytest …/s6_01/test_ecs_s6_01_joint_qualification_gate.py -q` | 0 | 3 passed |
| 3 | `uv run python …/ECS-S5-43/check_final_classification.py` | 0 | yes (matrix pin coherent) |
| 4 | `uv run python …/ECS-S5-44/check_completeness_matrix.py` | 0 | yes |
| 5 | `uv run pytest …/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py -q` (manifest **R08**) | 0 | 4 passed (independent) |

Producer Operator-mode timings and stdout tails: [JOINT_QUALIFICATION_RECORD.md](JOINT_QUALIFICATION_RECORD.md) and [JOINT_QUALIFICATION.json](JOINT_QUALIFICATION.json). Integr-verify re-run at `969253d…` and post-#2068 re-run at `8d35a86…` are cited in `.tmp/proof/` only (not duplicated here).

## ECS-S6-01 acceptance (task)

| # | Acceptance item | Verdict |
|---|---|---|
| 1 | 20/20 results (R01–R19 + R20) on one revision of `development` lineage | **MET** |
| 2 | Each row: `command`, real `exit_code`, evidence tail | **MET** (recorded; R08 re-executed) |
| 3 | Authenticated strict run (ECS-S1-13) among joint runs | **MET** (R08; independent pytest) |
| 4 | Residuals listed with owners | **MET** (`R20.residuals`: `[]`; `external_gates` names ARCH-FREEZE FCS/M3, EVOL-X, TRACE-X as `UNAVAILABLE`) |
| 5 | Independent confirmation on the same revision as qualification | **MET** (this statement @ `8d35a86…`) |

**Residual (non-blocking for task acceptance):** R01–R07 and R09–R19 exit codes are taken from the producer record and structural gate only; byte-for-byte independent repetition would be Operator-tier `run_joint_qualification.py` at `8d35a86…`.

## Part IV §4.1 — EC PRODUCT COMPLETE (milestone)

| ID | Condition | Verdict | Basis |
|---|---|---|---|
| P1 | R01–R19 each accepted separately with evidence; R20 joint accepted on one revision | **NOT_MET** | R20 scoped acceptance above; ECS-S5-43 reports **0 REUSED**, **88 INVALIDATED**, **34 REVALIDATION_REQUIRED** at `8d35a86…` — separate per-R acceptance and reuse closure are not established |
| P2 | Authenticated strict run 3/3 with STRICT witness on joint revision | **MET** | R08 green on `8d35a86…`; independent re-run exit 0 |
| P3 | 151 WBS tasks, 240 findings, 1073 EDER rows dispositioned once or exact external blocker; no EC-owned mandatory blocker; no unclassified invalidation | **NOT_MET** | ECS-S5-44 matrix @ `8d35a86…`: rows carry `PARTIAL`, `BLOCKED`, `EXECUTED_PENDING_AUDIT`, and similar — not terminal dispositions; checker passes shape, not §4.1 semantics |
| P4 | Results on `development`, bound to revisions (C11, C21) | **MET** | Record pinned to `8d35a86…`, ancestor of `origin/development`; classification and completeness pins match |

**Milestone §4.1:** **NOT_MET** (P1 and P3 fail; do not record **EC PRODUCT COMPLETE**).

## External program gates (recorded, not PASS)

| Gate | State in `JOINT_QUALIFICATION.json` | Effect |
|---|---|---|
| ARCH-FREEZE FCS | `UNAVAILABLE` | S7 closure blocked (external) |
| ARCH-FREEZE M3 | `UNAVAILABLE` | S7 closure blocked (external) |
| EVOL-X | `UNAVAILABLE` | EC-P-21 consumed state open |
| TRACE-X residuals | `UNAVAILABLE` | EC-P-21 consumed state open |

Roadmap posture for stage S7: **closure blocked** pending ARCH-FREEZE FCS and M3 (section 1.5, 2.0 S7 entry). **EC CLOSED** is not claimed.

## Findings

| Id | Severity | Finding |
|---|---|---|
| F-1 | INFO | Scoped V-AUD: one independent manifest re-run (R08) only; consistent with prior `VAUD_REPORT.md` methodology |
| F-2 | HIGH (milestone) | Ledger and evidence-reuse gaps (P1, P3) remain at `8d35a86…`; see [EC_PRODUCT_COMPLETE_RECORD.md](EC_PRODUCT_COMPLETE_RECORD.md) |
| F-3 | MEDIUM | `EVIDENCE.md` names GATE-V2 clause 4 re-pin (ARCH-FREEZE); no in-repo verifier record at this revision |