# AFS-W6-03 independent verdict: TOOL-LIFE-X RA-1 re-audit and DIST-SCALE-X at the scoped ceiling

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (Stage W6, AFS-W6-03; acceptance: verdicts CLOSED per N3; evidence V-AUD; contract C-AUD)
Legacy refs: PT-Q08, PT-Q09, T-IGX-052-F.
Package audited: `docs/project/maintainers/qualification/arch_freeze_program/afs_w6_03/AFS_W6_03_AUDIT_PACKAGE.md` (sha256 `0551c529045d7fdca5a9861d83c829d793c2296fb8e9d5a640f8d9dd9f9b9882`, merged in #2154).

## Verdict summary

| Family | Verdict | Short reason |
| --- | --- | --- |
| TOOL-LIFE-X (RA-1 re-audit) | **CONDITIONAL** | Every executable criterion re-run at the pin is green and matches the DS-3 baseline exactly; the `invoker.py` drift after DS-3 is covered by execution. Open: F-03 and F-04 (**OPERATOR-RULING-NEEDED**) and C-4 part (2) (L2 inventory entry not yet made). |
| DIST-SCALE-X (scoped envelope) | **NOT CLOSED** | The scoped envelope declared by the parent closure rests on WL-7 1 h evidence and RabbitMQ / Celery / Docker dimensions that two independent reviews (ECS-S5-34) found invalid or not proven; dimension J reuse evidence is stale at the pin. The only independently accepted ceiling is narrower than the declared envelope. 14400 s soak: **NOT PROVEN** (stated, not waived). |

Neither family is CLOSED per N3 by this record.

## Independence statement

- Auditor: AI agent session (Claude Code), host session `local_11da1461-1388-444e-977b-5f04f703d652`, CLI session `b6dc6e27-99a2-4f12-8f4d-06c8619b7303`, role `independent-quality-auditor`, started for W6 audits only.
- Distinct from: the planner/orchestrator (session `2507f248-c217-445f-bb9b-cff9fc52ab09`, side-session root `local_c5060c4a-b621-4b84-8571-5809de57e900`), the executor that wrote the package, every implementer of the audited code and tests, every signer, the DS-3 auditor and the ECS-S5-34 reviewers. This session wrote no audited material and changed no product code, test or record other than this file.
- Limits: same model family as other campaign sessions. Whether an AI session satisfies RM@499 / Q2 independence is an Operator matter (stated in ECS-S5-34-V and AUD-TOOLLIFE2); this record does not decide it. Prior records were read as claims; their commands were re-run where the light budget allowed.

## Pins and tree identity

| Item | Value | Check |
| --- | --- | --- |
| Audit pin S | `00234f0a3b38091a05d0b5306fb4cdf1e1110f27` (`origin/development` tip at audit start) | contains `18f8c0f3993c1473d2ff387123200807d3988619` (`merge-base --is-ancestor`, exit 0) |
| G2 | `bcb445293091656b47c22d6589b23398c0c23666` | `git diff --stat bcb44529 S -- intergrax agents applications`: empty |
| FCS | `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` | ancestor of S; `git diff --quiet FCS S -- intergrax agents applications`: exit 0 |
| Held paths | `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` | `FREEZE_HOLD: 0 held path(s) changed since bcb445293..., 0 without a valid exception` |
| DS-3 pin | `2765679a5e4e388e7de27a083a99325bbfc08d89` | ancestor of S |
| `intergrax/runtime/nexus/tools/invoker.py` at S | sha256 `42932f2c4f464dcc79648813eca0d3070d79158168652e0e0e1a98bada3f7e77` | |

## Preregistration

Written to `.tmp/session/audit-w6-03/PREREG.md` before any test run (sha256 of the main part before the supplement: `9085703978567e0a5fc2005a23ac44ce0e9f22f516bb0db2a052ca49d741dd1f`; after the supplement, which was appended before the supplementary run: `94878ad6797c63d79ccddcc1b317cce36e65e99b4e04c9f68edc1103cb46c02d`). Content:

- TOOL-LIFE-X expectations (DS-3 baselines): G3 38 passed; G5 5 passed; G6 67 passed over the 12 F8 files; G8 6 passed; G9 `invoker.py` commits `2765679a5..S` listed and classified.
- Rule TOOL-LIFE-X: CLOSED iff G3, G5, G6, G8 green, G9 drift covered, and C-4, F-03, F-04 carry no open blocking condition; any red test -> NOT CLOSED; tests green but C-4 open or F-03/F-04 Operator-reserved -> CONDITIONAL (OPERATOR-RULING-NEEDED where reserved); lower counts or weakened assertions -> investigate / NOT CLOSED.
- DIST-SCALE-X expectations: the four light files green (skips judged individually); checklist rows re-stated against S; rows 11/16 PASS (SCOPED) only; 14400 s NOT PROVEN.
- Rule DIST-SCALE-X: CLOSED (scoped envelope) iff light files green, every checklist row PASS or PASS (SCOPED) with evidence valid at S, and the 4 h exclusion has a recorded basis; otherwise CONDITIONAL / NOT CLOSED with cause.
- Supplement (G9-supp): the `invoker.py` dependents touched by the two post-DS-3 commits must show 0 failed; red -> TOOL-LIFE-X NOT CLOSED.

## TOOL-LIFE-X: results at S

All runs: Windows, `uv run`, no xdist, unique `--basetemp .tmp/pt/audit-w6-03/<id>`, one run each.

| ID | Command | Result | DS-3 baseline | Verdict |
| --- | --- | --- | --- | --- |
| G3 | `uv run --extra mcp pytest tests/unit/runtime/tools/test_tools_side_effect_safety.py` | 38 passed, exit 0, 31 s | 38 passed | PASS |
| G5 | `uv run --extra mcp pytest tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py` | 5 passed, exit 0, 41 s (whole module, in order) | 5 passed | PASS |
| G6 | `uv run --extra mcp pytest <12 F8 files, list in TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md section 5>` | 67 passed, exit 0, 46 s | 67 passed | PASS |
| G8 | `uv run pytest tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py` | 6 passed, exit 0, 10 s | 6 passed | PASS |
| G9 | `git log 2765679a5..S -- intergrax/runtime/nexus/tools/invoker.py` | 2 commits (below) | rerun condition | PASS (covered) |
| G9-supp | `uv run pytest` over `tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py`, `..._batch_b_real_governance_authorization.py`, `..._batch_b_retry_idempotency_unknown_outcome.py`, `..._batch_c_stalled_abandoned_recovery.py`, `..._p6_terminal_classification_symmetry.py`, `..._independent_review_defects.py`, `test_ecs_s5_42_p39_interrupted_wait.py` | 84 passed, exit 0, 15 s | n/a (not in DS-3) | PASS |

Note: the package names the G3 path `tests/unit/tools/...` and the G8 path under `external_operations/`; the files actually live at `tests/unit/runtime/tools/test_tools_side_effect_safety.py` and `tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py` (the package said "confirm with find"; confirmed).

### G9 drift classification (`invoker.py`, DS-3 pin to S, +62 / -3 lines)

| Commit | Change | Reached by | Classification |
| --- | --- | --- | --- |
| `45171b1349` ECS-S5-42-P39 (#2009) | New `_record_broken_wait_terminal`: a non-timeout exception during the caller's wait records UNKNOWN while the worker future is unsettled (cancel if queued), the tool's own outcome when settled; `complete_attached` moved into the helper | G6 (F8 terminal lifecycle), G8 (C0 terminalisation path is adjacent, unchanged), G9-supp (`test_ecs_s5_42_p39_interrupted_wait.py`, batch B unknown outcome) | Semantic narrowing toward UNKNOWN (fail-closed); covered by execution; no expectation weakened in the G-sets |
| `c0c9d75143` ECS-S5-39-OPP (#2018) | OPD-16a: with no authorization port, a side-effecting tool needs an applicable declarative rule, else `NO_APPLICABLE_RULE` refusal | G3, G6, G9-supp | Stricter admission (fail-closed). The same commit edited three TOOL-LIFE-X test fixtures (batch B governance, batch B retry, batch C) only to supply an `allow` inline rule so the lifecycle path is still reached; assertions unchanged (diff read). Not a weakening |

### Dispositions

- **C-4 (F-13), disclosure addendum: PARTLY MET.** Contrary to the package text (item 1 says the addendum is missing), the addendum exists at S: section "Disclosure addendum (DS-3 audit, C-4)" of `TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` (added by `d97a6190d4`, #2052; file sha256 `1c1f141b3b83aac076051ab605bdfe8bbacccdca71651496372531288c3947ea`). Its content matches OD-TLX-D item (1) (`SIGN-4_TLX/SIGNED_DECISIONS.md`, sha256 `672518014018fb4ab88eaf22d4c87b47abbf7478423418ca26448bc4cd38c32c`): `a5f813a2c`, four tests red to `1548640708`, "63 passed" only at `60a3ad53b`, reconciliation by `ec105a789`. Auditor decision: the disclosure part of C-4 is **met**. OD-TLX-D item (2) (add `test_tools_side_effect_safety.py` to the standing mandatory L2 inventory) is signed YES but **not done**; the addendum itself says so. Open, administrative; ordinary documentation change for the orchestrator (not made here).
- **F-03 (no external review artifact for the 2026-10-26 acceptance): OPERATOR-RULING-NEEDED.** AUD-TOOLLIFE2 classifies it as Operator-level and out of scope of OD-TLX-D. Options for the Operator: (a) accept this W6-03 record plus DS-3 as the independent review artifact for the code-level criteria, which requires ruling that an AI auditor session satisfies RM@499 independence; (b) waive; (c) keep open. The auditor does not decide it.
- **F-04 (exit criteria 7/8 narrowed through OD-EC7): OPERATOR-RULING-NEEDED.** OD-EC7 (`TOOL_LIFE_X_R4_OD_EC7_RECORD.md`) is an Operator-approved scope narrowing; whether the narrowed EC7/EC8 suffice for N3 CLOSED is a requirement matter reserved to the Operator. Code-level evidence for the narrowed scope (Batch C L2) is green at S (G9-supp).
- **F-12 (17-module L3/TL11 set not enumerated): still open, LOW.** Not run here (L3/TL11, Docker PostgreSQL L3 are heavy / frozen environment).
- **DS-3 rerun condition: MET.** G3, G6, G8 re-run at S after both `invoker.py` changes; counts identical to DS-3.

**TOOL-LIFE-X verdict: CONDITIONAL.** It becomes CLOSED per N3 when (1) the Operator rules F-03 and F-04 (including AI-auditor independence), and (2) C-4 item (2) is recorded in the L2 inventory. No code-level defect found.

## DIST-SCALE-X: results at S

### Light runs

| Command | Result |
| --- | --- |
| `uv run pytest tests/qualification/dist_scale_x/test_dist_scale_x_l1_catalog_integrity.py tests/qualification/dist_scale_x/test_dist_scale_x_l2_evidence_contract_gates.py tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py tests/qualification/dist_scale_x/test_dist_scale_x_review_defects.py` | 132 passed, 1 skipped, exit 0, 61 s |
| Skip | `test_dist_scale_x_review_defects.py::test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run`: "NOT RUN, not a pass: ... every entry is stale" |
| Skip investigated (`p5_j_evidence_contract.reuse_evidence_violations`) | all 5 dimension J reuse entries (J-01, J-02, J-04, J-07, J-08) resolve in history but are **stale**: the cited harness files (`wl_03_hot_key_contention.py`, `wl_06_rabbit_broker_storm.py`, `wl_04_http_physical_qualification.py`, `wl_06_retry_storm.py`) changed since the cited SHAs `8656fb7d8c` / `e6020efc3f` |
| Committed native evidence digests | `sha256sum -c SHA256SUMS.txt` in `enterprise_campaign/ECS-S5-34/evidence_dist_physical_20261212` (19 OK) and `..._20261213` (12 OK): 31/31 OK |

### Checklist rows (L9 matrix) re-stated at S

Sources: `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` (sha256 `979011f5...c19`), `INDEPENDENT_REVIEW_DIST_SCALE_X.md` (verdict NOT ACCEPTED / AUDIT FAIL, sha256 `6c543163...07dc`), `INDEPENDENT_REVIEW_S5_34_V.md` (ACCEPTED AT A SCOPED CEILING, sha256 `d130bd72...14`), `INDEPENDENT_REVIEW_S5_34_V2.md` (findings N1-N4, E1-E3 CLOSED WITH RESIDUE, ceiling not widened, sha256 `460329b3...10ed`).

| Row | Parent closure claim | Independently valid at S | Auditor |
| --- | --- | --- | --- |
| 1 WL-1..7 spec + harness | PASS / PARTIAL | spec present; WL-7 harness of the closure run was not the locked WL-7 workload (review F2); corrected harness never run physically | NOT PROVEN (harness) |
| 2 adapters MB-1..5 | ALREADY PROVEN | RabbitMQ / Celery / HTTP targets outside the accepted ceiling | NOT PROVEN |
| 3 multi-worker | ALREADY PROVEN | native PostgreSQL runs only, out of the locked profile | SCOPED (out of profile) |
| 4 overload | ALREADY PROVEN | not in the accepted ceiling | NOT PROVEN |
| 5 retry storm WL-6 | ALREADY PROVEN | RabbitMQ target outside the ceiling; J-02/J-07 reuse stale | NOT PROVEN |
| 6 hot key WL-3 | ALREADY PROVEN | native WL-3 inside the ceiling (out of profile); J-01 reuse stale | SCOPED (out of profile) |
| 7 crash / restart | PASS | P4 G/H native runs inside the ceiling, out of profile; cited Docker-era runs have only `run.log` (review F5) | SCOPED (out of profile) |
| 8 partial failure | PASS | P4 F half without manifest (F5); P5 I manifests local only (F6) | NOT PROVEN |
| 9 tenant stress WL-2 | ALREADY PROVEN | native WL-2 inside the ceiling, out of profile | SCOPED (out of profile) |
| 10 resource exhaustion | PASS | `p5_resource_exhaustion.py` needs RabbitMQ; not run (F10) | NOT PROVEN |
| 11 soak M WL-7 | PASS (SCOPED), 1 h `wl07-soak-c8e86ebef60e` | manifest environment mismatch (F1) and single-tenant single-thread loop, not WL-7 (F2); WL-7 at any duration outside the ceiling; 14400 s NOT PROVEN | NOT PROVEN |
| 12 chaos N | PASS | Docker / RabbitMQ chaos targets not run (F7, F8, F12) | NOT PROVEN |
| 13 zero invariant violations | PASS | holds only for the runs inside the ceiling | SCOPED |
| 14 capacity envelope | ENVELOPE_ONLY | document present; rests on rows 2-12 | documentary only |
| 15 failure envelope | ENVELOPE_ONLY | document present; rests on rows 2-12 | documentary only |
| 16 blockers = 0 | PASS (SCOPED) | consistent with row 11 only if row 11 holds; it does not | NOT PROVEN |

SAC: `SAC-DIST-SCALE-X-v1` with the WL-7 1 h amendment (`DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md`) and the 4 h deferral (`DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md`, Operator 2026-10-28) are recorded; no silent amendment found. The 4 h exclusion has a recorded basis; it is **NOT PROVEN, not waived** by this record.

Harness drift: `tests/qualification/dist_scale_x` and `testing_support` changed after the last independent re-check (`7a96960f7`, V2): 11 commits, 16 files, +1135 / -97 (e.g. `56b20f9fef` ECS-S5-42-P2, `7e28e1222c` ECS-S5-42-P30 stale-J refusal). These were not independently reviewed; the light files above pass at S.

**DIST-SCALE-X verdict: NOT CLOSED** for the scoped envelope declared by the parent closure. Paths to CLOSED (each needs the Operator; none is decided here): (a) an Operator ruling that narrows the DIST-SCALE-X scoped envelope for N3 to the independently accepted ceiling of ECS-S5-34-V (PostgreSQL-only native runs, out of the locked profile; no WL-7, no RabbitMQ / Celery / Docker) with rows 11/16 and the capacity/failure envelopes reworded to match, then a re-audit of that narrowed envelope; or (b) physical runs of the locked profile (RabbitMQ, Celery, Docker targets, WL-7 at least 3600 s on the corrected harness) and fresh dimension J evidence, which the Operator freeze (no Docker) currently forbids.

## Not run (heavy, Operator mode or frozen environment)

| Item | Exact command | Reason |
| --- | --- | --- |
| Full TOOL-LIFE-X 29-file set | `uv run --extra mcp pytest <29 files of package appendix A>` | beyond the light budget; family requalification |
| TOOL-LIFE-X Docker PostgreSQL L3 | `uv run pytest tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py` | Docker (C10/C15 freeze) |
| DIST-SCALE-X P1-P6 batches, P2 L3/L4 | `uv run pytest tests/qualification/dist_scale_x/test_dist_scale_x_p<N>_qualification_batch.py`, `.../test_dist_scale_x_p2_l3_l4_qualification.py` | physical backends (PostgreSQL, RabbitMQ, Celery, Docker) |
| WL-7 soak (3600 s or 14400 s) | WL-7 profile driver per `DIST_SCALE_X_P6_ENVELOPE_RECORD.md` | physical, hours long, RabbitMQ / Celery |

## DF candidates (ACCEPTANCE FIRST, not fixed here)

- **DFC-W6-03-1 (LOW, documentation):** the W6-03 package states the C-4 addendum is missing; it exists since `d97a6190d4` (#2052). Package text stale.
- **DFC-W6-03-2 (LOW, documentation):** package paths for G3 and G8 test files are wrong (see note above).
- **DFC-W6-03-3 (MEDIUM, evidence):** all five DIST-SCALE-X dimension J reuse entries are stale at S; `test_p5_j_current_entries_resolve_in_this_clone_or_are_not_run` reports NOT RUN, so dimension J has no current evidence.
- **DFC-W6-03-4 (MEDIUM, evidence/records):** the DIST-SCALE-X parent closure still reads row 11 / 16 PASS (SCOPED) on the 1 h run that ECS-S5-34 found invalid (F1, F2); the records carry correction notes but the parent disposition is unchanged.
- **DFC-W6-03-5 (LOW, administrative):** OD-TLX-D item (2) signed but `test_tools_side_effect_safety.py` is not in the standing mandatory L2 inventory.

## Not established by this record

No product defect claim; no parent status, roadmap label, FRZ row or IIAC record change; no decision on AI-auditor independence, F-03, F-04, envelope narrowing or the 4 h soak; no stability under repetition (one run each) or mutation testing.

## Addendum A1 (2026-12-18): application of the Operator rulings

Auditor session: `local_11da1461-1388-444e-977b-5f04f703d652` (same auditor as the verdict above). Addendum pin: origin/development `60e71d74a0f9280f368140e8b2416454047ba49f`.

Ruling source: `OPERATOR_DELEGATED_RULINGS_2026-12-17_W6.md` (merged in #2167, `43ae4352431c3e70bc481f72202edc28151197d4`; file sha256 `22e14cd0e2eda08bca60c96db434904e9b8269db7368848f713a09ab904d26fd`), ratified by the Operator in chat on 2026-12-18 ("Ratyfikuję #2167"; English gloss: "I ratify #2167"), as relayed by the orchestrator session. Rulings applied: R-W6-03-F03, R-W6-03-F04, R-W6-03-DSX.

Tree identity: `git diff --stat 00234f0a3b38..60e71d74a0f9 -- intergrax agents applications tests/qualification/dist_scale_x tests/unit/runtime/tools tests/unit/runtime/external_operations tests/unit/runtime/nexus/tools` is empty, so the code-level results above still hold at the addendum pin. Confirmation run at the addendum pin: `uv run python -m pytest -q --basetemp .tmp/pt/audit-w6-addenda tests/unit/runtime/tools/test_tools_side_effect_safety.py`: 38 passed (same as G3 and DS-3).

Independence note: R-W6-03-F03 rules that an AI auditor session satisfies RM@499 independence, and this session is such an auditor. The ruling is applied as the Operator's decision; this addendum does not judge its own independence.

### A1.1 TOOL-LIFE-X

| Open condition (verdict above) | Ruling or record | Auditor check | Status |
| --- | --- | --- | --- |
| F-03: no independent review artifact; RM@499 independence | R-W6-03-F03: option (a) chosen; the W6-03 audit plus DS-3 is the independent review artifact for the code-level criteria; an AI auditor session distinct from planner, implementer, executor and signer satisfies RM@499 independence | The ruling answers exactly the option the verdict offered; the independence statement above (distinct roles) is unchanged | Resolved |
| F-04: EC7/EC8 narrowed through OD-EC7 | R-W6-03-F04: OD-EC7 narrowing approved (`TOOL_LIFE_X_R4_OD_EC7_RECORD.md`, sha256 `ff824176f1d4b1dc3a79a3c9a9408f2206bc663d79c54ca8221ed44bf78927af`) | Code-level evidence for the narrowed scope (Batch C L2) was green at S (G9-supp) | Resolved |
| C-4 item (2): `test_tools_side_effect_safety.py` in the standing mandatory L2 inventory (DFC-W6-03-5) | Section 5a of `TOOL_LIFE_X_R4_FINAL_ROOT_CAUSE_AND_PARENT_ACCEPTANCE_EVIDENCE.md` (added in #2167; file sha256 `f19a26cbbcbe89a1421a6261891e3aad11020844f366568a4ab1bbb30473fe72`) | Checked against OD-TLX-D item (2) (`SIGN-4_TLX/SIGNED_DECISIONS.md`, sha256 `672518014018fb4ab88eaf22d4c87b47abbf7478423418ca26448bc4cd38c32c`): "(2) YES: test_tools_side_effect_safety.py is added to the standing mandatory L2 inventory." Section 5a adds exactly that file, path correct (`tests/unit/runtime/tools/`), as a separate mandatory entry next to the 12-file L2 command, without re-attributing the historical "67 passed". The cited count (38) matches G3, DS-3 and the confirmation run. OD-TLX-D does not name the document that holds the inventory; the R4 evidence record, whose section 5 is the L2 command set, is a reasonable home. | Met |

Preregistered rule (verdict above): CLOSED iff G3, G5, G6, G8 green, G9 drift covered, and C-4, F-03, F-04 carry no open blocking condition. All parts now hold.

**TOOL-LIFE-X verdict (A1): CLOSED** per N3, at the code-level criteria of the RA-1 re-audit, with F-03 resolved by Operator ruling (AI-auditor independence) and F-04 by the approved OD-EC7 narrowing.

Auditor's own judgement on whether the rulings close the family: yes, for the conditions this verdict set. What remains outside the closure and is not claimed:

- F-12 (LOW): the 17-module L3/TL11 set is not enumerated.
- OD-TLX-D item (3) (auditor replay of the Batch B L2 set, the F8 67/67 inventory and the L3/TL11 17-module set with `--extra mcp`): the L3/TL11 part was not run here (Docker PostgreSQL L3, frozen environment; see "Not run").
- Stability under repetition and mutation testing were not established.

None of these was a condition of the preregistered rule.

### A1.2 DIST-SCALE-X

R-W6-03-DSX narrows the DIST-SCALE-X freeze claim (a requirement change) to the ceiling this audit accepted (ECS-S5-34-V: PostgreSQL-only native runs, out of the locked profile).

| Rows | Status at S (verdict above) | Under the narrowed scope |
| --- | --- | --- |
| 3, 6, 7, 9 | SCOPED (out of profile) | Inside the claim, as SCOPED (out of profile) |
| 13 | SCOPED (holds only for the runs inside the ceiling) | Inside the claim, limited to those runs |
| 1, 2, 4, 5, 8, 10, 11, 12, 16 | NOT PROVEN | Excluded from the claim; recorded NOT PROVEN, not passed. Row 11 covers WL-7 at any duration and the 14400 s soak |
| 14, 15 | documentary only | Not evidence; no claim rests on them |

Evidence for the rows inside the claim, unchanged at the addendum pin: committed native evidence digests 31/31 OK (`enterprise_campaign/ECS-S5-34/evidence_dist_physical_20261212` and `..._20261213`); light DIST-SCALE-X files 132 passed, 1 skipped at S (no delta since).

Auditor's own judgement: the ruling, as written, settles the scope question but does not by itself close the family. Path (a) of the verdict above asked for the narrowing **and** for rows 11 and 16 and the capacity and failure envelopes (rows 14, 15) to be restated to match. That restatement has not been made. `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` still reads row 11 and row 16 as PASS (SCOPED) on the invalid 1 h run, and the envelope documents still rest on rows 2-12. The ruling itself keeps DFC-W6-03-4 open and asks for a correction record. While the family's own closure record states more than the narrowed claim, closing the family would publish two inconsistent dispositions.

**DIST-SCALE-X verdict (A1): CONDITIONAL** at the narrowed scope. The rows inside the claim (3, 6, 7, 9, 13) are independently accepted. What remains for CLOSED:

1. A correction record for the parent closure (DFC-W6-03-4) that:
   - restates rows 11 and 16 as NOT PROVEN and excluded;
   - restates rows 1, 2, 4, 5, 8, 10 and 12 to match;
   - marks the capacity and failure envelopes (rows 14, 15) as limited to the narrowed ceiling.
2. An auditor check of that record.

No new physical run is needed, and none of the excluded rows is required.

Open and unchanged:

- DFC-W6-03-3: dimension J reuse is stale; it supports no row inside the claim.
- The DIST-SCALE-X harness drift after V2 (11 commits) was not independently reviewed; the claim rests on the committed evidence at its own SHAs.

### A1.3 Status changes made by this addendum

| Family | Before | After (A1) |
| --- | --- | --- |
| TOOL-LIFE-X | CONDITIONAL | CLOSED |
| DIST-SCALE-X | NOT CLOSED | CONDITIONAL at the narrowed scope (R-W6-03-DSX) |

DFC-W6-03-5 is closed by section 5a. DFC-W6-03-1..4 are unchanged.

## Addendum A2 (2026-12-18): auditor check of the DFC-W6-03-4 correction record

Auditor session: `local_11da1461-1388-444e-977b-5f04f703d652`. Pin: origin/development `622085aa2abf1c5754959351ad465def5b947e0e` (merge of #2172). `git diff --stat 60e71d74a0f9..622085aa2abf -- intergrax agents applications tests` is empty.

Record checked: `DIST_SCALE_X_PARENT_CLOSURE_CORRECTION_W6.md` (sha256 `4f8c22f01e312a79250917a6d33c185045fc4541d18e6e739ad9c11ed70a58ff`), and the dated pointer note at the top of `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` (sha256 after #2172 `c0e85a004542c34f1ee26e1b44793cd9426a179fc8f806d8af674066e61178cd`; the #2172 diff to that file is the 2-line note only).

### A2.1 Checks against A1.2 item 1

| Requirement (A1.2) | Finding | Result |
| --- | --- | --- |
| Rows 11 and 16 restated NOT PROVEN and excluded | Section 2 rows 11 and 16 read NOT PROVEN, Excluded. The record cites F1 and F2 and states that the 1 h evidence stays invalid. It claims WL-7 at no duration. | Met |
| Rows 1, 2, 4, 5, 8, 10 and 12 restated to match | Each row reads NOT PROVEN, Excluded. Each stated reason matches the row table of the verdict above (for example, row 8 cites F5/F6, row 10 cites F10, row 12 cites F7/F8/F12). | Met |
| Envelopes (rows 14, 15) limited to the narrowed ceiling | Both rows read "Documentary only; limited to the narrowed ceiling", with no claim resting on them. Section 2 states the P7 envelope documents are valid only as documents bounded by the ceiling. | Met |
| Rows inside the claim match A1.2 | Rows 3, 6, 7 and 9 read SCOPED (out of profile), Inside. Row 13 reads SCOPED, limited to the runs inside the ceiling. | Met |
| Precedence over the parent record | Section 1 states "this record controls". The reconciliation carries a dated pointer that supersedes the row 11 and 16 PASS (SCOPED) dispositions and the conflicting rows and envelopes. | Met |
| No overclaim | The record claims no new run, no PASS beyond the audit and no status change. DFC-W6-03-3 and the harness drift note stay open. | Met |

### A2.2 Residual, non-blocking

- **DFC-W6-03-6 (LOW, administrative):** several subordinate records still describe the WL-7 1 h run (`wl07-soak-c8e86ebef60e`) or the envelopes in their pre-correction terms, and none carries a pointer to the correction record:
  - `DIST_SCALE_X_CAPACITY_ENVELOPE.md`
  - `DIST_SCALE_X_FAILURE_ENVELOPE.md`
  - `DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md`
  - `DIST_SCALE_X_M_EVIDENCE.md`
  - and the other DIST-SCALE-X records found by `grep -rln wl07-soak-c8e86ebef60e docs`

  The parent reconciliation's own header label (`CLOSED — OPERATOR SCOPED ACCEPTANCE`) and its section 0 line "L9 rows 11 / 16 PASS (SCOPED)" are covered only by the pointer note. This is not blocking: the family's closure record now defers to the correction record, which controls. A pointer note in each subordinate record would remove the remaining ambiguity.
- DFC-W6-03-3 (dimension J stale) and the unreviewed harness drift after V2 remain open as stated in A1.2. Neither supports a row inside the claim.

### A2.3 Verdict

The correction record meets A1.2 item 1. This check is item 2. DFC-W6-03-4 is closed.

**DIST-SCALE-X verdict (A2): CLOSED** per N3, at the narrowed scope of R-W6-03-DSX only:

- Inside the claim: rows 3, 6, 7 and 9 as SCOPED (out of profile), and row 13 limited to those runs.
- Excluded: rows 1, 2, 4, 5, 8, 10, 11, 12 and 16, which stay NOT PROVEN (not passed). This includes WL-7 at any duration and the 14400 s soak.
- Rows 14 and 15 are documentary only.

| Family | Before (A1) | After (A2) |
| --- | --- | --- |
| DIST-SCALE-X | CONDITIONAL at the narrowed scope | CLOSED at the narrowed scope (R-W6-03-DSX) |

New DF candidate: DFC-W6-03-6. Open and unchanged: DFC-W6-03-1, -2 and -3.
