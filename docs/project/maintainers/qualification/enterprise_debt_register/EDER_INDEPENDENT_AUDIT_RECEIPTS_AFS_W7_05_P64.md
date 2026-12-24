# EDER independent audit receipts: six rows (AFS-W7-05-P64, DF-052 and DF-139)

| Field | Value |
| --- | --- |
| **Date** | 2026-12-24 |
| **Audited SHA** | `4f9b2dd0500d30d54aeae179f0d30465f878b972` (`development` tip fetched for this audit) |
| **Scope** | EDER-D-0081, EDER-D-0376, EDER-D-0403, EDER-D-0237, EDER-D-0449, EDER-D-0450 |
| **Specification** | `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` |
| **Independence** | I did not author, implement, review or merge any of the six rows, their closures or their repairs. I am not the session that applied the closures, not the session that repaired the records (commit `3f644ef831`) and not the campaign orchestrator. The orchestrator commissioned this audit and wrote the order. The stored pyright log for EDER-D-0237 was produced by the orchestrator, so I re-ran pyright myself. |

Paths: `RM` = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`; `Q` = `docs/project/maintainers/qualification`; `REG` = `Q/enterprise_debt_register/register.jsonl`. Line numbers are at the audited SHA unless a SHA is given.

## Auditor's own deviations

- I ran `scripts/maintenance/check_architecture_boundary_chaos.py` once (a read-only gate, neither pytest nor pyright; the order does not name it) to corroborate the stored log for EDER-D-0403.
- `uv run` created the `.venv` of my worktree. Helper scripts and extracts were written under my worktree `.tmp/`.
- Some read commands changed into a subdirectory of my own worktree.
- One command fed an empty heredoc to the system `python`, which failed with a console error. It read and wrote nothing and no result here depends on it.
- The goal test-claim and test-record steps were not used for the two pytest runs.
- pytest: 2 invocations (limit 3). pyright: 1 invocation (limit 1).

## Summary

| Row | Verdict |
| --- | --- |
| EDER-D-0081 | PASS |
| EDER-D-0376 | PASS |
| EDER-D-0403 | FAIL |
| EDER-D-0237 | PASS |
| EDER-D-0449 | FAIL |
| EDER-D-0450 | FAIL |

Totals: 3 PASS, 3 FAIL, 0 NOT DETERMINABLE.

## EDER-D-0081

**Closure condition (`REG:320`):** "Reconciled: Q-11 states that F-015 was a code defect (both stores supplied) fixed by T-IGX-032-A and records whether the p2c test was green at the accepted P2-C SHA; non-author reviewer confirms; independent audit of the root-cause conclusion (the annotation does not claim a non-author review)."

Q-11 is `Q/historical_certification_campaign/HISTORICAL_REMAINING_EXACT_BLOCKERS.md:27`.

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | Q-11 states "code defect", both stores supplied | Q-11 `:27`, annotation 2026-12-23 | "F-015 is a code defect (CONFIRMED; the environment or fixture-leak alternative is REFUTED)"; "strict production composition supplied both a KV store and a document store" | met |
| 2 | Q-11 states it was fixed by T-IGX-032-A | same line | Names the T-IGX-032-A plan, the `032-A` handoff entry, and fix `b6a056e7da` with red-first test `ac8f966629` | met |
| 3 | Q-11 records the result at the accepted P2-C SHA | same line | Green at `8e43b1604` CONFIRMED by recorded evidence ("6/6"); the investigator's own re-run there is INCONCLUSIVE, and Q-11 says so | met |
| 4 | Fix is the T-IGX-032-A change | `git show b6a056e7da` | Commit references `governance/tickets/T-IGX-032-A.md`; changes `document_store=document_store` to `document_store if kv_store is None else None`; both commits are ancestors of the audited SHA | met |
| 5 | Root cause, audited by me in code | `intergrax/applications/_shared/production_platform_persistence.py:125-126`; `intergrax/applications/_shared/harness_host_runtime.py:466-470`; `intergrax/skills/execution_pinning_persistence.py:511-518`; pre-fix side of `b6a056e7da` | Strict composition supplies both stores; the host forwards both; the pre-fix resolver forwarded both; the leaf raises "not both". No configuration input is needed to trigger it: code defect | confirmed |
| 6 | Fix holds | `intergrax/skills/skill_execution_pinning_wiring.py:36-39`; `tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py` | KV is authoritative; 9 passed in my run | met |
| 7 | Earlier independent audits agree | `Q/historical_certification_campaign/audits/q11/Q11_REPORT.md`; `Q/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md` section 2 | Both linked from Q-11; both reach the same mechanism | met |

The non-author confirmation and the independent audit of the root-cause conclusion are given by this receipt (checks 1-6).

**EDER-D-0081 receipt: PASS.** Q-11 now states the code-defect conclusion, the fix and the result at the accepted SHA, and my own reading of the code confirms the root cause.

## EDER-D-0376

**Closure condition (`REG:615`):** "A reviewer who is not the implementer confirms the P2-C HTTP file passes (7 passed at ef4d216c0, 13 passed with s1_03 in ECS-S1-03) and the roadmap row cites the full run."

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | The P2-C HTTP file passes | `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`, my run at the audited SHA | 7 passed, 0 skipped, exit 0 | met |
| 2 | Same file as at `ef4d216c0` | `git diff --stat ef4d216c007c HEAD -- <file>` | empty | met |
| 3 | 13 passed with s1_03 | `Q/enterprise_campaign/ECS-S1-03/EVIDENCE.md:13` | Command names `s1_03` and the P2-C file; exit 0, 13 passed; 7 P2-C cases plus 6 s1_03 cases by my count of the test functions and their parametrization; base `b1eac1bef7` is an ancestor | met |
| 4 | Roadmap row cites the full run | `RM:2256` | Annotation 2026-12-23 cites ECS-S1-03 `EVIDENCE.md` L13, 13 passed, exit 0, and marks "partial log" as superseded | met |

Notes outside the condition: the historical words "(partial log)" stay in `RM:2256` before the annotation; `Q/PROD_Q_R1_R7_Q_P2_STRICT_PRODUCTION_INTEGRATED_E2E.md:230` and `:249` still say partial log. The "7 passed at ef4d216c0" run is stated in the condition; I did not find a stored log of it and did not check out that commit. Checks 1 and 2 cover the same file content.

**EDER-D-0376 receipt: PASS.** The file passes in my own run and the roadmap row now cites the recorded full run.

## EDER-D-0403

**Closure condition (`REG:642`):** "Reviewer confirms the erratum (F-00, F-02, F-03; F-01 acknowledged) on RM:580 and inventory :3 and that the repaired chaos script resolves child paths (resolve_script, :30); a recorded run of the repaired script is attached or the row says none exists."

`RM:580` of the condition is the QUAL-X-P0 row, now `RM:582`.

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | Erratum on the roadmap row | `RM:582` | "erratum F-00 / F-02 / F-03, F-01 acknowledged" | met |
| 2 | F-00, F-02, F-03 on inventory line 3 | `Q/QUAL_X_ENTERPRISE_QUALIFICATION_BASELINE_AND_GATE_INVENTORY.md:3` | all three present | met |
| 3 | F-01 acknowledged on inventory line 3 | same line | Not stated. The line names F-00, F-02, F-03 and deferred F-04 and F-06. A search of the inventory finds no statement about erratum F-01 | **not met** |
| 4 | Script resolves child paths | `scripts/maintenance/check_architecture_boundary_chaos.py:30` | `resolve_script(script)`; fix `4a2cc5466f` | met |
| 5 | Recorded run attached | `Q/enterprise_debt_register/evidence/EDER_D0403_BOUNDARY_CHAOS_c153ffcd.log`, cited in the row's `closure_evidence` | command, SHA `c153ffcd6d`, exit 0, "architecture boundary chaos (5 checks)"; `scripts/maintenance` unchanged since that SHA | met |
| 6 | Corroboration | my run at the audited SHA | exit 0, same six output lines | met |

Line 3 links the decision record that holds the F-01 acknowledgement (`Q/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`, OD-QUALXP0-VERIFIED-2026-11-07). Read literally, the condition wants the erratum, including "F-01 acknowledged", on both named places, and a link is not that statement. The row's own `closure_evidence` also attributes "F-01 acknowledged" to the roadmap only. The earlier receipt passed this point by citing the two places together.

What is missing: the words that F-01 is acknowledged on inventory line 3. Held-path change needed: **no**.

**EDER-D-0403 receipt: FAIL.** The run is now attached and the script is repaired, but inventory line 3 does not state that F-01 is acknowledged.

## EDER-D-0237

**Closure condition (`REG:476`):** "Reviewer confirms at the closing SHA that nexus_loop.py passes an ExecutionTerminalPersistenceCapability (not TaskCheckpointPersistence) to wire_execution_terminal_store and pyright is clean on that call site."

Closing SHA: `3e1a49f3fe56c0a48ad836ee10ca61341123e85a` (ancestor of the audited SHA).

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | Call site at the closing SHA | `git show 3e1a49f3fe:intergrax/runtime/nexus/nexus_loop.py`, lines 494-501 | The store is narrowed by `terminal_capability_from_task_checkpoint_store`, then passed as `checkpoint_store` | met |
| 2 | Types at the closing SHA | `git show 3e1a49f3fe:intergrax/runtime/execution/execution_terminal/persistence.py` | Helper returns `ExecutionTerminalPersistenceCapability \| None`; the parameter has the same type | met |
| 3 | Call site at the audited SHA | `intergrax/runtime/nexus/nexus_loop.py:503-510`; `persistence.py:289-305`; protocol `intergrax/contracts/execution_terminal.py:70` | Same call expression and same two signatures | met |
| 4 | Stored log | `Q/enterprise_debt_register/evidence/EDER_D0237_PYRIGHT_NEXUS_LOOP_c153ffcd.log` | pyright 1.1.411 on `nexus_loop.py` at `c153ffcd6d`, exit 1, errors at `:343` and `:1170` only; neither is the call site | met |
| 5 | My pyright run at the audited SHA | `uv run pyright intergrax/runtime/nexus/nexus_loop.py` | pyright 1.1.411, exit 1, the same two errors at `:343` and `:1170`; no diagnostic on the call site | met |
| 6 | Stored log still applies | `git diff --stat c153ffcd6d HEAD` for `nexus_loop.py`, `persistence.py`, `contracts/execution_terminal.py` | empty | met |

Basis for "at the closing SHA": no pyright run exists at `3e1a49f3fe`, and `nexus_loop.py` and `persistence.py` changed between that SHA and the audited SHA in other places. The call expression, the helper's return type and the parameter type are identical at both, so the argument there is assigned to its own declared type. The two remaining pyright errors in the file are DF-138, not this call site.

**EDER-D-0237 receipt: PASS.** The capability is passed at the closing SHA and at the audited SHA, and pyright reports nothing on that call site.

## EDER-D-0449

**Closure condition (`REG:688`):** "RM L494 and L335 cite the ECS-S4-02 audit result (ACCEPTED @ a3ca48420) and the row status follows the status grammar."

The line numbers are those of the condition's basis `ef4d216c00`. I read both there: L494 is the row TRACE-X-P5-R2-P3-R1-R1-R1-R1-R1-R1-R1 (now `RM:496`) and L335 is the EQOA-A1-010 residual paragraph (now `RM:337`).

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | The audit result exists | `Q/enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md:96` | ACCEPTED at `a3ca48420` (ancestor) | yes |
| 2 | Row cites it | `RM:496`, status cell | "ECS-S4-02 `AUDIT_REPORT.md` L96 verdict **ACCEPTED** @ `a3ca48420`" | met |
| 3 | L335 paragraph cites it | `RM:337` (read with `RM:325-342`) | No "ECS-S4-02", no "ACCEPTED", no `a3ca48420`. It speaks only of "Historical HIST04 dossier **PASS_SCOPED** evidence" | **not met** |
| 4 | Status grammar | `RM:306`; `RM:496` | Grammar: `<checkbox> <base status>[ — <qualifier>] [@ SHA]`; history and evidence markers carry `[ ]`, and `OPEN RESIDUAL — READY FOR AUDIT` is one. The cell is `[ ] OPEN RESIDUAL — READY FOR AUDIT` followed by a parenthetical note | met |
| 5 | `closure_evidence` claim | `REG:688` | Claims that `:496` cites the verdict (true) and that `:337` "keeps the row status per grammar". It does not claim that `:337` cites the verdict | half of the condition unevidenced |

"Follows the status grammar" means the cell form of `RM:306`; it does not require an accepted state. That differs from EDER-D-0456, whose condition does require one.

What is missing: a citation of the ECS-S4-02 result (ACCEPTED @ `a3ca48420`) in the EQOA-A1-010 paragraph at `RM:337`. Held-path change needed: **no**.

**EDER-D-0449 receipt: FAIL.** The row line cites the audit result, but the second line the condition names does not.

## EDER-D-0450

**Closure condition (`REG:689`):** "RM L503 and L335 cite the ECS-S4-02 verdict (PASS_SCOPED @ a3ca48420) and the Redis-variant limitation stays a stated condition."

At `ef4d216c00`, L503 is the row TRACE-X-P5-R2-P4-R1-R1-R1-R1-R1-R1 (now `RM:505`) and L335 is the same paragraph (now `RM:337`).

| # | Check | Where | Found | Result |
| --- | --- | --- | --- | --- |
| 1 | The verdict exists | `Q/enterprise_campaign/ECS-S4-02/AUDIT_REPORT.md:97` | ACCEPTED SCOPED (PASS_SCOPED); Redis variants blocked on environment; MEDIUM finding B-F1 | yes |
| 2 | Row cites it | `RM:505`, status cell | "ECS-S4-02 `AUDIT_REPORT.md` L97 verdict **ACCEPTED SCOPED (PASS_SCOPED)** @ `a3ca48420`" | met |
| 3 | L335 paragraph cites it | `RM:337` | "PASS_SCOPED" is attributed to the "Historical HIST04 dossier". No "ECS-S4-02" and no `a3ca48420` | **not met** |
| 4 | Redis limitation stated | `RM:505`; `RM:337` | Stated on the row ("Redis variants blocked on environment"); the paragraph does not mention it | met (on the row) |
| 5 | `closure_evidence` claim | `REG:689` | Cites only `:505`; says nothing about the L335 paragraph | half of the citation unevidenced |

What is missing: a citation of the ECS-S4-02 verdict (PASS_SCOPED @ `a3ca48420`) at `RM:337`. Held-path change needed: **no**.

**EDER-D-0450 receipt: FAIL.** The paragraph the condition names does not cite the ECS-S4-02 verdict or its SHA.

## Commands run

| Command | Exit |
| --- | --- |
| `git fetch origin development`; `git switch -C afs-w7-05-p64-eder-recheck FETCH_HEAD`; `git rev-parse HEAD` | 0 |
| `git show`, `git diff`, `git log`, `git grep`, `git merge-base --is-ancestor` (read-only; every ancestry check named above) | 0 |
| `uv run pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py -rs -v --basetemp=.tmp/pt/a` | 0 (7 passed) |
| `uv run pytest tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py -rs -v --basetemp=.tmp/pt/b` | 0 (9 passed) |
| `uv run pyright intergrax/runtime/nexus/nexus_loop.py` | 1 (2 errors, `:343` and `:1170`) |
| `uv run python scripts/maintenance/check_architecture_boundary_chaos.py` | 0 |

## Log digests (sha256)

| Log | sha256 |
| --- | --- |
| `pytest_p2c_http.log` (mine) | `d663c4e26436ed6e66cfcdb5b6f00ae21e5eb25be4fbad839632891ec16c2a89` |
| `pytest_pinning_precedence.log` (mine) | `ec54508c27c2500916eeb731ec12a1b9692607aa461a93e0402acedd08c4148b` |
| `pyright_nexus_loop.log` (mine) | `669b282de247b8b822088d6e9dc4b93d3a7b080db87b56c9a6b0939363758d19` |
| `boundary_chaos.log` (mine) | `6901181955df2f1946af58112f2d8d21b81aad88eb0d30d805b167ce68f1cc29` |
| `EDER_D0237_PYRIGHT_NEXUS_LOOP_c153ffcd.log` (relied on) | `ac62bc2bb0ea98fc2b30b8860324d0cfb81b50862529ff834f9bf9f544bd82f4` |
| `EDER_D0403_BOUNDARY_CHAOS_c153ffcd.log` (relied on) | `1f1b6da906b980541e585078084aebef8f551ac7c7666149f6b675b29049bd9e` |

My logs are preserved in `.tmp/session/af-orch/p64_eder_recheck/` of the main checkout.

## Closing statement

This file records audit verdicts only. It sets no register state, closes no row and is no acceptance of AFS-W2-03.
