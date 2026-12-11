# ECS-S3-09 - V-AUD re-verification of the remediation of 48 rejected dispositions

- **Specification:** `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-09; sections 1.6 and 1.8; ECS-S3-06).
- **Verified revision:** `db1b52104c3cb80ae7d0b720a33c0854600cf15b` (head of PR 1577, branch `ecs-s3-09-remediation`). During this verification PR 1577 appeared on `development` as `3f483b7f7`; the 34 files it changes are identical there to the verified head.
- **Baseline of the rejection:** `V_AUD_INDEPENDENT_VERIFICATION.md` and `V_AUD_VERDICTS.jsonl` (revision `48385b3680ff71cfe4b81bb86fed589f63e1f459`, PR 1576).
- **Scope:** the 48 findings rejected there (25 owned by ECS-S3-05, 23 by ECS-S3-06). The 116 accepted rows were not re-verified.
- **This record changes no qualification status, disposition or producer or auditor file.**

## 1. Independence statement

The verifier is an AI agent session that produced neither the remediation (PR 1577) nor the earlier verification (PR 1576). It may share a model family with both; no organisational or human independence is claimed. Its context was compacted once during the run; judgements below rest on repository content at the verified revision.

## 2. Overall verdict

**NOT ACCEPTED** for ECS-S3-09 acceptance. 41 of 48 PASS, 7 FAIL.

| Owning task | PASS | FAIL, not delivered | FAIL, residual blocker | Total |
|---|---|---|---|---|
| ECS-S3-05 | 18 | 2 | 5 | 25 |
| ECS-S3-06 | 23 | 0 | 0 | 23 |
| **Total** | **41** | **2** | **5** | **48** |

PASS means the disposition is one of those section 1.8 allows and the cited fix, delivery or decision was found in the repository. For the 14 decided rows it does not mean the consequence is executed (section 5).

## 3. Not delivered (FAIL)

| Finding | Reason |
|---|---|
| `EQOA-A1-004` | Partial. `[x]` marking, table grammar and the DUP-X self-dependency are fixed. Stale `NEXT` or `CURRENT` wording on closed rows named by the finding remains in `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` at lines 451, 458, 2006, 2074 and 2108. |
| `EQOA-A7-016` | Partial. The underlying documents are corrected. The shared obligations are deduplicated only in the generated `PDC_GAP_REGISTER` (`SHARED_OBLIGATIONS` in `scripts/qualification/pdc_x_requirements.py`). `PDC_DOMAIN_REQUIREMENTS_MATRIX` (md and json), which the recommendation names, still lists and counts `PDC-D6-R014` and `PDC-D8-R019` beside `PDC-D2-R008` and `PDC-D2-R018`, with no superseded marker. |

## 4. Rows with a residual blocker (not closed under 1.8)

The blocker records are accurate. Section 1.8 states an exact blocker is not a disposition.

| Finding | Residual |
|---|---|
| `EQOA-A2-033` | EBH-5, EBH-6 and EBH-7 register rows are not dispositioned (Operator). The row is labelled `DELIVERED_EARLIER` although this is not delivered. |
| `EQOA-A2-036` | B6 `add6a6ce` is relabelled historical and the pins are stated; Operator re-affirmation of `ent-sign-w5-od-08-2026-11-11` (DP-07) is open. |
| `EQOA-A2-044` | W4, W5 and W6 logs were not retained; the retain-or-cite recommendation is not met (Operator and HARNESS owner). |
| `EQOA-A2-046` | Classification notes added and the two cited test nodes pass; the 7 failures of W7 run 4 are unclassified; DP-09 artefact or audit pending. |
| `EQOA-A3-017` | CE-02 assignment and SHAs recorded; no per-row test node IDs; row U transport parity stays open. |

## 5. Open item-level finding: decided consequences are not routed

13 of the 14 `SETTLING_OWNER_DECISION` rows in this set are `NOT_YET_EXECUTED` and name no ECS task (all except `EQOA-A2-022`). ECS-S3-06 requires the consequence to be executed or routed to an ECS task. The producer's summary lists 40 such rows across the 174 and states the item acceptance is not met while they stay open. That list also contains `EQOA-A2-022`, whose record says `EXECUTED`; the two should be reconciled.

## 6. Per-finding verdicts

### 6.1 ECS-S3-05 (25)

| Finding | Verdict |
|---|---|
| `EQOA-A1-002` | PASS |
| `EQOA-A1-004` | FAIL (section 3) |
| `EQOA-A1-005` | PASS |
| `EQOA-A1-013` | PASS |
| `EQOA-A1-023` | PASS |
| `EQOA-A2-007` | PASS |
| `EQOA-A2-011` | PASS |
| `EQOA-A2-014` | PASS |
| `EQOA-A2-018` | PASS |
| `EQOA-A2-026` | PASS (dossiers tracked; delegation record stated unpublished) |
| `EQOA-A2-032` | PASS |
| `EQOA-A2-033` | FAIL (section 4) |
| `EQOA-A2-036` | FAIL (section 4) |
| `EQOA-A2-039` | PASS |
| `EQOA-A2-044` | FAIL (section 4) |
| `EQOA-A2-046` | FAIL (section 4) |
| `EQOA-A3-006` | PASS (SHAs in the checklist traceability annex; observation 1) |
| `EQOA-A3-017` | FAIL (section 4) |
| `EQOA-A3-029` | PASS (observation 1) |
| `EQOA-A7-002` | PASS |
| `EQOA-A7-016` | FAIL (section 3) |
| `EQOA-A7-022` | PASS (all 18 REQ-MCP rows carry task, SHA and state) |
| `EQOA-A8-007` | PASS |
| `EQOA-A8-018` | PASS (observation 5) |
| `EQOA-A8-019` | PASS (`_check_unindexed_features`; gate passes) |

### 6.2 ECS-S3-06, delivered earlier (9)

| Finding | Verdict and evidence |
|---|---|
| `EQOA-A2-004` | PASS. `30f67c94a` and `a5ff540d8` are ancestors; publication note in the historical SHA registry. |
| `EQOA-A3-026` | PASS. Construction gate present and passing; `FRZ-BND-05` stays OPEN (observation 2). |
| `EQOA-A4-002` | PASS. Durability guard tests, including negative cases, pass. |
| `EQOA-A4-043` | PASS. `PROOF_RECEIPTS.md` limits receipts to historical evidence (observation 3). |
| `EQOA-A4-046` | PASS. Owner chain row in `DOCUMENTATION_MAP.md` (observation 4). |
| `EQOA-A5-001` | PASS. Scan-root and dependency-ownership gates pass. |
| `EQOA-A8-002` | PASS. Scope labels in the MEMORY, OBSERVABILITY, RAG and UNIFIED_EXECUTION_RUNTIME hubs. |
| `EQOA-A8-017` | PASS. Reopen-condition table and DP-57 note in `ARTIFACT_LIFECYCLE.md`. |
| `EQOA-A8-022` | PASS. `R-P8-01`, `R-P7-04` and `R-P7-06` carried in the MCP ARCH-FREEZE handoff. |

### 6.3 ECS-S3-06, settling owner decision (14)

Decision text was read in `OPERATOR_DECISIONS_EQOA_REMEDIATION.md` (an orchestrator transcription, not an Operator signature) and, for AF-SPEC-C3, the ARCH-FREEZE delivery specification.

| Finding | Decision | Verdict | Consequence |
|---|---|---|---|
| `EQOA-A1-018` | DP-42, DP-12 | PASS | open, unrouted |
| `EQOA-A2-008` | OD-REM-01, DP-04, DP-05 | PASS | open, unrouted |
| `EQOA-A2-020` | OD-REM-01, DP-04, DP-05 | PASS | open, unrouted |
| `EQOA-A2-022` | DP-41 | PASS | executed (roadmap) |
| `EQOA-A2-034` | DP-45 | PASS | open, unrouted |
| `EQOA-A2-040` | DP-44 (log published under `iiac_evidence`) | PASS | open, unrouted |
| `EQOA-A2-041` | OD-REM-01, DP-04, DP-05 | PASS | open, unrouted |
| `EQOA-A2-042` | DP-09 | PASS | open, unrouted |
| `EQOA-A2-048` | DP-04, DP-05 | PASS | open, unrouted |
| `EQOA-A2-050` | DP-04, DP-09 | PASS | open, unrouted |
| `EQOA-A3-007` | DP-64, AF-SPEC-C3 | PASS | open, unrouted |
| `EQOA-A5-009` | DP-62 | PASS | open, unrouted |
| `EQOA-A7-025` | DP-07 | PASS | open, unrouted |
| `EQOA-A7-036` | DP-49 | PASS | open, unrouted |

## 7. Observations (not verdict-changing)

1. `EQOA-A3-006`, `EQOA-A3-029`: scope and SHA are given by a checklist annex, not in the row; rows still read plain `PASS`, and the annex evidence revision "this change" is not a SHA.
2. `EQOA-A3-026`: the `FRZ-BND-05` row cites neither the new gate nor `HIST-F-BND-03B`. The latter is reconciled as remediated in `ARCH_FREEZE_W2_04_CLOSED_WORLD_BND03_TYP_RECORD.md` section 4.
3. `EQOA-A4-043`: the policy is attributed to DP-05, whose one-line transcription does not mention proof receipts. The text equals the interim rule in the finding's recommendation.
4. `EQOA-A4-046`: inventory refresh after ARCH-FREEZE is expressed as the `VBN-INVENTORY-DRIFT` control, not as a named role.
5. `EQOA-A8-018`: the Scenario Factory capability architecture still has a "planned / proposed" ADR line.
6. `EQOA-A2-046` (section 1.6, history preserved): the W7 record's original "unclassified findings = 0" line was rewritten in place to a corrected statement.

## 8. Checks run

Reading and grep of the cited documents for every row; the following commands at the verified revision:

| Command | Exit | Result |
|---|---|---|
| `uv run pytest` on the GR6 strict-host node and the NPSC-4.2 allowlist node | 0 | 2 passed |
| `uv run pytest tests/unit/governance/test_pdc_x_requirements.py -q` | 0 | 11 passed |
| `uv run pytest tests/unit/architecture/test_rw_gates_construction_ownership.py tests/unit/skills/test_skill_execution_pinning_durability_guard.py tests/unit/architecture/test_g01_ebh3_scan_roots.py tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py -q` | 0 | 83 passed |
| `uv run python scripts/docs/check_docs_domain_pairs.py` | 0 | 23 domain pairs, 8 feature pairs OK |

Accounting compared with `48385b3680`: 186 unique findings, same ID set; no `arch_freeze_impact` changed; 44 rows changed, all among the 48; BLOCKS set of 8 unchanged. The four rejected rows with unchanged accounting rows (`A2-007`, `A7-016`, `A7-022`, `A8-007`) were judged on the documents.
