# EDER read of EDER rows by a sub-agent (AFS-W2-03, record P9)

Note on the file name: it keeps "NON_AUTHOR" from the work order. The P5 evidence, this read and the `igx-reviewer` read were made by different sub-agents of ONE parent session (`local_a107a227-4b62-4408-a894-686a2b04748a`). They are not independent at session level, so nothing here is an independent or non-author verification in the register sense.

## Reader and revision

- Reader: an `igx-implementer` sub-agent (AFS-W2-03-P9) of the same parent session that produced the P5 evidence and the fixes' evidence notes. It wrote none of the fixes and none of the rows read here, but it is not independent of that session. This read is not a G6 audit and not organisationally independent.
- Revision read and tested: `12cadfc31074eae22e15a121565c881911f848fb` (`development`, includes PR 1780, 1781 and 1795). Gate transcript: `EDER_P9_GATE_RUNS.txt` (same folder), committed with this record.
- RM = `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`.

## Can this read be the independent audit that `needs_independent_audit=yes` requires?

No. `enterprise_debt_register/README.md` line 16 (rule 4): EDER never records "independently verified" without a preserved independent audit artefact (`independent_audit_ref`); line 54: CLOSED needs `independent_audit_ref` when `needs_independent_audit=yes`; line 69: the move to CLOSED needs "an independent G6 auditor session where `needs_independent_audit=yes`". Closed rows with `yes` in the register cite a V-AUD verdict file (for example `EDER-F-0028` cites `ECS-S3-09/V_AUD_VERDICTS.jsonl@ce8cf6064`). This read is by a same-programme agent session and the earlier record F states the same limit for itself. So every row with `needs_independent_audit=yes` stays open here, whatever the code shows. What is missing for each is the same item: a preserved independent audit record (V-AUD or G6) at an exact SHA, then `independent_audit_ref` set.

## Gate re-run (EDER_P5_GATE_RUNS.txt, at `12cadfc31`)

All four scripts exit 0 and both test files pass; full output in `EDER_P9_GATE_RUNS.txt`. The P5 transcript is confirmed (it ran at tree `25c18d302`; the same commands give the same result at `12cadfc31`).

## Verdict table

| Row | Claim | What I checked | Command and result | Verdict |
|---|---|---|---|---|
| EDER-F-0112 | gate green, zero runtime ledger entries, needs audit | `scripts/maintenance/check_intergrax_no_applications_imports.py:35` scans `intergrax/runtime`; `git grep -E "^\s*(from\|import)\s+(intergrax\.applications\|applications)\b" intergrax/runtime` has no hit (only a docstring in `llm_resolver.py:6`); the gate has no ledger or allowlist | gate exit 0; `test_intergrax_no_applications_import_gate` and `test_ec17_lower_layer_no_tier3_imports_ast.py` pass | KEEP OPEN: independent audit missing |
| EDER-F-0114 | CORE_OWNERSHIP_VIOLATION gone | gate output PASS, 17 core deps | `check_dependency_ownership.py` exit 0; `test_dependency_governance.py` pass | KEEP OPEN: independent audit missing |
| EDER-F-0115 | audit gate runs, no longer names `uaep.py` | script discovers emitters from `PRODUCT_ROOTS` | `check_runtime_event_tenant_propagation.py` exit 0 | KEEP OPEN: independent audit missing |
| EDER-D-0085 | `is_durable` derived, non-durable reports False (the two SKILL execution pin stores only; the earlier PARTIAL verdict at `EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md:207` concerned the profile stores and does not block) | `execution_pinning_persistence.py:314` (KV via `kv_store_survives_process_restart`), `:411` (doc store, `survives_process_restart is True`); `test_lab_mode_still_allows_in_memory_stores` asserts False for in-memory KV and doc store; strict tests refuse non-durable backends. Mutation: both getters forced to `True`, the file then restored | guard file alone: 12 passed (at `650673b6e`; the 23 of the combined run include other files); with mutation 8 failed, 4 passed (the defect fails the tests); `needs_independent_audit=no` | KEEP OPEN: content looks met; the reader is not independent of the P5/fix session (missing: an independent-session reader re-running guard and mutation at one exact SHA, log committed) |
| EDER-F-0111 | derived, negative tests exist | same code and tests as D-0085; three negative cases of the condition (in-memory KV, in-memory doc, unattested redis KV) are `test_strict_in_memory_kv_store_is_refused`, `..._in_memory_document_store_...`, `..._redis_without_attestation_...` | pass; row is also INGESTED with open blocker (impact UNKNOWN) | KEEP OPEN: audit, triage blocker |
| EDER-F-0113 | gate green | `check_agent_registry_bypass.py:12-30` allows only `intergrax.integrations.contracts` leaves; S2d relocation and S2b scope-authority test not found in tracked plans or tests; gate not split | gate exit 0; `test_check_agent_registry_bypass_ast.py`, `test_wa_agent_import_rule.py` pass | KEEP OPEN: S2d/S2b not shown, audit missing |
| EDER-F-0118 | default-deny fallback | `agent_router.py:59-61` refuses fallback with production_mode; `:141` | `test_fc1_agent_router_posture_and_fallback.py` pass | KEEP OPEN: audit missing |
| EDER-F-0126 | stub is LAB only | `stub_vision.py:30-32` still emits `object.stub` with provenance `STUB`; triton/HF adapters empty on zero detections; stub needs explicit LAB opt-in | `test_fc3_vision_fail_closed.py`, `test_t_igx_198_vision_stub_lab_only.py` pass | KEEP OPEN: audit missing (content looks met) |
| EDER-F-0127 | ollama outside the boundary gone, gates list it | `images_loader.py` gone; `import ollama` only under `llm_adapters/providers`; `check_integration_vendor_imports.py:18` lists ollama and 4 other SDKs over `intergrax`, `agents`, `applications`; the two agents gates named in the row still have no ollama entry | `test_vendor_sdk_boundary.py` (seeded import outside the provider is rejected) pass | KEEP OPEN: audit missing; wording of the condition names the agents gates |
| EDER-F-0128 | silent vendor defaults | only `test_config_x_fc3_vendor_slug_defaults.py` located | pass | KEEP OPEN: needs Operator decision on FRZ-CFG-02/06/08 (OQ-3) and an audit |
| EDER-F-0136 | tenant default gone | `local_workspace_application/serving/schemas.py:11` requires `tenant_id`; no committed /run reachability test and no tracked FRZ-TEN-10 scope decision located | none found | KEEP OPEN: two clauses unmet, audit missing |
| EDER-F-0144 | no in-memory K8s scaler in product | `production_adapters.py:96-110` raises in the default posture; ELASTIC doc `:179-182` says intent_only | `test_fc2_capacity_fail_closed.py` pass | KEEP OPEN: audit missing |
| EDER-F-0145 | no silent downgrade | `queue_worker_wiring.py` refuses the eager worker in production; kafka/rabbitmq raise `BROKER_WIRING_NOT_BUILT`; `BACKGROUND_TASKS.md:213` documents it and a residual | `test_fc2_queue_worker_fail_closed.py` pass | KEEP OPEN: audit missing |
| EDER-F-0157 | EBH-3 gate widened | `test_ebh_3_dependency_ownership_gate.py:20` scan roots `intergrax`, `agents`, `applications`; cited agent file no longer at that path | pass | KEEP OPEN: audit missing; exception list not individually verified |
| EDER-F-0178 | unmapped path fail-closed | `impact_map.py` fail-closed prefixes and `unmapped_product_paths`; census completeness test and AUD-ENF-3 pass not located | `test_wd_changed_since_default_deny.py` pass | KEEP OPEN: clauses unmet, audit missing |
| EDER-F-0179 | promotion disclosed, FULL/FREEZE never promoted | `runner.py:289-300` promotion note; tests d01-d07 | `test_wd_fast_promotion_disclosure.py` pass | KEEP OPEN: audit missing (content looks met) |
| EDER-F-0140 | fixed by PR 1781 | `uaep_executor.py:380-391` raises `UAEPBlockedError` in production_mode when engine or adapter is None; non-production still skips by design | `test_uaep_executor_context_assembly_posture.py` (strict blocks, laboratory skips) pass | KEEP OPEN: INGESTED, blocker `AUDIT_NEED_UNDECIDED`, "V6 recorded" has no record |
| EDER-F-0149 | classified by PR 1780 | classification, forgone invariants, gate in `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md`; `APPLICATION_HOSTING.md:595` still says 4+3 sites and does not link it | `test_afs_w3_23_serving_classification.py`, `test_g01_direct_serving_count.py` pass | KEEP OPEN: condition names `APPLICATION_HOSTING.md`; audit missing |
| EDER-D-0072 | symmetric terminal classification (PR 1795) | `invoker.py:1916` one helper used at `:2019`, `:2101`, `:2113`; `needs_independent_audit=no`. Clause 2 (L2 sets extended): PR 1795 touched 2 files; `campaign_b_w2_manifest.v1.json` R10 holds the sibling c0 test, not the P6 test; no Batch A-E set found tracked | `test_tool_life_x_p6_terminal_classification_symmetry.py` 9 passed; mutation (late-completion path back to inline code) 1 failed, restored | KEEP OPEN: clause 2 not shown |

## The 13 named rows

Method: `git grep` of every cited SHA prefix and of the stage names over all tracked files, excluding `register.jsonl` and the roadmap. Result: the P5 conclusion holds for all 13 (no tracked audit or acceptance record that gives results, SHA and auditor and meets the closure_condition). Candidates P5 did not list, all insufficient:

| Row | Candidate found | Why it does not close the row |
|---|---|---|
| D-0477 (EBH-2E) | `ECS-S5-27/doable_work/DW2_A2-043_CLOSURE_SHA_PER_SURFACE.md:15` repeats roadmap line 2011 | a ledger repeat plus a file-change count; no results, no auditor |
| D-0486, D-0488 (ADR3-IMP-05, W3-Q2 SHA `b67281105f`) | `ECS-S3-08/V_AUD_INDEPENDENT_VERIFICATION.md:41` and `ECS-S3-08_NONE_JUSTIFICATIONS.md:40` read roadmap line 1988 | verifies a ledger line and ancestry; no audit results and no W3-specific record. `HARNESS_01_ADR3_ACCEPTANCE.md:65` only requires an audit |
| D-0496 (EBH-2H) | `DW2_A2-043_CLOSURE_SHA_PER_SURFACE.md:16` | same as D-0477 |
| D-0501 (QINF-01, `0155580ac9`) | `V_AUD_INDEPENDENT_VERIFICATION.md:41-42`, `NONE_JUSTIFICATIONS.md:40,73` | an independent verifier read the roadmap line and ran `merge-base --is-ancestor` (exit 0); it is not an acceptance record with results at the SHA |
| D-0562 (EBH-6) | `EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md` "Scoped acceptance": PASS applies to the evidence at `TEST_EXECUTION_SHA` `f27bfaf2` only | P5 said no such statement exists; a scoped statement does exist. It is an auditor record with a generic identity (its own note of 2026-12-12), not an Operator or delegate acceptance, and states no impact or reopen condition. Row stays open |
| D-0535 (TRACE-X) | `TRACE_X_P6_..._CERTIFICATION.md:27` "superseded-and-accepted through descendants" | a status label; no review of the 40 descendants |
| D-0491, D-0492, D-0494, D-0499, D-0500 | none beyond matrices, checklists, `sha_registry.jsonl` | confirmed: no record |

Verdict for all 13: no closure, no state change. Missing step stays as in the P5 record (a tracked record, requalification under AFS-W7-05/09, or an Operator-tier `EXCEPTION_ACCEPTED` or `ACCEPTED_LIMITATION`, which this read does not make). Register notes are added to D-0477, D-0486, D-0496, D-0501, D-0562 where this read found a candidate P5 did not name.

## Limits

- No closure. EDER-D-0085 was first closed in this PR and then restored to its development state (TRIAGED): the `igx-reviewer` agent (`a1672cb59317d51d6`) read it second-party (no tests run), but it is a sub-agent of the same parent session, so the closure lacked an independent reader. The evidence is kept in `current_head_evidence` as a reading with verdict "content looks met; NOT closed". Missing step: a reader from a session other than the one that produced the P5 evidence and the fix, re-running the guard file and the mutation at one exact SHA with the log committed.
- Test results are those of the named files only, once, at `12cadfc31`; no broad suite ran.
- The transcripts are this sub-agent's own and not independently re-run; the mutation runs were made on a working tree based on `12cadfc31` with an uncommitted edit (restored), and the log has no commit SHA for them.
- No `closure_condition` was edited. No qualification status changed. No `EXCEPTION_ACCEPTED`, `ACCEPTED_*` or `DEFERRED_*` was used.

## Register effect

Closed: 0. 24 existing rows carry a note (the 19 judged rows and D-0477, D-0486, D-0496, D-0501, D-0562 as listed); 0 new rows (the profile pin stores finding is proposed as a row, see Side finding). Rows read in depth, all kept open: F-0112, 0114, 0115, 0111, 0113, 0118, 0126, 0127, 0128, 0136, 0144, 0145, 0157, 0178, 0179, 0140, 0149, D-0072, and D-0085 (content looks met; NOT closed); F-0141 was out of scope. The 13 named rows: unchanged state, 5 get a note.

## Re-check after merging development

Merged `origin/development` (PRs 1803, 1788) into the branch without conflict (head `fbc8f6208`). The files read for the verdicts are unchanged except `uaep_executor.py` (a sandbox-manager default; the context-assembly check read for F-0140 is untouched). The four gates, the D-0085 guard file, the UAEP posture test and the register test and checker were re-run at that head and pass (`EDER_P9_GATE_RUNS.txt`). The other test files were run at `12cadfc31` only; their inputs did not change in the merge. The register edit of this PR touches only the 24 rows named here.

## Side finding

The profile pin stores `intergrax/applications/_shared/profile_resolution/persistence.py:134,179,224,272` hard-code `is_durable` True (the same defect as the skill pin stores of D-0085, in a sibling module). The fix is in progress as AFS-W2-03-P12.

The register row is PROPOSED, not registered: adding a new row is reserved for the Operator and goes into the Operator-tier PR of AFS-W2-03-P10. This PR adds no row and does not change `reconciliation.json` or the register tests. The id `EDER-N-0005` below is the next free one at the time of writing and is not reserved. Proposed row (INGESTED, no closure):

```json
{
 "reg_id": "EDER-N-0005",
 "record_type": "DEBT_ENTRY",
 "register_class": "DEBT",
 "origin": {
  "kind": "NEW",
  "id": "AFS-W2-03-P9-SIDE-FINDING",
  "origin_register": "EDER_NON_AUTHOR_READ_AFS_W2_03_P9",
  "dossier": "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_NON_AUTHOR_READ_AFS_W2_03_P9.md"
 },
 "title": "Profile pin stores hard-code is_durable True (four classes in profile_resolution/persistence.py); sibling of EDER-D-0085, which covers the skill execution pin stores only",
 "entry_kind": "ITEM",
 "snapshot_currency": null,
 "production_impact": null,
 "owner_raw": "SKILL-X / durability owner (proposed by the AFS-W2-03-P9 reader)",
 "owner_ref": "SKILL-X",
 "co_owner_refs": [],
 "owner_status": "CONFIRMED",
 "owner_stage_status": "CLOSED_CHECKED",
 "owner_stage_ref": "A1/stage_rows.jsonl:SKILL-X@roadmap-L487 (as for EDER-F-0111)",
 "accountable_person": null,
 "severity": "MEDIUM",
 "severity_source": "OWNER_RATED",
 "triage_priority": "P2",
 "source_evidence": [
  "intergrax/applications/_shared/profile_resolution/persistence.py@12cadfc31074eae22e15a121565c881911f848fb:134",
  "intergrax/applications/_shared/profile_resolution/persistence.py@12cadfc31074eae22e15a121565c881911f848fb:179",
  "intergrax/applications/_shared/profile_resolution/persistence.py@12cadfc31074eae22e15a121565c881911f848fb:224",
  "intergrax/applications/_shared/profile_resolution/persistence.py@12cadfc31074eae22e15a121565c881911f848fb:272",
  "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md@12cadfc31074eae22e15a121565c881911f848fb:207"
 ],
 "source_evidence_narrative": [
  "Found while reading EDER-D-0085 (skill execution pin stores): four is_durable properties in the profile resolution persistence module return True unconditionally, as the skill pin stores did before their fix. The earlier PARTIAL verdict for D-0085 already named lines 223 and 271. A fix is in progress as AFS-W2-03-P12; no text may claim it has landed."
 ],
 "snapshot_shas": [],
 "current_head_status": "UNKNOWN",
 "current_head_evidence": [
  "AFS-W2-03-P9 (2026-12-13): read at 12cadfc31074eae22e15a121565c881911f848fb: lines 134, 179, 224 and 272 each read 'def is_durable ... return True'. Row raised, not closed."
 ],
 "frz_arch_freeze_impact": "UNKNOWN",
 "frz_impact_basis": "UNKNOWN: not classified yet; the owner confirms",
 "frz_refs": [],
 "disposition": "TRIAGE_PENDING",
 "next_track": "CODE_FIX",
 "next_track_basis": "nearest enum: the closure is a code change (AFS-W2-03-P12)",
 "secondary_tracks": [],
 "closure_condition": "The is_durable value of the profile pin stores is derived from the real backend and not hard-coded to True: a committed test shows a non-durable profile store reports False, passing at an exact SHA with the log or JUnit committed; independent audit at that SHA.",
 "closure_condition_basis": "AFS_W2_03_P9_READER_TEXT (sibling of EDER-D-0085)",
 "reopen_condition": "Reopen if any cited evidence path changes after closure without a linked update row, or if the consistency check re-opens the row; or if the closing SHA is no longer an ancestor of the freeze candidate.",
 "reopen_condition_basis": "DEFAULT_POLICY",
 "needs_independent_audit": "tbd",
 "needs_independent_audit_reason": "impact class UNKNOWN: decide after the impact is classified",
 "stale_flag": null,
 "linked_finding_ids": [],
 "canonical_refs": [
  "EDER-D-0085",
  "AFS-W2-03-P12"
 ],
 "ingest_basis": "POST_INGEST_REGISTER_ITEM",
 "lifecycle_state": "INGESTED",
 "baseline_sha": "12cadfc31074eae22e15a121565c881911f848fb",
 "current_head_sha": "12cadfc31074eae22e15a121565c881911f848fb",
 "owner_vocabulary_status": "CONFIRMED",
 "linked_reg_ids": [
  "EDER-D-0085"
 ],
 "owner_confirmation_ref": "OP-EC-01/OD-EQO-09=A @ 2026-11-26T17:26:01+01:00",
 "triage_blockers": [
  "IMPACT_UNKNOWN",
  "AUDIT_NEED_UNDECIDED"
 ]
}
```
