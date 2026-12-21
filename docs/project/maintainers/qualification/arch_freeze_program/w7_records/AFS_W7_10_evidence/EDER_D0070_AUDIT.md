# Independent audit of EDER-D-0070 (OD-HIST03-B, HIST03-F-015) at M3

Item AFS-W7-10. Auditor: independent read-only session; produced none of the evidence, edited no tracked file, committed and pushed nothing.
M3 = `026479a835588a281517cf302e390e6770b725bc`. Register read from origin/development at `7e593851d8f7b99a99ea056ad3ccc38fa7c622dc` (last commit touching register.jsonl; origin/development tip `9cde277e72f4cecc60eb3bbfad6c63ddb5d44141`).

## Verdict: CLOSABLE WITH CORRECTIONS

The test half of the closure condition is met and re-executed by me at M3. The ruling half is met only in the narrow sense stated in section 4: no tracked text rules on the dependent SEC/PRD rows, and the register edit must not claim it does. Corrections: section 5.

## 1. Own run at M3 (clean checkout, venv synced)

- HEAD at M3 = `026479a835588a281517cf302e390e6770b725bc` before and after the run. `git status --short` before and after: empty.
- Command: `uv run --no-sync python -m pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py -q -rs -p no:randomly -o cache_dir=<out>/pc --basetemp=<out>/bt --junitxml=<out>/p2c.xml`
- Exit code 0. `7 passed, 1 warning in 30.43s` (warning: Starlette deprecation of httpx in TestClient; unrelated). No skip line from `-rs`.
- JUnit `p2c.xml`: tests=7, failures=0, errors=0, skipped=0; sha256 `18eb5d21e5887762529d6b9f3844c42adb30ee7349b13da6f3b177b308ea1064`.
- Test file sha256 `fc340d64e1b585e62a3fd55f1280ec89f347b82c7fd2c6601cedf1cd869296ce`; last changed by `777b89cf7c` (#1100, 2026-12-07), after the fix `b6a056e7da` (2026-11-08). I read that diff: 29 insertions, 9 deletions, test fixture wiring only (synthetic Slack verifier environment variables, recording OTLP transport helper, a tmp_path sandbox variant of the strict HTTP wiring); the seven test functions and their assertions are not touched in it.
- Cases: g00 baseline ancestor, 01 positive HTTP admission continuity, 02 admission deny prevents inner execution, 03 release after success, 04 release after inner failure, 05 identity and scope continuity, 06 request tenant mismatch skips execution seam.
- Extra (not required): `tests/unit/skills/test_skill_execution_pinning_wiring_store_precedence.py` at M3: 9 passed (sha256 of its JUnit `b0df4295d0689a3c8afa0156c87f988d4718d03a00e42f60ea007ea508abe053`).

## 2. Do the tests cover HIST03-F-015?

Sources read: dossier `historical_certification_campaign/dossiers/hist03/HIST03_FINDINGS_AND_RESIDUALS.json` (entry HIST03-F-015), `HISTORICAL_REMAINING_EXACT_BLOCKERS.md` rows OD-HIST03-B and HIST03-F-015, `audits/q11/Q11_REPORT.md`, `governance/tickets/T-IGX-032-A.md`, `w7_records/AFS_W7_D2_05_PRD_REG_CMP_DOC_TEN_RECORD.md` section 1.2, and the code at M3.

The finding: strict production composition supplies both a KV store and a document store; `build_harness_host_runtime` forwards both to `resolve_skill_execution_pinning_wiring`, which forwarded both to `wire_skill_execution_pinning_store`, which raises `ValueError ... not both`; 6 of 7 P2-C tests failed in isolation; the fix was to be KV-authoritative, then re-run the file and dependent P2-C modules, then independent audit.

Covered:
- Wiring at M3 (`intergrax/skills/skill_execution_pinning_wiring.py:26-33`): the resolver passes `document_store if kv_store is None else None`; the leaf guard is untouched. The fix `b6a056e7da` and its red-first test `ac8f966629` are ancestors of M3 (`git merge-base --is-ancestor` true for both).
- The 6 HTTP cases build the strict production ASGI app through the same chain (strict_production_serving -> process app -> backend app -> host runtime -> pinning resolver) and failed exactly there before the fix, so their passing proves the defect no longer reproduces. The precedence unit file (9 passed) covers the resolver rule directly.
- The residual the plan flagged (`is_durable` hard-coded True) no longer holds at M3: `execution_pinning_persistence.py` reads real durability (`kv_store_survives_process_restart`, strict `survives_process_restart is True`).

Not covered by these tests (name them; none blocks this row):
- Q-11 asked that the `research_application` factory (`factory.py:90`, same persistence helper) be included in the re-verification. The P2-C file does not exercise it. The other caller of the resolver, `queue_worker_wiring.py:239`, is also not exercised by the P2-C file. Search: `grep -rn resolve_skill_execution_pinning_wiring intergrax` gives three call sites (host runtime, queue worker wiring, the resolver itself).
- "Dependent P2-C modules" named in the finding's required action: only this file is the closure condition; other P2-C modules are run in the same prod_q shard (run scope list), but I did not audit each.
- The finding's FRZ rows (SEC-04, PRD-08, PRD-09) are about HTTP admission evidence; the tests cover that evidence, they do not qualify the rows (the rows have their own conditions).
- The 6 admission cases patch the inner delegate and the LLM; they prove admission and wiring, not production-provider behaviour. That is the scope of the original tests as well.

## 3. Committed evidence

- Path `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_05_M3_evidence/prod_q_0.xml` on origin/development; added by `99ca2689c9` (AFS-W7-05). Not present in the M3 tree (committed later), which is expected.
- I read it from origin/development: sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e` (equals the digest in the closing record and run index). Suite header: tests=233, failures=0, errors=0, skipped=0, timestamp 2026-12-21T18:23:29+01:00. All 7 P2-C cases present, none with failure, error or skipped (grep of the file for `<skipped|<failure|<error` = 0).
- Tie to M3: `w7_records/AFS_W7_05_M3_ROW_CLOSING_RECORD.md` section 1 (clean worktree at M3, exit 0, 233 passed, digest) and `AFS_W7_05_M3_evidence/runs.txt` line 1 `sha=026479a8...` and line `prod_q_0 exit=0 283s 233 passed, 1 warning`; `run_scopes.txt` section `prod_q_0` lists the P2-C file (1 hit).
- Caveat to keep honest: the same record (line 44) says the shard logs name a second worktree at the same M3 commit and "some tracked proof outputs show as modified after the runs". The tie to M3 is therefore by the producer's record, not by a git-verifiable digest of the tree. My own run in a clean checkout at M3 (section 1) independently confirms the same 7 cases at M3. I did not verify the digest of the committed XML against the original run output, only that the stored file matches the recorded digest.

## 4. The ruling on the dependent rows

Searches: `grep -rln OD-HIST03-B docs governance coordination` (40 files, listed by category below); `grep` of the checklist for `OD-HIST03-B`, `D-0070`, `P2-C`; of the HIST03 FRZ matrix for `HIST03-F-015`; of `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, OD-AF-40, OD-AF-42..45 and the W2_03 final rulings for `D-0070|HIST03`; `ls operator_decisions/`.

Texts that rule OD-HIST03-B:
1. `historical_certification_campaign/decisions/OPERATOR_DECISION_RECORDS_W0.md`, DR-6 (lines 122-139): option 1 (Q-11 first, then a ticket with an owner). Decided by a delegate: `operator-delegate cert-w0` @ 2026-11-08T15:04:58+01:00 under `DELEG-HIST-W0-2026-11-08.md`, which states it is NOT signed by the Operator but a transcription of the Operator's chat instruction. It is a route ruling. On dependent rows it says only: "evidence for rows citing P2-C HTTP admission (SEC-04, PRD-08, PRD-09) stays invalid" until Q-11 and the ticket. It does not rule on closure.
2. `arch_freeze_program/operator_decisions/OD-AF-41-W7-PRE-PIN-SCOPE-RULINGS-2026-12-21.md`, ruling 3 (and `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` line 117): decided by the Operator (chat 2026-12-21, answer "Zatwierdzam wszystkie decyzje w wariancie rekomendowanym", 06:24:01Z). Text: "FRZ-PRD-07 / EDER-D-0070 (OD-HIST03-B): the item closes when the P2-C HTTP admission test ... passes at M3 with a committed log or JUnit, plus an independent audit. This ruling does not close the row and does not edit the EDER register." It names exactly FRZ-PRD-07 and EDER-D-0070/OD-HIST03-B. It names no SEC row, no other PRD row and no REL row.
3. `eder_triage/w2_03_final/B4.jsonl` and `OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md` row EDER-D-0070 (line 185): the EXCEPTION_ACCEPTED scope, by Operator delegation; not a ruling on dependent rows.
4. `AFS_W7_D2_05_PRD_REG_CMP_DOC_TEN_RECORD.md` section 1.2: a record, not a ruling; says the finding does not reproduce at the M3'''' tree and the decision item was about owner assignment for a product change that landed (T-IGX-032-A).

Which rows really depend on the finding, from sources:
- The finding's own `frz_id` field: `FRZ-SEC-04; FRZ-PRD-08; FRZ-PRD-09`. Downgrade text "P2-C HTTP admission evidence not reproducible at ba07ebaa3 (HIST03-F-015)" appears on exactly those three rows of `HIST03_FRZ_40_PER_ID_MATRIX.json`. The A7 register text says "PRD/SEC/REL rows" generically; the only REL mention is that generic text and the A7 invariant label "FRZ-PRD/SEC/REL". I found no FRZ-REL row in the checklist that cites P2-C or HTTP admission (grep count 0), and none in the HIST03 matrix.
- FRZ-PRD-07 is not among the finding's own FRZ ids. It is tied to the finding by the W7 D2 record (EQOA-A4-002 and HIST03-F-015, section 1) and by the acceptance-matrix PRD-07 row (line 505), and OD-AF-41 ruling 3 names it. The checklist cites P2-C HTTP admission also on FRZ-REG-02 (line 271, "targeted P2-C authority/regression modules") and FRZ-REG-09 (line 278), as P2 contributions, not as dependencies on this finding.
- Conclusion: the only dependent row an Operator-level text names is FRZ-PRD-07. SEC-04, PRD-08, PRD-09 are the finding's own dependents and no tracked text rules on them. No REL row is shown to depend on it.

Assessment of the condition "the OD-HIST03-B ruling on the dependent PRD/SEC/REL rows is recorded": it is met in the reading that matters for this register row: the Operator's OD-AF-41 ruling 3 is the recorded ruling on OD-HIST03-B and sets what closes it, and DR-6 is the recorded route. It is not met in a reading that requires a ruling on SEC-04, PRD-08, PRD-09 or any REL row; no such text exists, and I do not stretch OD-AF-41 ruling 3 to cover them. Closing the register row does not require that ruling because those rows keep their own conditions (checklist status OPEN) and stay OPEN. The register edit must say so (section 5).

## 5. The row edit against the schema (`register_schema.json`, rules read, plus `scripts/governance/check_enterprise_debt_register.py:89-90`)

Today: `lifecycle_state` EXCEPTION_ACCEPTED, `disposition` EXCEPTION_ACCEPTED, `needs_independent_audit` yes, `independent_audit_ref` a BOUND string, binding `audit_campaign` ARCH-FREEZE, `existing_audit_ref` "tbd".

Required for CLOSED: `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by` (schema allOf); `independent_audit_ref` because needs_independent_audit = yes and lifecycle CLOSED; the checker requires `reviewed_by` != `closed_by`. Precedent (EDER-D-0567 and the 42 CLOSED rows with a path ref): `disposition` CLOSED_VERIFIED; audit ref is `path@SHA`; the binding object is left as is.

Edit (one line, same reg_id, only these fields change):
- `lifecycle_state`: `CLOSED`; `disposition`: `CLOSED_VERIFIED`.
- `closed_at_sha`: `026479a835588a281517cf302e390e6770b725bc` (M3).
- `closed_by`: the AFS-W7-10 application session (not this auditor, not the reviewer of record).
- `reviewed_by`: this audit, written as `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md` (reviewer: this independent auditor session; it differs from `closed_by`).
- `independent_audit_ref`: `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md@<sha of the commit that adds this file>`. A path@SHA to a commit that does not contain the file is invalid, so the file must be committed first and the edit made in a later commit.
- `independent_audit_binding`: unchanged. `audit_campaign` stays `ARCH-FREEZE`, `existing_audit_ref` `tbd`, `historical_verdict` `PENDING_FREEZE_AUDIT`, `re_audit_required_on_freeze_sha` true. Reason: this audit is a row audit at M3, not the W8 admission audit node; changing the binding would claim the ARCH-FREEZE:W8-PROMOTE-ADM node ran. The 42 precedent rows do the same.
- `current_head_status`: `RESOLVED` (the schema says RESOLVED is set only with a closure_evidence record; the finding no longer reproduces); `current_head_evidence`: add the JUnit path with digest, `AFS_W7_05_M3_evidence/prod_q_0.xml` sha256 `907a6059...8d2e`, and this audit's own run digest.
- `closure_evidence` must (a) cite `w7_records/AFS_W7_05_M3_ROW_CLOSING_RECORD.md` section 1 with the JUnit path, 43442 bytes, sha256, M3 SHA, 7 passed; (b) cite `AFS_W7_10_evidence/EDER_D0070_AUDIT.md` with my run: 7 passed, exit 0, JUnit sha256 `18eb5d21...a1064`; (c) cite OD-AF-41 ruling 3 (Operator) as the ruling that sets the closure condition and DR-6 (delegate, route only), and say expressly that no text rules on FRZ-SEC-04, FRZ-PRD-08, FRZ-PRD-09 or any REL row, that those rows and FRZ-PRD-07 keep their own conditions and stay OPEN, and that closing this row sets no FRZ status and no PASS; (d) KEEP the existing text of the exception record incl. the path `eder_triage/w2_03_final/B4.jsonl@3e1a49f3fe...` (append, do not replace).
- Do not clear the old `exception_scope_ref`, `acceptance_record`, `accepting_authority`, `review_by_or_reopen`, `residual_risk` text silently; either keep them as history or note in `closure_evidence` that the exception is superseded by the closure. The schema does not forbid keeping them on a CLOSED row.

Correction that is easy to miss (a test will fail otherwise): `tests/unit/qualification/test_eder_p30_followup_edits.py:24` lists `EDER-D-0070` in `STAY_OPEN`; `test_rows_with_a_run_or_an_audit_need_stay_open` (lines 55-60) skips a row only if its `closure_evidence` contains the substring `w2_03_final`, otherwise it asserts the row is not CLOSED. The edit passes only if the new `closure_evidence` still contains `w2_03_final` (point d above), or the owner of that test removes D-0070 from `STAY_OPEN`, which is a test edit and needs its own reason. I did not run that test (outside this order), but the logic is read from the file.

Also check on edit: `partial_inventory.jsonl` line 309 has D-0070 `partial: false`, so it needs no change. Counters: the row is EXCEPTION_ACCEPTED, outside the open counters; closing it changes no UNDISPOSED/partial count (per `AFS_W7_10_EDER_CLOSURE_AT_M3.md` line 87).

Linked rows EDER-F-0197, EDER-F-0202, EDER-F-0214 (the row's `linked_reg_ids`; their `linked_reg_ids` are empty, so the link is one-way):
- F-0197 (queued HIST work owned by the closed ENT-AUDIT-X stream; origin EQOA-A7-018) EXCEPTION_ACCEPTED, F-0202 (owner-less rows; EQOA-A7-023) CLOSED_VERIFIED, F-0214 (122 stale snapshot entries; EQOA-A7-035) EXCEPTION_ACCEPTED. They are governance findings about the register's handling of HIST items, not about the P2-C wiring. Their closure conditions do not mention D-0070. Closing D-0070 does not change them and the edit must not touch them. F-0214 is the finding that D-0070's snapshot (stale_flag) was one of 122; D-0070 being re-verified at M3 counts as one row re-verified, but F-0214 needs all 122, so it stays EXCEPTION_ACCEPTED.
- Search: loaded the register from origin/development and printed those three rows; searched all rows for `linked_reg_ids` containing EDER-D-0070 (none other than these three).

## 6. Residual limits of this audit

- I audited one file's run at M3 and the committed JUnit as stored; I did not rerun the 233-test shard.
- The M3 tie of the committed JUnit rests on the producer's record (second worktree, some tracked proof outputs modified afterwards); my own clean run is the independent confirmation for the P2-C file.
- No run of the other resolver caller (research factory, queue worker) was made; see section 2.

Verdict: CLOSABLE WITH CORRECTIONS (section 5; mainly the closure_evidence wording on the dependent rows, the `w2_03_final` substring, `closed_by` != `reviewed_by`, and the audit ref as path@SHA of the commit holding this file).
