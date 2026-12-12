# DW2 independent verdict (PR 1686)

Verifier: independent, not the producer. Subject revision: `3a15f6183676a86279c31b43349d8b7c638a72eb` (branch `ecs-s5-27-dw2-evidence`, 20 files). Records cite base `6e0837090cf3301c1fb28e72c70fd3f24b846022` (ancestor of the subject). Nothing in the producer's files was changed.

**Overall: FAIL** (one blocking finding, F1). Everything else verified holds, with the lower findings below.

## Per-check verdict

| # | Check | Verdict |
|---|---|---|
| 1 | Hub sentence "states no tenant or security rule of its own" | FAIL for CONTEXT_ENGINEERING; borderline for SKILLS and PLATFORM_FOUNDATION; TRUE for ORCHESTRATION and REASONING_AND_COGNITION. Links resolve; "certified" supported (see F2) |
| 2 | Inventories recomputed and sampled | PASS (A7-037, A7-007, A7-003, A1-008, A3-019 counts reproduced) |
| 3 | A3-019 evidence and rerun | PASS with a finding (F3: log not committed); rerun of the 5 files at the subject revision: 58 passed, exit 0 (191.62 s) at the subject revision, matching the producer figure |
| 4 | A4-045, A2-043, A1-015, A2-051 | PASS; proposals marked as proposals, owners and inputs named, no closure claimed |
| 5 | Secrets / machine-private data | PASS (grep for user paths, host names, keys, tokens, e-mails in the 15 committed doable_work files: none) |

## Findings

- **F1 (blocking): the hub sentence is false for CONTEXT_ENGINEERING.** `CONTEXT_ENGINEERING.md` item 7 (about line 654, audit finding 03) states a normative trust rule: "every collected fragment must originate from a provider authorized for that source type", with items 8-9 on provider identity and trust machinery. That is a security rule owned by this hub, so "no ... security rule of its own" is untrue. The same hub also carries `tenant_id` in `ContextAssemblyRequest` (line 592, a field, not a rule).
- **F1b (medium, borderline): SKILLS and PLATFORM_FOUNDATION.** `SKILLS.md` line 96 ("only resolved, policy-allowed tools run through `ToolRuntime`") and line 287 ("Selection is not installation or permission") state authorization behaviour; `PLATFORM_FOUNDATION.md` line 375 states that "required isolation" belongs on domain persistence ports. They can be read as references to Governance, but the blanket sentence does not say so. ORCHESTRATION line 250 (tenant/host concurrency: host runtime) and REASONING_AND_COGNITION line 605 (tool allowlist via contract, table row) are descriptions and do not contradict the sentence. Fix direction (producer's to make): narrow the sentence, for example "states no tenant-isolation rule of its own; security rules named here are owned by the cited records".
- **F2 (low): "certified" wording.** The certification status line shows TENANT-X CLOSED / independently accepted, FRZ-TEN-01..12 PASS, "global tenant isolation certification = PASS (TENANT-X scope)", PROD-Q NEXT/CURRENT; it also lists two earlier REJECTED stages. "Certified" is supported, but the pointer drops "(TENANT-X scope)" and the evidence SHAs are point-in-time. No status was changed or overstated beyond that. `GOVERNED_EXECUTION.md` line 11 supports "tenant/scope enters governance with every Execution". Both links resolve from `docs/project/architecture/`.
- **F3 (low): A3-019 rerun log not committed.** `DW2_A3-019_PASS_ROW_PROOF.md` section 3 gives the exact command and result (58 passed, exit 0, 117.98 s) but the log `.tmp/session/ecs-s5-27-dw2/pytest.log` is untracked and `test-record` was not written. The command is reproducible, which meets the check; the 58 figure is only as good as the producer's statement ; this verifier's own rerun confirms it (58 passed).
- **F4 (low, informational): A7-037 count basis.** 168 sites reproduce only against `6e0837090` (the producer's script at the current subject tree gives 164, because 21 test files changed since). The record states its revision, so this is correct as written, but anyone re-running at a newer tree sees different numbers.

## Recomputed counts (at `6e0837090`, from git objects)

| Item | Claimed | Recomputed |
|---|---|---|
| A7-037 sites | 168 in 132 files; 164 outside register; 162 real; 4 EBH-7 | 168 / 132 files; 151 skip, 14 importorskip, 3 skipif; 164 `file_named_in_register=false`; EBH-7 4 in 3 files; sets of (file,line,kind) identical to the JSONL; the 2 non-sites are `pytest.raises(pytest.skip.Exception)` at `dist_scale_x/test_dist_scale_x_review_defects.py:319,577` |
| A7-007 rows | 76, 17 open | 76 rows; 49 SQLite (all paths exist), 8 provider constants (all 8 values still in the adapters), 1 gone (`applications/debug_lab_nexus_loop.py` untracked, no `RuntimeEventPersistence` in the moved file), 1 resolved, 17 open (16 + 1) |
| A7-003 rows | 210 (DG-001 67, DG-002 31, OPEN-BP-01 112) | `git grep -c` command gives 67 / 31 / 112; the (token, path, line count) set equals the JSONL exactly; class counts per ID match the record table |
| A1-008 rows | 107 pairs, 54 FRZ rows | 107 / 54; 14 sampled rows checked against checklist line, matrix SEMANTIC_OWNER and status: 14 of 14 match |
| A3-019 rows | 47 PASS rows | 47 PASS rows in the matrix; commit and file drift for 4 sampled SHAs (993/1703, 1039/1970, 985/1683, 969/1659) match |
| A1-015 | 37 / 46 prod_q test files | 37 at `8b3db6763`, 46 at `6e0837090` |
| A2-043 | 16 / 81 commits, 1 / 29 since baseline | 16, 81, total 30 = 1 + 29; the three closure SHAs resolve; roadmap line 2042 cites `f38e455cc` |
| A4-045 | 12 class locations | all 12 `file:line` match; `DurableArtifactRef` at `artifact_ref.py:141` |

Row samples at file:line: A7-037 12 of 12 sampled rows show a skip call at the cited line; A7-007 49 path checks and 8 constant checks; A1-008 14; A3-019 4 SHAs; A7-003 full set compare.

## Items 4: statements and closure

- A4-045: table states what the code shows, "decides nothing"; per-class choice named for the PDC-X D8 owner via the reserved path. No closure claimed.
- A2-043: SHA candidates labelled as the producer's inference; note A names the W4 record disagreement as undecided; owner (HARNESS-W4) and input (confirmation, requalification at ECS-S6-01) named. No closure claimed.
- A1-015: corrected wording marked "proposal, not applied"; roadmap not edited; 438 is stated as not reproducible; the owner and run command are named.
- A2-051: states the selection and the 47 ids are unrecoverable from the repository; options for the QUAL-X owner (and Operator for an accepted limitation) named. No closure claimed.
- A1-008, A7-003, A7-007, A7-037, A3-019: proposals or inventories; owners named (ARCH-FREEZE, EBH-6, DUP-X, EBH-7 skip-register, ECS-S6-01); statuses unchanged.

## Not verified

- Run-time skip inventory (junit) for A7-037; the producer did not make one either.
- A7-003 only finds literal tokens (the record states this).
- The 12 "roadmap-linked rows" of A1-008: the record says the identity is an inference; not decidable from records.
- Whether F1b borderline hubs are rewritten: a domain content decision.
- `igx_gov prepush` documentation gates on the producer's hub edits were not re-run beyond this branch's own prepush.
- The A3-019 suites prove stage batches, not per-row requirements (the producer says so; not contested).
- No other worktree was used; the claims about `8b3db6763` come from git objects only.

## Overall

FAIL: F1 is a false sentence in a canonical hub (blocking by the brief). The evidence records for A1-008, A1-015, A2-043, A2-051, A3-019, A4-045, A7-003, A7-007 and A7-037 are accurate as written and honest about what remains. Re-verification needed only for the hub sentence after the producer narrows it.

## Re-verification (2026-12-12)

Subject revision: `5e0ed0ec6c0349d8d2bec3c6f58f0e306c3fd3bf`. Reviewed only `git diff 64c2a2bac..HEAD` (7 files). No tests re-run (not requested). The original text above is kept.

- **F1 (hub sentence): CLOSED.** New sentence: "the cross-cutting tenant and security rules are not stated in this hub". It is true in all five hubs: the rules still present in the hubs are domain-local, not cross-cutting. CONTEXT_ENGINEERING item 7 (line 654) is a provider-to-source-type binding inside context assembly; it defines no tenant-isolation or authorization model. The cross-cutting model sits in GOVERNED_EXECUTION (line 11) and the TENANT-X certification. ORCHESTRATION line 250 and REASONING_AND_COGNITION line 605 are descriptions. Limit: "cross-cutting" is a judgment boundary; the sentence is true because it claims less, not because the hubs are free of security-related text.
- **F1b (SKILLS 96 and 287, PLATFORM_FOUNDATION 375): CLOSED.** Unchanged text. SKILLS 96 and 287 restate that execution is policy-gated and defer to Governance (SKILLS line 322: "Governance owns allow/deny/HITL"). PLATFORM_FOUNDATION 375 places persistence semantics, including required isolation, on domain store ports; it is storage design, not a cross-cutting tenant rule. The new wording does not contradict them.
- **F2 ("certified" wording): CLOSED.** The pointer now reads "certified (TENANT-X scope)", matching the certification status line "global tenant isolation certification = PASS (TENANT-X scope)". No status changed or overstated.
- **F4 (A7-037 count basis): CLOSED.** The A7-037 table row now states the measurement revision `6e0837090` and that a newer tree gives different numbers.
- **Other changes:** the diff touches only the one pointer line in each of the five hubs, one table cell in `DW2_A7-037_SKIP_COMPARISON.md`, and `DW2_A8-006_HUB_TENANT_POINTERS.md` (pointer text plus a new section 5 recording the withdrawn sentence). No other file changed. Both link targets (`GOVERNED_EXECUTION.md`, `TENANT_X_CROSS_PLATFORM_TENANT_ISOLATION_CERTIFICATION.md`) still resolve from `docs/project/architecture/`. F3 (untracked log) was low and unchanged; my own rerun stands.

**Overall after re-verification: PASS** (the blocking finding F1 is closed; no new finding).
