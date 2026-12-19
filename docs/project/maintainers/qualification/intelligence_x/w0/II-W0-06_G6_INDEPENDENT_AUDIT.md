# II-W0-06 formal independent G6 audit of the dependency adoption (IIS-W0-06)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block `#### IIS-W0-06`; its Acceptance, Negative oracle and Evidence lines are the criteria). Procedure: independent re-execution of the committed checks, a clause-by-clause review of the acceptance line and a diff review of the adoption, in the format of `II-W0-05_G6_INDEPENDENT_AUDIT.md`.

Role: `independent-quality-auditor`, designated by Operator decision D4 (separate session, no part in producing the IIS-W0-06 package, the adoption or the AM-12 batch). This record is the auditor's **verdict proposal and decision package**. It accepts nothing, closes nothing and changes no register, gate, roadmap, owner record or qualification status. G6 acceptance, F-3 and every status are reserved for the Operator. No audited file was edited.

## 0. Verdict

**G6 verdict (auditor's proposal): CONDITIONAL PASS.**

The substance of the adoption is independently confirmed: the original DAG check, re-run from the git objects of the package commit, reproduces the committed result and the set Q byte for byte, `--verify-record` passes, and the amended check reproduces the committed amended result byte for byte on the adopted documents; an independent query of the adopted graph confirms that it is acyclic, that `INTELLIGENCE-X` follows Foundation, that SFX-U01..U37 need both entry conditions and that independent SEF work keeps no Intelligence prerequisite. Every amendment except AM-10 (skipped by decision) and AM-12 (applied in its own batch, PR #1887) was applied exactly as packaged; nothing outside the declared regions changed; no positive FOUNDATION-ACCEPTED, GATE-II-*, EXIT-W0 or G6 claim exists. The verdict is conditional on two Operator dispositions (section 7, items 2 and 3): F-3 is still PENDING, and PR #1872 changed an elevated path and was merged manually without the `igx_gov` independent review record. All other findings are LOW or INFO.

## 1. Inputs and audit identity

| Item | Value |
|---|---|
| Package (PROPOSED) | PR #1862, merge `a28cf1d2027ebf1de9ea7f33c43d3e008868f97d`, head `f0a583a9` |
| Adoption | PR #1872, head `d38ceaa83d934c439aadd77248b6fb08b68d1ea0`, merge `5525623eacb33ec87faa4d0bf4c05fd70b48a408`; mechanical commit `10444da23a472695756e7743891badc9c8e213f1`; merged manually by the Operator |
| AM-12 / D-7 batch | PR #1887, head `875477f3`, merge `55eff1a9b4053c8dabbeaa4dfbe451c90406a2ef` |
| Audit state | `origin/development` @ `3de73c05c219321a922bbe2c814de91a2d12aa23`; `5525623e` is an ancestor; the only differences after `5525623e` are unrelated AHS files (`AHS_W1_01_WITNESS_MATRIX.md` and three tests), so every audited path equals its state at `5525623e` plus `55eff1a9` |
| Operator decision | `II-W0-06_OPERATOR_ADOPTION_DECISION.md` (OD-II-W0-06-ADOPTION-01, 2026-12-13), sha256 `613550d9...` |
| Owner records | `II-W0-06_ARCH_FREEZE_OWNER_RECORD.md` (AF-OWNER-II-W0-06-S1-01, sha256 `7fe4a954...`), `II-W0-06_EQO_EC_OWNER_RECORD.md` (EQO-OWNER-II-W0-06-S1-01, sha256 `817f9212...`), `II-W0-06_AM12_BATCH_RECORD.md` (sha256 `46d179d8...`) |
| Original check | `II-W0-06_dag_check.py.txt`, sha256 `7328217d106a37205f7310a63853c8ea7323eb307a52eefa6a85da229d87439f` (confirmed) |
| Committed results | `II-W0-06_dag_check_result.json` sha256 `664b4685ba5470ba1e0415993c2bf3bf647d342e2a11c46ab14793fa542fd5be`; `II-W0-06_set_Q.tsv` sha256 `c8bc513f710229c28854f9373aac1e339bd55e1a240f4c9165b14b43916f09aa` |
| Amended check | `II-W0-06_dag_check_amended.py.txt` sha256 `73625290b72b657277e08429d5d77665fef6f63864960072207c489d833cd092`; result `II-W0-06_amended_check_result.json` sha256 `c30717595bc34123cc53c988a74b756739f5ee3ae90b7c205f6602a9d4220970` |
| Criteria manifest | proposal section 6.4 JSON block, sha256 `120267ce9d82eec9ce4eae0eac1439925a12c90d9101f83a3d28dbfbc31647af` (confirmed on the raw block between the fences) |
| Interpreter | CPython 3.13.1, `python -I`; auditor outputs in a session scratch directory (local, not committed) |

## 2. Check re-execution (independent)

| Check | Auditor result |
|---|---|
| Original check on the package sources (`git archive a28cf1d2` extract; the original stops on amended sources by design) | exit 0; result JSON and `set_Q.tsv` byte-identical to the committed files (sha256 `664b4685...`, `c8bc513f...`). BEFORE 280 nodes / 783 edges, acyclic; AFTER 305 / 848, acyclic; 65 edges added, 0 removed; declared set equals added set; every oracle true; all 15 mutations (M1-M16) make their oracle fail, each control can fail, the M16 extra edge is detected; AM-01..AM-09 and AM-11 anchors match once (AM-08: 37 matches) |
| `--verify-record` | exit 0; all 8 checks true |
| Amended check on the adopted documents (no `--mechanical`) | exit 0; result JSON byte-identical (sha256 `c3071759...`); `ok: true`; actual graph equals expected graph; in-memory text equals package section 5.2 for all four documents; no undeclared difference. Final blobs: roadmap `0b5dc048507e`, SFX roadmap `ecf3eeb085d9`, SEF plan `0064690520fb`, packet `ca855dc93e37` |
| Amended check with `--mechanical 10444da23...` | `ok: true`; the mechanical blobs equal the package for all four documents |
| Negative control outside the declared regions (one character appended to line 5 of `ASF-SEF-MASTER-PLAN.md`, restored afterwards) | exit 1, `ok: false`, difference `['replace', 5, 5, 5, 5]` reported; the OD record's claim holds for changes outside the declared regions |
| Negative control inside a declared region (one byte in the AM-11 Amendment log line, restored) | difference reported (`['replace', 149, 149, 149, 149]`), but the region is declared and is not policed by the script by design; see finding F-06 |
| Independent graph queries on the adopted edge set | `FOUNDATION-ACCEPTED`, `ARCH-FREEZE` and `GATE-II-ENTRY` are ancestors of `INTELLIGENCE-X`; pred(`FOUNDATION-ACCEPTED`) = {`ARCH-FREEZE`, `EC-EVIDENCE-SCOPED`, `II-W0-06`}; pred(`GATE-II-ENTRY`) = {`AUTH-W1`, `FOUNDATION-ACCEPTED`}; all of SFX-U01..U37 have both `GATE-SFX-ENTRY` and `GATE-INTELLIGENCE-CONSUME` as ancestors, SFX-U38 has no predecessor; `SEF-ENGINEERING-INDEPENDENT` and `SEF-X` have only `ARCH-FREEZE` as predecessor and no Intelligence ancestor; `SEF-INTELLIGENCE-ADOPTION-SCOPED` requires `GATE-INTELLIGENCE-CONSUME` and `SEF-ENGINEERING-INDEPENDENT` |
| Merged content vs PR head of #1872 | `git diff d38ceaa 5525623e` over the 13 changed files is empty |

## 3. Acceptance clauses (IIS-W0-06)

| Clause | Auditor result |
|---|---|
| ARCH-FREEZE, EQO, SFX and SEF dependency changes explicitly ratified | PASS with condition. OD-II-W0-06-ADOPTION-01 adopts D-1..D-9 "as recommended, also on behalf of the program owners" (labelled English rendering in the record); AF and EQO owner records exist for S1. F-3 inside D-5a stays PENDING (F-01); F-4 adopted (SEF-X stays in the SCENARIO-GATE set) |
| No cycle | PASS. Acyclic before and after (section 2) |
| `INTELLIGENCE-X` follows Foundation | PASS. Graph query (section 2); the roadmap row sits after `SCENARIO-GATE`, status `ADOPTED (execution not started)` |
| SFX-P5+ requires both entry conditions; independent SEF work preserved | PASS. Graph query (section 2); the additive gate is applied in unit terms (AM-07, AM-08) |
| Approved finite criteria manifest | PASS. sha256 `120267ce...` confirmed; 12 `source_bindings`, all resolve to their pinned blobs at `a28cf1d2` and at `5525623e`; counts: 346 included, 1197 conservative pending, 1782 memberships, 239 duplicates, 12 criteria. The package and the EQO owner record say "11" bindings (F-02) |
| Owner records exist | PASS for S1. Both records cite blobs that equal the documents at `5525623e` (AF: roadmap `0e394fdae962`, MEP-AF2 v2.1 `c6c7034c988b`, node ledger `955f8b40e4a4`, RM499 entry map `cfff60abd317`; EQO: campaign roadmap `c2bc62980315`, closure criteria `e60b65b1dd54`, master closure matrix `aa51b849dfca`, `C01_C25_ACCOUNTING.json` `30b221f68d6c`). Every evidence cell is `EVIDENCE_PENDING`, which is correct: S2 and S3 are not claimed |
| Affected owners reconcile II-FIND-11/12 | PASS. II-FIND-12 via AM-09 (AM-10 skipped by decision, optional per D-6). II-FIND-11 via PR #1887: `T-IGX-070-C.md` blob `5bcbbb85ef42` to `814acc86e0cd`, adds "II-FIND-11 digest reconciliation (2026-12-13)" keeping both digests `5b15f41e...` (current plan file sha256, confirmed) and `7c039ad2...` (present in `DELEGATION-SFX-R2-070-C-PLAN-APPROVAL.md`), and the G2 publication `f33501780a62` (exists as a commit); lifecycle stays `plan_pending`; no backdating |
| Historical predicates and digests preserved | PASS. No digest was rewritten; the original script hash and the committed result files are unchanged; the AM-12 note is additive |
| II-AC-13 coverage | PASS with LOW findings. The requirement trace maps II-AC-13 to II-W0-05, II-W0-06 and II-W9-07 (accepted in IIS-W9-09); the acceptance matrix row stays "Not accepted", as expected. Residual pending wording after #1887 (F-03, F-04) is a consistency defect for II-AC-13, not a dependency defect |
| Exact candidate identity; V-DOC evidence with identity, procedure, result, limitations | PASS. Package, OD record and AM-12 batch record name commits, blobs and sha256 values; the procedures are reproducible (section 2) |
| Evidence reviewed by an authority other than the producer | This audit. See F-05 for the gap in the PR process |

## 4. Amendment application and claims

| Check | Auditor result |
|---|---|
| AM-01..AM-09, AM-11 applied verbatim | PASS. Amended check `ok: true`; mechanical blobs equal the package |
| AM-10 | Skipped by Operator decision (D-6 makes it optional) |
| AM-12 | Applied in its own batch, PR #1887 (section 3) |
| Declared regions reviewed manually | Roadmap: status cell `NOT_ADOPTED` to `ADOPTED (execution not started)` plus Amendment log. Packet and SEF plan: Amendment log only; links resolve. SFX roadmap: section 3.2 row `GATE-INTELLIGENCE-CONSUME`, section 3.3 row and paragraph, section 3.4 retitle and text, SC-10 `RETAINED_OPEN` to `CLOSED_ON_ADOPTION` (provided for by the AM-07 prose), Amendment log. Nothing beyond what the package declares |
| Protected paths | Every file changed by #1872 and #1887 matched against `governance/merge_policy/protected_paths.yaml`: only `SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md` matches (class `elevated`, check `decisions`); no `operator_reserved` path; the specification, the SFX master plan and the AF / EQO documents are untouched. The register edits append execution status to existing rows (R8, the PROP-SFX-ROADMAP-01 parenthetical, the formal-adoption row, the II-FIND row); no decision text changed |
| FOUNDATION-ACCEPTED, GATE-II-*, EXIT-W0, G6 claims | PASS. Every added line in #1872 and #1887 that mentions them is negative or pending ("Not claimed", "stays unsatisfied", "NOT_REACHED", "pending independent G6") |
| Negative oracle of the task block | No cycle, no silent digest change, no expansion of ARCH-FREEZE or SCENARIO-GATE (F-4 keeps SEF-X in the set, conservative), HO-2 not bypassed, criteria finite and defined, no inferred acceptance, authority recorded, GATE-II-ENTRY is not a prerequisite of II-W0-06 (pred(`FOUNDATION-ACCEPTED`) contains `II-W0-06`, not the reverse) |

## 5. Record limitations

- D-8 names no independent reader for the elevated or reserved parts; this audit is the first independent review of the adopted state.
- The owner records cover S1 only; S2 (actual satisfaction) and S3 (`FOUNDATION-ACCEPTED`, II-W0-07) remain open by design.
- The PR checks of #1872 and #1887 show 9 passing and 19 skipped jobs (among them `held-path-freeze`, `boundary-gates`, `governance-changes`); the skipped jobs give no evidence either way.

## 6. Findings

| ID | Severity | Finding | Evidence | Recommended disposition |
|---|---|---|---|---|
| F-01 | MEDIUM (open decision) | F-3 (`C-SEF-01` vs `C-SEF-01..03`) is PENDING. The SFX roadmap names "C-SEF-01 (consumer registration), C-SEF-02..."; `SFX-MASTER-PLAN.md` uses `C-SEF-01..03` for `GATE-SEF-CONSUME`; the SEF master plan has no `C-SEF-01` hit | SFX roadmap line 142; OD record D-5a | Operator, as SEF owner, decides; the package recommends (b) `C-SEF-01..03` |
| F-05 | MEDIUM (process) | PR #1872 changed an elevated path (`SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`) and was merged manually without the `igx_gov` independent review record bound to the PR head (the headless reviewer could not authenticate). The PR has 0 reviews and an empty "## Review" section; two read-only content reviews passed on `dc3bae3` and `d38ceaa` but are not recorded in the PR | PR #1872 metadata; protected-path scan (section 4) | Content gap: covered by this audit (merged content equals `d38ceaa`, every check reproduced, the elevated edits are status notes only). Process gap: not cured retroactively; the Operator decides whether this audit stands as the review record |
| F-02 | LOW | The package (section 9) and the EQO owner record say 11 `source_bindings`; the manifest holds 12, all verified | manifest block, section 6.4 | Correct the count in a later records change |
| F-03 | LOW | Stale wording after #1887: the capability register `INTEGRAX_INTELLIGENCE.md` (Blockers, Next action), the SFX decision register ("II-FIND-11 pending (AM-12)"), the SFX progress register ("II-FIND-11 is still open"), the SFX roadmap ("II-FIND-11 and II-FIND-12 keep their open state"; section 3.4 "the II-FIND-11 edit stays in a separate batch") and OD record section 6 ("Pending: AM-12") still describe AM-12 as pending | files at `3de73c05` | Reconcile in one records change; the OD record itself stays as recorded and gets an addendum only if the Operator wishes |
| F-04 | LOW | The SFX source register row of the roadmap proposal still shows `PROPOSED` / "none until adopted" (only the last cell was updated); the PROP-SFX-ROADMAP-01 parenthetical reads awkwardly | SFX source register | Same records change as F-03 |
| F-06 | LOW | The amended check does not police the declared regions (Amendment logs, AM-07 prose, SFX 3.3 / 3.4 / SC-10, roadmap status cell); a change inside them is reported in `undeclared_differences` but does not fail the check. The auditor reviewed these regions manually (section 4) | negative control, section 2 | Accept for this adoption; state the scope precisely in future records |
| F-07 | LOW | The back-reference in `T-IGX-070-C.md` uses `../docs/project/...`, which does not resolve from `governance/tickets/`; it should be `../../docs/...` (inside backticks, so no link check fails) | PR #1887 diff | Fix in the records change of F-03 |
| F-08 | INFO | The auditor ran the checks with CPython 3.13.1, the producer's interpreter may differ; outputs are byte-identical, so the result is interpreter-independent for this input | section 2 | None |

No HIGH or CRITICAL finding. No finding affects the dependency graph, the criteria manifest or a preserved digest.

## 7. Decisions for the Operator

Every item below is reserved for the Operator.

1. G6 for IIS-W0-06: accept this CONDITIONAL PASS, or require further work.
2. F-3 (F-01): decide `C-SEF-01` vs `C-SEF-01..03` as SEF owner; until decided the item stays PENDING and the SFX roadmap wording stands.
3. PR #1872 process gap (F-05): accept this audit as the independent review of the elevated register edits, or require a separate `igx_gov` review record.
4. Register reconciliation (F-02, F-03, F-04, F-07): route to one later records change; no dependency effect.
5. EXIT-W0 stays incomplete: S2, S3 (`FOUNDATION-ACCEPTED`, II-W0-07) and `GATE-II-ENTRY` remain open; nothing in this audit advances them.

## 8. Limitations of this audit

- The chat wording of OD-II-W0-06-ADOPTION-01 and of the two read-only content reviews cannot be verified by the auditor; they are taken from the records as labelled renderings.
- The audit covers `5525623e` with `55eff1a9` (state at `3de73c05` for the audited paths) only; no later `development` state is covered.
- No heavy test run was made (docs-only change, V-DOC evidence).
- The F-06 regions were reviewed by reading the diffs, not by an automated check.
- This record is a verdict proposal; it makes no closure, status or acceptance claim.
