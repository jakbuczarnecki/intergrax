# IIAC certifier record - ARCH-FREEZE RB-2 at G6, delta round (AFS-W7-05-P62)

- Role: certification-governance-agent, certifier_session_id `a52480d181289aa81`.
- Stage: IIAC-GOV-1, policy IIAC-2026-11-05.1, audited G2 candidate `ac333eac83a428f0db1f986fe63234cfb826320f` (tree `0d24673a8c6912150763e363e8e57d82e831c000`), prior G5 `a07699795568a1778e1e7a49528eaccc4d3ee721`. The pin of this candidate by the delegate under OD-AF-51 is pending; this record does not ratify or pin it and activates nothing.
- Supersedes the first-round record and manifest bound to `3369b19d159fece383f96c6abb856ae0f4045bf8` (void candidate).
- Verdict certified: PASS, with the check 6 limitation below.

## Auditor artifacts taken over (sha256 of the copies, equal to the values given)

- Dossier `22c6d77cf97f00b6306a3bae738108c5e8569853ed4bd7f1198c1b167bfeaa65`
- Findings `f0f914125a1bd12fb8264bc0c519f089858d5c2f293ff30117494c565803b86c`
- Handoff record `863a2f56b7c2c8a08b3da58789dc3eeb77157d4541a19f8fbf5aa5bba259c47d` as taken over. Exactly one edit followed: the two lines "to be bound by the certifier" now hold `ae4731b86e48c982b` and `a52480d181289aa81` (`diff` against the auditor's file shows only these); sha256 after binding `90cf51997dba4484800c302c1fe72f7ab9da89e2fb1054b0b6c9170c914fde5e`. The four digested files are byte-identical.
- audit_scope.json `52134f47aa30200ddf457fa9aae95dff8d0223d9e731630227db67901e24e870`
- test_matrix.txt `e763c3348eac05540cd8e5ce132fb4ee656b0234fa5d1aa77c444810608495fa`

## Checks

1. Template conformance: OK. `audit_scope.json` keys equal the first round, which equalled g5. The dossier adds section 8 and the findings file adds `superseded_binding`; both are additions to the g5 form.
2. Binding: OK. SHA, tree and prior SHA match; `3369b19d` and G5 are ancestors of the candidate; the candidate equals the fetched head of `afs-w7-05-g2-package`.
3. Scope completeness: OK. Own recomputation: 147 files; `audited_write_set`: 147 unique; no difference in either direction. Against the first round one file is added, `scripts/governance/agent_merge.py`.
4. Test matrix: OK with notes. (a) 117 passed, 1 skipped, exit 0; (b) 82 passed, exit 0; (b2) 302 passed, exit 0; each at `ac333eac`. The notes of the first round on (c) to (f) still apply. The certifier ran no tests.
5. Consistency: OK. Dossier, findings and handoff record say PASS; 0 BLOCKER, CRITICAL, MAJOR, MINOR; 2 INFO (F-G6-01, F-G6-02), each with evidence.
6. Role separation: OK with limitation.
   - Own check: `aed9407bdd783b333`, `a52480d181289aa81` and the repair producer `aa83f64da185ce955` (stated by the coordinator) differ, and the auditor and certifier are none of the 17 implementer sessions in the handoff record.
   - Not run by the certifier: the auditor worktree HEAD and status (worktree isolation refused that read in the first round).
   - Relayed evidence: the orchestrating session ran both commands in the main checkout at 2026-12-23T23:14:18Z, after the delta round ended, and sent the output as a message (no saved copy, no exit codes given). `rev-parse HEAD`: `ac333eac83a428f0db1f986fe63234cfb826320f`. `status --short --untracked-files=all`: exactly five untracked files, the auditor artifacts under `RB-2/g6/`, and no tracked change.
   - Own corroboration: the five source files still hash to the values taken over.
   - Limitation: relayed by the orchestrating session, not verified by the certifier; it shows the state after the audit and by itself does not prove what happened during it.

## Carry-over (specification 1.8a rule 2): confirmed

The certifier did not produce the first-round evidence.

- Identity of inputs: the git objects of `intergrax`, `applications`, `agents`, `.github`, `scripts/maintenance`, `scripts/observer`, `pyproject.toml` and `uv.lock` are equal at `3369b19d` and `ac333eac`. Within `scripts` and `tests/unit/governance` the only changes are `agent_merge.py` and `test_publication_contract.py`.
- Impact: no file under `intergrax`, `applications`, `agents` or `.github` references `agent_merge` (search tool, per directory); it is not in `MATERIAL_GOVERNANCE_PATHS`. The other changed files are documentation; in the decision register OD-AF-50 is reworded and OD-AF-54 added, and OD-AF-49 (basis of F-G6-01) is unchanged.
- Confirmed as carried over: P1, the product assessment of dossier sections 3.1 to 3.8, the section 4 assessment of the other five scripts and the build files, and F-G6-01.
- Not carried over: `agent_merge.py` (audited anew), and the SHA-bound runs (repeated).
- Affected tests: `test_publication_contract.py` is the only test file that names the changed debt functions or `operator_ruling_ref`. Other test files reference the module; they were not part of the auditor's matrix.

## CI (read by the certifier with `gh run view`, head `ac333eac`)

- 51457388850 Regression gate, workflow_dispatch: success (16 jobs success, 14 skipped).
- 51456259322 Regression gate, pull_request: success (5 success, 17 skipped).
- 51456259188 boundary-gates, pull_request: success.

## Manifest and verifiers (own runs, from the certifier worktree `<W>`)

`<M>` = `docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G6.json`, sha256 `f7c2150100394b2d64a3ba595d1b1db8dca5724a488779b32b068f01882af95b`.

- `uv run python scripts/governance/verify_iiac_audit_manifest.py <M> --require-handoff-template --repo <W>` : exit 0, `verify_iiac_audit_manifest: PASS`.
- `uv run python scripts/governance/verify_iiac_role_separation.py <M> --strict-product-diff --repo <W>` : exit 0, `verify_iiac_role_separation: PASS`.
- The four manifest digests equal the sha256 of the files at the manifest paths (own check).
- Not shown by the validators: audited and audit execution SHAs are equal, so the product write-surface diff was not exercised; neither validator binds the digests to file bytes.
- `verify_iiac_manifest_artifacts.py --profile legacy` can pass only after publication; not run, not claimed.
- Publication SHAs hold the audited SHA as placeholders; the publisher must rebind them (the activation gate rejects a `certification_publication_sha` equal to the audited SHA).

## Note for the activation step

The activation gate compares the delegate with the single `implementation_session_id` only. Separation of the activation delegate from the other implementer sessions, including `aa83f64da185ce955`, is a process obligation, not enforced by the gate.

## Refusals and deviations in this round

- A shell command of the certifier was refused: "PreToolUse:Bash hook error: a sub-agent never merges (agent_id is set); end with DONE and let the parent session publish. Only igx_gov prepush/ticket/before-push/pr-ready/review-record/lint/inventory/tests run. A PR description naming these commands must be written to a file with the file tool and passed as gh pr create --body-file <file> / gh pr edit --body-file <file>." The cause was the certifier's own search pattern naming the merge guard module, against the order. It was not rerun in the shell; the module references were read with the search and read tools, as the order directs.

## Limits

- `process_enforced` assurance level; sets no ARCH-FREEZE ladder rung.
- The repair session id is not in the handoff record; it is known to the certifier only from the coordinator's statement.
- Commits carry no session ids. The certifier did not re-audit the product.
