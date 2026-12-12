# AFS-W2-06 - IIAC corpus and validator hardening, evidence record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, block AFS-W2-06. Evidence class V-GATE and V-AUD (reference only for V-AUD). This record claims no acceptance by a deciding authority, no certification, no FRZ promotion and no stage closure.

Candidate SHA of the validator runs: `a31d38eee8d326e17106a0204c8d6a50323ac985` (`origin/development`). No file under the IIAC protected paths is changed by this task.

## Predecessor work (reused)

PT-E04 (#623), traceability validator amendment (#628) and review fixes (#653, #1025), PT-E05 (`bc8ebaf9a`, #673 lineage). Ticket `T-IGX-044-F` records `Review: PASS @ 1e59b5f0692eb9609df55ae6b62187426f97e5f2`; that commit is an ancestor of the candidate and the IIAC validator files under `scripts/governance/` are unchanged between the two.

## Validator runs at the candidate SHA

| Command (`uv run python -m scripts.governance.<name>`) | Result |
|---|---|
| `verify_iiac_manifest_corpus --repo .` | exit 0; 47 manifests, 4 allowlisted drafts |
| `verify_iiac_policy_activation --require-in-force` | exit 0; `IN_FORCE @ IIAC-2026-11-05.1`; product qualification at HEAD is `IN_FORCE_PRODUCT_NOT_CERTIFIED` (916 product paths changed since the baseline; owned by AFS-W4-02, not by this task) |
| `verify_iiac_audit_manifest <bound manifest> --require-handoff-template` | exit 0 |
| `verify_iiac_role_separation <bound manifest> --strict-product-diff` | exit 0 |
| `verify_iiac_manifest_artifacts <bound manifest> --profile legacy` | exit 0, 0 warnings |
| `verify_iiac_g0_inventory_completeness` | exit 0 |
| `verify_arch_freeze_plan_traceability` | exit 0; FRZ 225 rows, 26 families |
| `lint_iiac_closure_regex` | exit 0; 10 files, 0 matches |
| `verify_iiac_delegation_refs governance/tickets/T-IGX-*.md` | exit 1; 28 errors, 240 warnings, all on historical ticket approval lines (see "Delegation errors" below) |

Bound manifest: `iiac_evidence/T-IGX-100-A/act_n11_scope_correction/iiac_audit_session_manifest.T-IGX-100-A.w33.json` (the one named by the activation record).

## Negative tests (seeded violations)

Run on the candidate SHA with the change of this task in the working tree.

- `tests/unit/governance/`: `test_e05_role_separation_identity.py`, `test_iiac_new_verifiers.py`, `test_iiac_activation_gate.py`, `test_iiac_negative_guards.py`, `test_lint_iiac_closure_regex.py`, `test_iiac_g0_inventory.py`, `test_arch_freeze_plan_traceability.py`: 426 passed, 1 failed, 1 skipped (symlink creation is unavailable on this host, so that case is not proven here). The failure was `test_published_allowlist_is_exactly_the_three_known_drafts_and_corpus_passes`: it compares `git status` before and after the corpus verifier, and this record was created while it ran.
- Rerun with the working tree left unchanged: that test and the whole of `test_iiac_negative_guards.py`, 18 passed.
- After the review fix: `tests/qualification/ent_audit_x/unit/test_formal_closure_preflight_gates.py` and `test_od_ent_02_verifiers.py`, 87 passed (the draft and load-by-path cases failed before the fix; a valid final v2 manifest passes); `test_iiac_negative_guards.py`, which imports the preflight, rerun and passed.
- After the parenthesised-reference fix to the delegation verifier: `test_iiac_new_verifiers.py`, 81 passed; its four new negative cases failed before the fix.

## Operator decisions of 2026-12-11

Relayed by the orchestrator. The criterion text of AFS-W2-06 now carries them (#1555, merged): the delegation verifier may exit non-zero only for the 28 findings listed in `AFS_W2_06_HISTORICAL_DELEGATION_RESIDUE.md`, the independent validator review (PT-E04 included) belongs to this task, and AUD-ENF-2 does not.

- D2: the 28 historical findings are named historical residue, not valid delegation evidence. No ticket is edited, no validator is weakened, the real verification result is kept, no other finding is allowed and active artefacts stay fully strict.
- D3: the independent validator review, PT-E04 included, belongs to AFS-W2-06; AUD-ENF-2 stays with AFS-W4-01.

Run at `90a91d5b8aff0b1529187580295e84f3f4d30f17` (this branch level with `development` at `0da387fa9`):

- The delegation verifier: exit 1, 28 errors, 240 warnings; the tickets with an error are exactly the 28 listed, one each.
- The other eight validators of the table above: exit 0, same bound manifest.

## Residuals checked

| Id | Residual | State |
|---|---|---|
| R1 | Direct callers of `verify_iiac_audit_manifest.py` skip strict bindings (Q-E05-12) | Code caller fixed by this task: the only one, the ENT-AUDIT-X closure preflight, now also applies the gate's manifest state check and companions to a manifest carrying `manifest_schema_version`, so a draft v2 manifest is rejected (red first; the draft gap was found by the independent review of `e6c8b2d4`). A manifest without that marker (v1) is read as before, without the strict bindings. The script itself is unchanged (protected IIAC path). Procedure documents that tell a person to run the script alone remain: `IIAC_SESSION_B_INDEPENDENT_GOVERNANCE_AUDITOR_INSTRUCTIONS.md` step 2 (protected, `iiac_*`). The protocol already states that a v2 final manifest also needs the gate. |
| R2 | AUD-ENF-2 audit not evidenced | Still true: no AUD-ENF-2 report for PT-E04 or PT-E05 is recorded in the repository. See "AUD-ENF-2" below. Not run here and not claimed. |
| R3 | Delegation verifier fails on historical tickets | All 28 errors are ticket data defects, none a false positive (classification below). They are the named historical residue (D2), not valid delegation evidence. The verifier is not wired into a gate as a corpus check, so the comparison with the list is manual. |
| R4 | FIND-AF2-08 validator hard-codes | The validator part landed (#628): counters are computed and `--sync-wbs` / `--sync-matrix` are refused. The remaining constants (225 rows, 26 families) are the invariants AFS-W2-01 requires. The register row still reads OPEN; its status belongs to AFS-W2-01. |
| R5 | Traceability validator review findings 2-5 | Fixed (#1025); `T-IGX-193-A` records `Review: PASS @ a9c90aaffa4e6f1449cc757e0c33e5622d150811`; the validator is unchanged since. |

## Delegation errors (R3)

The verifier was changed after the candidate run: a parenthesised `(Delegation: ...)` annotation was reported as "no reference" or "not adjacent", and passed silently on a personal operator line. It is now named for what it is and never satisfies the requirement. The count stays 28; five kinds change to `DELEGATION_UNTRACKED_PATH`.

| Tickets (`T-IGX-`) | Count | Defect | Derivable from the repository |
|---|---|---|---|
| 022-A, 022-B, 023-A, 023-B, 024-A | 5 | Parenthesised reference to an untracked `.tmp/` master delegation record (`sha256:5264bca3...`) | No. PT-D03 held the record back (its `EVIDENCE_MANIFEST.md`); it was never published. Only a holder of a copy with that digest can publish it. A decision transcription is not a substitute. |
| 035-F, 075-D, 080-A, 081-A, 082-A, 083-A, 094-A, 095-A, 097-A, 097-B | 10 | Free-text Delegation line, separated from the approval line | No. No delegation record is named or found. |
| 035-E, 075-A, 076-A | 3 | Free text instead of a path | No. |
| 034-B | 1 | Path absent at the cited commit | No. The file added later is a presence reconciliation, not a delegation record, and does not name the label. |
| 036-Y, 036-Z, 041-M, 041-N, 041-O, 050-A2 | 6 | The cited record does not name the ticket | No. No other record delegates these tickets. |
| 030-A | 1 | `.tmp/` path without commit pin | Reference yes, passing result no (see "Ticket corrections"). |
| 071-A, 072-A | 2 | Cited commit is not an ancestor of HEAD | Yes: an ancestor commit holds the identical blob. |

Outside the 28: some of these tickets carry further `Approved OD-...:` lines that the verifier does not read.

### Ticket corrections

None is applied (D2). For the history: `071-A` and `072-A` have an ancestor commit holding the identical record. `030-A` has a tracked record, but pinning it would still give `DELEGATION_SCOPE_MISMATCH`, because the record names the ticket only by its file name `T-IGX-030-A.md`; the verifier is left unchanged.

## AUD-ENF-2

Requirement: an independent audit of PT-E04 (`T-IGX-044-E`) and PT-E05 (`T-IGX-044-F`, material) at the exact head SHA, by a session that neither implemented, reviewed nor certifies. WP-12 assigns it to the IIAC re-audit session (node PT-Q02), which the delivery specification carries as AFS-W4-01: verdict per row, findings with severity, verdict recorded in the audit register, exactly `PASS`. The plans `PLAN_T-IGX-044-E.md` section 8 and `PLAN_T-IGX-044-F.md` section 9 list suggested mutation checks (each seeded removal of a gate must make a named test fail).

Missing: the audit session, its report and register entry. It is due at AFS-W4-01.

### Suspected cycle

None. The specification orders AFS-W2-06 before AFS-G2-01, AFS-G2-02 and AFS-W4-01, and states that AUD-ENF-2 is not a condition of AFS-W2-06.

## Independent validator review

### First result (relayed)

Reviewer: sub-agent `a25c306818c1c52e2` (reviewer, read-only). Head: `9c8166c3e8381a1aafd907627dcc8a22505d89c9`. Verdict: **PASS**; #1549 loosens nothing. The result was relayed by the orchestrator and transcribed here by the implementer, who did not see the reviewer's output; the findings were not re-checked here.

| No | Severity | Earlier gap, none blocking |
|---|---|---|
| 1 | Medium | `iiac_common.py` lines 169-183: the auditor write-surface diff lacks `--no-renames`, `-z` and `core.quotePath=false`. |
| 2 | Low | Receipt paths are not normalised before duplicate detection. |
| 3 | Low | A countersigned handoff commit need not be an ancestor. |
| 4 | Low | The corpus check applies the legacy artifact profile to v2 final manifests. |
| 5 | Low | A malformed `operator-delegate` line is skipped silently. |
| 6 | Info | This record predated the residue wording and said no PT-E04 review existed. Corrected here. |

Not verified by the reviewer: runtime exit codes, test results and allowlist digests. It is not a G6 review. Findings 1-5 are not changed by this task (no validator code change was ordered) and have no owner task recorded here.

### Signed report (C-AUD)

Report, committed verbatim: [`AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md`](AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md). Same reviewer, audited SHA `cc84bb6371a5a0179b82a474160f4652601fc2a7`, verdict **PASS** with per-item verdicts, findings with severity and an independence statement. It is a static review; its own "Not verified" and "Advisory limits" sections apply. Commits after the audited SHA that add the report and this section change documentation only.

It keeps findings 1-5, closes finding 6 and adds:

| No | Severity | Finding |
|---|---|---|
| 7 | Low | `scripts/qualification/evol_x_closure_publication_preflight.py` lines 1147 and 2268 call the gate companions without `_manifest_state_errors`, so a v2 manifest left in `draft` skips the countersignature, host receipt and session corpus checks and is not rejected for being a draft by this preflight. |

Findings 1-5 and 7 are not changed by this task and have no owner task recorded. The report states that finding 1 should get an owner before AFS-W4-01.

**Audit register: none exists for this programme.** C-AUD requires the verdict "recorded in the audit register", but the specification names no file for it (section 1.4 lists none), as `AFS_W2_11_INDEPENDENT_AUDIT_RECORD.md` already states. The registers in the repository belong to other campaigns (for example `historical_certification_campaign/HISTORICAL_INDEPENDENT_AUDIT_REGISTER.md`). No entry was added and no new register was created. The report and this record are where the verdict is held.

## Acceptance criteria

| Criterion | Result |
|---|---|
| Validators exit 0 at the candidate SHA; the delegation verifier reports exactly the named residue | Met at `90a91d5b8` (see above) |
| Negative tests fail as designed; `_CLOSURE` lint clean | Met for the targeted files above (run at the SHAs stated there; one symlink case skipped on this host, so not proven); `_CLOSURE` lint exit 0 |
| Independent review PASS (PT-E04 included) | PASS: signed report [`AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md`](AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md) for `cc84bb637`, static review. Still unmet from C-AUD: the verdict is not recorded in an audit register, because none exists for this programme |

Outside these criteria: this pull request still needs the head-bound merge review of the guard.
