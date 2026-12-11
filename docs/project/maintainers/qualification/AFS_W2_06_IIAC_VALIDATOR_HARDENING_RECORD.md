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

## Residuals checked

| Id | Residual | State |
|---|---|---|
| R1 | Direct callers of `verify_iiac_audit_manifest.py` skip strict bindings (Q-E05-12) | Code caller fixed by this task: the only one, the ENT-AUDIT-X closure preflight, now also applies the gate's manifest state check and companions to a manifest carrying `manifest_schema_version`, so a draft v2 manifest is rejected (red first; the draft gap was found by the independent review of `e6c8b2d4`). A manifest without that marker (v1) is read as before, without the strict bindings. The script itself is unchanged (protected IIAC path). Procedure documents that tell a person to run the script alone remain: `IIAC_SESSION_B_INDEPENDENT_GOVERNANCE_AUDITOR_INSTRUCTIONS.md` step 2 (protected, `iiac_*`). The protocol already states that a v2 final manifest also needs the gate. |
| R2 | AUD-ENF-2 audit not evidenced | Still true: no AUD-ENF-2 report for PT-E04 or PT-E05 is recorded in the repository. See "AUD-ENF-2" below. Not run here and not claimed. |
| R3 | Delegation verifier fails on historical tickets | All 28 errors are ticket data defects, none a false positive (classification below). PT-E04 (#623) disclosed them at merge. The verifier is not wired into a gate as a corpus check; the activation gate resolves only the delegation of the record it evaluates. |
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
| 030-A | 1 | `.tmp/` path without commit pin | Reference yes, passing result no (see proposal). |
| 071-A, 072-A | 2 | Cited commit is not an ancestor of HEAD | Yes: an ancestor commit holds the identical blob. |

Outside the 28: some of these tickets carry further `Approved OD-...:` lines that the verifier does not read.

### Proposed corrections (not applied)

By Operator order historical tickets are not rewritten and no validator is relaxed. For a later decision only:

| Ticket line | Proposed value | Checked effect |
|---|---|---|
| `T-IGX-071-A.md` `Delegation:` | same path `@c46ef60637be1b356b93c6ea0cae986e4faf22ce` | error cleared, warnings only |
| `T-IGX-072-A.md` `Delegation:` | same path `@a6cd65b7843e018c9af471dae5bb145c4ad3c785` | error cleared, warnings only |
| `T-IGX-030-A.md` inline `Delegation:` | `docs/project/maintainers/qualification/historical_certification_campaign/delegations/DELEG-HIST-030A-2026-11-08.md@2a7aec93d4e1dfe049a7805f037866d5db2f4779` | still fails with `DELEGATION_SCOPE_MISMATCH` |

For 030-A the record names the ticket only by its file name `T-IGX-030-A.md`, which the token rule does not read as the ticket id. The verifier is left unchanged. That record is also a language revision of the text first signed and prescribes the `.tmp/` form of the line.

Consequence: the requirement "validators exit 0 on the real corpus" is not met for the delegation verifier and cannot be met from repository data without an Operator decision.

## AUD-ENF-2

Requirement: an independent audit of PT-E04 (`T-IGX-044-E`) and PT-E05 (`T-IGX-044-F`, material) at the exact head SHA, by a session that neither implemented, reviewed nor certifies. WP-12 assigns it to the IIAC re-audit session (node PT-Q02), which the delivery specification carries as AFS-W4-01: verdict per row, findings with severity, verdict recorded in the audit register, exactly `PASS`. The plans `PLAN_T-IGX-044-E.md` section 8 and `PLAN_T-IGX-044-F.md` section 9 list suggested mutation checks (each seeded removal of a gate must make a named test fail).

Missing: the audit session, its report and register entry, and an independent review record for PT-E04.

### Suspected cycle

The delivery specification has no cycle. It never names AUD-ENF-2, and it orders the tasks one way: AFS-W2-06 "**Depends:** none; complete before AFS-W4-01."; AFS-G2-01 "**Depends:** W3, W3G, AFS-W2-04, AFS-W2-06, ..."; AFS-G2-02 "**Depends:** AFS-G2-01."; AFS-W4-01 "**Depends:** AFS-G2-02; AFS-W2-02 (D08), AFS-W2-06.". A cycle appears only if the AUD-ENF-2 report, which the WP-12 reference plan assigns to PT-Q02 (AFS-W4-01), is made a condition of AFS-W2-06.

Smallest resolution: do not make it one. AFS-W2-06 keeps its own criterion "independent review PASS", met by an independent review of the validators, PT-E04 included, at the candidate SHA. AUD-ENF-2 stays due at AFS-W4-01, whose scope (`a73d15ab3..G2`, all IIAC changes) contains PT-E04 and PT-E05. No criterion changes.

## Acceptance criteria

| Criterion | Result |
|---|---|
| Validators exit 0 at the candidate SHA | PASS for the IIAC manifest corpus, bound manifest, activation gate, G0 inventory and traceability validator; the delegation verifier does not exit 0 on historical tickets (R3) |
| Negative tests fail as designed; `_CLOSURE` lint clean | PASS for the targeted files above (one symlink case skipped on this host); `_CLOSURE` lint exit 0 |
| Independent review PASS | Referenced, not re-run: `T-IGX-044-F` (PT-E05) and `T-IGX-193-A` (traceability validator). No separate review record exists for PT-E04 and no AUD-ENF-2 report (R2). The change of this task needs its own independent review at its head SHA. |
