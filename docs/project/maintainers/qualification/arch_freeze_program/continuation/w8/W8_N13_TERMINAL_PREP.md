# W8-08 terminal consistency check (N13)

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-08 and Part IV N13. Acceptance: "N1–N12 re-verified true at the closure SHA; N13 true."

The specification names no N13 command; it points to this file. No program checks N13 or N1-N12 as a whole (`ACT-N13` in `scripts/governance/iiac_activation_gate.py` is an unrelated IIAC rule). N13 is the commands below plus the manual matching.

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`. M3 = `af686cd497310f2133eae49caac86428a2a77546`, G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`, FCS = M3. `<S>` = closure publication SHA.

## Commands at `<S>` (not run)

| N | Command or check |
| --- | --- |
| N1 | `uv run python -m scripts.governance.arch_freeze_ladder_check --head <S> --require AUDIT_BASELINE_2,G2,R,FCS,M3,FREEZE_CERTIFICATION_SHA,TEST_EXECUTION_SHA,AUDIT_EXECUTION_SHA,EVIDENCE_PUBLICATION_SHA,CERTIFICATION_PUBLICATION_SHA,FORMAL_CLOSURE_PUBLICATION_SHA`; RB-2 phases and ENT baselines by reading (no ladder row name) |
| N2 | `git merge-base --is-ancestor <each ladder SHA> origin/development`; `git diff --name-only 4d605cc0ce7ed1a469ee4b9a42441a91e411d999 24831cb8d05be44ae176e6b7445c55ebad2aa9da`; `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head <FCS or S>`; `executable_identity_violations('af686cd497310f2133eae49caac86428a2a77546', '<S>')` |
| N3 | compare the `AFP/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md` blob at `<S>` with the dossier entry |
| N4 | `uv run python -m scripts.governance.arch_freeze_counters --expect closed` |
| N5 | compare the VBN equivalence record blob at `<S>` with the dossier entry |
| N6 | `uv run python -m scripts.qualification.ecap_section_2c_gate --report <enterprise_audit_report.json> --classification <classification.json> --mode FREEZE --expected-sha af686cd497310f2133eae49caac86428a2a77546 --as-of <date>` |
| N7 | `uv run python scripts/qualification/eder_freeze_counters.py --check` |
| N8 | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` |
| N9 | `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force`; `_CLOSURE` lint `<command>` |
| N10 | `gh ruleset check main` (read-only); compare with the enforcement records of the dossier |
| N11 | the W8-01 command at `<S>`, or the W8-01 record with an equivalence confirmation |
| N12 | `git grep -nE "OD-ARCH-FREEZE-01\|OD-AF-15\|OD-AF-16b" <S> -- docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` |
| all | `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` |

## Known obstacles (read, not run)

- N4: the counters script omits `FRZ-DEBT-02` and `FRZ-DOC-06` from its X-1 set (DF-297), so `--expect closed` is expected to report them; the script is on a held path.
- N2: seven documentation paths make `executable_identity_violations(M3, <S>)` non-empty; OD-AF-113 point 1 covers ENTRY only.
- N7: `EDER-D-0569` reads `CLOSED_VERIFIED` at `cbd34f703b` (DF-252 predates that); the exit code is not known.

No product CI is dispatched for N13 (section 1.8b phase D).

## Closure SHA and publication (AFS-W8-06)

- `<S>` is the `FORMAL_CLOSURE_PUBLICATION_SHA`: "Commit publishing the closure", decided by the deciding authority (specification line 100; I-9, line 85). It must be an ancestor of `development` (I-4, line 80), so it is the commit as merged there, not a branch head.
- That commit publishes the closure text, node ledger, ladder and validator results; its results are the closure commit, the ladder row and roadmap state CLOSED (AFS-W8-06, lines 1410-1413). Acceptance: "validators exit 0 at the closure SHA; ladder complete (N1)" (line 1414). The specification names no validator list; the table above is this file's list.
- A commit cannot name its own SHA. A follow-up documentation commit records the ladder row, the AFS-W8-07 handoff fields and the result below. Until then the full ladder check cannot exit 0. The handoff and terminal check require the real SHA (line 1442).

The closure commit has to carry: the closure text of [W8-05](../../w8_records/AFS_W8_05_CLOSURE_TEXT.md) with its state filled; the node ledger update; roadmap state CLOSED; the validator results; the dated application of OD-AF-122 step 7, which applies only if its conditions (a)-(c) hold.

## Pre-closure run (2027-01-01, not evidence at `<S>`)

Head `43b7b3f80890eb2393a0b9ee39b27bda8efaa1f3`, with the record edits of AFS-W8-06-P475 in the working tree. No pytest and no CI was run. Every N stays IMPLEMENTED - PENDING VERIFICATION or as the admission dossier states it.

| Check | Kind | Exit | Note |
| --- | --- | --- | --- |
| ladder check, all roles except `FORMAL_CLOSURE_PUBLICATION_SHA` | script | 0 | |
| ladder check with `FORMAL_CLOSURE_PUBLICATION_SHA` | script | 1 | row missing, expected before `<S>` |
| `verify_held_path_freeze` | script | 0 | 0 held paths changed |
| `arch_freeze_counters --expect closed` | script | 1 | `FRZ-DEBT-02`, `FRZ-DOC-06` (DF-297) |
| `eder_freeze_counters.py --check` | script | 0 | partial 0 |
| `check_arch_freeze_manifest_drift.py` | script | 0 | |
| `verify_iiac_policy_activation --require-in-force` | script | 0 | |
| `verify_arch_freeze_plan_traceability` | script | 0 | |
| EVOL-X closure publication preflight (gates A, B) | script | 0 | |
| ENT-AUDIT-X closure preflight, gate A / gate B | script | 1 / 1 | DF-307 |
| `executable_identity_violations(M3, head)` | import of a test module, no pytest | - | 8 documentation paths, accepted through CLOSED by OD-AF-118 point 3 and OD-AF-121 |
| `git diff --name-only G2 R` outside `docs/` | git | 0 | empty |
| `gh ruleset check main` | read-only | 0 | required: `ci-smoke`, `governance-fast`, `governance-policy-pin`, `boundary-gates` |

Owed and not run here: N6 (`ecap_section_2c_gate` needs the off-git audit report), N9 `_CLOSURE` lint (command not named), N11 (the W8-01 command is a long local audit; or its record with an equivalence confirmation), and any pytest, which needs the Operator's consent (OD-AF-122, Limits).

## Result

| Field | Value |
| --- | --- |
| `<S>` | `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` |
| N1-N12 re-verified | met, with scope limits: [terminal record](../../w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| N13 | met (scoped), same record |
