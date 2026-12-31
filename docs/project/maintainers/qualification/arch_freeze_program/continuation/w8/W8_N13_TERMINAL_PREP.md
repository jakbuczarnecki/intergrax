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

## Result

| Field | Value |
| --- | --- |
| `<S>` | `<sha40>` |
| N1-N12 re-verified | `<result>` |
| N13 | `<result>` |
