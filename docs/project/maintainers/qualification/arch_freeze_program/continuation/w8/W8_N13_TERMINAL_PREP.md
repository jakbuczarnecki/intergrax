# W8-08 terminal consistency check (N13)

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-08 and Part IV N13. Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

**Executable N13 validator: none exists.** A search of `scripts/` and `tests/` at `0acf45a0dd` found no program that checks N13 or re-verifies N1-N12 as a whole (`ACT-N13` messages in `scripts/governance/iiac_activation_gate.py` are unrelated IIAC rules; `scripts/qualification/ent_audit_x_formal_closure_preflight.py` is an ENT-AUDIT-X stage check). N13 is the command list below plus the manual items.

## Commands at FORMAL_CLOSURE_PUBLICATION_SHA `<S>` (not run)

| N | Command or check |
| --- | --- |
| N1 | `uv run python -m scripts.governance.arch_freeze_ladder_check --head <S> --require AUDIT_BASELINE_2,G2,R,FCS,M3,FREEZE_CERTIFICATION_SHA,TEST_EXECUTION_SHA,AUDIT_EXECUTION_SHA,EVIDENCE_PUBLICATION_SHA,CERTIFICATION_PUBLICATION_SHA,FORMAL_CLOSURE_PUBLICATION_SHA`; RB-2 phases and ENT baselines by reading (no ladder row name) |
| N2 | `git merge-base --is-ancestor <each ladder SHA> origin/development`; `git diff --name-only <G2> <R>`; `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head <FCS>`; `executable_identity_violations(M3, <S>)` |
| N3 | `git show <S>:docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md`; compare with the dossier entry |
| N4 | `uv run python -m scripts.governance.arch_freeze_counters --expect closed` |
| N5 | `git ls-tree <S> -- <VBN verdict record path at M3>`; compare the blob with the dossier entry |
| N6 | `uv run python -m scripts.qualification.ecap_section_2c_gate --report <enterprise_audit_report.json> --classification <classification.json> --mode FREEZE --expected-sha <M3>` |
| N7 | `uv run python scripts/qualification/eder_freeze_counters.py --check` (exits 1 while `EDER-D-0569` is open, DF-252, DF-174) |
| N8 | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` |
| N9 | `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force` |
| N10 | `gh ruleset check main` (read-only); compare with the enforcement records of the dossier |
| N11 | `uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode CHANGED-SINCE --since-sha <M3> --output-dir <dir>` |
| N12 | `git grep -nE "OD-ARCH-FREEZE-01\|OD-AF-15\|OD-AF-16b" <S> -- docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` |
| all | `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` |

The commands give inputs only; matching each referenced record against its digest stays a manual step. Placeholders: `<S>`, `<M3>`, `<G2>`, `<R>`, `<FCS>` and the file paths in angle brackets.

## Result

| Field | Value |
| --- | --- |
| `<S>` | open |
| N1-N12 re-verified | open |
| N13 | open |

Not determined: whether the held-path and manifest validators accept a post-closure head without further arguments (commands not run). No product CI is dispatched for N13 (section 1.8b phase D).
