# W8-08 terminal consistency check (N13)

**DRAFT — no outcome claimed.** SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-08 and Part IV N13. Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

**Executable N13 validator: none exists.** A search of `scripts/` and `tests/` at `0acf45a0dd` found no program that checks N13 or re-verifies N1-N12 as a whole (`ACT-N13` messages in `scripts/governance/iiac_activation_gate.py` are unrelated IIAC rules; `scripts/qualification/ent_audit_x_formal_closure_preflight.py` is an ENT-AUDIT-X stage check). N13 is the command list below plus the manual items.

## Commands at FORMAL_CLOSURE_PUBLICATION_SHA `<S>` (not run)

| N | Command or check |
| --- | --- |
| N1 | `uv run python -m scripts.governance.arch_freeze_ladder_check --head <S> --require AUDIT_BASELINE_2,G2,R,FCS,M3,FREEZE_CERTIFICATION_SHA,TEST_EXECUTION_SHA,AUDIT_EXECUTION_SHA,EVIDENCE_PUBLICATION_SHA,CERTIFICATION_PUBLICATION_SHA,FORMAL_CLOSURE_PUBLICATION_SHA`; RB-2 phases and ENT baselines by reading (no ladder row name) |
| N2 | `git merge-base --is-ancestor <each ladder SHA> origin/development`; `git diff --name-only <G2> <R>`; `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head <FCS>`; `executable_identity_violations(M3, <S>)` |
| N4 | `uv run python -m scripts.governance.arch_freeze_counters --expect closed` |
| N8 | `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` |
| N9 | `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force` |
| N3, N5, N6, N7, N10, N11, N12 | read the referenced records of the admission dossier; confirm each still exists at `<S>` and matches its digest |
| all | `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` |

## Result

| Field | Value |
| --- | --- |
| `<S>` | open |
| N1-N12 re-verified | open |
| N13 | open |

Not determined: whether the held-path and manifest validators accept a post-closure head without further arguments (commands not run). No product CI is dispatched for N13 (section 1.8b phase D).
