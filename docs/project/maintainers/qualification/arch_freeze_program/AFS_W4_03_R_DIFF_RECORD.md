# AFS-W4-03 R diff record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4-03)

- G2 = `bcb445293091656b47c22d6589b23398c0c23666` (tree `bd817062afc0ebf386374893b38ecc1d179f96b0`)
- R = `4773044a0228c9566bd2900b5ce698dd4ec8e245` (RB-2 phase-2 docs commit; ancestor of development through restore merge `38d3d2430e7d9a4c6ed80c2b0e6ade46306dd69d`)
- `1a7f39ca9638ee7b84764ebb33ff59290d11c147` = squash of #2126 on development, tree-equal to R

## git diff --name-only G2 R

Command: `git diff --name-only bcb445293 4773044a0`; count: 30. All paths are under `docs/`:

```text
docs/project/maintainers/qualification/AFS_G2_01_CANDIDATE_GATES_RECORD.md
docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md
docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md
docs/project/maintainers/qualification/EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md
docs/project/maintainers/qualification/EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md
docs/project/maintainers/qualification/EBH_7_SHA_LADDER.md
docs/project/maintainers/qualification/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G2_2026-12-16.md
docs/project/maintainers/qualification/IIAC_POLICY_ACTIVATION_RECORD.json
docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_AUDIT_REGISTER.md
docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md
docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md
docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_DELTA_REAUDIT_35fbfa7ff_bcb445293.md
docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json
docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-12-RB2-ACTIVATION-2026-12-16.md
docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-W4-01-R1-G2-REPIN-2026-12-16.md
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/ARTIFACT_DIGESTS.json
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/B6_EVIDENCE_CONSISTENCY_MATRIX.md
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/L3_REPLAY_RECORD.md
docs/project/maintainers/qualification/ebh_7_p03_independent_replay/MANIFEST.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/activation/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_ACTIVATION_PREP_DRAFT.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/activation/activation_delegate/README.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/certifier/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_CERTIFIER_DRAFT.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/IIAC_ARCH_FREEZE_RB2_G2_SESSION_B_DOSSIER.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/IIAC_ARCH_FREEZE_RB2_G2_SESSION_B_FINDINGS.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G2.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/audit_scope.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G2.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g2/test_matrix.txt
```

## Outside docs

Command: `git diff --name-only bcb445293 4773044a0 | grep -vc '^docs/'` output: 0

## Tree equality of R and the squash

Command: `git diff 4773044a0 1a7f39ca9` output size: 0 bytes (empty).

## RB-2 g6 round (AFS-W4-02-P63)

- G2 = `ac333eac83a428f0db1f986fe63234cfb826320f` (tree `0d24673a8c6912150763e363e8e57d82e831c000`); pinned by the delegate under OD-AF-51, not ratified by the Operator
- R = `f91e0e77f16e701f24d9f50bfd02b0ed4fe8bfda` (RB-2 phase-2 activation commit: `IIAC_POLICY_ACTIVATION_RECORD.json` only; tree `83688b2535e499a6776814ec0757059546523614`)
- P1 = `ecae3ff92e969a63870ce9e362105e6d0fa900a4`
- R reaches `development` only if the pull request merges as a merge commit (`History: preserve`).

### git diff --name-only G2 R

Command: `git diff --name-only ac333eac83 f91e0e77f1`; count: 24. All paths are under `docs/`:

```text
docs/project/maintainers/qualification/AFS_G2_01_CANDIDATE_GATES_RECORD.md
docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md
docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md
docs/project/maintainers/qualification/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G6_2026-12-24.md
docs/project/maintainers/qualification/IIAC_POLICY_ACTIVATION_RECORD.json
docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_AUDIT_REGISTER.md
docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md
docs/project/maintainers/qualification/arch_freeze_program/audits/PT_Q02_W4_01_AUDIT_a73d15ab3_ac333eac8.md
docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json
docs/project/maintainers/qualification/arch_freeze_program/manifests/FINAL_INDEX.json
docs/project/maintainers/qualification/arch_freeze_program/manifests/FINAL_SUMMARY.md
docs/project/maintainers/qualification/arch_freeze_program/manifests/composition_manifest.json
docs/project/maintainers/qualification/arch_freeze_program/manifests/contract_manifest.json
docs/project/maintainers/qualification/arch_freeze_program/manifests/layer_manifest.json
docs/project/maintainers/qualification/arch_freeze_program/manifests/ownership_manifest.json
docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-12-RB2-ACTIVATION-G6-2026-12-24.md
docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_ARCH_FREEZE_RB2_G6_SESSION_B_DOSSIER.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_ARCH_FREEZE_RB2_G6_SESSION_B_FINDINGS.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_CERTIFIER_RECORD_ARCH_FREEZE_RB2_G6.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/IIAC_SESSION_HANDOFF_RECORD_ARCH_FREEZE_RB2_G6.md
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/audit_scope.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/iiac_audit_session_manifest.ARCH-FREEZE-RB-2.G6.json
docs/project/maintainers/qualification/iiac_evidence/ARCH-FREEZE/RB-2/g6/test_matrix.txt
```

### Outside docs

Command: `git diff --name-only ac333eac83 f91e0e77f1 | grep -vc '^docs/'` output: 0
