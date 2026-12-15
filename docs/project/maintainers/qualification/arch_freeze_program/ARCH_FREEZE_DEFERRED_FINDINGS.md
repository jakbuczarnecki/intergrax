# ARCH-FREEZE deferred findings register

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`

Rule: ACCEPTANCE FIRST, FINDINGS DEFERRED (Operator order, 2026-12-15).

A finding found during delivery is recorded here and does not start repair work. Repair work starts only when there is proof that, without it, a mandatory criterion of the current stage cannot be met, or that required correctness, security or qualification integrity cannot be preserved.

A finding tied to a criterion of a later stage is resolved at that stage at the latest. Before formal CLOSED, this register is verified as a whole:
- every row that affects N1-N13 is resolved;
- every other row goes to the Operator for a later decision.

Fields: ID; description; location and evidence; expected severity; acceptance link; recommendation.

| ID | Description | Location and evidence | Severity | Acceptance link | Recommendation |
|---|---|---|---|---|---|
| DF-001 | Register row KR-42 is internally inconsistent. Its status is FIXED but its disposition is FIX, and `env_proof` is `n/a`. It names two causes: the unsynced `vector-qdrant` extra, and the `local_workspace` and `research` applications not being production_ready (health 0.89 < 0.9). | `known_red_register.v1.json` row KR-42. The 3 ENT-A nodes (PRD-01, PRD-02, REG-03 semantic gates) were red at 540e7c50e in the default venv and passed at 01dbb1a3e with the extra (exit 0, 710 s). Recorded in `AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md` section 3i. | MEDIUM | AFS-W2-08 criterion 2 is met by classification only. The AFS-G2-01 expected-red probe fails if these nodes are red in CI at the candidate. | The register owner reconciles the row (class, disposition, env_proof, the second cause) no later than the stage that needs PT-V05 green. Rows are not edited during delivery. |
| DF-002 | The `diagnostics_full` CI profile exceeds its 120-minute step limit and gives no node verdict. | Run 49551332791 at 540e7c50e (section 3h). | LOW | None: the run is outside the AFS-W2-08 scope (V02-V05, B01/B02). | Operator decision after CLOSED: split the profile or raise the limit. |
| DF-003 | The PT-V05 stages after `semantic_acceptance` have never run, and the AR-13 definition is still open. | `AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md` section 3h. | MEDIUM | AFS-W2-08 criterion 1 requires the runs to be recorded, not green. | Return to this at the first stage whose criterion needs a PT-V05 PASS. Otherwise, Operator decision. |
| DF-004 | #2038 added a sqlite touchpoint to the registry without updating the count literal in the EBH-5 test, so PT-V03 went red. | `tests/qualification/ebh_5/test_ebh_5_proof_integrity_gates.py`. Run 49551275655. | LOW | AFS-W2-08 criterion 2. RESOLVED by #2101 (01dbb1a3e). | None for ARCH-FREEZE. Optionally derive the count from the registry after CLOSED. |
| DF-005 | 3 `test_eder_p30_*` tests fail on development. They were already failing at 540e7c50e, before PR #2097. | `tests/unit/qualification/test_eder_p30_*`: 3 failed, 14 passed at 540e7c50e. | MEDIUM | AFS-W2-03 (EDER) acceptance. Not a G2 condition. | Resolve before the AFS-W2-03 acceptance check (no later than AFS-W6-11). |
