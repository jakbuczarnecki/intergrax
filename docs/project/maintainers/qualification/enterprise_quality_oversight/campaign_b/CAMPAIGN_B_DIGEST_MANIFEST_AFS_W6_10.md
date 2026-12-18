# Campaign B digest manifest (AFS-W6-10)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-10)

Scope: digest-only publication of the Campaign B charter, manifest and B-1 results. It copies no result content; the statuses below are quoted from the W6-01 and W6-02 records and nothing here is a new run or a new verdict.

Pin: `42c33f636371eb84c6ec15ae4e6c3a29d8505401` (origin/development; product tree equals G2 `bcb445293091656b47c22d6589b23398c0c23666`).

Sources of the statuses: `RUN_SET_OMEGA_AFS_W6_01.md` (executor record, AFS-W6-01) and `docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md` (independent audit, AFS-W6-02, PR #2180, verdict PASS WITH CONDITIONS).

## 1. Published artifact digests (sha256)

Paths are relative to the repository root. Check from the repository root with `sha256sum -c` over this block (section 3).

```text
4f5afa0a4c7219e86434ff99e0fce27a7d526f1d8947e53836dce9102156384a  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/CAMPAIGN_B_OMEGA_CHARTER.md
9bf409c97df5f1c72f47e0ed9062782b710491e3e6e73949adf52586ca98f3d2  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/campaign_b_omega_manifest.v1.json
ba35190d6ce8193c2b4b2bdd382966f2211287410825292df499c7443c0be3cf  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/RUN_SET_OMEGA_AFS_W6_01.md
60a61585728dd7612ea593b30d1f6b6fbfd14db3951455eac944e0b6224dd363  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/RUN_SET_LIGHT_AFS_W6_01.md
249bd1fb2f9e560902f738f7e812a4ee3fb2a3d9994c476cff245661cf401bdf  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W07.log
2f66381226bb4ca513d60d7d6b0939cce33de533c336c4a2af2bad14bbfe07a2  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W08.log
329db2d22bf46130ec69cd26ca5fc09809498842f7a0ed087ab221028d14b8fe  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W11.log
f69c15645ccf358910783c65126c33c84a5df8aaa74ef5edad6ff9ed6ff47e36  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W13.log
edea630ab609eac8d067e435a21fbc15740d24af104bca09a43a7f7ab43b067c  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W14.log
25c96721c0462b9278a92c727d9a9844147788710a2f6270c5446c9c48e5ab30  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W25.log
c23ff9cd44d7448ca5e3d32dbc48037c46869be3600d577fbd57ce4594323e39  docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/summary.txt
1772d25a9639a38a4267284be73e4f2084ad25d7db10daee23c79a6ac9794341  docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md
```

Cross-checks against the records: the manifest digest equals the one the auditor recorded (`266253df...c178`); the six heavy log digests equal those in `RUN_SET_OMEGA_AFS_W6_01.md` and the auditor's section 5 table. `summary.txt` also lists the digests of the two superseded first attempts (W07 rc=2 `40eab785...`, W11 rc=2 `5e9e227e...`, environment deviation ED-1); those two logs are not published, so they have no entry above.

Digest basis: the files as committed (LF/CRLF as in the working tree; `git ls-files --eol` shows `i/crlf w/crlf` for the heavy logs, so working-tree bytes equal index bytes).

## 2. Wave status

Status words are exactly those of the records. W6-01 = executor record; W6-02 = independent audit.

Light waves (B-1), executor `PASS@18f8c0f` (run at development `18f8c0f39`, same product tree, not re-run by the executor at the pin):

| Wave | Case | W6-01 | W6-02 (replay at the pin) |
|---|---|---|---|
| W00 | R00 | PASS@18f8c0f | REPRODUCED |
| W01 | R01a | PASS@18f8c0f | REPRODUCED |
| W02 | R01b | PASS@18f8c0f | REPRODUCED |
| W03 | R02 | PASS@18f8c0f | REPRODUCED |
| W04 | R03 | PASS@18f8c0f | REPRODUCED |
| W05 | R04 | PASS@18f8c0f (14 skipped) | REPRODUCED, stronger: 14 passed, 0 skipped (worktree guard) |
| W06 | R05 | PASS@18f8c0f | REPRODUCED |
| W10 | R09 | PASS@18f8c0f | REPRODUCED |
| W12 | R11 | PASS@18f8c0f | REPRODUCED |
| W15 | R14 | PASS@18f8c0f | REPRODUCED |
| W18 | R17 | FAIL@18f8c0f (STALE, DF-035); final record: covered by W19 and PR #2187, local re-run at 0f843292 still STALE (exit 1), no standalone PASS | REPRODUCED known FAIL (exit 1, STALE, DF-035) at the audit read pin, before PR #2187 |
| W20 | R20 | PASS@18f8c0f | not replayed by the audit |
| W21 | R21 | PASS@18f8c0f | not replayed by the audit |
| W22 | R22 | PASS@18f8c0f | not replayed by the audit |
| W23 | R23 | PASS@18f8c0f | not replayed by the audit |
| W24 | R24 | PASS@18f8c0f (6 passed, 4 skipped) | NOT CERTIFYING (2 failed, 6 passed, 2 skipped; depends on optional extras not fixed by the manifest) |
| W26 | S01 | PASS@18f8c0f | not replayed by the audit |
| W27 | S02 | PASS@18f8c0f | not replayed by the audit |

Heavy waves:

| Wave | Case | W6-01 | W6-02 |
|---|---|---|---|
| W07 | R06 | PASS (92 passed; ED-1) | not replayed (executor log only) |
| W08 | R07 | PASS (4 passed) | REPRODUCED |
| W09 | R08 | NOT RUN (pt_b01) | NOT RUN |
| W11 | R10 | PASS (58 passed; ED-1) | not replayed (executor log only) |
| W13 | R12 | PASS (1 passed) | REPRODUCED |
| W14 | R13 | PASS (39 passed) | not replayed (executor log only) |
| W16 | R15 | NOT RUN (pt_b01) | NOT RUN |
| W17 | R16 | NOT RUN (pt_b01) | NOT RUN |
| W25 | R25 | PASS (exit0=12 nonzero=0) | not replayed (executor log only) |
| W28 | S03 | NOT RUN (pt_b02) | NOT RUN |

External and family waves:

| Wave | Case | W6-01 | W6-02 |
|---|---|---|---|
| W19 | EBH7-REPLAY | PASS (GitHub run 50294046843, success; 757 passed, 9 skipped, 0 failed; replay head 39a55afc12c8a1659fc1742a0f6d43e5dae1c345 = G2 tree plus qualification/ docs from development 0f843292) | FAIL (GitHub run 50285553151, 8 failed, 749 passed, 9 skipped), attributed to DF-035; superseded by run 50294046843 |
| W29 | A6-006 | EXCLUDED (Operator ruling 2026-12-17) | ACCEPTED AS EXCLUDED; not counted as PASS |
| W30..W35 | FS-1..FS-6 | PASS (39/37/41/45/30/33 rows; structural only) | runner re-run at the read pin, all exit 0; independent structural count agrees |

Combined status (the more recent independent statement wins; nothing is upgraded):

- W19: PASS in run 50294046843 (supersedes the failed run 50285553151). W18 (R17): covered by W19 and PR #2187; the local re-run at 0f843292 was still STALE, so no standalone PASS is claimed for it.
- NOT RUN: W09, W16, W17, W28.
- Not certifying: W24 (R24).
- Open conditions of the audit: DF-035 (narrowed: W19 resolved, W18/R17 still STALE on the local Windows run at 0f843292; see DF-044), DF-036, the NOT RUN waves, red-first of NT-01..16 (DF-040), R24 environment (DF-041). The campaign is not claimed as a full Campaign B PASS.

## 3. Verification

Run from the repository root; the digest lines are taken out of section 1 of this file, so the file and the artifacts are checked against each other:

```text
sed -n '/^```text$/,/^```$/p' docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/CAMPAIGN_B_DIGEST_MANIFEST_AFS_W6_10.md | grep -E '^[0-9a-f]{64}  ' | sha256sum -c -
```

Recorded output (re-executed 2026-12-18 at the head of the AFS-W6-01 addendum branch, development `3197a522fe` plus the AFS-W6-01 addendum files; sha256sum exit 0). The run-set digest was refreshed for the W6-01 addendum: `RUN_SET_OMEGA_AFS_W6_01.md` old sha256 `5c1e519d89efc71dab4e54c62c561753a20355e0f146b249b7874e67745700f7`, new `ba35190d6ce8193c2b4b2bdd382966f2211287410825292df499c7443c0be3cf`; all other 11 digests unchanged.

```text
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/CAMPAIGN_B_OMEGA_CHARTER.md: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/campaign_b_omega_manifest.v1.json: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/RUN_SET_OMEGA_AFS_W6_01.md: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/RUN_SET_LIGHT_AFS_W6_01.md: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W07.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W08.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W11.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W13.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W14.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/W25.log: OK
docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/omega_evidence/heavy/summary.txt: OK
docs/project/maintainers/qualification/arch_freeze_program/w6_audits/AFS_W6_02_INDEPENDENT_VERDICT.md: OK
12/12 digests match (sha256sum exit 0).
```

## 4. Deferred findings

DF-040..DF-043 in `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_DEFERRED_FINDINGS.md` carry the auditor's DFC-W6-02-1..4.
- AFS-W6-01 addendum: the conditions DF-040, DF-041, DF-042, DF-043 are carried unchanged; A6-006 accepted as excluded; FS-1..FS-6 structural only.

Relocation note (AFS-W7-02, 2026-12-18): the charter and the manifest digests in section 1 were refreshed after the runner relocation (see the charter relocation note); the recorded output above is historical at its pin.
