# AFS-W8-02 certifying run at M3 (evidence publication)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W8-02).
Item: AFS-W8-02-P466. M3 = `af686cd497310f2133eae49caac86428a2a77546`.

**Result: the one local certifying wave at M3 finished with exit code 0 and report status PASS, 11 of 11 stages.
AFS-W8-02 is NOT met: see "Open".** This record states what was run and published. It is not an acceptance. No baseline
is promoted, no auditor or certifier verdict exists for this cycle, no signature is made or implied, and no FRZ or
qualification status changes. No ladder row is added.

## Authorization

[OD-AF-118](../operator_decisions/OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 2: one local
certifying run for the post-freeze baseline. CI is not consented. Publication follows the
[AFS-W5-11 precedent](../AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md).

## Command

```text
uv run python -m scripts.enterprise_audit.run_qual_wave --profile certifying --log-dir .tmp/w8-02-wave
```

| Field | Value |
| --- | --- |
| TEST_EXECUTION_SHA (TES) | `af686cd497310f2133eae49caac86428a2a77546` (= M3; report `pinned_sha`, `clean_tree` true) |
| Start, end (UTC) | 2026-12-31T16:29:51Z, 2026-12-31T18:35:46Z (7555.6 s) |
| Exit code, report status | 0, PASS |
| check_manifest_digest | `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab` |

## Stages (from `qual_wave_report.json`)

| Stage | Result | Duration |
| --- | --- | --- |
| l1 | 342 passed | 108.0 s |
| l2 | 42 passed | 17.8 s |
| semantic_acceptance | 69 passed | 1369.8 s |
| semantic_matrix | 91 passed | 1780.4 s |
| adv31 | 33 passed | 13.6 s |
| ten13 | 13 passed | 188.5 s |
| vbn9 | 9 passed | 69.0 s |
| d31 | 2 passed | 4.1 s |
| l3_cli_full | exit 0 | 1908.9 s |
| l3_validate | FULL 91/91, evidence integrity verified | not timed (0 in the report) |
| first_freeze_candidate | exit 0, candidate written | 2089.9 s |

## Digests of the run outputs

| File | sha256 | Published |
| --- | --- | --- |
| `l3-cli-full/evidence_manifest.v1.json` | `f66a8dc6aa625285b6117b23122c021b2bd9deedaa7fa724274309fc87a4d7ec` | yes |
| `qual_wave_report.json` | `07c315f7d1f5f30293d911532cfb9c34857bbb8b64cd57e14ec6b77c28d733d1` | yes |
| `CANDIDATE_ENTERPRISE_AUDIT_BASELINE.json` | `00bd800ddf93be03b9559505593863f5278df8fa013538ee676c0aeaa4b920ad` | no |

The candidate holds `candidate_baseline_sha` = M3, the digest above and `findings` `{}`. It is not committed; it exists
only outside git, in `<parent of main checkout>/_wt/intergrax/_evidence/w8-02-wave/` (with the run log, the task state
and the wave's log directory). A promotion needs it byte-identical in the baseline directory, or a new run.

## Published tree (strict B5)

`docs/project/maintainers/qualification/ent_audit_x/b6_independent_handoff/qualification_at_af686cd497310f2133eae49caac86428a2a77546/`

Built with `scripts/enterprise_audit/publish_b5_evidence_bundle.py` from the evidence copy (sources read-only). The
existing `.gitattributes` rule `qualification_at_*/** -text` keeps the bytes.

| File | sha256 |
| --- | --- |
| `l3-cli-full/enterprise_audit_outcomes.json` | `bfdd56952fae668111fae30dcc6357a83a0560089050b7c99cefd595367b4a35` |
| `l3-cli-full/enterprise_audit_report.json` | `b4deb78e35bb112646f9e076fee4f430d195805b965a4d65b886bcdc0e8995c3` |
| `l3-cli-full/enterprise_audit_report.md` | `fe856a978350aa42c0de636b3ec0faa4d04e828addbfa8da448a5db7c6eade0c` |
| `l3-cli-full/evidence_manifest.v1.json` | `f66a8dc6aa625285b6117b23122c021b2bd9deedaa7fa724274309fc87a4d7ec` |
| `l3-cli-full/frz_coverage.v1.json` | `7d4f73460afe24320553e31b19e52e608cd489fe54bccbb58c38fc55c4e6fe40` |
| `l3-cli-full/vbn_domains.v1.json` | `1ed4172ba70a7bab1543d83150e2cb2cf788779562ac6cb21f8ded0cb824c281` |
| `qual_wave_report.json` | `07c315f7d1f5f30293d911532cfb9c34857bbb8b64cd57e14ec6b77c28d733d1` |
| `publication_index.v1.json` | `9de9a71f89d70f1868621181ef37afe46417c8f1aa290c5b1b7726c6c4dea92c` |

Checked on the published tree: `verify_b5_publication_tree(<tree>, expected_qualification_sha=M3)` (strict) returned no
errors; `verify_closed_evidence_bundle(<tree>/l3-cli-full)` returned no errors.

The L3 report is `audit_mode` `FULL`, `certifying_run` true, 91 of 91 checks executed, 0 skipped, `findings` empty,
`baseline_sha` `38db01540ecb797108ae6d9a054f23205f96f675`. It prints the limitations "Path B: FRZ-PRD live qualification
dimension remains OPEN" and "Historical gate PASS at scoped SHA does not imply current-HEAD PASS (ECAP-P2)".

## Open (not decided by this record)

1. **FREEZE evidence bundle.** The published closed bundle is `FULL` mode. The FREEZE stage (`first_freeze_candidate`)
   passed 91 of 91 with no findings, but its output has no evidence manifest; it is not published. Its report, outside
   git at `log-dir/wave-artifacts/freeze-candidate-run/enterprise_audit_report.json`, has sha256
   `6b1d04773f5361ca5310ea0d05366f64debc9f346f133e3f9f1f00536a04f9b1`. The specification (AFS-W8-02) says "FREEZE
   evidence bundle". The orchestrator reports that Operator decision OD-AF-119 point 1 addresses this question; its
   record follows in a separate PR and was not read by the recorder. AFS-W8-02 stays not met until promotion.
2. **Independence.** OD-AF-118 point 6 covers AFS-W8-03. It does not cover the independence of AI auditor and certifier
   sessions for this ENT-AUDIT-X cycle. Pending.
3. **Baseline.** Not promoted. OD-AF-16b stays `OPEN`. The delegation signature named in OD-AF-118 point 7 is not given.
   AFS-W8-02 is not met.

## Publication base

Checked at `01c33f3314d1babc43d091be83dedcfc034a30eb`, this publication merged with `development` at
`0dfea6397a90240b2cb69ba19443aedc2407bf97`. The run above is bound to M3 and does not cover this later tree.

- Six dependency bumps merged after M3 (`8366d12551`, `0614ce3ba2`, `29be4b3551`, `96a66ce457`, `2ae9272686`,
  `16be2c17c5`) changed `pyproject.toml` and `uv.lock` and broke the freeze checks on the earlier publication base
  `b54522df57`. PR #2437 (`0dfea6397a`) reverted them, under the Operator decision of 2026-12-31 (option A) as reported
  by the orchestrator.
- `verify_held_path_freeze --head HEAD`: `FREEZE_HOLD: 0 held path(s) changed since
  4d605cc0ce7ed1a469ee4b9a42441a91e411d999, 0 without a valid exception`.
- `git diff --name-only M3 0dfea6397a -- . ':!docs'` is empty.
- `verify_arch_freeze_plan_traceability`: all checks passed.
- `executable_identity_violations(M3, HEAD)` returned 8 paths: the seven of OD-AF-113 point 1 and
  `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (changed by
  `b54522df57`, PR #2365). The eighth path is **not accepted**: OD-AF-118 point 3 accepts only the seven. Operator
  decision pending.

## Run conditions

- Pre-flight: the orchestrator reports that it waived an idle pytest process of another project (PID 13080). This is the
  orchestrator's decision; the recorder did not observe the process.
- DF-275: the FREEZE stage of this run finished in 2089.9 s on the certifying machine.

## Note 2026-12-31: ENT-AUDIT-X ladder rows (AFS-W8-02-P469)

Added after this record: `ENT_AUDIT_X_SHA_LADDER.md` holds a prose note for this cycle and still no table row.
All four role rows are added in the promotion-preparation commit. A TES or evidence publication row added earlier
would make `iiac_baseline_promotion.py` reject the promoted AFS-W5-11 record (ladder pin mismatch).
No acceptance, promotion or status change.

## Closing section 2027-01-01: baseline promoted (AFS-W8-02-P471)

The sections above state the position at their dates. Their "not met", "Open" and "Pending" statements are superseded
where this section says so; their text is not changed.

### Chain

| Step | PR | Merge SHA | Result |
| --- | --- | --- | --- |
| Evidence publication | 2439 | `01b6ee2afcd041b950943c9cfc015b82d72c1028` | closed bundle and B5 tree at M3 |
| Independent audit | 2441 | `76b49d93ee86d1cf6d1cd22b1234c8425606de3d` | PASS_SCOPED, findings F-W802-001..008 |
| IIAC certification | 2442 | `bde58ff2b6fc46582bf96fd63115ca1d975a5c36` | PASS_SCOPED |
| Unsigned delegated OD-ENT-01 record | 2443 | `91f923c5839281c304b7684b9318c7e289f4b993` | record only |
| Delegation and OD-AF-121 | 2444 | `53da2b865c889f0f1cccb4634143a582522fc64c` | delegation transcribed from the Operator's chat reply |
| Signature and promotion | 2445 | `b359163c98ac265ff2d67f051ec6359305cd5369` | accepted baseline `af686cd497310f2133eae49caac86428a2a77546` |

The open points of the earlier section are settled as follows: the FREEZE wording by
[OD-AF-119](../operator_decisions/OD-AF-119-W8-02-BUNDLE-INDEPENDENCE-AND-RESIDUALS-AF686CD4-2026-12-31.md) point 1,
independence by its point 2, the delegation signature and the eighth identity path by
[OD-AF-121](../operator_decisions/OD-AF-121-DELEGATION-SIGNATURE-AND-EIGHTH-PATH-AF686CD4-2027-01-01.md).

### Acceptance criteria of AFS-W8-02

Checked read-only at `b359163c98ac265ff2d67f051ec6359305cd5369` (no test run).

| Criterion | Observed | State |
| --- | --- | --- |
| Bundle digests verify | `verify_b5_publication_tree` (strict, expected SHA = M3) on the published tree returned no errors; `verify_closed_evidence_bundle` on its `l3-cli-full` returned no errors. This covers the FULL-mode closed bundle; the FREEZE stage output has no manifest (OD-AF-119 point 1). | Shown met, scoped |
| Baseline JSON changed only via allowlist | `git diff --name-only M3 b359163c98 -- . ':!docs'` returns only `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`; `executable_identity_violations(M3, b359163c98)` returns eight `docs/` paths (accepted by OD-AF-118 point 3 and OD-AF-121 point 2) and not the baseline JSON. PR 2445 states that only `accepted_baseline_sha` changed. | Shown met |

Results of AFS-W8-02: the evidence bundle and the post-freeze ENT baseline are recorded. The OD-AF-16b row is
`OD-AF-16b-EXEC` in the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), appended by this change.
The original OD-AF-16b row stays `OPEN` (its text is not changed; its section 16 handoff part belongs to AFS-W8-07).
Whether the appended row satisfies "OD-AF-16b recorded" (N12) has not been checked independently:
**IMPLEMENTED - PENDING VERIFICATION**.

The `ACCEPTED_BASELINE_SHA` row of [`ARCH_FREEZE_SHA_LADDER.md`](../../ARCH_FREEZE_SHA_LADDER.md) now holds
`af686cd497310f2133eae49caac86428a2a77546`.

### Not determined and limits

- Both verdicts are scoped (integrity and consistency): neither the auditor nor the certifier reran a test.
- Audit findings F-W802-001..008 are open (001 to 006 `OPEN_SCOPED`, 007 and 008 informational); none is closed.
- `test_ladder_pinned_b5_tree_verifies_strictly_on_every_platform` has not been run on the new TES row of the
  ENT-AUDIT-X ladder.
- Promotion-mode `verify_record` of the AFS-W5-11 record now fails on the B6 pin; no gate runs it (PR 2445).
- Closure preflight gates A and B fail as before the promotion (PR 2445: identical output).
- No FRZ row, counter or checklist cell changes, and no admission or CLOSED claim is made.
