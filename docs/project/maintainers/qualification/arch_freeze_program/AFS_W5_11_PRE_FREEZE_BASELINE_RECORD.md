# AFS-W5-11 - pre-freeze ENT baseline record (evidence publication)

Item: AFS-W5-11, step 2 (evidence publication for the OD-ENT-01 delegated promotion).
Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-11).
Step 1 record: [AFS_W5_11_BASELINE_ARCHIVE_RECORD.md](./AFS_W5_11_BASELINE_ARCHIVE_RECORD.md).

This record states what was run and published. It is not an acceptance. No baseline is promoted, no auditor or certifier
verdict exists yet, and no signature is made or implied here.

## Certifying run

| Field | Value |
| --- | --- |
| TEST_EXECUTION_SHA (TES) | `38db01540ecb797108ae6d9a054f23205f96f675` (`development`, merge of PR #2145) |
| Command | `scripts/enterprise_audit/run_qual_wave.py --profile certifying` (clean tree, HEAD = TES) |
| Wave status | PASS, 11 of 11 stages |
| check_manifest_digest | `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab` |
| Candidate baseline | `candidate_baseline_sha` = TES, same digest, `findings` `{}` |

| Stage | Result |
| --- | --- |
| l1 | 342 passed |
| l2 | 42 passed |
| semantic_acceptance | 69 passed |
| semantic_matrix | 91 passed |
| adv31 | 33 passed |
| ten13 | 13 passed |
| vbn9 | 9 passed |
| d31 | 2 passed |
| l3_cli_full | exit 0 |
| l3_validate | FULL 91/91, evidence integrity verified |
| first_freeze_candidate | PASS |

## Published tree (strict B5)

`docs/project/maintainers/qualification/ent_audit_x/b6_independent_handoff/qualification_at_38db01540ecb797108ae6d9a054f23205f96f675/`

Built with `scripts/enterprise_audit/publish_b5_evidence_bundle.py` from `.tmp/proof/w511/qualwave/` (sources read-only;
sha256 of every copy equals its source). The existing `.gitattributes` rule `qualification_at_*/** -text` already keeps
the bytes.

| File | sha256 |
| --- | --- |
| `l3-cli-full/enterprise_audit_outcomes.json` | `d4a771b1e40a2655b44c3c08adf858db5014fdfc49b668f5bf48300494314950` |
| `l3-cli-full/enterprise_audit_report.json` | `73cf0ef42a0bb60670376801fd580aee8002df5bc2c07b1148cda70f98aba029` |
| `l3-cli-full/enterprise_audit_report.md` | `36b6b5b84d4c7b8e5a4208e7fbb86b43b30762ec5d812879c0d005fb2cc90c83` |
| `l3-cli-full/evidence_manifest.v1.json` | `3c30c6637f1bd77eb45f019b11d6193779f33e518084bd103d66eb9bdba6603d` |
| `l3-cli-full/frz_coverage.v1.json` | `7d4f73460afe24320553e31b19e52e608cd489fe54bccbb58c38fc55c4e6fe40` |
| `l3-cli-full/vbn_domains.v1.json` | `d11f9c0f93596716c8ef9086f11bc4c92c34b7315d0dcd5b1f1327a28a410501` |
| `qual_wave_report.json` | `c79c4032a0ea6285f81c51b5c3033b211a65f93abd772e81b2600a9fc6505a80` |
| `publication_index.v1.json` | `1882bfe59495ef15f6f283f7d2ccb810aa8dc7c9cdf0fea3673258ea962a3271` |

Candidate baseline copy (outside the strict tree: `verify_b5_publication_tree` is closed-world and rejects the extra
file): `arch_freeze_program/afs_w5_11_candidate_38db01540/CANDIDATE_ENTERPRISE_AUDIT_BASELINE.json`, sha256
`cfb1ddf03b870b89b72ca26c9e998352e79a18b818d36522b14dbc8b3bedeb87` (byte-preserved by a `-text` `.gitattributes` rule).
It is a copy of the gitignored candidate; promotion needs it back in the baseline directory byte-identical, or a rerun
at the TES.

## Verification

- `verify_b5_publication_tree(<tree>, expected_qualification_sha=TES)` (strict): no errors.
- `verify_closed_evidence_bundle(<tree>/l3-cli-full)`: no errors.

## Superseded earlier attempt

The FREEZE-only bootstrap at `7741e7e025ebf2f6adf377bdb1c6f52bd9347f9a` (run 3, `freeze_bootstrap_at_*`) is superseded
and not published. Its qual wave failed at l1 because of a non-hermetic FREEZE promotion-disclosure test, fixed by
PR #2145 (`38db01540`). It had no `qual_wave_report.json`, hence no strict tree and no exact ladder row.

## Ladder rows (`ENT_AUDIT_X_SHA_LADDER.md`)

Four rows appended after the existing table rows: an exact `TEST_EXECUTION_SHA` row for the TES (now legitimate because
the strict tree exists), `EVIDENCE_PUBLICATION_SHA` `*pending*`, `B6_ACCEPTANCE_PUBLICATION_SHA` `*pending*` (fail
closed: the promotion verifier reports it unset and blocks promotion) and `ACCEPTED_BASELINE_SHA` `*pending promotion*`.
The promotion parser takes the last matching row; `mechanical_readiness_check._parse_ladder_pin` takes the first row.

> Correction note 2026-12-31 (AFS-W7-22-P451; the text above is history): `ACCEPTED_BASELINE_SHA` is no longer pending. The
> current accepted pre-freeze baseline is `38db01540ecb797108ae6d9a054f23205f96f675` (promotion commit `b55990fa3b`).
> Sources: `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json`, `ent_audit_x/ENT_AUDIT_X_SHA_LADDER.md`:76,
> `iiac_evidence/ENT-AUDIT-X/operator_decisions/OD_ENT_01_AFS_W5_11.json` (delegated).

## Remaining chain

1. EVIDENCE_PUBLICATION_SHA: the merge commit of the PR that lands this tree, set by a docs-only follow-up commit.
2. ENT-AUDIT-X IIAC auditor session: independent audit of the TES and this tree; its publication commit becomes the
   B6_ACCEPTANCE_PUBLICATION_SHA row.
3. Certifier session (distinct from implementer and auditor): certification manifest with verdict PASS or PASS_SCOPED
   and three pairwise distinct session ids.
4. Unsigned OD-ENT-01 record (`record_origin` `operator-delegate`) with `test_execution_sha` and
   `accepted_baseline_sha` = the TES, plus the evidence, B6 and IIAC manifest pins.
5. Operator delegation (OD-AF-16a): names that record, the designated session, expiry and `signed_text_digest`.
6. Designated certifier session signs the record within the delegation window.
7. Promotion via `iiac_baseline_promotion.py` with `--evidence-dir` set to the published `l3-cli-full`; then the ladder
   ACCEPTED_BASELINE_SHA row is set.

> Correction note 2026-12-31 (AFS-W7-22-P451): step 7 is done; the accepted pre-freeze baseline is
> `38db01540ecb797108ae6d9a054f23205f96f675` (sources in the correction note under "Ladder rows").
