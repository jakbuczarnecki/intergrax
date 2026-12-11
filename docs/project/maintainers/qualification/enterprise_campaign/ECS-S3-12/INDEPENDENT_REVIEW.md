# ECS-S3-12 Independent review (V-DEC)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S3-12.
Reviewed: PR #1626, head `e32ca4dae62f793e5eafff8593ee9f5b0fca36ba` (fetched, exact revision). Implementer session: the session that authored PR #1626; this review is by a separate session.

## Verdict: ACCEPTED

No blocking defect. One non-blocking wording note below.

## Checks

| Criterion | Result |
|---|---|
| OD-EQO-09=A says what is claimed | `EQO_ORCHESTRATION_STATE.json` (`op_ec_01_and_wave2_bookkeeping.accepted_eqo_decisions`, OP-EC-01, 2026-11-26T17:26:01+01:00): "A (confirm 821 SINGLE_PROPOSED + 120 gap owners = 941 CONFIRMED; keep 132 OPERATOR_ONLY; ...)". Text matches the quote in EVIDENCE.md. |
| Covers the 120 rows | The five owner-gap lists in `EQO_E03_OPERATOR_PACKET_DRAFT.md` (15+14+75+12+4) parse to 120 distinct ids; 821+120=941; 941+132=1073. All 120 register rows carry `owner_confirmation_ref = OP-EC-01/OD-EQO-09=A @ 2026-11-26T17:26:01+01:00`, `owner_status=CONFIRMED`, owner in the vocabulary. |
| No invented identity, no `accountable_person` | PR touches only the four files under `ECS-S3-12/`. Register: 0 rows with `accountable_person`; the PR assigns no owner (script reads `owner_ref` from the register). |
| Counts reconcile, register unchanged | Rerun: rows 1073, confirmed 1073, pending 0, missing 0, double 0. The register shows no diff against `origin/development`. 1073 register rows, all `owner_status=CONFIRMED`. |
| Determinism | Script run twice into separate temp dirs: `owner_confirmation.jsonl` sha256 `b1e460c6...a2a8ad` and `pending_by_owner.json` sha256 `ca3d163b...e356` identical across both runs and identical to the committed files. |
| Register check | `uv run python -m scripts.governance.check_enterprise_debt_register`: `OK: enterprise debt register check`. |
| No qualification claim | EVIDENCE.md states task acceptance still needs this review; no qualification status claimed. |
| Spec acceptance | Every row has a confirmed owner (none INGESTED), so the blocker clause is vacuously met; confirmation is recorded by its authority (Operator decision record). |

## Non-blocking notes

1. EVIDENCE.md says OD-EQO-09=A "names the 120 gap owners explicitly". The decision names them by count and cohort ("120 gap owners"), not row by row; the row set is fixed by the packet draft lists. The reconciliation holds, but the wording is slightly strong.
2. The per-row `owner_ref` of the 120 rows was applied to the register under T-IGX-090-B, and the Operator confirmed them in aggregate. This is consistent with the decision text; no per-row Operator record exists or is claimed.
3. The script tests the decision only by substring (`OD-EQO-09`, `120 gap owners`) in the state file. This is weak as a guard but correct for the current content.

Not verified: the SINGLE_PROPOSED and OPERATOR_ONLY cohorts beyond the register's own `owner_status` and the EC-14 D1 text (outside the stated review focus).
