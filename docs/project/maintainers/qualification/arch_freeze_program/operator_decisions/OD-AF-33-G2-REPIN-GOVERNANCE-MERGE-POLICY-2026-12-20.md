# DECISION - OD-AF-33 G2 re-pin after the governance merge-policy changes (#2225, #2227)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-33-G2-REPIN-GOVERNANCE-MERGE-POLICY-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Operator chat replies on 2026-12-20, verbatim (Polish): (1) "Zatwierdzam OD-AF-33" (option A, first naming `d864824f`); (2) "Zatwierdzam OD-AF-33 z G2 = d1eafca3" (re-approval naming `d1eafca3`); (3) "Zatwierdzam OD-AF-33 z G2 = 4c31055c i wstrzymanie zmian w governance" (re-approval naming `4c31055c` and a hold on governance changes). Authority: Operator. Ratification of the G2 re-pin is the Operator's merge. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator approved the re-pin, 2026-12-20). The G2 re-pin is PENDING OPERATOR RATIFICATION (see below).

## Cause

Pull request #2225 ("Let agents record new Operator decisions as elevated changes", branch commit `d864824fe550e6b8a31f346bcdfe901065eb2b30`, merged as `d1eafca3`) changed the held path `scripts/governance/agent_merge.py` after G2''''' = `29b8ab4e3`. The `held-path-freeze` check is therefore red on development `d1eafca3` (run 50595474446).

## Why d1eafca3 and not d864824f

The first approval named `d864824f`. That commit is the tip of the #2225 branch, which was cut before #2224 (OD-AF-32) was merged, so its tree lacks the held-path changes of #2224 (`orchestrator.py` and `strict_sanctioned_follow_on_http_execution_admission.py` under `applications/governed_contractor_application/host/`). With G2 = `d864824f` the check reports those two held paths as changed. The merge commit `d1eafca3` holds the held paths of both #2224 and #2225, so the Operator re-approved with G2 = `d1eafca3`.

## Why 4c31055c and not d1eafca3

Pull request #2227 ("Let agents record Operator rulings in the debt register as elevated changes", merge commit `4c31055ce0e62b054d867f93489153c2b52f5fbc`) changed `scripts/governance/agent_merge.py` again after `d1eafca3`. The Operator therefore re-approved with G2 = `4c31055c`. Development moved on afterwards with #2228 (`7dd524b2`), which changes no held path; the check below confirms this.

## Hold on governance changes

The Operator's third reply includes "wstrzymanie zmian w governance": no governance or held-path merges until M3''' is pinned. This record notes the hold; it does not itself change any rule.

## G2 re-pin

**G2'''''' = `4c31055ce0e62b054d867f93489153c2b52f5fbc`** (previous G2''''' = `29b8ab4e326909d290aba898dd3ff098047680ef`; the interim value `d1eafca3` is kept in the history of `held_path_freeze.v1.json`).

- This pull request changes docs only: `held_path_freeze.v1.json` (`g2_sha` and two new history entries naming this record, one per re-approval), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, the final manifests regenerated from the `4c31055c` tree and `FINAL_INDEX.json`, the register row and this record.
- The re-pin uses the mechanism ruled in OD-AF-29 option A (record [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md)).
- The re-pin is a reserved decision and is PENDING OPERATOR RATIFICATION by the Operator's merge of this pull request.
- After that merge, FCS'''' = M3''' gets a separate pin record at the merge commit. That record is not part of this pull request.
- The earlier OD-AF-33 FCS pin draft, PR #2226, was closed unmerged and is superseded by this record.

## Not decided here

FCS'''' and M3''' (later record), ENTRY, CLOSED; any PASS claim, qualification status or FRZ row status.
