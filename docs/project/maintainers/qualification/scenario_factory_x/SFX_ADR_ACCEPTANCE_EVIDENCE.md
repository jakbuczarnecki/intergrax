# SFS-W0-05 evidence: acceptance of ADR-SFX-001..006

Evidence note for review, checked at `origin/development` `f44ddcd00c`. It is not a PASS and not a gate opening. No ADR or decision record was edited.

Sources: [OD-SFX-06](operator_decisions/OD-SFX-06.md), [ADR-SFX-001](../../../technical/adr/entries/2026-11-12/ADR-SFX-001.md) to [ADR-SFX-006](../../../technical/adr/entries/2026-11-12/ADR-SFX-006.md), [independent review record](SFX_ADR_001_006_INDEPENDENT_REVIEW_RECORD.md), [decision register](../SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) section 2.1.

## Acceptance clauses

| Clause | Result | Citation and limit |
|---|---|---|
| OD-SFX-06 is signed | MET | Status "DECIDED - OPERATOR CHAT ANSWER, 2026-12-13"; the chat answer is the form of signature set by section 1 of the package; register section 2.3 states that it is the signature. The record is an agent's English rendering |
| It names the accepted revision of each ADR | MET | "Decision" table: one blob per ADR |
| Every open question of ADR-SFX-002 is answered, or owner and deadline are decided | MET | "Open questions settled": OQ-002-1 to OQ-002-6 each have an answer |
| No accepted ADR contradicts D1 | MET, through the amendments | ADR-SFX-001 and ADR-SFX-004 "Amendment 2026-12-13" replace the older `agent-env` toolkit wording and ADR-SFX-004 section 6 v1; OD-SFX-06 says the amendment governs. The superseded older text is still in the bodies. ADR-SFX-002, 003, 005 and 006 were searched for `agent-env`, `sync_agent_env`, `role_registry`, client folders and "shared skill": no hit |
| No accepted ADR cites the superseded master plan as the normative plan | MET, through the amendments, with a residue | Each amendment says master plan references are provenance and the roadmap governs where they differ. The bodies still cite master plan sections, and ADR-SFX-002 takes definitions from them (persistence mapping section 7.5, lifecycle states section 7.9). The task's Scope says the references are "replaced by the roadmap set"; they were not replaced in the text |
| An independent review covers the accepted text | MET, with the reviewer's stated limits | Review record sections 1-2 (2026-11-27) and section 5 (amendments, three rounds). Limits: documents compared with documents; code citations not rechecked; no script, link or gate run; roadmap, register and specification read in part; reviewed diffs not checked against committed text; advisory only. The acceptance edits below were made after the review |

## Changes since the accepted blobs

Command: `git diff <accepted blob> HEAD:<ADR path>`.

| ADR | Accepted blob | Current blob | Change |
|---|---|---|---|
| 001 | `9c6fcefb5d391ba43f224e27725a2e26a97bbfc9` | `ee970014e4c63bd0b7016b9aadc759be2877c6b8` | A |
| 002 | `29706ca28230a507535d5d1e8d8a28af3af4a3ef` | `31cb36f53545ea6f49de36d84a4885113b492ac7` | A |
| 003 | `439db501065f828b66b9805b029dca40b33efaaa` | `676e61bfc8c382e4b5a6fcde0133993a7b94fc61` | A (the acceptance line also says ME-4 and ME-5 stay open) |
| 004 | `7f4db004e4bcd926187072fd3db22e76a67ae4b9` | `cbcf7ddd64da2b0912d61e5c1dd74e455da92912` | A |
| 005 | `a64879be7fac8d4a5501a66e51a168a18f18acb9` | `b94efde85a81b4e9ab9cb5b5699fb82be7c95c41` | A |
| 006 | `e96347ac5f7eaeafe0d6919c69aa27bd1348bad3` | `0282024d5caea683c823b10b5ec80cf46621132c` | A, plus one line recording that OD-SFX-17 and OD-SFX-18 are decided and OD-SFX-13 and C-SEF-01..04 stay open |

A = three edits: Status "Proposed" to "Accepted as amended" with the OD-SFX-06 link; amendment heading "not accepted" to "accepted with this ADR"; the bullet "The status stays Proposed" replaced by an "Acceptance" bullet. No decision text changed. This matches the statement in OD-SFX-06 that the change edits the ADRs only to show the status and point to the record.

## Open point

The OQ-002-5 answer (report FAILED with `failure.code = sfx.job.retry_budget_exhausted` "until a dead-letter state exists") has a condition that may now be met in part: the queue contract has `DEAD_LETTERED` at the freeze pin (see [re-pin record](SFX_CAPABILITY_INVENTORY_REPIN_RECORD.md), CAP-33). This changes no ADR; the job design task has to decide whether the state can be used.
