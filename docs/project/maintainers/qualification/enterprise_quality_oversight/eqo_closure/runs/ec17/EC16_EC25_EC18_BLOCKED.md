# EC-16, EC-25, EC-18: blocked

Ref: governance/tickets/T-IGX-372-A.md

Checked against `development` `f7a3a987b` on 2026-12-07. Dependencies are from roadmap section 7.
None of the three items was executed; no status is claimed beyond that.

| Item | Status | Exact blocker |
|---|---|---|
| EC-16 | BLOCKED | Needs EC-17 (PARTIAL, [record](EC17_RECORD.md)) and EC-24. No EC-24 commit or open pull request was found. |
| EC-25 | BLOCKED | Needs EC-16, EC-17 and EC-24, none of them met. |
| EC-18 | BLOCKED | Needs EC-15, EC-16, EC-17 and EC-25; EC-15 is merged (#1052), the other three are not met. |

Unblock order: EC-24, then the EC-17 blockers, then EC-16, EC-25, EC-18.

Search used for EC-24: `git log origin/development --since=2026-11-26` and open pull request titles.

Owner of each of the three blockers: the EC campaign coordinator, who assigns EC-24 and schedules the items.
