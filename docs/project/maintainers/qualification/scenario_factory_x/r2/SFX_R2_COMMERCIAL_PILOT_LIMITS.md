# SFX R2 — Commercial pilot limits (R2-W8-05)

Checked in code: `agents/scenario_factory/value/limits.py` (`PILOT_LIMITS`); a commercial handoff outside them is refused.

| Limit | Value |
| --- | --- |
| Environment | LAB sandbox, NOT PRODUCTION |
| Highest authority level | L2 |
| Data | reference or synthetic only |
| Writes to client systems | none |
| Production credentials | none |
| Submit | by a human |
| Price | not stated; price points need real cost data ([commercialization roadmap](SFX_R2_COMMERCIALIZATION_ROADMAP.md)) |

Volume, duration and price limits are not set by the design; they need an Operator decision.

## Customer self-service

Documented as a later phase only ([UX extension](SFX_R2_UX_MISSION_EXTENSION.md), roadmap milestone 5). It is not authorized and has no code path; it needs the post-W8 hardening programme and a new authorization.
