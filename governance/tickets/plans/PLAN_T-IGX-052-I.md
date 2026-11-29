# PLAN T-IGX-052-I — Post-freeze held-path guard (FRZ-FRZ-10)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-052-I. **Lifecycle:** pre-G2 technical preparation (this plan); W5 activation; W8 verification. **Do not activate before W5.**

## Purpose

FRZ-FRZ-10 (`RED_FIRST_LATER_WAVE`). Held-path guard compares protected paths against an approved G2 freeze pin using exact Git tree identity, not working-tree-only state.

## Architectural contract

After activation:

| Situation | Result |
|---|---|
| Protected path unchanged vs pin | allowed |
| Protected path changed without valid exception | denied |
| Protected path added without valid exception | denied |
| Protected path deleted without valid exception | denied |
| Malformed pin or missing required authority | denied |
| Valid exact-scope exception | allowed per canonical exception policy only |

Guard must not auto-refresh freeze baseline or use its own output as exception authority.

## Write set — current authorized scope (preparation only)

| Path | Intent |
|---|---|
| `governance/tickets/plans/PLAN_T-IGX-052-I.md` | This plan (pre-G2) |

## Planned write set (requires separate approval before implementation)

| Path | Marker |
|---|---|
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | NT-FRZ-10-1 |
| Held-path guard script, schema, CI wiring | **Not authorized** in this wave |

Unauthorized until explicit write-set amendment: new gate script paths, JSON schema, `.github/` workflow edits, `governance/qualification/**` freeze pin mutations.

## Negative test NT-FRZ-10-1 (planned)

Canonical negative test file listed above; not authored until implementation authority.

## Verification (post-approval, W5+)

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`
- Policy gate integration per T-B7-PFP-ACTIVATE / T-B7-PFP-VERIFY tickets

## Plan digest

`d50b6540517223a8e1f9bc92feaeceea396eac0732661a13a9eb1ccc1807616f`