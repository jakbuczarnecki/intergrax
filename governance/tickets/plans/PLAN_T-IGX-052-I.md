# PLAN T-IGX-052-I — Post-freeze held-path guard (FRZ-FRZ-10)

**Status:** DRAFT — IMPLEMENTATION AUTHORITY REQUIRED. No `Approved:` line.

**Owner ticket:** T-IGX-052-I. **Lifecycle schedule (canonical):** technical implementation of guard scripts and required CI integration **completed before G2**; **W5** activates the existing mechanism; **W8** verifies operation. Do not activate before W5. Do not defer creation of held-path scripts to the post-G2 period.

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

Held-path protected scope is defined by RW-PLAN and applicable IIAC material governance paths — not invented in this plan.

## Planned write set (requires separate approval before implementation; must land before G2)

| Path | Marker |
|---|---|
| `tests/unit/governance/test_pfp_post_freeze_policy_gate.py` | NT-FRZ-10-1 |
| Held-path guard script, JSON schema, CI wiring | Implementation + CI integration before G2; **activation** W5; **verification** W8 |

Unauthorized until explicit write-set amendment: new gate script paths, JSON schema, `.github/` workflow edits, `governance/qualification/**` freeze pin mutations.

## Negative test NT-FRZ-10-1 (planned)

Canonical negative test file listed above; not authored until implementation authority.

## Verification (post-approval, W5+)

- `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q`
- Policy gate integration per T-B7-PFP-ACTIVATE / T-B7-PFP-VERIFY tickets

Implementation, activation, and verification remain separated: this wave does not activate the guard or generate an unauthorized G2 pin.
