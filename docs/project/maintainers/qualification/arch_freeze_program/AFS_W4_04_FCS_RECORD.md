History. The current FCS record is [`AFS_W4_04_FCS_G6_RECORD.md`](./AFS_W4_04_FCS_G6_RECORD.md).

# AFS-W4-04 FCS product-freeze confirmation record (candidate)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W4-04; checkpoint contract section 1.8).

Evidence below was taken at HEAD `034ec5a032aac63540839210ccec17de49a6c8ab` (parent of the FCS candidate commit; the candidate adds only this record, the ladder row change and `governance/tickets/AF-FCS-W4-04.md`). G2 = `bcb445293091656b47c22d6589b23398c0c23666`; R = `4773044a0228c9566bd2900b5ce698dd4ec8e245`.

## IIAC activation (requirement: IN_FORCE, exit 0)

```text
$ uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force
IIAC policy activation: IN_FORCE @ IIAC-2026-11-05.1 from 0ac6f06e94d2fd505ef352c96351d9f5b2c3c9db
IIAC product qualification @ HEAD: IN_FORCE_PRODUCT_CERTIFIED
rc=0
```

## Held paths equal G2

```text
$ uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD
FREEZE_HOLD: 0 held path(s) changed since bcb445293091656b47c22d6589b23398c0c23666, 0 without a valid exception
rc=0
```

## Known-red register

`known_red_register.v1.json` (46 rows): red_class counts FIXED 37, PROVEN-ENV 8, OUT 1. Rows of class EXPECTED-RED-UNTIL: none (the string occurs only in the `red_classes` definition). Rows of that class with status other than FIXED: none.

## Checkpoint 1.8 at FCS SHA

Checkpoint 1.8 at FCS SHA `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` (tree `8d3bd3a568aea8cd579918cd96302e0aad62db04`, merge commit of #2128): green. Regression gate push run 49859254992, governance-fast success, artifact `governance-fast-65f08e048a41fc78ae0e9bc3f969b2e45c50318d-49859254992-1` (JUnit 4908 tests, 0 failures, 0 errors, 2 skipped); ci full run 49859389148 success; both headSha = FCS.

## Operator decision

Operator decision (D2): OD-AF-13 DECIDED 2026-12-16T20:47:26+01:00 ([OD-AF-13-FCS-2026-12-16.md](./operator_decisions/OD-AF-13-FCS-2026-12-16.md)).
