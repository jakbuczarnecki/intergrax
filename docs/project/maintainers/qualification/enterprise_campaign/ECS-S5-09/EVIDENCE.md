# ECS-S5-09 - EQO-W2-08 verification (T-IGX-044-F)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-02 .. ECS-S5-14 (instance ECS-S5-09). Evidence V-RUN, V-DSP. ECS-S5-01 classification: nothing is REUSED, so the tests were re-executed. No product change.

Revision under test: `origin/development` @ `0dbba5ac5f2e61e2bce016d57223f4822a5f9864`.
WBS acceptance (EQO-W2-08): "validator on material paths TRAIN_PIN".

## Product change location

Each commit was checked with `merge-base --is-ancestor <sha> origin/development` (exit 0).

| Part | Commit(s) |
|---|---|
| Ticket and plan, amendment 5 | `df9edc525`, `549739670` |
| Part 1: v2 manifest marker, identity normalisation, delegation resolver | `d8773c98d` |
| Part 2: `verify_iiac_audit_manifest` v2 profile and countersignature | `376dd1560` |
| Part 3: `verify_iiac_role_separation` v2 write surface and identity provenance | `e03320578` |
| Part 4: PT-E04 verifiers and operator line kinds wired into the activation gate | `b55ee2039`, `eadc54c48` |
| Part 5: protocol documentation | `51f878770` |
| Part 6: negative tests NT-E05-01..27, controls C1, C2 | `f44323f61`, `b565e6cee` |
| Amendment 5 alignment, validator hardening | `db983c1b4`, `00c5da6b8`, `8d5715fc6`, `d601bcce9` |
| Strict reads restored in the direct validators | `cf6460e45`, `70ccf6bc9` |

## Test run

| Field | Value |
|---|---|
| Revision | `0dbba5ac5f2e61e2bce016d57223f4822a5f9864` |
| Command | `uv run pytest tests/unit/governance/test_e05_role_separation_identity.py tests/unit/governance/test_iiac_new_verifiers.py tests/unit/governance/test_iiac_activation_gate.py tests/unit/governance/test_iiac_negative_guards.py -q` |
| Exit | 0 |
| Counts | 162 passed, 1 skipped (`test_iiac_activation_gate.py:448`, symlink creation unavailable on this host), 0 failed (1308 s) |

## Dispositions

Routed findings: none in the specification table (`-`). V-DSP: nothing to disposition. The single skip is an environment limit (Windows symlink privilege) and is recorded, not hidden.

## Result

Met.
