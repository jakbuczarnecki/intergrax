# T-IGX-222-A | ARCH-FREEZE decisions D1=A and D2=A

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Operator decisions of 2026-12-07.

D1=A (OD-AF-17): add `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` to the exact executable-identity
allowlist of the Protocol 03 verifier. No prefix is added.

D2=A (051-G): measured on `origin/development` `be5f4150b` with the repository scanners: Any 138, object 352,
string-keyed dispatch tables 24. All meet the decided numbers, so no code changes. The enforced ceiling
`governance/qualification/typ_ratchet_baseline.v1.json:818` still reads `object: 358`; that path is outside M-002
allowed paths and is not edited here.

## Write set

- `scripts/qualification/verify_ebh7_p03_immutable_evidence.py`
- `tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py`
- `governance/tickets/T-IGX-222-A.md`

## Review

Pending. Independent review (DP-60) is required.

Review: PASS @ 41c5a3bfd9bce34120aba7a4746894f95bc14a98
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

## Lifecycle state

in_progress
