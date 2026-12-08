# T-IGX-963-A | EC-18 completeness checker and EC-15 command digest verification

Implementer session: local_4a021cde-e8a6-4937-a205-60fb7ad00425
Mandate: governance/mandates/M-003.yaml
Base: origin/development 1495c7c82

## Scope

Enterprise Campaign EC-18: add a deterministic requirement completeness checker and its receipt. EC-15: a result of
reused evidence counts only when its `command_sha256` equals the digest of the probe command; a missing or different
digest requires revalidation. The ticket exists because `scripts/qualification/` is an elevated path.

## Lifecycle state

in_progress

## Write set

- `governance/tickets/T-IGX-963-A.md`
- `scripts/qualification/ec_requirement_completeness.py`
- `tests/unit/qualification/test_ec_requirement_completeness.py`
- `docs/project/maintainers/qualification/EC18_COMPLETENESS_RECEIPT.md`
- `scripts/qualification/ec_evidence_reuse.py`
- `tests/unit/qualification/test_ec_evidence_reuse.py`

## Review

Pending.

Review: PASS @ 287a7d9a33ce5ea401096b81fe5b62ad9eba0867
Reviewer session: cli_fa339d9b-7bfd-4b6f-b140-73eb99f013b5
