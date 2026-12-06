# T-IGX-052-E — ARCH-FREEZE W5 standalone ECAP executable (T-AF2-ECAP-EXEC, DP-54)

## Scope

**EDER-N-0004** / MEP node **T-AF2-ECAP-EXEC** (DP-54 decided YES, Operator option **a**): a standalone ECAP executable under `scripts/` with tests that evaluates ECAP section 2.C and exits 0 only for PASS (BLOCKER = 0, unclassified = 0, expired debt = 0). Roadmap row: `docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md` section 5.3, row "T-IGX-052-E". It consumes the existing ECAP section 2.C contract and the W2 draft revision; it does not wait for the W5 final **052-D** (plan amendment A1).

## Authorization

Mandate: governance/mandates/M-002.yaml

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-E.md`](plans/PLAN_T-IGX-052-E.md) (amendment A1, section 6). The legacy delegate approval block (plan digest `1123bb71...`, delegate session `local_a13b6670-...`, 2026-12-04) is historical under M-002 and was dropped per `governance/mandates/README.md` (Migration); its record stays in the git history of this file.

## Write set

- `scripts/qualification/ecap_section_2c_gate.py`
- `tests/unit/qualification/test_ecap_section_2c_gate.py`
- `tests/unit/qualification/fixtures/ecap_2c/`
- `governance/tickets/plans/PLAN_T-IGX-052-E.md`
- `governance/tickets/T-IGX-052-E.md`

## Test contract

`uv run ruff check` and `uv run ruff format --check` on the two Python files; `uv run pytest tests/unit/qualification/test_ecap_section_2c_gate.py`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

FRZ promotion; any ECAP section 2.C or section 15 result; a real FREEZE run at M3; edits of the ECAP protocol text (052-D); the DP-54 register row status (it stays open until the executable is merged, and is closed only by the register owner); CI wiring.

## Operator decision note (historical, not an approval)

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00). English rendering: "I delegate the decision on all issues to you. Accept the recommended options." Source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-4 T-IGX-052-E.

## Implementer session

Implementer session: local_21f2a451-5313-4f54-a70c-824ffc640c42
Previous implementer sessions: local_d3aa95e9-d2d1-4ac8-a497-e8efcdc16796

## Lifecycle state

quality_gate

State note: executable, fixtures and tests merged to `development` by PR #993 (84d8b7e27); independent review PASS recorded after merge (see `## Review`).

## Implementation record (amendment A1)

- Executable: `scripts/qualification/ecap_section_2c_gate.py` (`--report`, `--classification`, `--mode FREEZE|FULL`, `--as-of`, `--expected-sha`, `--output`). Exit 0 PASS, 1 FAIL, 2 contract error.
- Inputs: ENT-AUDIT-X `enterprise_audit_report.json` (ECAP section 2.C steps C1-C4) and an ECAP section 13 classification register (schema `intergrax.ecap_2c_classification.v1`).
- Fixtures (synthetic): `conforming`, `blocker`, `unclassified`, `expired_debt`.
- Acceptance: FREEZE-mode run exits 0 on `conforming` and 1 on the three seeded fixtures.

## Review

Independent review of PR #993 (head `4c67141c587786d62d9736461a911fcc49872de5`): PASS. Checked against roadmap section 5.3 row T-IGX-052-E, ECAP sections 2.C, 13 and 15, the ENT-AUDIT-X report schema and the M-002 migration rule; ruff check, ruff format check and the test file (21 passed) at that head. The DP-54 register row is untouched.

Recorded after merge: PR #993 was merged by the Operator (84d8b7e27) before review-record could run; review-record refuses non-OPEN PRs.

Non-blocking notes:

- A non-string `class` value (for example a list) raises an uncaught `TypeError` (exit 1 with a traceback) instead of a contract error (exit 2); it still never yields PASS.
- FULL mode does not compare the register `audit_sha` with the report `current_sha` and ignores `--expected-sha`.
- The `expires_on` requirement for `TRACKED_FREEZE_DEBT` is the executable's own schema choice; ECAP section 13 and 15 require only a disposition. It fails closed.

Review: PASS @ 4c67141c587786d62d9736461a911fcc49872de5
Reviewer session: local_85354751-a05f-43b9-baa6-f502653265f1
