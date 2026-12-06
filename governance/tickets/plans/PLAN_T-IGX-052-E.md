# PLAN T-IGX-052-E — W5 ECAP executable (scaffold, BLOCKED)

Status: **DRAFT / BLOCKED_EXTERNAL**. Source: EDER-N-0004; MEP W5 before LOCK.

## 1. Purpose

Hold ticket SSOT for DP-54 so register rows and W5 matrix stay consistent.

## 2. Prerequisites

- **052-D** final ECAP revision merged.
- Operator authorization for executable surface (path TBD).

## 3. Write set

TBD at implementation approval (`scripts/` + tests + docs).

## 4. Test contract

TBD; push-fast until product scope exists.

## 5. Out of scope

This scaffold commit; vendor integrations; CI tier expansion.

## 6. Amendment A1 (under mandate M-002, 2026-12-06)

Supersedes sections 2-5 above; those stay as the historical scaffold.

**052-D wait resolved.** The canonical roadmap (`docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md`, section 5.3, row "T-IGX-052-E", mandate M-002 requirement) defines the executable as consuming the existing ECAP section 2.C contract and the W2 draft revision, so it does not wait for the 5.6 final text. The roadmap overrides the older "BLOCKED until W5 final 052-D" text of this plan and of the ticket. DP-54 is decided YES in the Operator decision register; the Operator-authorised executable surface is the mandate write set below.

**Inputs (contract sources).**

- ECAP protocol `docs/project/maintainers/qualification/ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md`: section 2.C (steps C1-C5, full platform current-HEAD audit, trigger includes ENT-AUDIT-X FREEZE mode), section 13 (findings classes), section 15 (admission: no unresolved debt without disposition).
- W2 draft `docs/project/maintainers/qualification/arch_freeze_program/ECAP_REVISION_DRAFT.md`: PASS bound to an exact audit SHA (M3 identity).
- MEP-AF2 v2.1 N6 (`arch_freeze_program/MEP-AF2_v2.1.md`): "ECAP section 2.C PASS at M3; FREEZE exit 0; BLOCKER = 0, unclassified = 0, expired debt = 0".

**Executable.** `scripts/qualification/ecap_section_2c_gate.py` reads an ENT-AUDIT-X `enterprise_audit_report.json` (C1-C4 output) and an ECAP section 13 classification register (`intergrax.ecap_2c_classification.v1`: `audit_sha`, `findings[]` with `finding_id`, `class`, and for `TRACKED_FREEZE_DEBT` a `disposition` and `expires_on`). Counting rules:

- BLOCKER: report severity `BLOCKER`, or a blocking section 13 class (`PROVEN_ARCHITECTURAL_DEFECT`, `IN_SCOPE_BLOCKER`, `MISSING_EXECUTION_EVIDENCE`, `UNQUALIFIED_REPLACEABILITY`, `ENVIRONMENT_TEST_ISSUE`, `ARCHITECTURE_DECISION_REQUIRED`). A `BLOCKER` severity cannot be classified away.
- unclassified: a report finding with no entry or a class outside section 13.
- expired debt: `TRACKED_FREEZE_DEBT` with empty disposition, missing or malformed `expires_on`, or `expires_on` before `--as-of`.
- FREEZE mode contract (exit 2 when broken): `audit_mode` FREEZE, certifying run, `run_status` completed, zero skipped checks, register SHA equal to report SHA, and report SHA equal to `--expected-sha` when given. Register entries for unknown or duplicate finding ids are contract errors.
- Exit 0 PASS, 1 FAIL, 2 contract error. Verdict JSON on stdout and optional `--output`.

**Fixtures.** `tests/unit/qualification/fixtures/ecap_2c/{conforming,blocker,unclassified,expired_debt}/` (synthetic; not audit evidence).

**Tests.** `tests/unit/qualification/test_ecap_section_2c_gate.py`: FREEZE run exit 0 on `conforming`, exit 1 on each seeded fixture; standalone subprocess run; contract-error and edge cases.

**Write set.** `scripts/qualification/ecap_section_2c_gate.py`, `tests/unit/qualification/test_ecap_section_2c_gate.py`, `tests/unit/qualification/fixtures/ecap_2c/`, this plan, the ticket.

**Test contract.** Ruff check and format check on the two Python files; `uv run pytest tests/unit/qualification/test_ecap_section_2c_gate.py`; `uv run python -m scripts.governance.igx_gov ticket`.

**Out of scope.** A real FREEZE run at M3, any section 2.C or 15 result, FRZ promotion, ECAP text edits (052-D), CI wiring, closing the DP-54 register row.
