# PLAN T-IGX-115-A — K3-A: held-path set

Status: **FINAL FOR APPROVAL** (batch B1 fix, revised split ruling). Not approved. Phase: **pre-G2 in full**.

## 1. Purpose

MEP-AF2 App V6.3 holds a set of paths from G2. Per the revised orchestrator ruling this ticket is K3-A, step 2 only of the `T-IGX-052-I` amendment draft A1.1: the one V6.3 held-path definition and its unit test. The guard, record schema, inactive record and NT-FRZ-10-1 stay with `T-IGX-052-I`; the CI workflow is `T-IGX-115-B`. Supports FRZ-FRZ-10; claims no row.

## 2. Dependencies

No product or guard predecessor; the set does not depend on the exception-record format (step 1, K3-E, no ticket yet). Must be on `development` before the `T-IGX-052-I` guard commit and before G2. This ticket edits no `T-IGX-052-I` file.

## 3. Frozen write set

The first two files are **new**.

```text
scripts/governance/held_paths.py
tests/unit/governance/test_held_paths.py
governance/tickets/T-IGX-115-A.md
```

Out: the guard, its schema and record, `.github/**`, `iiac_common.py`, `iiac_activation_gate.py` and every other IIAC path (read or import only), `pyproject.toml`, `uv.lock`, program ledgers.

## 4. Technical contract

Interface of `held_paths.py` (stdlib only, no I/O): `HELD_PREFIXES: tuple[str, ...]`, `HELD_FILES: tuple[str, ...]`, `is_held(path: str) -> bool` on a repository-relative POSIX path. `is_held` is true for a path under a held prefix or equal to a held file; there is no exclusion or exception input. The guard reads this module itself.

Prefixes `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`; files `pyproject.toml`, `uv.lock`; and these IIAC paths, listed one by one:

```text
docs/project/maintainers/qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md
scripts/governance/verify_iiac_policy_activation.py
scripts/governance/iiac_activation_gate.py
scripts/governance/iiac_common.py
scripts/governance/verify_iiac_audit_manifest.py
scripts/governance/verify_iiac_role_separation.py
scripts/governance/iiac_verifier_common.py
scripts/governance/verify_iiac_manifest_corpus.py
scripts/governance/verify_iiac_manifest_artifacts.py
scripts/governance/iiac_known_draft_manifests.v1.json
```

Source: `MATERIAL_GOVERNANCE_PATHS` in `iiac_activation_gate.py`. The first six entries are the set MEP-AF2 cites (five scripts and the protocol document); the last four were added by `T-IGX-044-F`. A test asserts that the IIAC entries cover that constant. Only the protocol document lies outside `scripts/`.

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first and verification: `uv run pytest tests/unit/governance/test_held_paths.py`. First commit: the test and a stub module with empty tuples and `is_held` returning `False`; it must fail on assertions, not on import. Cases: prefixes and files equal the lists of section 4; every listed file is tracked; the IIAC entries cover `MATERIAL_GOVERNANCE_PATHS`; each prefix and file is held; docs, `tests/`, `governance/tickets/` and look-alike names (`intergrax_docs/x`, `pyproject.toml.bak`) are not.
2. `uv run ruff check scripts/governance/held_paths.py tests/unit/governance/test_held_paths.py`
3. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q2 | Held-path set as its own ticket, guard in 052-I, workflow in 115-B? | yes |
| Q-IIAC | MEP counts "5 IIAC scripts and 6 material governance paths", which overlap at the cited revision. Is the list in section 4 the intended set? | yes (superset of both readings found in code) |

## 7. Review and out of scope

Independent V reviewer who did not implement. Out of scope: guard, record, workflow, activation, ruleset settings, FRZ promotion, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-A.md` and no AI-tool attribution.
