# PLAN T-IGX-115-A — K3-A: held-path set and held-path freeze guard

Status: **FINAL FOR APPROVAL** (batch B1 fix). Not approved. Phase: **pre-G2 in full**.

## 1. Purpose

MEP-AF2 App V6.3 requires a CI guard for the held paths from G2. Per the orchestrator split ruling this ticket is K3-A: steps 2 and 3 of the `T-IGX-052-I` amendment draft A1.1 (held-path definition, then guard, record schema, inactive record, NT-FRZ-10-1). There is **one** guard implementation. The CI workflow is `T-IGX-115-B` (K3-F). Supports FRZ-FRZ-10; claims no row.

## 2. Dependencies

- Step 1 (policy rebaseline and exception-record prose format, K3-E; no ticket yet) is on `development` before the guard commit. A format that differs from section 4 stops work and needs a new digest.
- `T-IGX-052-I` need **not** be merged. Its amendment draft still assigns the guard to itself: it must be re-pointed to this ticket before its digest is approved, so that two tickets never hold the same write set. This ticket edits no 052-I file.

## 3. Frozen write set

All **new** except the ticket:

```text
scripts/governance/held_paths.py
scripts/governance/verify_held_path_freeze.py
scripts/governance/held_path_freeze.v1.schema.json
docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json
tests/unit/governance/test_pfp_post_freeze_policy_gate.py
governance/tickets/T-IGX-115-A.md
```

Out: `.github/**`, `iiac_common.py`, `iiac_activation_gate.py` and every other IIAC path (imports only), `pyproject.toml`, `uv.lock`, the SHA ladder, program ledgers, the ENT-AUDIT manifest (PD2-03).

## 4. Technical contract

### 4.1 Held-path set (`held_paths.py`)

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

### 4.2 Guard interface

- CLI `python -m scripts.governance.verify_held_path_freeze --repo-root <dir> --head <rev>`. The guard reads `held_paths.py` itself; there is no path-set option (the library function takes the set as an argument). A missing or empty set is a configuration error.
- Record `held_path_freeze.v1.json`, read from the committed tree of `<rev>`: `schema_version`, `status` (`INACTIVE`|`ACTIVE`), `phase` (`FREEZE_HOLD`|`POST_FREEZE`, only when `ACTIVE`), `g2_sha` (null when `INACTIVE`), append-only `history` naming files under an `operator_decisions/` directory, `exceptions`. `ACTIVE` needs a full 40-hex `g2_sha` equal to the `G2` row of `ARCH_FREEZE_SHA_LADDER.md` and an ancestor of the head. After one `ACTIVE` commit, a return to `INACTIVE`, a removed history entry or a changed `g2_sha` without a new entry is denied.
- Comparison of committed trees only (`git ls-tree -r -z --full-tree`, maps of path, mode, object id). Working tree and index are not read. The guard writes nothing.
- Exit `0` allowed or inactive (with notice); `1` held change without valid exception, each path printed; `2` any configuration, record, schema, SHA, ladder, shallow-history or git error; `3` rehearsal without held change.
- `--rehearsal-record <file>` reads a local record, skips only ladder and history checks and never exits `0`.
- `FREEZE_HOLD` honours no exception. `POST_FREEZE` exception: `id`, exact file `paths`, per path expected object id or `deleted`, change class A/B/C (default C), ADR, review, approval, recertification, base SHA; referenced files exist at head; every changed held path is covered with a matching result.

### 4.3 Activation (Q1 default)

The record is committed `INACTIVE`. The `G2` recording docs commit sets `ACTIVE`, phase `FREEZE_HOLD`: the guard is in force **from G2**. W5 `T-B7-PFP-ACTIVATE` moves it to `POST_FREEZE`; W8 `T-B7-PFP-VERIFY` re-checks. This ticket activates nothing.

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`). Proof output under `.tmp/proof/T-IGX-115-A/`.

1. Red-first (NT-FRZ-10-1), assertion level. First commit: the test, `held_paths.py`, and a stub guard that prints a notice and exits `0`. `uv run pytest "tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_nt_frz_10_1_held_change_without_exception_is_denied" -q` must fail on `assert 0 == 1`; an import or collection error is not red.
2. `uv run pytest tests/unit/governance/test_pfp_post_freeze_policy_gate.py -q` at the implementation commit. Cases: set content; added, deleted, mode change, move out; protocol-document edit; each prefix; docs, `tests/`, `governance/tickets/` pass; uncommitted change ignored; inactive; malformed record; ladder mismatch; non-ancestor; git failure; empty set; deactivation; silent re-pin; valid and invalid exceptions; exception ignored in `FREEZE_HOLD`; rehearsal never `0`; nothing written.
3. `uv run ruff check scripts/governance/held_paths.py scripts/governance/verify_held_path_freeze.py tests/unit/governance/test_pfp_post_freeze_policy_gate.py`
4. `uv run python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` (exit `0`, inactive)
5. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Operator questions

| ID | Question | Recommended default (assumed here) |
|---|---|---|
| Q1 | Guard active at `G2` or only at W5? | `G2`, phase `FREEZE_HOLD` |
| Q2 | Separate K3 tickets (115-A guard, 115-B workflow)? | yes; the final split is the Operator's |
| Q-IIAC | MEP counts "5 IIAC scripts and 6 material governance paths", which overlap at the cited revision. Is the list in 4.1 the intended set? | yes (superset of both readings found in code) |

## 7. Review and out of scope

Independent V reviewer who did not implement. Out of scope: the workflow, activating the record, ruleset settings, FRZ promotion, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-A.md` and no AI-tool attribution.
