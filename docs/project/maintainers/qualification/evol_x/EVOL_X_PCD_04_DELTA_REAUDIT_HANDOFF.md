# EVOL-X PCD-04: independent delta re-audit request (A-11 stale audit)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W2-05).
Policy: `IIAC-2026-11-05.1`. Status: **REQUESTED, NOT PERFORMED**. This document is not audit evidence, not a
certification and not an Operator attestation. It changes no register, SHA or validator, and A-11 stays red after it.

## 1. Finding

On `development` at `841ede2b13ee0ddfc2c421c2fdbfd642bd5f9430`,
`uv run python -m scripts.qualification.evol_x_closure_publication_preflight` exits 1:

```text
A-11 stale audit: audited scope changed after audited_implementation_sha: testing_support/change_safety/discovery/closed_world.py
```

Cause: `5667643568726b9f9db20d2bb6f3b1b202d839a6` (AFS-W3G-09b, PR 1432; record
`../AFS_W3G_09B_CW11_LIVE_TREE_RECORD.md`) changed `forbidden_tier_import_rule` after the path had been re-audited by
PCD-01 at `ae71b803f41bec84353cf9e8a2b776b3cfdb7224`. In `forbidden_tier_import_rule`, the Tier-0/1
`agents-import` branch now matches only the top-level `agents` package, no longer `intergrax.agents*`.

It is the only unaudited change below `EVOL_X_AUDITED_SCOPE` at that tip: the PCD-02 and PCD-03 paths are unchanged
since their delta SHAs, `closed_world.py` is the only change since the PCD-03 delta SHA
(`ba89d3ece774ab2df3c5bb25bfc5780fb24b10b5`), and the replay evidence prefix is unchanged since
`evidence_publication_sha`.

## 2. The legitimate route

The A-11 lane (module docstring of the preflight, "Post-closure scope delta") clears a changed path only through a
`PCD_REGISTER.json` entry backed by an independent delta re-audit and a certifier disposition.

One path may be listed by only one entry, and an entry's `audit_scope.json` must list exactly its `covered_paths`.
`closed_world.py` is already in PCD-01, so a PCD-04 entry for that file alone fails closed. The register change that
the lane accepts without any code change is: PCD-04 covers all three PCD-01 paths at a later audited SHA and replaces
the PCD-01 entry in the register. The PCD-01 evidence directory stays byte-identical.

Scope of PCD-04 (`base_key` = `audited_implementation_sha`, base `3c4a641b3e48a13f437e830a0562e2a80b03aabb`;
`delta_audited_sha` = a `development` commit at which these files equal `HEAD`):

- `testing_support/change_safety/discovery/closed_world.py` (changed since PCD-01)
- `testing_support/change_safety/discovery/closed_world_gates.py` (unchanged since PCD-01)
- `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json` (unchanged since PCD-01)

## 3. Who must act

| Step | Actor | Output (all under `iiac_evidence/EVOL-X-PCD/PCD-04/`) |
|---|---|---|
| 1. Dispatch and commission (R-6, OD-DEVOS-AUTONOMY-01) | orchestrator or Operator | three distinct sessions; implementer of this delta: the AFS-W3G-09b implementer session |
| 2. Delta re-audit | new session, agent `independent-quality-auditor`; never an implementer of the delta | dossier, `audit_scope.json`, `findings.json`, `test_matrix.txt`, session manifest, `EVIDENCE_INDEX.json`, handoff record with the attestation left open |
| 3. Handoff attestation | the Operator, or a session commissioned by the Operator for it | the `Approved handoff: operator @ <time>` line with its real provenance, before publication |
| 4. Publication | publisher session | commit of the auditor bytes: `audit_publication_sha` |
| 5. Disposition | separate session, agent `certification-governance-agent` | `ACCEPTED` or rejection; register entry (PCD-04 replaces PCD-01) |
| 6. Merge | **Operator** | `iiac_*` is never agent-mergeable. Merge commit, never squash: `audit_publication_sha` must stay an ancestor of `HEAD` |

Suggested audit checks: `tests/unit/architecture/test_closed_world_tier_gate.py`, the closed-world gates under
`tests/qualification/evol_x/`, and independent confirmation that the narrowed rule does not weaken the tier boundary
(`agents/` is Tier-2; `intergrax/agents/` is Tier-0). A rejection is a valid outcome: then the rule change itself must
be corrected in a new change and audited.

## 4. Done criterion

`uv run python -m scripts.qualification.evol_x_closure_publication_preflight` exits 0 and
`tests/unit/governance/test_evol_x_real_repo_fresh_clone.py` passes at the merged tip.
