# AFS-W7-08 R4 - layer-rule docs on the EBH-7 identity allowlist (BND-01, BND-02, OWN-01, CTR-04)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-08)
Ruling: `operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md`, R4 (lines 36-39), option B: add the exact three doc paths to `_EXECUTABLE_IDENTITY_ALLOWLIST_EXACT` (precedent OD-AF-17 option A, `docs/project/maintainers/qualification/AFS_W3G_07_BASELINE_ALLOWLIST_RECORD.md`), with independent DP-60-style review, then edit them.

Review status: PENDING REVIEW. The independent review is done by a separate reviewer; no PASS is recorded here.

## Allowlist change

`scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (itself under the allowlisted prefix) gains exactly three entries in `_EXECUTABLE_IDENTITY_ALLOWLIST_EXACT`:

- `docs/project/architecture/PLATFORM_FOUNDATION.md`
- `docs/project/maintainers/architecture/LAYER_BOUNDARY_HARDENING.md`
- `docs/project/architecture/DEPENDENCY_OWNERSHIP.md`

No prefix is added; siblings of these files remain violations. The docs are non-executable; identity of tests, scripts and product code is unchanged. No product pin changes.

## Doc edits (A4-011: one authoritative statement)

- Authoritative statement: `PLATFORM_FOUNDATION.md`, section "Dependency Direction (Strict)" (a paragraph added after the Tier-2 rule names it as the single statement; `AGENTS.md` hard boundaries are the agent-facing excerpt, enforced by `tests/unit/architecture/test_bnd03_tier0_upward_edges_gate.py` and `scripts/maintenance/check_agents_no_tier3_imports.py`, per R5).
- `PLATFORM_FOUNDATION.md` Production row (l.102), TL-FIX-A remediation lines (l.350, l.367 before the edit): audit-time verdicts are kept verbatim; each gains a pointer to the current gate and to the FRZ-BND acceptance. No claim of certification is added.
- `LAYER_BOUNDARY_HARDENING.md` and `DEPENDENCY_OWNERSHIP.md`: a scope note each, pointing to the authoritative section; neither restates the layer rules.

## For the reviewer (checks the diff and cited files only)

1. The three added paths are exactly the three docs, with no wildcard.
2. The edited docs add no layer rule of their own and no PASS or certification claim.
3. `_path_allowed` in the verifier is unchanged apart from the set content.
