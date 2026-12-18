# AFS-W6-09 tree identity probe

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W6-09)

Purpose: a docs-only change under `docs/project/maintainers/qualification/` passes the required checks and the
tree identity check (held-path freeze guard) at the pre-pin tip. Source: N2. Evidence: V-RUN.

- Pre-pin tip (development at probe time): `18f8c0f3993c1473d2ff387123200807d3988619`
- G2 (product tree pin): `bcb445293091656b47c22d6589b23398c0c23666`
- Guard: `.github/workflows/held-path-freeze.yml` runs `scripts.governance.verify_held_path_freeze`

Local command (run at the pre-pin tip, exit 0):

```text
uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD
FREEZE_HOLD: 0 held path(s) changed since bcb445293091656b47c22d6589b23398c0c23666, 0 without a valid exception
```

Result: product tree = G2 at the pre-pin tip (zero held paths changed). This probe changes only this file under
`docs/project/maintainers/qualification/`, so the guard must report the same result on the PR.
