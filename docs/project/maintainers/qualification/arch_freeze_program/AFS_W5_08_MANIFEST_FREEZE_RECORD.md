# AFS-W5-08 final architecture manifests: freeze record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W5-08; N8).

## Basis

- G2 = `bcb445293091656b47c22d6589b23398c0c23666` (tree `bd817062afc0ebf386374893b38ecc1d179f96b0`), the G2 row of `ARCH_FREEZE_SHA_LADDER.md`.
- Product paths at the base of this change (FCS candidate `65f08e048`) are identical to G2 (held paths equal G2). No product, `scripts/` or `.github/` file changed.
- The previous manifests in `manifests/` were the `*.draft.json` files generated from `332c5217c`; they were not G2 output, so the finals were generated.

## Generation

Generator and drift gate: `scripts/maintenance/check_arch_freeze_manifest_drift.py` (stdlib only, reads the committed HEAD tree). The generator ran on a detached checkout of G2:

```text
python scripts/maintenance/check_arch_freeze_manifest_drift.py generate --root <checkout of G2> --out manifests/
```

Cross-check: generation from the current HEAD tree gives content identical to the G2 generation for all four manifests (only the `provenance` block differs, which the gate ignores).

Generator SHA-256 (LF-normalized): `003818fc4a5348fe9f35e4d6c65363b5f3a199c6e622cccbc9f5e1cd2812aa61`.

## Frozen files and digests (SHA-256, CRLF normalized to LF; pinned in `FINAL_INDEX.json`)

| File | FRZ row | SHA-256 |
| --- | --- | --- |
| `layer_manifest.json` | FRZ-FRZ-06 | `fa08045adb12650c8655e7f11de00f677c39db5d53ada69b181cf3223a239582` |
| `contract_manifest.json` | FRZ-FRZ-05 | `968461f2af8937172d4a1c83b0acdf2d6211b948f94e4b330c5e67e5a97afe63` |
| `ownership_manifest.json` | FRZ-FRZ-07 | `082e92d506bb99b1dc2a5cbf90157c6cf861b729fb97b290089299a3bb8b16ee` |
| `composition_manifest.json` | FRZ-FRZ-08 | `fa455ea1763f20d8d53f86b6be6dda44523df751352d7d7a2c04256d88cdf5bd` |

`FINAL_SUMMARY.md` holds the generated counts. Layer: 91 units, 6 forbidden edges (all R4, all inside the gate scan roots). The draft files stay as history.

## N8 inputs

N8 = manifests frozen and drift-gated. Inputs: the four finals, `FINAL_INDEX.json` (g2_commit = G2, per-file digests), the G2 row of the ladder, the workflow `.github/workflows/arch-freeze-manifest-drift.yml` (`check --root .`), and `tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py`.

## Gate result

`check --root .`: `OK: the final manifests of G2 bcb445293091656b47c22d6589b23398c0c23666 match the HEAD tree`. Test results are in the delivery report of the commit. This record does not set any FRZ row or independent-audit status.
