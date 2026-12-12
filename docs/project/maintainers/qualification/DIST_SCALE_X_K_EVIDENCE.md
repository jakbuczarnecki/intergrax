# DIST-SCALE-X — Dimension K Evidence (P2 + P3)

## P2 (retained)

| Field | Value |
| --- | --- |
| **EXECUTION_SHA** | `ee5a8371e2bf2203d420ea89c6b697ca2ee78d4c` |

| run_id | Notes |
| --- | --- |
| `wl02-hot-3719cd260bf3` | ≥3 tenants, 80% hot; cold completed work; cross-tenant queue read fail-closed |

## P3 continuation (WL-2 @ 85%)

| Field | Value |
| --- | --- |
| **EXECUTION_SHA** | `8656fb7d8c42e24e1448c4b7e97f18a15c1d765c` |

| run_id | Notes |
| --- | --- |
| `wl02-p3-1a787bdee1a0` | 85% measured hot share; cold progress; cross-tenant fail-closed |

Manifest: `.tmp/proof/dist-scale-x/wl02-p3-3c61beaf2929/dist_scale_x_evidence_manifest.json`

Provenance: [DIST_SCALE_X_P3_PHYSICAL_PROVENANCE.md](DIST_SCALE_X_P3_PHYSICAL_PROVENANCE.md) · P2: [DIST_SCALE_X_P2_PHYSICAL_PROVENANCE.md](DIST_SCALE_X_P2_PHYSICAL_PROVENANCE.md)

## Correction notes (2026-12-11, ECS-S5-34 review findings)

Added after [INDEPENDENT_REVIEW_DIST_SCALE_X.md](enterprise_campaign/ECS-S5-34/INDEPENDENT_REVIEW_DIST_SCALE_X.md). No qualification status is changed here; historical manifests are not edited; re-review is pending.

- (F15) The manifest path `wl02-p3-3c61beaf2929` given above belongs to a different run (code SHA `5bc896e2797708f9b71efd1b6611bc910168e4be`). The manifest of the listed run `wl02-p3-1a787bdee1a0` (code SHA `8656fb7d8c42e24e1448c4b7e97f18a15c1d765c`) is `.tmp/proof/dist-scale-x/wl02-p3-1a787bdee1a0/dist_scale_x_evidence_manifest.json` (local only).
