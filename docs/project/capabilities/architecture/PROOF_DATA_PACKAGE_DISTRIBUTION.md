# Proof Data Package Distribution

**Status:** Canonical (VPI-IMPLEMENTATION-5C3)  
**Schema:** `intergrax.proof_data_package.v1`  
**Owner:** Intergrax platform proof infrastructure

## Purpose

Large scenario proofs require multi-gigabyte external assets (datasets, precomputed embeddings, manifests). These assets must be distributed independently from `proof.json` v3 discovery descriptors and independently from Git.

This module provides reusable, provider-neutral primitives:

| Component | Responsibility |
|-----------|----------------|
| `ProofDataPackageDescriptor` | Immutable package identity, file list, SHA256 + size, redistribution status |
| `DataPackageTransportPort` | Obtain bytes (HTTP reference, local file mirror for tests) |
| `DataPackageCache` | Content-addressable cache keyed by SHA256 |
| `DataPackageInstaller` | Validate descriptor, download/resume, verify, atomic publish |

**Non-goals in generic layer:** VPI semantics, PostgreSQL/Qdrant, embedding execution, cloud SDK uploads, proof.json v3 changes.

## Package identity vs location

Package identity (`package_id`, `package_version`, file checksums) is separate from download location. The same immutable package may be mirrored at multiple HTTPS bases (R2, S3, GCS, Azure Blob, B2) without changing checksums.

Install requests supply `base_uri` separately from the committed descriptor.

## Trust model

The committed descriptor in the Intergrax repository is the trust anchor for expected file SHA256 values. Installers verify every byte against the descriptor; internal dataset/embedding manifests retain semantic identity responsibilities.

Cryptographic package signing is **not** implemented in 5C3. SHA256 provides transport integrity only.

## Operations

| Operation | Command / entry |
|-----------|-----------------|
| **Build descriptor** | Scenario-owned builder (`data_package/build_descriptor.py`) from trusted local files |
| **Install package** | `setup_data.py` (VPI) or `DataPackageInstaller` API |
| **Publish** | Future infrastructure upload; blocked until redistribution review |

## VPI integration

VPI-specific semantics live under `platform_proofs/scenarios/verified_product_identification/data_package/`. Storage bootstrap resolves installed paths when `data_package/installed/` is populated; it does **not** trigger network download.

## HTTP transport resume semantics

`HttpDataPackageTransport` derives the resume offset from the current partial file size before **every** HTTP attempt. Caller-supplied `resume_from_byte` is a hint only; on-disk partial bytes are authoritative and are never truncated to match stale caller state.

| Behavior | Policy |
|----------|--------|
| Transient network failure | Partial file is preserved; next attempt resumes from latest persisted byte |
| `Content-Range` mismatch on 206 | Fail closed; never append mismatched bytes |
| Server ignores `Range` (200) | Reset only the affected partial file and restart from zero |
| HTTP 416 | Bounded single reset-and-restart for that file; no unbounded recursion |
| Retries | `max_retries` is the total HTTP attempt budget per `download_file` call |
| Diagnostics | Error messages sanitize URIs (query strings omitted) |

`TransportDownloadResult.bytes_written` reports useful bytes persisted during the invocation: bytes that remain part of the resulting partial/final file after the call completes. Bytes transferred in an earlier attempt but later discarded because the partial was reset (HTTP 200 after `Range`, bounded HTTP 416 restart) are excluded. Bytes that survive a failed attempt and remain in the resumed partial are included. Pre-existing partial bytes from before the invocation are not counted. `DataPackageInstallReport.bytes_downloaded` aggregates those per-file persisted byte counts across the install.

## Cross-cutting ownership (EQO-A remediation note, as of 2026-11-16)

One line per area; "not applicable" lines state the reason.

| Area | Statement |
| ---- | --------- |
| Plan pair | None. This document is proof infrastructure, a satellite of the stages `QUAL-X` and `EBH-6`, not a feature with its own plan; the Operator decided the promote-or-demote question (register entry ADR-REG-004 in [`ENTERPRISE_CROSS_LAYER_CANONICAL_LAYER_INVENTORY_EAC0.md`](../../maintainers/audits/ENTERPRISE_CROSS_LAYER_CANONICAL_LAYER_INVENTORY_EAC0.md)) as demotion on 2026-11-16; closing that register entry is a separate action not done by this note. Recorded in the exemption table of [`../README.md`](../README.md). |
| Tenant isolation | Not applicable: `intergrax/proof_data/` contains no tenant identifier and handles content-addressed proof assets only. |
| Configuration | The download location (`base_uri`) is supplied per install request, separate from the committed descriptor (see "Package identity vs location"). |
| Observability | The only reporting surface is the typed `DataPackageInstallReport` (`intergrax/proof_data/report.py`); the package emits no runtime events and has no logging calls at baseline. |
| Failure and recovery | See "HTTP transport resume semantics" above. |
| Consumers | No importer under `intergrax/`, `agents/` or `applications/` at baseline; the VPI proof scenarios under `platform_proofs/` reference it. |

## Related documents

- [DATASET_REPRODUCIBILITY.md](../../../../platform_proofs/scenarios/verified_product_identification/DATASET_REPRODUCIBILITY.md)
- [DATASET_DISTRIBUTION_REVIEW.md](../../../../platform_proofs/scenarios/verified_product_identification/DATASET_DISTRIBUTION_REVIEW.md)
