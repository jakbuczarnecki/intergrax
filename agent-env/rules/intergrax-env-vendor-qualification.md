---
description: Environment configuration and vendor integration qualification guardrails
loading: auto
---

# Intergrax — env config & vendor qualification

**Authority (semantic detail):** the qualification record the task cites. **Evidence layout:** [intergrax-session-artifacts.md](intergrax-session-artifacts.md) (`.tmp/` only).

## Environment configuration

- Environment-specific values **must** enter through **environment variables** and existing **approved typed configuration contracts** (Integrations/platform settings modules — not ad-hoc literals in product code).
- **Forbidden:** hardcoded credentials, API keys, secrets, or production vendor endpoints in source, tests committed as qualification proof, or agent/session artifacts.
- **Missing mandatory configuration:** fail closed at composition/startup — no silent defaults that widen authority or bypass contracts.
- **Diagnostic overrides:** explicit operator intent, temporary, isolated (prefer `.tmp/session/<task-id>/` overlays), restored after use; never checked into tracked trees.
- **Logging & evidence:** no secrets in logs, subprocess argv, process-tree snapshots, or qualification bundles; redact or omit — see session-artifacts rule for capture paths.

## Vendor integration qualification

- Prefer **Docker / Testcontainers** for real infrastructure when suitable: **pinned** service versions, readiness probes, bounded teardown.
- **Cloud-only** integrations: use controlled vendor **sandbox** environments when live integration proof is required.
- **Contract stubs, fakes, or in-process doubles** are not real vendor integration evidence — label scope accordingly in qualification records.
- Preserve **platform-defined contracts**, provider **replaceability**, and **sanctioned composition ownership** (as defined by the qualification record the task cites); no vendor-specific shortcuts at semantic boundaries (`intergrax/` ↔ `agents/` ↔ `applications/` layering unchanged).

## Current C10/C15 restriction (operator freeze)

Until explicitly lifted by an Operator decision — **do not change**:

- Preserve the **original Windows** execution environment for this workstream.
- **No Docker migration**, **no new vendor integrations**, **no production configuration** changes.
- **Diagnostic pytest** (broad/unbounded suites, harness replay): requires **separate operator authorization**; respect the Test budget section of [intergrax-core.md](intergrax-core.md).
- Qualification and program statuses remain unchanged by rule or tooling edits alone; they change only through the qualification record the task cites.
