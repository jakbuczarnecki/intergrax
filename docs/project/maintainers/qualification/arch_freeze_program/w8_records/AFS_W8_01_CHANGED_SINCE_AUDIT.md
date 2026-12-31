# AFS-W8-01 changed-since audit at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W8-01; N11, FRZ-FRZ-10).

**Result: the CHANGED-SINCE M3 audit passed on attempt 2 (31 of 31 checks, exit 0). "Changes only within the allowlist" is met only under OD-AF-118 point 3.** Attempt 1 ended on an infrastructure fault with no result. This record changes no FRZ or qualification status and records no ladder rung.

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`. M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Authorization

[OD-AF-118](../operator_decisions/OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) (merged at `fcc3387c0b`):

- Point 1 consents to `run_enterprise_audit --mode CHANGED-SINCE --since-sha af686cd497310f2133eae49caac86428a2a77546`, 31 checks run locally one after another, not CI.
- Point 3 accepts the seven documentation paths of OD-AF-113 point 1 also through closure publication and CLOSED (N2, AFS-W8-01), as the only accepted result of the identity check M3..HEAD.

Point 1 states no number of runs. Attempt 2 was ordered by the coordinator, who treats attempt 1 as an infrastructure fault and not as the consented run's result.

## Command

```text
python scripts/hooks/igx_bounded.py run --name w8-01-audit --limit 21600 --dir .tmp/proof/w8-01 -- uv run python -m scripts.enterprise_audit.run_enterprise_audit --mode CHANGED-SINCE --since-sha af686cd497310f2133eae49caac86428a2a77546
```

Both attempts ran locally from a clean worktree, after `uv sync --frozen --extra dev-ci --extra dev-ci-rag`.

## Attempt 1: infrastructure fault, no result

| Item | Value |
| --- | --- |
| Head | `e4dfffd6d0ea0db32903cf12b053cc60dd88e481` |
| Start, end (UTC) | 2026-12-31T15:42:32Z, 2026-12-31T15:47:47Z (315.3 s) |
| Exit code | 1, from an unhandled `FileNotFoundError` (not an audit verdict) |
| Checks passed, failed | unknown; no outcome or report was written |

The worktree was removed while the run was using it. The worktree lifecycle ledger (`<git common dir>/igx-worktree-ledger.jsonl`) holds a removal intent for it at 2026-12-31T15:47:32Z with the proof "ancestor of origin/development". The traceback ends in `manifest_digest`: the check manifest file no longer existed. What started the reclaim is not determined. Recorded as DF-303.

Evidence outside git, `<parent of main checkout>/_wt/intergrax/_evidence/w8-01-attempt1/`: `w8-01-audit.log` SHA-256 `cbd6c2302d59d54a41922bb87298bc01916483dcd41af9ec77a2074d834263db`; `w8-01-audit.task.json` `c61d27e9fd602c19079a791df9a13127e13e58cbb025d030819c3dd01c2b9acc`.

## Attempt 2

| Item | Value |
| --- | --- |
| Head (tested SHA) | `419a3b169d1776a0bd1471ea052206127857e778` = `development` at `fcc3387c0b` merged into the branch of this record; differs from it by this record (attempt 1 text) only |
| Worktree | clean before the run; locked (`git worktree lock`) |
| Start, end (UTC) | 2026-12-31T16:00:44Z, 2026-12-31T16:16:26Z (942.2 s) |
| Exit code | 0 |
| Report status | PASS, certifying run, no findings |
| Checks planned, executed, skipped, failed | 31, 31, 0, 0 |
| Selection | not escalated to FULL: 18 pytest node ids, 10 pytest files, 3 Python scripts |
| Report coverage label | `PARTIAL` (31 of the 91 manifest checks were planned) |
| ENT baseline SHA read by the run | `38db01540ecb797108ae6d9a054f23205f96f675` |
| Check manifest digest | `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab` |

Checks, all exit 0:

- `ENT-A-`: `BND-01`, `BND-03`, `DOC-01`, `EVOL-01`, `EXE-01`, `INV-01`, `PRD-01`, `REG-02`, `SEC-01`.
- `TEN-`: `ASYNC`, `AUTHORITY`, `CONFIG`, `CREDENTIALS`, `CROSS-TENANT`, `EVIDENCE`, `FAIL-CLOSED`, `IDENTITY`, `PROPAGATION`, `PROVIDER`, `RECOVERY`, `STATE`, `TRACE`.
- `VBN-`: `CONTRACT-LEAKAGE`, `CORE-HARDCODING`, `INVENTORY-DRIFT`, `OBS-OPS-COUPLING`, `REACHABILITY`, `REPLACEABILITY-MATRIX`, `SHADOW-SELECTION`, `SILENT-FALLBACK`, `SQLITE-EFFECTIVE`.

Limitations printed by the report:

- "Path B: FRZ-PRD live qualification dimension remains OPEN — see QUALIFICATION_LIMITATIONS."
- "Historical gate PASS at scoped SHA does not imply current-HEAD PASS (ECAP-P2)."

Artifacts outside git, `<parent of main checkout>/_wt/intergrax/_evidence/w8-01-attempt2/`:

| File | SHA-256 |
| --- | --- |
| `enterprise_audit_report.json` | `8793971a321d23a829bdad2850f00b838071b2dd0f352365d7c2b6f8d3b83630` |
| `enterprise_audit_report.md` | `cdda83fe52a2096c107f31f8193ec2aa3817c95af8a66d3c75bf1b7ef2b6b84e` |
| `enterprise_audit_outcomes.json` | `68b97983e79c060685ceccf8dd92c6f9e46348fa7005645e0fd9adb888b85aca` |
| `frz_coverage.v1.json` | `7d4f73460afe24320553e31b19e52e608cd489fe54bccbb58c38fc55c4e6fe40` |
| `vbn_domains.v1.json` | `151d2654ea451e9ffc98c1c500c1c88332f4114c4e691b372679c7d9f1f99bac` |
| `w8-01-audit.log` | `d18c9ddea8874d5c68b39e6faf5909af80e1d845deb7062292974b377661eec8` |
| `w8-01-audit.task.json` | `8ca449275f67eb0b8f831cd962fafc1c35b1a5a43604004083aaff451f163dc5` |

## Changes since M3

`git diff --name-only M3 419a3b169d`: 189 paths (132 added, 57 modified).

| Area | Paths |
| --- | --- |
| `docs/project/maintainers/qualification/` | 182 |
| `docs/project/architecture/satellites/` | 3 |
| `docs/project/technical/guides/` | 2 |
| `docs/project/capabilities/plan/` | 1 |
| `docs/project/maintainers/delivery-specifications/` | 1 |
| outside `docs/` | 0 (`git diff --name-only M3 HEAD -- . ':!docs'` is empty) |

`executable_identity_violations(M3, 419a3b169d)` (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`) returned exactly seven paths, the seven of OD-AF-113 point 1, none added and none missing:

- `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
- `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
- `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`

The result is not empty. It is accepted by OD-AF-118 point 3; the specification text is unchanged.

## Post-freeze policy state

| Item | Observation |
| --- | --- |
| Activation | OD-AF-25; `AFS_W5_07_PFP_ACTIVATION_RECORD.md` |
| Held-path record | `AFP/held_path_freeze.v1.json`: `ACTIVE`, phase `FREEZE_HOLD`, `g2_sha` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, no exceptions |
| Guard in CI | `.github/workflows/held-path-freeze.yml`; check `held-path-freeze` passed on PR #2434; push run `52987146657` on `e4dfffd6d0`: success |
| Guard run locally | `python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD` at `419a3b169d`: exit 0, `FREEZE_HOLD: 0 held path(s) changed since 4d605cc0ce7ed1a469ee4b9a42441a91e411d999, 0 without a valid exception` |

## Acceptance

| Criterion | Status | Basis |
| --- | --- | --- |
| Policy active | met | CHANGED-SINCE M3 passed; held-path record active; guard passes |
| Changes since M3 only within the allowlist | met only under OD-AF-118 point 3 | identity check returns the seven accepted paths; nothing outside `docs/` changed |
| Evidence V-RUN (CHANGED-SINCE M3) | met | attempt 2: clean worktree, tested SHA, command, exit code 0, artifact digests |
| N2 (identity and allowlist part) | met only under OD-AF-118 point 3 | identity check above; other N2 parts not checked here |
| N11 (AFS-W8-01 input) | supported by this record; not declared here | the lines above; AFS-W5-07 is the other input |

The results bind to `419a3b169d`. A later head is not covered by the run.
