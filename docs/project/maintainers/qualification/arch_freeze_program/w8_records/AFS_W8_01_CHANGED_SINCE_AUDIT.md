# AFS-W8-01 changed-since audit at M3 (attempt 1)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W8-01; N11, FRZ-FRZ-10).

**Result: NOT MET. The audit run produced no report.** This record claims no PASS, does not claim N11 and changes no FRZ or qualification status.

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`. M3 = `af686cd497310f2133eae49caac86428a2a77546`. Head under check = `e4dfffd6d0ea0db32903cf12b053cc60dd88e481` (M3 is its ancestor).

## Authorization

The run and the reading of the seven paths below are covered by OD-AF-118 (recorded separately). The author of this record received that decision as relayed by the coordinator and has not read the OD-AF-118 record.

## Run

| Item | Value |
| --- | --- |
| Command | `uv run python -m scripts.enterprise_audit.run_enterprise_audit --mode CHANGED-SINCE --since-sha af686cd497310f2133eae49caac86428a2a77546` |
| Wrapper | `python scripts/hooks/igx_bounded.py run --name w8-01-audit --limit 21600 --dir .tmp/proof/w8-01` |
| Where | local, clean worktree at the head under check; not CI |
| Environment preparation | `uv sync --frozen --extra dev-ci --extra dev-ci-rag` before the run |
| Start, end (UTC) | 2026-12-31T15:42:32Z, 2026-12-31T15:47:47Z (315.3 s) |
| Exit code | 1, from an unhandled `FileNotFoundError` (not an audit verdict) |
| Selection | 31 checks (28 pytest, 3 Python scripts), not escalated to FULL; listed with the selection function before the run |
| Checks passed, failed | unknown; no outcome was written |
| Report files | none written |

The traceback ends in `manifest_digest`, called from `runner.py` after the check loop: `intergrax/platform/enterprise_audit/data/enterprise_audit_check_manifest.v1.json` no longer existed.

### Cause

The worktree was removed while the run was using it. The worktree lifecycle ledger (`<git common dir>/igx-worktree-ledger.jsonl`) holds a removal intent for that worktree at 2026-12-31T15:47:32Z, with the proof "ancestor of origin/development"; 15 s later the run ended. Afterwards the directory held only `.tmp`, `.venv`, `build` and part of `tests`, and git no longer knew it. What started the reclaim is not determined. Whether any check ran against missing files is not determined.

The command was run once and was not run again.

### Preserved evidence

Outside git, in `<parent of main checkout>/_wt/intergrax/_evidence/w8-01-attempt1/`:

| File | SHA-256 |
| --- | --- |
| `w8-01-audit.log` | `cbd6c2302d59d54a41922bb87298bc01916483dcd41af9ec77a2074d834263db` |
| `w8-01-audit.task.json` | `c61d27e9fd602c19079a791df9a13127e13e58cbb025d030819c3dd01c2b9acc` |

## Changes since M3

`git diff --name-only M3 HEAD`: 187 paths (130 added, 57 modified).

| Area | Paths |
| --- | --- |
| `docs/project/maintainers/qualification/` | 180 |
| `docs/project/architecture/satellites/` | 3 |
| `docs/project/technical/guides/` | 2 |
| `docs/project/capabilities/plan/` | 1 |
| `docs/project/maintainers/delivery-specifications/` | 1 |
| outside `docs/` | 0 (`git diff --name-only M3 HEAD -- . ':!docs'` is empty) |

`executable_identity_violations(M3, HEAD)` (`tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`) returned exactly seven paths. They are the seven of OD-AF-113 point 1, with none added and none missing:

- `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`
- `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`
- `docs/project/architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`

The result is not empty. OD-AF-118 (recorded separately) accepts exactly these seven paths for AFS-W8-01, N2, closure publication and CLOSED.

## Post-freeze policy state

| Item | Observation |
| --- | --- |
| Activation | OD-AF-25; `AFS_W5_07_PFP_ACTIVATION_RECORD.md` |
| Held-path record | `AFP/held_path_freeze.v1.json`: `ACTIVE`, phase `FREEZE_HOLD`, `g2_sha` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, no exceptions |
| Guard in CI | `.github/workflows/held-path-freeze.yml`; check `held-path-freeze` passed on PR #2434; push run `52987146657` on the head under check: success |
| Guard run locally at the head under check | `python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD`: exit 0, `FREEZE_HOLD: 0 held path(s) changed since 4d605cc0ce7ed1a469ee4b9a42441a91e411d999, 0 without a valid exception` |

## Acceptance

| Criterion | Status | Basis |
| --- | --- | --- |
| Policy active | observations above support it; not accepted by this record | the verification the task names (CHANGED-SINCE M3) did not complete |
| Changes since M3 only within the allowlist | met only under a named Operator decision (OD-AF-113 point 1 for ENTRY; OD-AF-118 for W8-01) | identity check returns the seven accepted paths |
| Evidence V-RUN (CHANGED-SINCE M3) | NOT MET | the run aborted; no check outcome, report or verdict |
| Task AFS-W8-01 | NOT MET | the line above |
| N2 (identity and allowlist part) | met only under OD-AF-118; other N2 parts not checked here | identity check above |
| N11 | NOT MET | AFS-W8-01 is not met |

## Open

A second run needs a new instruction: this attempt was authorized as one run. Before it, the worktree should be locked (`git worktree add --lock`) so that the lifecycle reclaim cannot remove it during the run.
