# PLAN T-IGX-115-A — K3: App V6.3 held-path set and CI wiring

Status: **FINAL FOR APPROVAL** (batch S1.4a). Not approved. Phase: **pre-G2 in full**.

## 1. Purpose

MEP-AF2 App V6.3 requires a CI guard for the held paths from G2 and leaves it to a separate K3 ticket (RW_PLAN section 16). There is **one** guard implementation, owned by `T-IGX-052-I` (FRZ-FRZ-10). This ticket adds only the V6.3 path set as guard input and its CI wiring. Supports FRZ-FRZ-10; claims no row.

## 2. Dependencies and interface precondition

- `T-IGX-052-I` amended with an exact write set, approved, implemented and merged first (its current plan authorizes no guard code). Serialized after it.
- Precondition on that guard: it takes the protected path set as an input file, reads the G2 SHA and the W5 activation from data outside held paths, is inert while G2 is NOT SET, and never refreshes its own baseline. If the approved 052-I amendment gives another interface, or wires this CI job itself, this plan is amended (new digest) before any work.

## 3. Frozen write set

```text
scripts/governance/held_paths_v63.v1.json
.github/workflows/held-path-guard.yml
tests/unit/governance/test_k3_held_path_set.py
```

Plus `governance/tickets/T-IGX-115-A.md`. No edit of the 052-I guard, schema or test; no second guard.

## 4. Technical contract

- Path set: `intergrax/`, `agents/`, `applications/`, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/`, and the IIAC paths: the IIAC protocol document, the 5 IIAC scripts and the 6 material governance paths of MEP section K, each listed explicitly by repository path. No other entry, no exclusions. The data file and the workflow are themselves held paths.
- Workflow: name and job id `held-path-guard`; `pull_request` and `push` to `main` and `development`; no path filter; no job-level `if`; `fetch-depth: 0`; `permissions: contents: read`; one step calling the 052-I guard with this path set. Making the check required is a settings action outside this ticket.
- Inert before G2; activation stays with `T-B7-PFP-ACTIVATE` (W5), verification with `T-B7-PFP-VERIFY` (W8).

## 5. Test contract

One process at a time; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first and verification: `uv run pytest tests/unit/governance/test_k3_held_path_set.py -p no:cacheprovider` (fails at the base: set and workflow are absent). Cases: set equals V6.3 (counts 5 and 6, every listed file tracked); workflow pins; on a temporary git fixture with a set G2 and activation, a changed, added and deleted held path is denied by the guard, a docs-only change is allowed; with G2 NOT SET the guard is inert.
2. `uv run python -m scripts.governance.igx_gov ticket`

## 6. Review and out of scope

Independent V reviewer. Out of scope: guard logic, freeze pin values, ruleset settings, FRZ promotion, product paths.

Nothing in this plan claims PASS, FRZ promotion, stage closure, independent verification, G2 or M3. An implementer never approves or independently reviews their own work. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-A.md` and no AI-tool attribution.
