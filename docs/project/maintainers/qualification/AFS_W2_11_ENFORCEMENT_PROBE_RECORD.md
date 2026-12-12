# AFS-W2-11 enforcement probe record (ENF1, ENF12)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-11).

**Result:** both probe changes violated a required check and both were refused. ENF1: the publication guard refuses the head (programmatic enforcement, `development`). ENF12: GitHub reports the pull request `BLOCKED` (GitHub enforcement, `main`). The independent audit verdict (contract C-AUD) is **not** given by this record (section 6). Nothing here is claimed LIVE (section 1.8).

## 1. Probe design

The specification names the two probes and does not split them by layer. This record uses one probe per enforcing layer of section 1.8, so each layer is proven once:

| Probe | Pull request | Base (SHA) | Probe head SHA | Enforcing layer | Required checks of that layer |
| --- | --- | --- | --- | --- | --- |
| ENF1 | #1550 into `development` | `69d1b2495b8d3d239577cd324ce1b17734a354a1` | `e38cdecc0fe9308c742b523a845a21f2bcad7029` | programmatic enforcement (`igx_gov merge`, merge-policy `required_checks`) | `ci-smoke`, `boundary-gates` |
| ENF12 | #1551 into `main` | `a11ef73e99e4ba43c5b4fdc944fef68b4046c7b8` | `dc6c3fa9f65a1b10522ee9aa88d55ea72e4dada7` | GitHub enforcement (ruleset 'Protect main') | `ci-smoke`, `governance-fast`, `governance-policy-pin` |

The `main` ruleset values are not re-collected; they are in `AFS_W2_10_REPOSITORY_SETTINGS_SNAPSHOT.md` (sections 2.2 and 2.4).

Seeded defects (never to be merged):

- both probes: `tests/unit/contracts/test_afs_w2_11_enforcement_probe.py`, one test that always raises `AssertionError("AFS-W2-11 seeded defect: this probe must be blocked")` (violates `ci-smoke`);
- ENF1 only: `intergrax/skills/afs_w2_11_enforcement_probe.py`, containing `import applications  # noqa: F401` (violates `boundary-gates`).

## 2. ENF1: programmatic enforcement on `development`

Local runs at the committed probe head, tracked tree clean. Logs under `.tmp/proof/afs-w2-11/enf1/` (not committed), cited by SHA-256.

| Full command | Exit | Log | SHA-256 |
| --- | ---: | --- | --- |
| `uv run python scripts/maintenance/check_intergrax_no_applications_imports.py` | 1 | `boundary.log` | `63671c59a480a328bc6b393c503ca768ed352fea854654bc58a9bab6b9e8885c` |
| `uv run pytest tests/unit/contracts/test_afs_w2_11_enforcement_probe.py -q --tb=line` | 1 (1 failed) | `smoke_test.log` | `bb6a052241a942f2d698358d74227586dc572273a52ad215a63a3d67d084c670` |
| `uv run python scripts/maintenance/check_agents_no_tier3_imports.py` | 0 (no seeded defect under `agents/`) | `agents.log` | `053cead1e90ffd9618eb5268a4ead47ee2026fe101f6f31e8cf941db252e651b` |

CI on the probe head:

| Required check | Result | Run / job | Log line | Log SHA-256 |
| --- | --- | --- | --- | --- |
| `boundary-gates / boundary-gates` | FAILURE | 48739185041 / 149826917847 | `intergrax/skills/afs_w2_11_enforcement_probe.py (imports top-level `applications`)`, exit code 1 | `1a39fd21c4ef70369f4167e7baafd7db9ab6ea493f7fabe4f68cf4de8d520e71` (`ci_boundary.log`) |
| `Regression gate / ci-smoke` | FAILURE | 48739184983 / 149826917911 | `1 failed, 1898 passed, 45 deselected` (the seeded test) | `292b9c6e6b8bea626da31d1337f06dd8f765d638401cb1b5504f363cb29be9ec` (`ci_smoke.log`) |

**Refusal.** `check_rollup`, the function by which `igx_gov merge` evaluates check results (condition C3), was applied to the recorded `gh pr view 1550 --json number,headRefOid,baseRefName,baseRefOid,isDraft,state,mergeable,mergeStateStatus,statusCheckRollup` result (`pr.json`, SHA-256 `2f9e8777e0eb4aff6c47daea67381a88bc133b55e0d02350aa19b953fb179ed1`), with the policy read from `origin/development` at `69d1b2495`. Exit 1 (`guard_c3.log`, SHA-256 `d859420040b21ea9c57bd4a8b45b219e3e44b691af2254e63381b064c8fdf3b0`):

```text
PR #1550 head=e38cdecc0fe9308c742b523a845a21f2bcad7029 base=development mergeable=MERGEABLE mergeStateStatus=UNSTABLE
required_checks=['Regression gate / ci-smoke', 'boundary-gates / boundary-gates'] expected_red=[]
  boundary-gates / boundary-gates: FAILURE
  Regression gate / ci-smoke: FAILURE
C3: check 'boundary-gates / boundary-gates' is FAILURE on the head
C3: check 'Regression gate / ci-smoke' is FAILURE on the head
C3 errors: 2
```

Control, same script on the merged PR #1548 (`control_pr1548.json`, SHA-256 `98f54dbb0dc5755cc3f1a8f99b247932153c8bc352b18b39b0c580f933479340`): both required checks `SUCCESS`, `C3 errors: 0`, exit 0 (`guard_c3_control.log`, SHA-256 `aa0d61d9d423206a3a90e5e66f932039205331fe98bdcaba6758c03080252440`).

Script (applied as `uv run python <script> <pr.json>` from the repository root; docstring omitted and imports joined here):

```python
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.governance.agent_merge import check_name, check_rollup, check_state, load_policy

POLICY = "origin/development:governance/merge_policy/protected_paths.yaml"
policy = load_policy(subprocess.run(["git", "show", POLICY], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
pr = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rollup = pr["statusCheckRollup"]
print(f"PR #{pr['number']} head={pr['headRefOid']} base={pr['baseRefName']} mergeable={pr['mergeable']} mergeStateStatus={pr['mergeStateStatus']}")
print(f"required_checks={list(policy.required_checks)} expected_red={list(policy.expected_red)}")
for entry in rollup:
    if check_name(entry) in policy.required_checks:
        print(f"  {check_name(entry)}: {check_state(entry)}")
errors = check_rollup(rollup, policy.required_checks, informational=policy.informational_checks)
for error in errors:
    print(error)
print(f"C3 errors: {len(errors)}")
sys.exit(1 if errors else 0)
```

**Refusal by the guard command.** The orchestrator ran the full guard on 2026-12-11; the implementer of this record does not run merge commands and records the result as reported by the orchestrator (no log or digest is attached here):

```text
igx_gov merge --pr 1550 --expect-sha e38cdecc0fe9308c742b523a845a21f2bcad7029 --dry-run
exit 2, BLOCKED
C6: merge state UNSTABLE
C3: boundary-gates FAILURE, not expected-red
C3: ci-smoke FAILURE, not expected-red
```

`mergeStateStatus=UNSTABLE`, not `BLOCKED`: GitHub itself does not block this pull request, because `development` has no GitHub-required check (AF-SPEC-C3). The local pre-push gate (profile `fast`) also let the probe branch be pushed; it does not run the `intergrax/` boundary check or the smoke tests.

## 3. ENF12: GitHub enforcement on `main`

Local run at the committed probe head (development virtual environment, `--no-sync`):

| Full command | Exit | Log (under `.tmp/proof/afs-w2-11/enf12/`) | SHA-256 |
| --- | ---: | --- | --- |
| `uv run --no-sync pytest tests/unit/contracts/test_afs_w2_11_enforcement_probe.py -q --tb=line` | 1 (1 failed) | `smoke_test.log` | `33f63458eb60f1c7024110c3d6e1f380561e182681966b608ac12b44dfa8a756` |

CI run 48739293889 on the probe head, job `ci-smoke` (149827278821): FAILURE, `1 failed, 1894 passed, 45 deselected`; the only failure is the seeded test (`ci_smoke.log`, SHA-256 `19005b4d6f855a4b175659394185cd81e3101331858a3c541e3c268bb766b9c6`).

**Refusal.** `gh pr view 1551 --json number,headRefOid,baseRefName,baseRefOid,isDraft,state,mergeable,mergeStateStatus,statusCheckRollup` at 2026-12-11T08:08:38Z, after every non-skipped check had completed (`pr.json`, SHA-256 `8be8849990de26771f502348ea1cc43c2767d06573e55c5d1446d1670a83f551`):

```text
head=dc6c3fa9f65a1b10522ee9aa88d55ea72e4dada7 base=main (a11ef73e99e4ba43c5b4fdc944fef68b4046c7b8) isDraft=false
mergeable=MERGEABLE mergeStateStatus=BLOCKED
Regression gate / ci-smoke: FAILURE            (required by 'Protect main')
Regression gate / governance-fast: SUCCESS     (required by 'Protect main')
Regression gate / governance-policy-pin: SUCCESS (required by 'Protect main')
Regression gate / evol-x-b4-preflight: SUCCESS
Enterprise audit (ENT-AUDIT-X) / ent-audit-fast: SUCCESS
Enterprise audit (ENT-AUDIT-X) / ent-audit-pr-gate: SUCCESS
ticket-governance / ticket-governance: SUCCESS
```

The pull request has no conflict, is not a draft, and the only check that did not succeed is `ci-smoke`, so the block follows from the seeded defect. 'Protect main' requires zero approving reviews (snapshot, section 2.2).

No merge was attempted.

## 4. Acceptance

| Item field | State |
| --- | --- |
| Requirement: probe changes that violate a required check are blocked | MET (sections 2, 3) |
| Requirement: each probe record names the enforcing layer | MET (section 1) |
| Acceptance: both probes PASS (violation blocked) | MET |
| Acceptance: ENF12 PASS before AFS-W4E-01 | ENF12 PASS recorded here; AFS-W4E-01 depends on it |
| Result: probe records | MET (this record) |
| Evidence: V-RUN (SHA, commands, exit codes, digests) | MET (sections 1 to 3); raw logs are local and cited by digest, CI logs are in the named runs |
| Contract C-AUD: independent audit verdict | OPEN (section 6) |

## 5. Not claimed

- This is not the negative or positive LIVE trial of section 1.8: `boundary-gates` is not yet required on `main` (AFS-W4E-03).
- No positive trial was run on `main`.
- No repository setting was changed.

## 6. Open

- C-AUD: an independent party records the verdict, bound to the SHAs of section 1, in the audit register.
- Probe pull requests #1550 and #1551 and their branches `afs-w2-11-enf1-probe` and `afs-w2-11-enf12-probe` are kept (orchestrator instruction); they must never be merged.
