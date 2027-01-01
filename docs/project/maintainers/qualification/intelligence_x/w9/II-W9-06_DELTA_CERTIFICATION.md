DRAFT - no result, no acceptance.

# II-W9-06: enterprise delta certification

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (IIS-W9-06; 1.8b phase D). `Q/` = `docs/project/maintainers/qualification/intelligence_x/`.

## 1. Requirement and evidence

| Clause | Evidence that will prove it |
|---|---|
| Output: independent certification record, affected-domain dispositions, limitations | Record of the existing certification authority |
| II-OPR-07.02, 07.07, 07.09; II-AC-08, 09, 13, 14 | FRZ, EVOL, ENT and IIAC evidence per affected domain; coverage rows |
| Positive: required affected obligations accepted, no false global promotion | Disposition table with an explicit "not promoted" statement |
| Negative: reject self-issued certificate, stale evidence, unqualified live provider, hidden mandatory exclusion | Certifier identity; SHA per evidence item; provider qualification reference; exclusions of specification 1.5 listed |
| Acceptance: exact candidate identity; reviewer other than producer | Record naming the SHA |

## 2. Preconditions

II-W9-05 accepted; IIS-W8-08 Foundation recertification done; candidate SHA and `<base>` (accepted Foundation or W1 baseline SHA) recorded.

## 3. Commands

```
git diff --name-only <base>...<sha>
git diff --name-only <base>...<sha> -- intergrax/runtime/policy intergrax/runtime/governance intergrax/runtime/security intergrax/runtime/sandbox intergrax/runtime/execution/authority intergrax/core/security intergrax/fastapi_core/auth 'applications/*/deploy/*' testing_support '*conftest.py' tests/unit/governance scripts/ci scripts/governance scripts/qualification scripts/maintenance scripts/gates scripts/release agent-env docs/audit_results pyproject.toml uv.lock
uv run python scripts/enterprise_audit/run_enterprise_audit.py run --mode CHANGED-SINCE --since-sha <base> --output-dir .tmp/proof/ii-w9-06/<sha>
uv run python scripts/enterprise_audit/build_impact_map.py --since-sha <base> --output .tmp/proof/ii-w9-06/<sha>/impact.json
uv run python scripts/governance/verify_trusted_policy_pin.py
uv run python scripts/governance/verify_held_path_freeze.py --repo-root . --head <sha>
```

## 4. Elevated files and pins to re-certify

The list is recomputed from the final diff, never copied from here: run the first command of section 3 and match every path against the `elevated` and `operator_reserved` entries of `governance/merge_policy/protected_paths.yaml`, which is the authority. The second command is a shortcut over a selection of those entries, not a replacement. A `pyproject.toml` or `uv.lock` change also needs the policy's semantic check.

Seen on the integration branch against `development` when this draft was written (to be recomputed):

- `intergrax/runtime/execution/authority/`: `goal_admission.py`, `goal_binding.py`, `goal_source_composition.py`, `narrowing.py`
- `intergrax/runtime/governance/default_root_execution_launcher.py`
- `scripts/qualification/intelligence_x/connectivity/ii_w1_03_connectivity_probe.py`
- `testing_support/decision_e2e/council.py`

Pins, baselines and ratified lists to check:

| Item | Path | Note |
|---|---|---|
| Contract census | `tests/unit/architecture/rw_gates_contract_census_unratified.txt` | changed on the branch |
| Frozen regression closure | `tests/unit/runtime/architecture/test_npsc5e_r2_h2_q1_frozen_regression_closure.py` | changed on the branch |
| EE-final revalidation pin | `tests/unit/runtime/architecture/_ee_final_enterprise_facts.py` | known to fail on the branch; not moved by implementers |
| Enterprise audit baseline | `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` | promotion is a separate authorized step |
| Trusted policy pin | `governance/TRUSTED_POLICY_PIN.yaml` | Operator-tier |
| Held-path freeze | `docs/project/maintainers/qualification/arch_freeze_program/held_path_freeze.v1.json` | elevated |

## 5. Results

| Field | Value |
|---|---|
| `<base>` and candidate SHA | not measured |
| Recomputed elevated list; pins moved and by whose authority | not measured |
| Audit and verifier exit codes | not measured |
| Disposition per affected domain (FRZ, EVOL, ENT, IIAC) | not measured |
| Limitations and exclusions | not measured |
| Certifier; verdict | not measured |

## 6. Who judges

The existing certification authority, independent of the producers. No certificate is self-issued.

## 7. Stop rules

- Stale evidence, a pin moved without authority, an unqualified live provider or a hidden exclusion: no certificate; withhold the consumer gate and requalify the affected domain.
- A later change to a certified path invalidates that domain's disposition only (1.8a rule 3).

## 8. Known limits

No global FRZ promotion; live admission and PROD-Q are outside the scope. The known branch failures (the EE-final pin and `test_npsc5f_final_head_matches_origin_development`) must be disposed at the published candidate.

## 9. Gaps in tooling

No read-only command prints the tier of every path of a diff; matching against the policy file is manual.
