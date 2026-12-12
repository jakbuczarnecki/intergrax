# ECS-S2-01-RP2 independent verification (2026-12-12)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md
  (ECS-S2-01 R10, ECS-S2-03 R11, S2 exit, rule Q6).
- Verified head: `1bcf93b9184e78a7c01949ed7e83fec9fc9ec3c5` (PR #1693). Base: `development` `d0f2a205e`.
- The verifier did not produce the change. The diff against the base is six files under `docs/` and `tests/`; no
  product path differs from the base.

## Verdict: FAIL

The re-pins and the added disposition row are correct. ECS-S2-01 is nevertheless not met: its acceptance requires
"COMPAT-X gates exit 0", and they do not.

## Findings

### F1 (blocking): COMPAT-X event-evolution gates are red

The 15 compat-x files that `REPIN_2.md` lists as not run were run here: exit 1, **11 failed, 232 passed**.

- Failing files: `test_compat_x_event_evolution_f35_security_audit_trail_site.py` (2),
  `test_compat_x_event_evolution_r3_p0_gates.py` (4), `test_compat_x_event_evolution_r3_r1_gates.py` (5).
- Cause reported by the gates: `unclassified persistence append intergrax/skills/host_lifecycle.py:66
  self.trail.append`, canonical production persistence bypass count 1 (expected 0).
- Origin: `3bf1fa0af` (#1608, ECS-S5-34), an ancestor of the last accepted pin revision `1de775f89`.
- The failure is not introduced by PR #1693. Product code and the failing test files are identical on the base, so it
  is present on `development`.
- `EVIDENCE.md` records that the other 15 files passed on an earlier head and were not rerun on the final head.
  `REPIN_2.md` again did not run them, because they do not read the changed pins. They do read product code, so under
  S2 exit and Q6 that reason does not carry their earlier result to this revision.

Required: the owner settles the append site (classify it with authority, or correct the product path) without
weakening the gate, and all 20 compat-x files are run at the re-pinned revision.

### F2 (minor, the stated replay gap): acceptable, not a failure by itself

`package_wiring.py`, `roster_agent_contract_authority.py` and `model_call_runtime_evidence_adapter.py` (#1698, #1699)
are covered only by W06 rows whose qualification head predates the change. A check of all 17 post-base paths found the
same three and no other without a row written for its latest change.

Why this does not fail the verification: the ECS-S2-03 acceptance "26/26 paths" concerns the paths of the recorded
scope, which do not include these three; the path-based gates exit 0; the gap is stated openly; and the W06 witnesses
for the three paths were run here at this revision and pass, as does the #1698 test
`test_host_binding_mig7.py`.

Limit: no file run here exercises `generate_with_tools` or `stream_with_tools` through
`ModelCallRuntimeEvidenceAdapter`, the behaviour #1699 changed. Under Q6 the three W06 dispositions should not be
reused as evidence for these changes; add scoped rows with a witness that exercises each change, or carry them to the
ECS-S5-01 classification.

### F3 (minor): PR description is stale

The PR #1693 description lacks the "Second merged base: `d0f2a205e`" section and the run after the second merge that
`REPIN_2.md` contains.

### Observations

- `adapter.py` has two rows for #1663 (TOOL-LIFE-X and AFS-W3-22). Redundant, stated in `REPIN_2.md`.
- #1621 removed `tenant_required` and `default_tenant_id` from the request-identity helpers. This is an intentional
  fail-closed change of a signature, which the COMPAT-X inventory does not measure. "No compatibility defect" in
  `REPIN_2.md` should be read as: no shim and no unversioned persisted-shape change found.

## Re-pins checked

Recomputed with the unchanged classifier at the verified head; every value equals the pin.

| Counter | Value |
|---|---|
| raw candidates | 7585 |
| remainder raw candidates | 7584 |
| semantic surfaces | 2086 |
| legacy-projected surfaces | 1989 |
| exclusions | 5499 |
| `compat.shim` candidates | 512 |
| unclassified candidates | 0 |
| remainder fingerprint | `7d517b618ab0a1916eaa4f7b5823a8b45920ce414b8daefb1a3cc2accc96e913` |

- Removing the two added candidates from the current remainder gives 7582 and fingerprint `0254fbb9...`, the previous
  pin. No substitution is hidden in the remainder.
- The 10 exclusion line moves (4, 2, 1, 3 by file) are present in the fixture and in `COMPAT_EXACT_DELTA.json`.
- The classifier sources are unchanged by this PR; no assertion or negative control is removed or relaxed.
- The diffs of `sqlite_provider_invocation_store.py` and the PostgreSQL `adapter.py` match the record and the row text.

## Commands and results

All files named explicitly, no `-n`, clean tree at the verified head.

- The 11 files named in `REPIN_2.md` (five compat-x, six replay-x), one invocation: exit 0, 204 passed (19 min 38 s).
- The other 15 compat-x files: exit 1, 11 failed, 232 passed (F1).
- `test_postgresql_bounded_fetch.py` and `test_afs_w3_18_provider_invocation_tenant.py`: exit 0, 42 passed.
- Witnesses of F2 (`test_mcp_server_x_p7_l1_contract.py`, `test_state_x_p0_baseline.py`,
  `test_host_binding_mig7.py`, `test_routing_hooks_through_evidence_wrapper.py`,
  `test_r8_evidence_adapter_token_count.py`, `test_p6r_evidence_adapter_flags.py`): first run 107 passed, 3 failed for
  missing optional packages (`qdrant_client`, `ollama`) in the fresh environment; `test_host_binding_mig7.py` rerun
  with `--extra vector-qdrant --extra llm-ollama`: exit 0, 7 passed.
