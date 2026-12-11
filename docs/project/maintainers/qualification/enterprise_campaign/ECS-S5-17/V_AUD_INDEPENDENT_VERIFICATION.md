# ECS-S5-17 (WB03) independent V-AUD verification

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-17, WB03, stage AUD)

The auditor did not produce the run and re-derived every result below. Producer dossier: PR 1489, head `6a2747805fa31061a13ad19b49901fd14e566711` (not merged when audited), files `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `EVIDENCE.md`, `DISPOSITION.md`, `run/`.

## Revision
- Audited run revision: `2756394d326a7ddc61a7033ab842d0dffa38a94c` (detached checkout in the auditor's own worktree; clean).
- `origin/development` at audit time: `3f2dc796e0d253b0ec39c2f52bad8a0e918f0567`.

## 1. Preregistration integrity
- `git show 6a2747805:.../PREREGISTRATION.md | sha256sum` = `3073589c5dd7e0955c1978bdf35f0ca86c3f1a0f87cc42df5789f2aa48ee9e10`, equal to `PREREGISTRATION.sha256`.
- The same file at the DES commit `fa20547f3` (committed 2026-12-10T18:37:27+01:00) has the identical hash, so it was not edited after DES.
- The run/EVD/DIS commit `6a2747805` is dated 2026-12-10T18:47:08+01:00, ten minutes after DES. The run logs (`run/*.log`) first appear in that commit; none exists in the DES commit. Order PASS.
- Superseded first run at `edea0bf78`: `EVIDENCE.md` states it was superseded and "is not used as evidence". No logs of it are retained, so nothing invalid can be mistaken for evidence. PASS (marking is textual, in EVIDENCE.md only).
- Moved-development claim: `git diff --stat 2756394d3 origin/development -- intergrax agents applications tests pyproject.toml uv.lock` is empty (re-derived against `3f2dc796e`). Claim CONFIRMED. The preregistered before == after rule was formally not met; the empty code/test delta makes the run equally valid at both revisions.

## 2. Independent probe re-runs (one pytest at a time, no `-n`, run revision checked out)
| Probe | Command (as preregistered) | Exit | Auditor result | Producer record |
|---|---|---|---|---|
| P1 | pytest fc3_inbound_verifier_fail_closed + interaction_intake_service `-q --tb=line` | 0 | 22 passed, 1 warning | 22 passed: match |
| P2A | `git grep -n -e "if self._context_engine is not None and self._llm_adapter is not None" -e "raise" -- intergrax/runtime/nexus/uaep/uaep_executor.py` | 0 | match at line 373; raises at 161, 328, 395, 541, 997, 1047, 1063, 1068, 1124, 1353 | match at 373: match |
| P2B | pytest mem_xint6 `test_fail_closed_without_context_engine_when_sources_active` + d2r `test_f_d2_10_markers_without_the_relocated_uaep_root_fail_closed` | 0 | 2 passed | 2 passed: match |
| P3 | pytest od_037_guard + nexus_loop_governance + d1_adversarial_lifecycle | 0 | 31 passed, 1 warning | 31 passed: match |
| P4 | pytest skill_execution_pinning_wiring_store_precedence | 0 | 9 passed | 9 passed: match |

Per-file counts for P1/P3 were not re-split; the totals equal the producer's, and zero-collection (probe defect) is excluded because the totals are non-zero and equal.

## 3. A4-031 static oracle (independent)
`intergrax/runtime/nexus/uaep/uaep_executor.py` lines 373-397: `if self._context_engine is not None and self._llm_adapter is not None:` assembles context, then the block ends at line 397 and line 398 continues with `RuntimeState` construction. There is no `else`, and no fail-closed denial for an unset engine or adapter. The only `raise` inside the block (line 395) converts `StructuredModelInputRequiredError` to `UAEPBlockedError`; it concerns structured input, not an unset engine. The conditional skip persists, so per the preregistered oracle the finding is not closed whatever P2B returns (P2B passes, 2 passed, but does not cover this branch).

Blocker, as named in `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/orchestration/EQO_OPERATOR_UNLOCK_PACKET.md`, table "Decisions that unblock work": **OD-031** "Explicit fail-closed on the unset UAEP assembly path, knowing partial hosts will stop"; READY after that choice: a Composer changes `uaep_executor.py` and adds the four tests named in the packet. Owner: Operator. The producer's DISPOSITION names OD-031 and the owner exactly. This audit does not decide OD-031.

## 4. Per-finding verdict
| Finding | Verdict | Basis |
|---|---|---|
| EQOA-A4-026 | CONFIRMED (already corrected, oracle met) | P1 reproduced: exit 0, 22 passed |
| EQOA-A4-037 | CONFIRMED (already corrected, oracle met) | P3 reproduced: exit 0, 31 passed |
| EQOA-A3-027 | CONFIRMED (already corrected, oracle met) | P4 reproduced: exit 0, 9 passed |
| EQOA-A4-031 | CONFIRMED_SCOPED | Producer's BLOCKER disposition confirmed: P2B green but static oracle fails at line 373; open G-DEC gap gated on OD-031 (Operator). Not closed. |

Scope note: "CONFIRMED" means the producer's disposition is reproduced at the run revision by the preregistered probes only; it is not a claim beyond those oracles.

## 5. Overall verdict
**CONFIRMED_SCOPED**: the producer's record is reproduced exactly (three findings closed on fresh evidence, one honest blocker). Area WB03 is not closed because of A4-031.

## 6. Needs
- COR: A4-026, A4-037, A3-027 need none. A4-031 needs the Operator to record OD-031 as accepted; then a Composer edits `uaep_executor.py` (fail-closed branch for unset engine or adapter) and adds the four packet tests with negative cases. A product-tier edit also needs the IIAC activation check (changes under `intergrax/` after ae467c8c).
- DRV: `git diff --stat 2756394d3 3f2dc796e -- intergrax agents applications tests pyproject.toml uv.lock` is empty, so no revalidation is needed for the probed paths now. Repeat if development changes any probed path or after the OD-031 correction (re-run P2A and P2B at least).
- CLS: close A4-026, A4-037, A3-027 on this AUD. Keep WB03 open until OD-031 is decided and COR plus its DRV are done.
