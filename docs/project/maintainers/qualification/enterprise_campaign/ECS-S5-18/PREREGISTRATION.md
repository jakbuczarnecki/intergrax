# ECS-S5-18 (WB04) preregistration - DES

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15..26, WB04)
Findings: EQOA-A2-047, EQOA-A7-013, EQOA-A5-015. Gap class: G-IQ. Evidence pin: `origin/development` HEAD at EXE time (recorded in the run record).
Rules: targeted files only, no `-n`, one pytest process at a time, all commands run from the worktree root.
Mock rule: a probe that mocks the unit under test invalidates the run.
Verdict vocabulary: `REFUTED` (oracle met, hypothesis not supported), `CONFIRMED_DEFECT` (oracle violated), `INCONCLUSIVE` (skips or missing input), `BLOCKED_EXACT` (needs Operator-mode or external input).

## EQOA-A2-047 - CTRL-X FRZ-CTL-01 PASS while 15 Security tests fail
- Hypothesis: the CTRL-X security qualification tests still fail at the pin and QUAL-X never fixed them.
- Probe P1 (command):
  `uv run pytest tests/qualification/control_planes/ctrl_x/test_ctrl_x_qualification_batch.py tests/qualification/control_planes/ctrl_x/test_ctrl_x_r1_security_composition.py tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py -q --tb=line -p no:cacheprovider`
- Oracle: exit code 0, summary has 0 failed and 0 errors, and at least one test selected from each of the three files. Any failed or errored test = `CONFIRMED_DEFECT` for COR. Skips in the security files without a reason = `INCONCLUSIVE`.

## EQOA-A7-013 - PDC-D6-R017 MCP exposure security orphaned
- Hypothesis: the two MCP security modules have no executing owner; the obligation is unverified.
- Probe P2a (command):
  `uv run pytest tests/qualification/mcp_server_x/test_mcp_server_x_p5_qualification_batch.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l2_security_trace.py tests/qualification/mcp_server_x/test_mcp_server_x_p7_l3_invoke_security.py -q --tb=line -p no:cacheprovider -rs`
- Oracle P2a: exit 0, 0 failed, 0 errors, and 0 skipped in the two security modules (a skip for absent `fastmcp` = `INCONCLUSIVE`, input missing).
- Probe P2b (command): `git grep -n "PDC-D6-R017" -- docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`
- Oracle P2b: records the current status text of R017 (still "await MCP-SERVER-X P8" = ownership gap persists; named audit step or accepted limitation = gap closed). Informational; the verdict combines P2a and P2b: P2a green and P2b still orphaned = executing evidence exists now but the register record needs an owner/disposition (no product defect).

## EQOA-A5-015 - ENT-AUDIT FULL run predates 14 security-adjacent paths
- Hypothesis: no ENT-AUDIT run record exists after commit 584c84168 (T-IGX-041-M); impacted gates are unproven at the pin.
- Probe P3a (command): `git show --name-only --format= 584c84168`; oracle: lists the changed paths (product, script and impact-map files), establishing the changed set.
- Probe P3b (command): `uv run python -m scripts.enterprise_audit.build_impact_map --since-sha cba32d247 --output .tmp/session/ecs-s5-18/changed_since_selection.json`; oracle: exit 0 and the JSON names the CHANGED-SINCE selection of ENT-AUDIT checks for the range cba32d247..HEAD.
- Probe P3c (command): `git log --oneline cba32d247..HEAD -- docs/project/maintainers/qualification/iiac_evidence/PDC-X/global/ecap`; oracle: a commit after 584c84168 adding an ENT-AUDIT run output = hypothesis refuted; none = no later run record.
- Executing a FULL or CHANGED-SINCE ENT-AUDIT run is a broad run (Operator-mode) and is NOT performed here: if P3c finds no later record the finding is `BLOCKED_EXACT` (input: Operator-mode ENT-AUDIT run at a pinned SHA; owner: ARCH-FREEZE).

## Later stages (not part of this record)
AUD: independent verifier, same revision as the EXE run. COR: per confirmed defect, with negative test, or N/A with evidence. DRV: when the pin moves. CLS: area closure. These are written as "pending AUD" stubs by the producer.
