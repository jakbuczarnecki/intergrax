# ECS-S5-15 (WB01) stage DES: preregistration of probes and oracles

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15 WB01)

Stage: DES (EQO-W3-WB01-DES). Gap class: G-IQ. Findings: EQOA-A1-021, EQOA-A4-015, EQOA-A4-044, EQOA-A5-003, EQOA-A7-030.

The SHA256 of this file is recorded in `PREREGISTRATION.sha256` and committed before any probe below is run. Probes run once against the revision `REV` = `origin/development` as fetched at EXE start (recorded in the EXE record). Product code under test is the `REV` tree; the worktree adds only documentation files. Git probes address `REV` explicitly, so the working tree does not affect them. No probe or oracle is changed after this commit; a later change is a new preregistration with a new hash.

Source of the findings: `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl` (baseline `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`).

Result values per probe: `PASS` (oracle met), `FAIL` (oracle not met), `OBSERVED` (the probe records facts that a disposition then reads against the oracle; exit code 0 alone is not a verdict).

## P00 historical WB01 probe (all findings, area level)

- Command: `uv run pytest tests/unit/governance/test_iiac_activation_gate.py -q --tb=line`
- Command SHA256 (preregistered 2026-11-27, `EQO` WB01 manifest): `b95cf0cc75c3fd56a677ea9bbeb8de5aa36b817d84cfa04a666208399b1083fa`
- Oracle: exit 0, zero failed. Role: continuity with the historical WB01 results (37 passed 1 skipped at `524afcb3c`; 1 failed at `28c27cb`). It does not by itself close any finding of this area.

## P01 EQOA-A1-021 (independent audit claimed with no audit artefact)

- Command: `git grep -n -I -e 324ad07d6 REV -- . ':!docs/project/maintainers/qualification/enterprise_quality_oversight'`
- Oracle: the finding is REFUTED only if at least one hit file is an audit artefact (an auditor-authored record with a verdict bound to commit `324ad07d6` or to the freeze control it created). If every hit is a roadmap, checklist, matrix or register row that only cites the SHA, the evidence deficiency STANDS and the disposition is an exact blocker or an owner relabel.

## P02 EQOA-A4-015 (production_mode False reachability)

- Command: `git grep -n -E "production_mode\s*(=|:\s*bool\s*=)\s*False" REV -- agents intergrax ':!*.ipynb'`
- Oracle: every hit is enumerated and classified as lab/test-only or as reachable by a production-qualified host, citing a documented flag contract. The finding is dispositioned CORRECTED/REFUTED only if every hit is shown lab/test-only by cited evidence. A hit with no such evidence stays an exact blocker (owner: Governance + Execution owners).

## P03 EQOA-A4-044 (host-task router ignores NexusLoop production_mode)

- Command A: `uv run pytest tests/unit/runtime/execution/test_fc1_host_task_routing_posture.py -q --tb=line`
- Oracle A: exit 0, zero failed, at least one collected test asserts that a non-production-state agent is rejected on the host-task path in production mode (negative test).
- Command B: `git grep -n -E "AgentRouter\(|production_mode" REV -- intergrax/runtime/execution/nexus_host_execution.py`
- Oracle B: the router built by `build_host_task_execution` receives the loop `production_mode` (a `production_mode` argument is passed into `AgentRouter(`). If the router is still built with the default, the defect is CONFIRMED for COR regardless of Command A.

## P04 EQOA-A5-003 (GOV-X1 gates rewritten, no weakening review)

- Command A: `git diff 27af801 REV -- tests/qualification/governance/strategy/test_gr10_gates.py` then count removed assertion lines: `git diff 27af801 REV -- tests/qualification/governance/strategy/test_gr10_gates.py | grep -c -E "^-[^-].*assert"`
- Oracle A: removed assertion lines are listed one by one. Zero removed assertions without an equal or stronger replacement means no weakening found for GR-10. Any removed assertion without such a replacement is a CONFIRMED weakening candidate for COR.
- Command B: `uv run pytest tests/qualification/governance/strategy/test_gr10_gates.py -q --tb=line`
- Oracle B: exit 0, zero failed (the current gates hold).
- Command C (GR-12 half of the finding): `git diff --stat 27af801 REV -- tests/qualification/governance/gr12` (removed-assertion count per file: `git diff 27af801 REV -- tests/qualification/governance/gr12 | grep -c -E "^-[^-].*assert"`). The GR-12 gate files are not executed (broad run, Operator-mode); only the diff is read.
- Oracle C: as Oracle A for GR-12; the result is a count and a list, and a count above zero is a weakening candidate that needs the independent reviewer, not a verdict by this producer.

## P05 EQOA-A7-030 (audit obligations without owner, target SHA or date)

- Command A: `git grep -n -E "DS-3|SSOT-D2|SSOT-D3|F-03|F-04" REV -- docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md`
- Command B: `git grep -n -i -E "re-audit" REV -- docs/project/maintainers/qualification docs/project/maintainers/plans`
- Oracle: the finding is REFUTED only if each of DS-3, SSOT-D2, SSOT-D3, F-03, F-04 has a named owner, a target SHA and a date, or a performed audit record with a verdict exists for it. Otherwise the gap STANDS and the disposition is an exact blocker naming owner and the unblocking input.

## Disposition rules (DIS)

- A finding with a failed oracle on a code probe is recorded as a confirmed defect for COR; this task fixes nothing.
- A finding whose oracle cannot be met from repository evidence gets an exact blocker (missing input, owner). No Operator decision is taken.
- No self-audit: AUD, COR, DRV and CLS are separate records (stubs `pending AUD`).
